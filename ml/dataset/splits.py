"""Leakage-free asset/artist-grouped splitting and automated leakage verifier (P2-12)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ml.dataset.licenses import APPROVED_COMMERCIAL_LICENSES

SplitName = Literal["train", "val", "test", "test_golden"]


@dataclass(frozen=True)
class LeakageReport:
    """Automated leakage & compliance audit report across dataset splits."""

    is_clean: bool
    total_items: int
    split_counts: dict[str, int]
    cross_split_canonical_hashes: list[str]
    cross_split_raw_hashes: list[str]
    cross_split_asset_ids: list[str]
    cross_split_artist_ids: list[str]
    unlicensed_item_ids: list[str]
    unconsented_item_ids: list[str]
    misplaced_golden_item_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_split_leakage(assignments: Sequence[dict[str, Any]]) -> LeakageReport:
    """Verify zero cross-split asset/artist/hash leakage and 100% license compliance."""
    canon_splits: dict[str, set[str]] = defaultdict(set)
    raw_splits: dict[str, set[str]] = defaultdict(set)
    asset_splits: dict[str, set[str]] = defaultdict(set)
    artist_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = defaultdict(int)

    unlicensed: list[str] = []
    unconsented: list[str] = []
    misplaced_golden: list[str] = []

    for rec in assignments:
        item_id = str(rec["item_id"])
        split = str(rec["split"])
        split_counts[split] += 1

        if rec.get("canonical_sha256"):
            canon_splits[str(rec["canonical_sha256"])].add(split)
        if rec.get("raw_sha256"):
            raw_splits[str(rec["raw_sha256"])].add(split)
        if rec.get("source_asset_id"):
            asset_splits[str(rec["source_asset_id"])].add(split)
        if rec.get("artist_id"):
            artist_splits[str(rec["artist_id"])].add(split)

        lic = str(rec.get("license_id") or "")
        if rec.get("license_verified") is not True or lic not in APPROVED_COMMERCIAL_LICENSES:
            unlicensed.append(item_id)

        if rec.get("source_type") == "user_upload" and rec.get("consent_granted") is not True:
            unconsented.append(item_id)

        if bool(rec.get("is_golden")) and split != "test_golden":
            misplaced_golden.append(item_id)

    cross_canon = sorted(k for k, sp in canon_splits.items() if len(sp) > 1)
    cross_raw = sorted(k for k, sp in raw_splits.items() if len(sp) > 1)
    cross_assets = sorted(k for k, sp in asset_splits.items() if len(sp) > 1)
    cross_artists = sorted(k for k, sp in artist_splits.items() if len(sp) > 1)

    is_clean = (
        not cross_canon
        and not cross_raw
        and not cross_assets
        and not cross_artists
        and not unlicensed
        and not unconsented
        and not misplaced_golden
    )
    return LeakageReport(
        is_clean=is_clean,
        total_items=len(assignments),
        split_counts=dict(sorted(split_counts.items())),
        cross_split_canonical_hashes=cross_canon,
        cross_split_raw_hashes=cross_raw,
        cross_split_asset_ids=cross_assets,
        cross_split_artist_ids=cross_artists,
        unlicensed_item_ids=sorted(unlicensed),
        unconsented_item_ids=sorted(unconsented),
        misplaced_golden_item_ids=sorted(misplaced_golden),
    )


def build_leakage_free_splits(
    records: Sequence[dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    golden_item_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Group records across shared source_asset_id AND artist_id and build deterministic splits."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_asset: dict[str, list[int]] = defaultdict(list)
    by_artist: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_asset[str(rec["source_asset_id"])].append(idx)
        by_artist[str(rec["artist_id"])].append(idx)

    for group in (*by_asset.values(), *by_artist.values()):
        first = group[0]
        for other in group[1:]:
            union(first, other)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)

    golden_ids = golden_item_ids or set()
    golden_clusters: list[list[int]] = []
    regular_clusters: list[tuple[str, list[int]]] = []

    for members in clusters.values():
        has_golden = any(
            bool(records[i].get("is_golden")) or str(records[i]["item_id"]) in golden_ids
            for i in members
        )
        if has_golden:
            golden_clusters.append(members)
        else:
            key = ",".join(sorted(str(records[i]["item_id"]) for i in members))
            digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
            regular_clusters.append((digest, members))

    regular_clusters.sort(key=lambda pair: pair[0])

    # Assign largest regular groups proportionally toward target split sizes.
    total_regular = sum(len(m) for _, m in regular_clusters)
    targets = {
        "train": train_ratio * max(total_regular, 1),
        "val": val_ratio * max(total_regular, 1),
        "test": test_ratio * max(total_regular, 1),
    }
    counts = {"train": 0, "val": 0, "test": 0}
    idx_to_split: dict[int, SplitName] = {}

    for members in golden_clusters:
        for i in members:
            idx_to_split[i] = "test_golden"

    for _, members in regular_clusters:
        # Choose split with greatest remaining ratio deficit (ties prefer train -> val -> test).
        best_split: Literal["train", "val", "test"] = "train"
        best_deficit = -1e18
        for split_name in ("train", "val", "test"):
            deficit = targets[split_name] - counts[split_name]
            if deficit > best_deficit:
                best_deficit = deficit
                best_split = split_name
        counts[best_split] += len(members)
        for i in members:
            idx_to_split[i] = best_split

    assignments: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        entry = dict(rec)
        entry["split"] = idx_to_split[idx]
        assignments.append(entry)

    assignments.sort(key=lambda r: (str(r["split"]), str(r["item_id"])))
    leakage = check_split_leakage(assignments)

    return {
        "schema_version": "1.0.0",
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "leakage": leakage.to_dict(),
        "assignments": assignments,
    }


def load_manifest_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read manifest.jsonl records into dictionaries."""
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))
    return records
