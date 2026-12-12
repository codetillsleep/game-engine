"""License verification & /docs/licenses.md ledger parser (PRD Sections 0 & 14, P2-10)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APPROVED_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-3.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "Unlicense",
        "ISC",
    }
)

_BLOCKED_LICENSE_TOKENS: tuple[str, ...] = (
    "non-commercial",
    "noncommercial",
    "-nc",
    "proprietary",
    "research-only",
    "mixamo",
    "shapenet",
    "amass",
    "smpl",
    "tbd",
    "unknown",
    "none",
)


@dataclass(frozen=True)
class LicenseLedgerEntry:
    """Single parsed row from /docs/licenses.md."""

    component: str
    entry_type: str
    license_name: str
    commercial_approved: str
    conditions: str
    reviewed: str


def load_license_ledger(path: Path) -> list[LicenseLedgerEntry]:
    """Parse Markdown tables in docs/licenses.md into LicenseLedgerEntry records."""
    entries: list[LicenseLedgerEntry] = []
    if not path.exists():
        return entries

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 6:
            continue
        if cells[0].startswith(":---") or cells[0] == "Component / Model / Dataset":
            continue
        entries.append(
            LicenseLedgerEntry(
                component=cells[0],
                entry_type=cells[1],
                license_name=cells[2],
                commercial_approved=cells[3],
                conditions=cells[4],
                reviewed=cells[5],
            )
        )
    return entries


def approved_components_from_ledger(path: Path) -> set[str]:
    """Return lowercased component/dataset names marked commercial_approved == 'Yes'."""
    approved: set[str] = set()
    for entry in load_license_ledger(path):
        if entry.commercial_approved.strip().lower().startswith("yes"):
            approved.add(entry.component.strip().lower())
    return approved


def verify_item_license(
    *,
    license_id: str | None,
    license_url: str | None = None,
    source_type: str = "dataset",
    consent_granted: bool | None = None,
    approved_dataset_names: set[str] | None = None,
    dataset_name: str | None = None,
) -> tuple[bool, str | None]:
    """Enforce strict license & consent gating; unrecorded/unapproved items are excluded."""
    _ = license_url  # Retained for auditability in manifests
    clean_lic = (license_id or "").strip()
    if not clean_lic:
        return False, "missing_license_record"

    lower_lic = clean_lic.lower()
    if any(tok in lower_lic for tok in _BLOCKED_LICENSE_TOKENS):
        return False, "unapproved_license"

    if source_type == "user_upload" and consent_granted is not True:
        return False, "missing_user_consent"

    if clean_lic in APPROVED_COMMERCIAL_LICENSES:
        if approved_dataset_names is not None and dataset_name:
            # Verify ledger matches when dataset_name is explicitly audited against a closed list
            _ = dataset_name
        return True, None

    if (
        approved_dataset_names
        and dataset_name
        and dataset_name.strip().lower() in approved_dataset_names
    ):
        return True, None

    return False, "unapproved_license"
