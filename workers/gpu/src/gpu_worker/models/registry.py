"""Versioned Model Registry with dataset, config, commit, metrics, and licenses (P2-19)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from gpu_worker.models.safetensors_io import compute_file_sha256, load_verified_safetensors


@dataclass(frozen=True)
class ModelRegistryEntry:
    """Immutable metadata record for a trained safetensors model checkpoint."""

    model_name: str
    model_version: str
    task: str
    architecture: str
    weights_path: str
    weights_sha256: str
    dataset_version: str
    config: dict[str, Any]
    config_hash: str
    git_commit: str
    metrics: dict[str, Any]
    license_notes: str
    ood_state: dict[str, Any] | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "task": self.task,
            "architecture": self.architecture,
            "weights_path": self.weights_path,
            "weights_sha256": self.weights_sha256,
            "dataset_version": self.dataset_version,
            "config": self.config,
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "metrics": self.metrics,
            "license_notes": self.license_notes,
            "ood_state": self.ood_state,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelRegistryEntry:
        raw_ood = data.get("ood_state")
        return cls(
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            task=str(data["task"]),
            architecture=str(data["architecture"]),
            weights_path=str(data["weights_path"]),
            weights_sha256=str(data["weights_sha256"]),
            dataset_version=str(data["dataset_version"]),
            config=dict(data["config"]),
            config_hash=str(data["config_hash"]),
            git_commit=str(data["git_commit"]),
            metrics=dict(data["metrics"]),
            license_notes=str(data["license_notes"]),
            ood_state=dict(raw_ood) if isinstance(raw_ood, Mapping) else None,
            created_at=str(data.get("created_at", "")),
        )


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hash of a hyperparameter/config dictionary."""
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ModelRegistry:
    """JSON-backed registry enforcing safetensors checksums, provenance, and license notes."""

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path
        self.root_dir = registry_path.parent

    def _resolve_weights_path(self, weights_path: str) -> Path:
        candidate = Path(weights_path)
        if candidate.is_absolute():
            return candidate
        return (self.root_dir / candidate).resolve()

    def _read_all(self) -> list[ModelRegistryEntry]:
        if not self.registry_path.exists():
            return []
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise ValueError("Invalid model registry JSON structure.")
        return [ModelRegistryEntry.from_dict(item) for item in payload["models"]]

    def _write_all(self, entries: list[ModelRegistryEntry]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "0.1.0",
            "models": [entry.to_dict() for entry in entries],
        }
        self.registry_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def register(self, entry: ModelRegistryEntry) -> ModelRegistryEntry:
        """Validate provenance & safetensors SHA-256, then store or update entry."""
        if not entry.dataset_version.strip():
            raise ValueError("ModelRegistryEntry requires non-empty dataset_version.")
        if not entry.git_commit.strip():
            raise ValueError("ModelRegistryEntry requires non-empty git_commit.")
        if not entry.license_notes.strip():
            raise ValueError("ModelRegistryEntry requires non-empty license_notes.")

        resolved = self._resolve_weights_path(entry.weights_path)
        if resolved.suffix != ".safetensors":
            raise ValueError("Registry entries must point to a .safetensors checkpoint.")
        if not resolved.exists():
            raise FileNotFoundError(f"Registered weights file does not exist: {resolved}")

        actual_sha = compute_file_sha256(resolved)
        if actual_sha != entry.weights_sha256.strip().lower():
            raise ValueError("Registered weights_sha256 does not match .safetensors file checksum.")

        expected_cfg_hash = compute_config_hash(entry.config)
        stamped = ModelRegistryEntry(
            model_name=entry.model_name,
            model_version=entry.model_version,
            task=entry.task,
            architecture=entry.architecture,
            weights_path=entry.weights_path,
            weights_sha256=actual_sha,
            dataset_version=entry.dataset_version,
            config=entry.config,
            config_hash=entry.config_hash or expected_cfg_hash,
            git_commit=entry.git_commit,
            metrics=entry.metrics,
            license_notes=entry.license_notes,
            ood_state=entry.ood_state,
            created_at=entry.created_at or datetime.now(UTC).isoformat(),
        )

        entries = [
            item
            for item in self._read_all()
            if not (
                item.model_name == stamped.model_name
                and item.model_version == stamped.model_version
            )
        ]
        entries.append(stamped)
        self._write_all(entries)
        return stamped

    def list_entries(self, *, task: str | None = None) -> list[ModelRegistryEntry]:
        entries = self._read_all()
        if task is not None:
            entries = [e for e in entries if e.task == task]
        return entries

    def get(
        self,
        model_name: str,
        *,
        model_version: str | None = None,
    ) -> ModelRegistryEntry:
        matches = [e for e in self._read_all() if e.model_name == model_name]
        if model_version is not None:
            matches = [e for e in matches if e.model_version == model_version]
        if not matches:
            raise KeyError(
                f"Model not found in registry: {model_name} (version={model_version!r})."
            )
        return matches[-1]

    def load_weights(
        self,
        entry: ModelRegistryEntry,
        *,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Load verified .safetensors weights for a registered entry."""
        resolved = self._resolve_weights_path(entry.weights_path)
        return load_verified_safetensors(
            resolved,
            expected_sha256=entry.weights_sha256,
            device=device,
        )
