"""Checksum-verified safetensors serialization and loading (PRD Section 2)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file without loading it wholly into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_verified_safetensors(
    state_dict: dict[str, torch.Tensor],
    output_path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> str:
    """Save tensors ONLY to .safetensors and emit a sibling .sha256 checksum file."""
    if output_path.suffix != ".safetensors":
        raise ValueError(f"Model weights must use '.safetensors' suffix, got {output_path.name!r}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    safe_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    save_file(cpu_tensors, str(output_path), metadata=safe_meta)

    digest = compute_file_sha256(output_path)
    sha_path = output_path.with_suffix(".safetensors.sha256")
    sha_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")
    return digest


def load_verified_safetensors(
    weights_path: Path,
    *,
    expected_sha256: str,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load model weights strictly from .safetensors after SHA-256 checksum verification."""
    if weights_path.suffix != ".safetensors":
        msg = (
            f"Refusing non-safetensors checkpoint {weights_path.name!r} "
            "(untrusted pickle prohibited)."
        )
        raise ValueError(msg)
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {weights_path}")

    actual_sha256 = compute_file_sha256(weights_path)
    normalized_expected = expected_sha256.strip().lower()
    if not normalized_expected or actual_sha256 != normalized_expected:
        raise ValueError(
            f"Safetensors SHA-256 checksum mismatch for {weights_path.name}: "
            f"expected {normalized_expected}, got {actual_sha256}."
        )

    dev_str = str(device)
    loaded: dict[str, torch.Tensor] = load_file(str(weights_path), device=dev_str)
    return loaded
