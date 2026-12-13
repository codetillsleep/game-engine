"""Calibrated per-joint confidence estimation and binary ECE metrics (P3-09)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from rigcore.templates.humanoid import H_CORE_TEMPLATE


@dataclass(frozen=True)
class BinaryCalibrationReport:
    """Binary confidence reliability metrics across equal-width probability bins."""

    ece: float
    mce: float
    brier: float
    nll: float
    accuracy: float
    avg_confidence: float
    num_bins: int
    per_joint_ece: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ece": self.ece,
            "mce": self.mce,
            "brier": self.brier,
            "nll": self.nll,
            "accuracy": self.accuracy,
            "avg_confidence": self.avg_confidence,
            "num_bins": self.num_bins,
            "per_joint_ece": self.per_joint_ece,
        }


def _compute_1d_ece_mce(
    probs_1d: NDArray[np.float64],
    targets_1d: NDArray[np.float64],
    *,
    num_bins: int,
) -> tuple[float, float]:
    n = int(probs_1d.shape[0])
    if n == 0:
        return 0.0, 0.0

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    for idx in range(num_bins):
        lo = bin_edges[idx]
        hi = bin_edges[idx + 1]
        if idx == 0:
            in_bin = (probs_1d >= lo) & (probs_1d <= hi)
        else:
            in_bin = (probs_1d > lo) & (probs_1d <= hi)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        acc_bin = float(np.mean(targets_1d[in_bin]))
        conf_bin = float(np.mean(probs_1d[in_bin]))
        gap = abs(acc_bin - conf_bin)
        ece += (float(count) / float(n)) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def compute_binary_calibration(
    probs: NDArray[np.float64] | NDArray[np.float32] | torch.Tensor,
    targets: NDArray[np.float64] | NDArray[np.float32] | NDArray[np.int64] | torch.Tensor,
    *,
    joint_names: Sequence[str] | None = None,
    num_bins: int = 10,
) -> BinaryCalibrationReport:
    """Compute binary ECE, MCE, Brier score, and NLL globally and per joint."""
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2.")

    if isinstance(probs, torch.Tensor):
        probs_np = probs.detach().cpu().numpy().astype(np.float64)
    else:
        probs_np = np.asarray(probs, dtype=np.float64)

    if isinstance(targets, torch.Tensor):
        targets_np = targets.detach().cpu().numpy().astype(np.float64)
    else:
        targets_np = np.asarray(targets, dtype=np.float64)

    if probs_np.shape != targets_np.shape:
        raise ValueError(
            f"probs shape {probs_np.shape} does not match targets shape {targets_np.shape}."
        )

    probs_clipped = np.clip(probs_np, 0.0, 1.0)
    flat_p = probs_clipped.reshape(-1)
    flat_y = targets_np.reshape(-1)
    if flat_p.size == 0:
        return BinaryCalibrationReport(
            ece=0.0,
            mce=0.0,
            brier=0.0,
            nll=0.0,
            accuracy=0.0,
            avg_confidence=0.0,
            num_bins=num_bins,
            per_joint_ece={},
        )

    ece, mce = _compute_1d_ece_mce(flat_p, flat_y, num_bins=num_bins)
    brier = float(np.mean((flat_p - flat_y) ** 2))
    eps = 1e-7
    p_nll = np.clip(flat_p, eps, 1.0 - eps)
    nll = float(-np.mean(flat_y * np.log(p_nll) + (1.0 - flat_y) * np.log(1.0 - p_nll)))

    per_joint_ece: dict[str, float] = {}
    if probs_clipped.ndim == 2:
        num_joints = int(probs_clipped.shape[1])
        names = (
            list(joint_names)
            if joint_names is not None and len(joint_names) == num_joints
            else [f"joint_{idx}" for idx in range(num_joints)]
        )
        for j_idx, name in enumerate(names):
            j_ece, _ = _compute_1d_ece_mce(
                probs_clipped[:, j_idx],
                targets_np[:, j_idx],
                num_bins=num_bins,
            )
            per_joint_ece[name] = j_ece

    return BinaryCalibrationReport(
        ece=ece,
        mce=mce,
        brier=brier,
        nll=nll,
        accuracy=float(np.mean(flat_y)),
        avg_confidence=float(np.mean(flat_p)),
        num_bins=num_bins,
        per_joint_ece=per_joint_ece,
    )


@dataclass
class PerJointConfidenceCalibrator:
    """Post-hoc hierarchical Platt scaler producing calibrated per-joint confidence in [0, 1]."""

    scales: list[float]
    biases: list[float]
    error_threshold: float = 0.03
    joint_names: tuple[str, ...] = H_CORE_TEMPLATE.bone_names
    global_scale: float = 1.0
    global_bias: float = 0.0

    def __post_init__(self) -> None:
        if len(self.scales) != len(self.biases):
            raise ValueError("scales and biases must have identical length.")
        if len(self.joint_names) != len(self.scales):
            raise ValueError("joint_names length must match scales length.")

    @classmethod
    def fit(
        cls,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        error_threshold: float = 0.03,
        joint_names: Sequence[str] = H_CORE_TEMPLATE.bone_names,
        l2_reg: float = 0.05,
        max_iter: int = 150,
    ) -> PerJointConfidenceCalibrator:
        """Fit global + shrinkage-regularized per-joint Platt parameters minimizing NLL."""
        if logits.ndim != 2 or targets.shape != logits.shape:
            raise ValueError("logits and targets must have identical shape [N, J].")
        num_samples, num_joints = int(logits.shape[0]), int(logits.shape[1])
        names_tuple = tuple(joint_names)
        if len(names_tuple) != num_joints:
            raise ValueError(
                f"Expected {num_joints} joint_names, got {len(names_tuple)}."
            )
        if num_samples == 0:
            return cls(
                scales=[1.0] * num_joints,
                biases=[0.0] * num_joints,
                error_threshold=error_threshold,
                joint_names=names_tuple,
            )

        logits_f = logits.detach().cpu().to(dtype=torch.float32)
        targets_f = targets.detach().cpu().to(dtype=torch.float32)

        # Stage 1: fit shared global scale + bias
        log_a_g = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        b_g = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt_global = torch.optim.LBFGS([log_a_g, b_g], lr=0.1, max_iter=max_iter)

        def _global_closure() -> torch.Tensor:
            opt_global.zero_grad()
            a = torch.clamp(torch.exp(log_a_g), min=0.05, max=10.0)
            b = torch.clamp(b_g, min=-6.0, max=6.0)
            loss = F.binary_cross_entropy_with_logits(a * logits_f + b, targets_f)
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        opt_global.step(_global_closure)  # type: ignore[no-untyped-call]

        with torch.no_grad():
            g_log_a = float(torch.clamp(log_a_g, min=-2.9957, max=2.3025).item())
            g_scale = float(torch.clamp(torch.exp(log_a_g), min=0.05, max=10.0).item())
            g_bias = float(torch.clamp(b_g, min=-6.0, max=6.0).item())

        # Stage 2: shrink per-joint Platt curves toward the global prior to prevent small-N overfit
        log_a_j = torch.nn.Parameter(torch.full((num_joints,), g_log_a, dtype=torch.float32))
        b_j = torch.nn.Parameter(torch.full((num_joints,), g_bias, dtype=torch.float32))
        prior_log_a = torch.full((num_joints,), g_log_a, dtype=torch.float32)
        prior_b = torch.full((num_joints,), g_bias, dtype=torch.float32)

        opt_joint = torch.optim.LBFGS([log_a_j, b_j], lr=0.08, max_iter=max_iter)

        def _joint_closure() -> torch.Tensor:
            opt_joint.zero_grad()
            a_vec = torch.clamp(torch.exp(log_a_j), min=0.05, max=10.0)
            b_vec = torch.clamp(b_j, min=-6.0, max=6.0)
            bce = F.binary_cross_entropy_with_logits(
                logits_f * a_vec.unsqueeze(0) + b_vec.unsqueeze(0),
                targets_f,
            )
            reg = l2_reg * (
                torch.mean((log_a_j - prior_log_a) ** 2) + torch.mean((b_j - prior_b) ** 2)
            )
            loss = bce + reg
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        opt_joint.step(_joint_closure)  # type: ignore[no-untyped-call]

        with torch.no_grad():
            scales = [
                float(v)
                for v in torch.clamp(torch.exp(log_a_j), min=0.05, max=10.0).tolist()
            ]
            biases = [float(v) for v in torch.clamp(b_j, min=-6.0, max=6.0).tolist()]

        return cls(
            scales=scales,
            biases=biases,
            error_threshold=float(error_threshold),
            joint_names=names_tuple,
            global_scale=g_scale,
            global_bias=g_bias,
        )

    def calibrate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply calibrated Platt transform to logits [..., J] -> probabilities [..., J]."""
        scale_t = torch.tensor(self.scales, device=logits.device, dtype=logits.dtype)
        bias_t = torch.tensor(self.biases, device=logits.device, dtype=logits.dtype)
        return torch.sigmoid(logits * scale_t + bias_t)

    def calibrate_numpy(
        self,
        logits: NDArray[np.float64] | NDArray[np.float32],
    ) -> NDArray[np.float64]:
        """NumPy helper converting per-joint logits [..., J] into calibrated probabilities."""
        arr = np.asarray(logits, dtype=np.float64)
        scale_np = np.asarray(self.scales, dtype=np.float64)
        bias_np = np.asarray(self.biases, dtype=np.float64)
        scaled = np.clip(arr * scale_np + bias_np, -40.0, 40.0)
        return np.asarray(1.0 / (1.0 + np.exp(-scaled)), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_threshold": self.error_threshold,
            "joint_names": list(self.joint_names),
            "global_scale": self.global_scale,
            "global_bias": self.global_bias,
            "scales": list(self.scales),
            "biases": list(self.biases),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PerJointConfidenceCalibrator:
        return cls(
            scales=[float(v) for v in payload["scales"]],
            biases=[float(v) for v in payload["biases"]],
            error_threshold=float(payload.get("error_threshold", 0.03)),
            joint_names=tuple(str(n) for n in payload["joint_names"]),
            global_scale=float(payload.get("global_scale", 1.0)),
            global_bias=float(payload.get("global_bias", 0.0)),
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> PerJointConfidenceCalibrator:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {path}.")
        return cls.from_dict(payload)
