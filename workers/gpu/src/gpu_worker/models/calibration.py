"""Temperature scaling calibration and Expected Calibration Error (ECE) metrics (P2-16)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray


@dataclass(frozen=True)
class ECEReport:
    """Confidence calibration metrics computed across equal-width probability bins."""

    ece: float
    mce: float
    accuracy: float
    avg_confidence: float
    num_bins: int
    bin_counts: list[int]
    bin_accuracies: list[float]
    bin_confidences: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ece": self.ece,
            "mce": self.mce,
            "accuracy": self.accuracy,
            "avg_confidence": self.avg_confidence,
            "num_bins": self.num_bins,
            "bin_counts": self.bin_counts,
            "bin_accuracies": self.bin_accuracies,
            "bin_confidences": self.bin_confidences,
        }


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_iter: int = 100,
) -> float:
    """Fit post-hoc temperature T > 0 on validation logits minimizing negative log-likelihood."""
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("logits must be [N, C] and labels must be [N].")
    if logits.shape[0] == 0:
        return 1.0

    logits_f = logits.detach().clone().to(dtype=torch.float32)
    labels_l = labels.detach().clone().to(dtype=torch.long)

    log_temp = torch.nn.Parameter(torch.zeros(1, device=logits_f.device, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=max_iter)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.05, max=20.0)
        loss = F.cross_entropy(logits_f / temp, labels_l)
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimizer.step(_closure)  # type: ignore[no-untyped-call]
    with torch.no_grad():
        final_t = float(torch.clamp(torch.exp(log_temp), min=0.05, max=20.0).item())
    return final_t


def compute_ece(
    probs: NDArray[np.float64] | NDArray[np.float32] | torch.Tensor,
    labels: NDArray[np.int64] | NDArray[np.int32] | torch.Tensor,
    *,
    num_bins: int = 15,
) -> ECEReport:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2.")

    if isinstance(probs, torch.Tensor):
        probs_np = probs.detach().cpu().numpy().astype(np.float64)
    else:
        probs_np = np.asarray(probs, dtype=np.float64)

    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels_np = np.asarray(labels, dtype=np.int64)

    n = int(labels_np.shape[0])
    if n == 0:
        return ECEReport(
            ece=0.0,
            mce=0.0,
            accuracy=0.0,
            avg_confidence=0.0,
            num_bins=num_bins,
            bin_counts=[0] * num_bins,
            bin_accuracies=[0.0] * num_bins,
            bin_confidences=[0.0] * num_bins,
        )

    confidences = np.max(probs_np, axis=1)
    preds = np.argmax(probs_np, axis=1)
    correct = (preds == labels_np).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_counts: list[int] = []
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    ece = 0.0
    mce = 0.0

    for idx in range(num_bins):
        lo = bin_edges[idx]
        hi = bin_edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        bin_counts.append(count)
        if count == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            continue

        acc_bin = float(np.mean(correct[in_bin]))
        conf_bin = float(np.mean(confidences[in_bin]))
        gap = abs(acc_bin - conf_bin)
        ece += (float(count) / float(n)) * gap
        mce = max(mce, gap)
        bin_accs.append(acc_bin)
        bin_confs.append(conf_bin)

    return ECEReport(
        ece=float(ece),
        mce=float(mce),
        accuracy=float(np.mean(correct)),
        avg_confidence=float(np.mean(confidences)),
        num_bins=num_bins,
        bin_counts=bin_counts,
        bin_accuracies=bin_accs,
        bin_confidences=bin_confs,
    )
