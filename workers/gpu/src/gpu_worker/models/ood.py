"""Out-of-distribution (OOD) detection combining energy score and class Mahalanobis distance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.intelligence import OODAssessment


def _logsumexp_1d(x: NDArray[np.float64]) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _softmax_rows(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return np.asarray(exps / np.sum(exps, axis=1, keepdims=True), dtype=np.float64)


@dataclass(frozen=True)
class OODDetector:
    """Fitted OOD scorer using normalized energy + regularized diagonal Mahalanobis distance."""

    class_means: NDArray[np.float64]
    shared_var: NDArray[np.float64]
    temperature: float
    energy_mean: float
    energy_std: float
    maha_mean: float
    maha_std: float
    threshold: float

    @classmethod
    def fit(
        cls,
        embeddings: NDArray[np.float64] | NDArray[np.float32],
        logits: NDArray[np.float64] | NDArray[np.float32],
        labels: NDArray[np.int64] | NDArray[np.int32],
        *,
        num_classes: int | None = None,
        temperature: float = 1.0,
        id_quantile: float = 0.95,
    ) -> OODDetector:
        """Fit per-class embedding statistics and ID calibration quantile threshold."""
        emb = np.asarray(embeddings, dtype=np.float64)
        log = np.asarray(logits, dtype=np.float64)
        lbl = np.asarray(labels, dtype=np.int64)
        if emb.shape[0] == 0:
            raise ValueError("Cannot fit OODDetector on zero samples.")

        n_classes = num_classes or int(log.shape[1])
        emb_dim = int(emb.shape[1])
        global_mean = np.mean(emb, axis=0)
        class_means = np.tile(global_mean, (n_classes, 1))
        centered_parts: list[NDArray[np.float64]] = []
        for c in range(n_classes):
            mask = lbl == c
            if np.any(mask):
                mu_c = np.mean(emb[mask], axis=0)
                class_means[c] = mu_c
                centered_parts.append(emb[mask] - mu_c[None, :])

        if centered_parts:
            stacked = np.vstack(centered_parts)
            shared_var = np.var(stacked, axis=0) + 1e-3
        else:
            shared_var = np.ones((emb_dim,), dtype=np.float64)

        temp = max(float(temperature), 1e-4)
        energies = np.array(
            [-temp * _logsumexp_1d(log[i] / temp) for i in range(log.shape[0])],
            dtype=np.float64,
        )
        mahas = cls._batch_min_mahalanobis(emb, class_means, shared_var)

        e_mean = float(np.mean(energies))
        e_std = max(float(np.std(energies)), 1e-4)
        m_mean = float(np.mean(mahas))
        m_std = max(float(np.std(mahas)), 1e-4)

        combined_id = 0.5 * ((energies - e_mean) / e_std) + 0.5 * ((mahas - m_mean) / m_std)
        threshold = float(np.quantile(combined_id, id_quantile))

        return cls(
            class_means=class_means,
            shared_var=shared_var,
            temperature=temp,
            energy_mean=e_mean,
            energy_std=e_std,
            maha_mean=m_mean,
            maha_std=m_std,
            threshold=threshold,
        )

    @staticmethod
    def _batch_min_mahalanobis(
        embeddings: NDArray[np.float64],
        class_means: NDArray[np.float64],
        shared_var: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        diff = embeddings[:, None, :] - class_means[None, :, :]
        sq = np.sum((diff * diff) / shared_var[None, None, :], axis=2)
        return np.asarray(np.sqrt(np.min(sq, axis=1)), dtype=np.float64)

    def raw_scores(
        self,
        embeddings: NDArray[np.float64] | NDArray[np.float32],
        logits: NDArray[np.float64] | NDArray[np.float32],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return (combined, energy, maha, msp) arrays for a batch."""
        emb = np.asarray(embeddings, dtype=np.float64)
        log = np.asarray(logits, dtype=np.float64)
        energies = np.array(
            [
                -self.temperature * _logsumexp_1d(log[i] / self.temperature)
                for i in range(log.shape[0])
            ],
            dtype=np.float64,
        )
        mahas = self._batch_min_mahalanobis(emb, self.class_means, self.shared_var)
        probs = _softmax_rows(log / self.temperature)
        msps = np.max(probs, axis=1)
        combined = 0.5 * ((energies - self.energy_mean) / self.energy_std) + 0.5 * (
            (mahas - self.maha_mean) / self.maha_std
        )
        return combined, energies, mahas, msps

    def score_one(
        self,
        embedding: NDArray[np.float64] | NDArray[np.float32],
        logits: NDArray[np.float64] | NDArray[np.float32],
    ) -> OODAssessment:
        """Evaluate a single sample and return an OODAssessment."""
        combined, energies, mahas, msps = self.raw_scores(
            np.asarray(embedding, dtype=np.float64).reshape(1, -1),
            np.asarray(logits, dtype=np.float64).reshape(1, -1),
        )
        comb = float(combined[0])
        return OODAssessment(
            is_ood=bool(comb > self.threshold),
            energy_score=float(energies[0]),
            max_softmax_prob=float(msps[0]),
            mahalanobis_distance=float(mahas[0]),
            combined_score=comb,
            threshold=self.threshold,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_means": self.class_means.tolist(),
            "shared_var": self.shared_var.tolist(),
            "temperature": self.temperature,
            "energy_mean": self.energy_mean,
            "energy_std": self.energy_std,
            "maha_mean": self.maha_mean,
            "maha_std": self.maha_std,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OODDetector:
        return cls(
            class_means=np.asarray(data["class_means"], dtype=np.float64),
            shared_var=np.asarray(data["shared_var"], dtype=np.float64),
            temperature=float(data["temperature"]),
            energy_mean=float(data["energy_mean"]),
            energy_std=float(data["energy_std"]),
            maha_mean=float(data["maha_mean"]),
            maha_std=float(data["maha_std"]),
            threshold=float(data["threshold"]),
        )


def compute_auroc(
    id_scores: NDArray[np.float64],
    ood_scores: NDArray[np.float64],
) -> float:
    """Compute AUROC treating higher score as OOD (positive class)."""
    n_id = int(id_scores.shape[0])
    n_ood = int(ood_scores.shape[0])
    if n_id == 0 or n_ood == 0:
        return 0.0

    # Exact U-statistic in O(N_id * N_ood) for clean, deterministic AUROC.
    diffs = ood_scores[:, None] - id_scores[None, :]
    wins = float(np.sum(diffs > 0.0)) + 0.5 * float(np.sum(diffs == 0.0))
    return wins / float(n_id * n_ood)


def compute_fpr_at_95_tpr(
    id_scores: NDArray[np.float64],
    ood_scores: NDArray[np.float64],
) -> float:
    """Compute false positive rate among ID samples at 95% OOD recall."""
    if id_scores.shape[0] == 0 or ood_scores.shape[0] == 0:
        return 1.0
    threshold_95 = float(np.quantile(ood_scores, 0.05))
    return float(np.mean(id_scores >= threshold_95))
