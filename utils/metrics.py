from __future__ import annotations

from dataclasses import dataclass

import torch


def _safe_divide(numerator: float, denominator: float, eps: float = 1e-7) -> float:
    return float(numerator / (denominator + eps))


def compute_metrics_from_counts(tp: float, tn: float, fp: float, fn: float) -> dict[str, float]:
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    iou = _safe_divide(tp, tp + fp + fn)
    dice = _safe_divide(2 * tp, 2 * tp + fp + fn)
    accuracy = _safe_divide(tp + tn, tp + tn + fp + fn)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": accuracy,
    }


@dataclass
class MetricAccumulator:
    threshold: float = 0.5
    tp: float = 0.0
    tn: float = 0.0
    fp: float = 0.0
    fn: float = 0.0

    def update(self, probabilities: torch.Tensor, targets: torch.Tensor) -> None:
        predictions = (probabilities >= self.threshold).to(dtype=torch.int64)
        targets = (targets >= 0.5).to(dtype=torch.int64)

        self.tp += float(((predictions == 1) & (targets == 1)).sum().item())
        self.tn += float(((predictions == 0) & (targets == 0)).sum().item())
        self.fp += float(((predictions == 1) & (targets == 0)).sum().item())
        self.fn += float(((predictions == 0) & (targets == 1)).sum().item())

    def compute(self) -> dict[str, float]:
        return compute_metrics_from_counts(self.tp, self.tn, self.fp, self.fn)
