"""
Evaluation metrics + threshold search.

Reports ACC / SEN / SPE / BACC / AUC.  BACC (balanced accuracy) is added
because the ADNC split is ~2.2:1 imbalanced, so plain ACC + fixed threshold=0.5
hides fold-wise degeneracy (sen=0 or spe=0 outcomes).

`find_best_threshold` sweeps thresholds on a validation set to maximise a
chosen metric (default BACC), so the test set can be evaluated with a
data-driven threshold instead of the hard-coded 0.5.
"""
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(
    labels: np.ndarray,
    probs:  np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)

    TP = int(((preds == 1) & (labels == 1)).sum())
    TN = int(((preds == 0) & (labels == 0)).sum())
    FP = int(((preds == 1) & (labels == 0)).sum())
    FN = int(((preds == 0) & (labels == 1)).sum())

    accuracy    = (TP + TN) / (TP + TN + FP + FN + 1e-8)
    sensitivity = TP / (FN + TP + 1e-8)                 # recall
    specificity = TN / (TN + FP + 1e-8)
    bacc        = 0.5 * (sensitivity + specificity)
    precision   = TP / (TP + FP + 1e-8)
    f1          = 2 * precision * sensitivity / (precision + sensitivity + 1e-8)

    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy":    float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "bacc":        float(bacc),
        "precision":   float(precision),
        "f1":          float(f1),
        "auc":         auc,
        "threshold":   float(threshold),
    }


def find_best_threshold(
    labels: np.ndarray,
    probs:  np.ndarray,
    metric: str = "bacc",
    grid: Tuple[float, float, float] = (0.05, 0.96, 0.01),
) -> Tuple[float, float]:
    """
    Sweep thresholds in `grid` (start, stop, step) and return the threshold
    that maximises `metric` on the given (labels, probs) pair.

    Ties broken by preferring thresholds closer to 0.5 (least aggressive).
    """
    start, stop, step = grid
    best_t, best_m = 0.5, -1.0
    for t in np.arange(start, stop, step):
        m = compute_metrics(labels, probs, threshold=float(t))
        val = m[metric]
        if (val > best_m) or (
            val == best_m and abs(t - 0.5) < abs(best_t - 0.5)
        ):
            best_m = val
            best_t = float(t)
    return best_t, best_m
