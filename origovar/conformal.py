"""Class-conditional (Mondrian) split conformal prediction.

For each class c, the threshold q_c is the ceil((n_c + 1)(1 - alpha))-th smallest
non-conformity score 1 - p_c among calibration variants whose true class is c. The
prediction set of a variant is {c : 1 - p_c <= q_c}. Under exchangeability every
class is covered with probability >= 1 - alpha. A set with one class is a resolved
call; two or more classes (or none) form the discovery layer, with a stated error rate.
"""
from __future__ import annotations

import numpy as np


def fit(P, y, alpha, n_classes):
    q = np.full(n_classes, 1.0)
    n = np.zeros(n_classes, int)
    for c in range(n_classes):
        s = np.sort(1 - P[y == c, c])
        n[c] = len(s)
        if len(s) == 0:
            continue
        k = int(np.ceil((len(s) + 1) * (1 - alpha)))
        q[c] = s[min(k, len(s)) - 1] if k <= len(s) else 1.0
    return q, n


def predict_sets(P, q):
    return (1 - P) <= q[None, :]


def coverage(S, y, n_classes):
    out = {}
    for c in range(n_classes):
        m = y == c
        out[c] = float(S[m, c].mean()) if m.any() else np.nan
    return out


# The guarantee is applied where truth exists for calibration: germline vs somatic
# (CH-like counts as somatic). Calls whose most likely class is 'artifact' are reported as
# artifacts outside the conformal sets (spike-in genomes contain almost no new artifacts
# to calibrate on).
CLASSES4 = ["germline", "somatic", "CH_like", "artifact"]


def two_class(P4):
    return np.column_stack([P4[:, 0], P4[:, 1] + P4[:, 2]])


def truth_two_class(labels):
    m = {"germline": 0, "somatic": 1, "CH_like": 1}
    return np.array([m.get(x, -1) for x in labels])


def label_sets(P4, q):
    """Set label per variant: 'germline', 'somatic', 'germline|somatic', 'none' or 'artifact'."""
    S = predict_sets(two_class(P4), q)
    lab = np.where(S[:, 0] & S[:, 1], "germline|somatic",
                   np.where(S[:, 0], "germline", np.where(S[:, 1], "somatic", "none")))
    lab = np.where(P4.argmax(1) == 3, "artifact", lab).astype(object)
    size = np.where(lab == "artifact", 1, S.sum(1))
    return lab, size.astype(np.int8)
