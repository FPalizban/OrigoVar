"""Classification and calibration metrics (labels = weak labels unless stated)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)


def _sub(n, cap, seed):
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


def ece_top(P, y, bins=15):
    conf = P.max(1)
    pred = P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def ece_classwise(P, y, present, bins=15):
    """One-vs-rest calibration error per class (equal-width bins)."""
    out = {}
    edges = np.linspace(0, 1, bins + 1)
    for c in present:
        p = P[:, c]
        t = (y == c).astype(float)
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        e = 0.0
        for b in range(bins):
            m = idx == b
            if m.any():
                e += m.mean() * abs(t[m].mean() - p[m].mean())
        out[int(c)] = float(e)
    return out


def reliability_bins(P, y, c, bins=10):
    p = P[:, c]
    t = (y == c).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin": b, "n": int(m.sum()), "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "obs_freq": float(t[m].mean()) if m.any() else np.nan})
    return rows


def head_metrics(y, P, classes, cap=5_000_000, seed=0):
    m = y >= 0
    y, P = y[m], P[m]
    if len(y) == 0:
        return {"n": 0}
    pred = P.argmax(1)
    present = np.unique(y)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=np.arange(len(classes)), zero_division=0)
    res = {
        "n": int(len(y)),
        "n_classes_present": int(len(present)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=present, average="weighted", zero_division=0)),
        "per_class": {classes[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                   "support": int(sup[i])} for i in range(len(classes))},
        "confusion": confusion_matrix(y, pred, labels=np.arange(len(classes))).tolist(),
    }
    s = _sub(len(y), cap, seed)
    ys, Ps = y[s], P[s]
    aucs, aps = [], []
    for c in present:
        t = (ys == c)
        if 0 < t.sum() < len(t):
            aucs.append(roc_auc_score(t, Ps[:, c]))
            aps.append(average_precision_score(t, Ps[:, c]))
    res["macro_auroc"] = float(np.mean(aucs)) if aucs else np.nan
    res["macro_auprc"] = float(np.mean(aps)) if aps else np.nan
    res["ece_top_label"] = ece_top(Ps, ys)
    cw = ece_classwise(Ps, ys, present)
    res["ece_classwise"] = {classes[k]: v for k, v in cw.items()}
    res["ece_classwise_mean"] = float(np.mean(list(cw.values()))) if cw else np.nan
    return res


def selective_metrics(y, P, tau, classes):
    m = y >= 0
    y, P = y[m], P[m]
    keep = P.max(1) >= tau
    if keep.sum() == 0:
        return {"tau": tau, "coverage": 0.0}
    pred = P.argmax(1)
    present = np.unique(y[keep])
    return {"tau": float(tau), "coverage": float(keep.mean()),
            "selective_accuracy": float((pred[keep] == y[keep]).mean()),
            "selective_macro_f1": float(f1_score(y[keep], pred[keep], labels=present, average="macro",
                                                 zero_division=0))}


def choose_tau(y, P, alpha):
    """Smallest confidence threshold whose retained set has error <= alpha (validation data)."""
    m = y >= 0
    y, P = y[m], P[m]
    if len(y) == 0:
        return 0.0
    conf = P.max(1)
    order = np.argsort(-conf)
    err = np.cumsum(P.argmax(1)[order] != y[order]) / np.arange(1, len(y) + 1)
    ok = np.where(err <= alpha)[0]
    if len(ok) == 0:
        return float(conf.max())
    return float(conf[order][ok.max()])
