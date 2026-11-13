"""Step 7: metrics, patient-level bootstrap confidence intervals, DeLong test, calibration."""
import numpy as np
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

import config as C

METRICS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Balanced accuracy",
           "ROC-AUC", "PR-AUC", "Brier"]


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return {
        "Accuracy": accuracy_score(y, yhat),
        "Precision": precision_score(y, yhat, zero_division=0),
        "Recall": recall_score(y, yhat, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y, yhat, zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y, yhat),
        "ROC-AUC": roc_auc_score(y, p) if two else np.nan,
        "PR-AUC": average_precision_score(y, p) if two else np.nan,
        "Brier": brier_score_loss(y, p),
    }


def confusion(y, p, thr=0.5) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _group_index(groups):
    ug, inv = np.unique(groups, return_inverse=True)
    return [np.where(inv == g)[0] for g in range(len(ug))]


def bootstrap_ci(y, p, groups, n_boot=C.N_BOOT, seed=C.SEED) -> dict:
    """95% CI by resampling PATIENTS (not images), because images of one patient are correlated."""
    idx_by_g = _group_index(groups)
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in METRICS}
    for _ in range(n_boot):
        ii = np.concatenate([idx_by_g[g] for g in rng.integers(0, len(idx_by_g), len(idx_by_g))])
        if len(np.unique(y[ii])) < 2:
            continue
        for k, v in metrics(y[ii], p[ii]).items():
            vals[k].append(v)
    point = metrics(y, p)
    return {k: {"value": float(point[k]), "lo": float(np.nanpercentile(vals[k], 2.5)),
                "hi": float(np.nanpercentile(vals[k], 97.5))} for k in METRICS}


def paired_bootstrap_auc(y, p1, p2, groups, n_boot=C.N_BOOT, seed=C.SEED) -> dict:
    """Patient-level paired bootstrap of AUC(p1) - AUC(p2). Robust to repeated images per patient."""
    idx_by_g = _group_index(groups)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by_g[g] for g in rng.integers(0, len(idx_by_g), len(idx_by_g))])
        if len(np.unique(y[ii])) < 2:
            continue
        d.append(roc_auc_score(y[ii], p1[ii]) - roc_auc_score(y[ii], p2[ii]))
    d = np.array(d)
    p_two_sided = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"diff": float(roc_auc_score(y, p1) - roc_auc_score(y, p2)),
            "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p": float(max(p_two_sided, 1.0 / len(d)))}


# ---------------------------------------------------------------- DeLong (Sun & Xu fast version)
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, p1, p2) -> dict:
    """Are two correlated ROC-AUCs (same patients) significantly different?"""
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    preds = np.vstack([p1, p2])[:, order]
    n = preds.shape[1] - m
    tx = np.array([_midrank(r[:m]) for r in preds])
    ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "z": float(z),
            "p": float(2 * norm.sf(abs(z)))}


# ---------------------------------------------------------------- curves for the website
def roc_points(y, p, max_points=80) -> list[dict]:
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > max_points:
        keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[keep], tpr[keep]
    return [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(fpr, tpr)]


def calibration(y, p, bins=8) -> dict:
    obs, pred = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return {"points": [{"predicted": round(float(a), 4), "observed": round(float(b), 4)}
                       for a, b in zip(pred, obs)],
            "brier": float(brier_score_loss(y, p))}
