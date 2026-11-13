"""Static report figures (PNG) for the written report. The website draws its own interactive charts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fixed colour per model (Okabe-Ito, colour-blind safe). Colour follows the model everywhere.
COLORS = {"Image only": "#0072B2", "Text only": "#E69F00", "Tabular only": "#009E73",
          "Early fusion": "#CC79A7", "Intermediate fusion": "#56B4E9", "Late fusion": "#D55E00",
          "Attention fusion": "#7B61C9"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def roc(res, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, pts in res["roc"].items():
        auc = res["pooled"][name]["ROC-AUC"]
        ax.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], lw=2, color=COLORS[name],
                label=f"{name} (AUC {auc['value']:.2f} [{auc['lo']:.2f}-{auc['hi']:.2f}])")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
    ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
           title="ROC curves (out-of-fold, patient-grouped 5-fold CV)")
    ax.legend(fontsize=7.5, loc="lower right")
    _save(fig, path)


def confusions(res, path):
    names = list(res["confusion"])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for ax, name in zip(axes.flat, names):
        c = res["confusion"][name]
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > m.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Other", "COVID"], yticklabels=["Other", "COVID"],
               xlabel="Predicted", ylabel="True", title=name)
        ax.grid(False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    _save(fig, path)


def calibration(res, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, c in res["calibration"].items():
        ax.plot([p["predicted"] for p in c["points"]], [p["observed"] for p in c["points"]], marker="o",
                ms=4, lw=1.5, color=COLORS[name], label=f"{name} (Brier {c['brier']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="Perfect calibration")
    ax.set(xlabel="Predicted probability of COVID-19", ylabel="Observed fraction COVID-19",
           title="Calibration (reliability) curves")
    ax.legend(fontsize=7.5)
    _save(fig, path)


def missing_modalities(res, path):
    rows = res["missing_modality"]
    scen = list(dict.fromkeys(r["scenario"] for r in rows))
    models = [m for m in COLORS if m not in ("Text only", "Tabular only")]
    x = np.arange(len(scen))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(models):
        vals = [next(r["ROC-AUC"] for r in rows if r["scenario"] == s and r["model"] == m) for s in scen]
        ax.bar(x + (i - len(models) / 2 + 0.5) * w, vals, w * 0.92, color=COLORS[m], label=m)
    ax.set(xticks=x, xticklabels=scen, ylabel="ROC-AUC", ylim=(0.4, 1.0),
           title="Robustness to missing modalities (removed at test time)")
    ax.axhline(0.5, color="#999", ls="--", lw=1)
    ax.legend(fontsize=8, ncol=3)
    _save(fig, path)


def degradation(res, path):
    rows = res["degradation"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind, xl in [(axes[0], "noise", "Gaussian noise (std, pixel scale 0-1)"),
                         (axes[1], "blur", "Gaussian blur (sigma, pixels)")]:
        for m in dict.fromkeys(r["model"] for r in rows):
            pts = sorted([(r["level"], r["ROC-AUC"]) for r in rows if r["model"] == m and r["kind"] in (kind, "clean")])
            ax.plot(*zip(*pts), marker="o", ms=4, lw=2, color=COLORS[m], label=m)
        ax.set(xlabel=xl, title=f"X-ray {kind}")
    axes[0].set_ylabel("ROC-AUC")
    axes[1].legend(fontsize=8)
    _save(fig, path)


def train_val_gap(res, path):
    rows = res["train_val_gap"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, [r["train_auc"] for r in rows], 0.38, color="#bbb", label="Training folds")
    ax.bar(x + 0.2, [r["val_auc"] for r in rows], 0.38, color=[COLORS[r["model"]] for r in rows],
           label="Held-out folds")
    ax.set(xticks=x, xticklabels=[r["model"] for r in rows], ylabel="ROC-AUC", ylim=(0.4, 1.02),
           title="Train vs. held-out AUC (a small gap = not memorising)")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8)
    _save(fig, path)


def attention(res, path):
    a = res["attention"]["by_class"]
    labels = ["X-ray", "Notes", "Clinical numbers"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (cls, col) in enumerate([("COVID-19 pneumonia", "#0072B2"), ("Other pneumonia", "#E69F00")]):
        ax.bar(x + (i - 0.5) * 0.38, [a[cls][k] for k in ["img", "txt", "tab"]], 0.36, color=col, label=cls)
    ax.set(xticks=x, xticklabels=labels, ylabel="Mean attention weight",
           title="How much the attention model trusted each modality")
    ax.legend(fontsize=8)
    _save(fig, path)
