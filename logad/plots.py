"""Charts for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

COL = {"rare": "#e67e22", "pca": "#8e44ad", "isolation": "#16a085", "autoencoder": "#2e6fdb", "deeplog": "#c0392b", "random": "#1f1b16"}
NAMES = {"rare": "rare events", "pca": "PCA", "isolation": "isolation forest", "autoencoder": "autoencoder",
         "deeplog": "DeepLog (LSTM)", "random": "random forest (supervised)"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)


def make_all(m, scores_path, out):
    out.mkdir(exist_ok=True)
    z = np.load(scores_path)
    y = z["y"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for k in ["rare", "pca", "isolation", "autoencoder", "deeplog", "random"]:
        if k not in z:
            continue
        p, r, _ = precision_recall_curve(y, z[k])
        ax.plot(r, p, color=COL[k], lw=2 if k in ("deeplog", "random") else 1.3, label=NAMES[k])
    ax.axhline(y.mean(), color="#999", ls=":", lw=1, label=f"random guessing ({y.mean():.1%})")
    ax.set_xlabel("recall (share of anomalous blocks caught)"); ax.set_ylabel("precision (share of alerts that are real)")
    ax.set_title("HDFS, last 20% of the log by time", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5)); _style(ax)
    fig.tight_layout(); fig.savefig(out / "pr_curves.png", dpi=150); plt.close(fig)

    # how the threshold is chosen matters as much as the model
    res = m["chrono"]["results"]
    names = list(res)
    keys = [("unlabelled_top3pct", "flag top 3% (no labels)"), ("budget_50_per_hour", "50 alerts / hour"),
            ("threshold_from_labelled_sample", "tuned on a small labelled sample")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric in zip(axes, ["precision", "recall"]):
        yy = np.arange(len(names))
        for j, (k, lab) in enumerate(keys):
            ax.barh(yy + (j - 1) * 0.27, [res[n][k][metric] for n in names], 0.27, label=lab)
        ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0, 1.05); ax.set_title(metric, fontsize=10); ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()                     # once: the axes are shared
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "thresholds.png", dpi=150); plt.close(fig)
