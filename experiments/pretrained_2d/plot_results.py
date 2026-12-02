"""Render charts for the Pretrained MobileNetV3-Small + Gated Attention MIL experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
REPO = Path(__file__).resolve().parents[2]


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-pre2d",
    })


def overview_graph(report):
    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    views = [
        ("5-Fold OOF\n(478 recs · 61 pts)", report["oof"]["macro_f1"], "#2a9d8f"),
        ("Official Test\n(373 recs · 45 pts)", report["official_test"]["macro_f1"], "#086a84"),
        ("Unseen Patients\n(361 recs · 43 pts)", report["unseen_patients"]["macro_f1"], "#1d4e89"),
        ("Always COPD\n(baseline)", 0.3223, "#66717b"),
    ]
    bars = ax.bar([v[0] for v in views], [v[1] for v in views], width=0.52, color=[v[2] for v in views])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_ylim(0, min(1.05, max(v[1] for v in views) + 0.16))
    ax.set_ylabel("Macro-F1")
    ax.set_title("Pretrained MobileNetV3-Small + Gated Attention MIL (Log-Mel + Δ + Δ²)", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def recall_and_cm_graph(report):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.4), layout="constrained")
    data = report["official_test"]
    labels = data["confusion_matrix_labels"]
    cm = np.array(data["confusion_matrix_true_by_predicted"], dtype=float)
    recalls = [data["classes"][lbl]["recall"] for lbl in labels]
    fracs = [f"{int(cm[i, i])}/{data['classes'][lbl]['recordings']}" for i, lbl in enumerate(labels)]
    bars = ax1.bar(labels, recalls, width=0.5, color=["#086a84", "#2a9d8f", "#d97706"])
    ax1.bar_label(bars, labels=fracs, padding=4)
    ax1.set_ylim(0, 1.15)
    ax1.yaxis.set_major_formatter(PercentFormatter(1))
    ax1.set_ylabel("Recall (% of recordings)")
    ax1.set_title("Official-test recall by diagnosis", loc="left")
    ax1.set_axisbelow(True)
    ax1.grid(axis="y", color="#dce2e5", linewidth=0.7)

    row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax2.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            pct = row_norm[i, j] * 100
            txt_color = "white" if row_norm[i, j] > 0.55 else "#1a1a1a"
            ax2.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_color, fontsize=10)
    ax2.set_xticks(range(len(labels)), labels)
    ax2.set_yticks(range(len(labels)), labels)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True diagnosis")
    ax2.set_title(f"Confusion matrix · F1={data['macro_f1']:.3f}", loc="left")
    return fig


def fold_graph(report):
    fig, ax = plt.subplots(figsize=(8.0, 4.2), layout="constrained")
    folds = report["folds"]
    xs = [f"Fold {f['fold']}\n(ep {f['epoch']})" for f in folds]
    ys = [f["val_macro_f1"] for f in folds]
    bars = ax.bar(xs, ys, width=0.5, color="#086a84")
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axhline(report["oof"]["macro_f1"], color="#d97706", linestyle="--", linewidth=1.4,
               label=f"Pooled OOF macro-F1 ({report['oof']['macro_f1']:.3f})")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Per-fold validation macro-F1 (5-fold patient-stratified CV)", loc="left")
    ax.legend(loc="upper right")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def main():
    style()
    report = json.loads((RESULTS / "logmel_delta_metrics.json").read_text())
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    for name, fig in [
        ("macro_f1", overview_graph(report)),
        ("recall_and_cm", recall_and_cm_graph(report)),
        ("cv_folds", fold_graph(report)),
    ]:
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        fig.savefig(dest / f"{name}.png", dpi=160)
        plt.close(fig)
    print("Saved Pretrained 2D MIL figures to", dest)


if __name__ == "__main__":
    main()
