"""Render charts for the Random Forest CQCC and MFCC experiments."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FEATURES = {"cqcc": "#88461d", "mfcc": "#086a84"}
VIEWS = {"official_test": "Official test", "unseen_patients": "Unseen patients"}


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-rf",
    })


def macro_f1_graph(metrics, baseline):
    fig, ax = plt.subplots(figsize=(9.0, 4.6), layout="constrained")
    positions = np.arange(len(VIEWS))
    labels = []
    for view, title in VIEWS.items():
        d = metrics["cqcc"][view]
        labels.append(f"{title}\n{d['recordings']} recs · {d['patients']} patients")

    series = [
        ("Always COPD", "#66717b", [
            2 * metrics["cqcc"][v]["classes"]["COPD"]["recordings"]
            / (metrics["cqcc"][v]["recordings"] + metrics["cqcc"][v]["classes"]["COPD"]["recordings"]) / 3
            for v in VIEWS
        ]),
        ("CQCC baseline (unweighted)", "#c89f81", [baseline["cqcc"][v]["macro_f1"] for v in VIEWS]),
        ("CQCC patient-weighted", FEATURES["cqcc"], [metrics["cqcc"][v]["macro_f1"] for v in VIEWS]),
        ("MFCC baseline (unweighted)", "#7ab2c2", [baseline["mfcc"][v]["macro_f1"] for v in VIEWS]),
        ("MFCC patient-weighted", FEATURES["mfcc"], [metrics["mfcc"][v]["macro_f1"] for v in VIEWS]),
    ]
    width = 0.15
    offsets = np.linspace(-2 * width, 2 * width, len(series))
    for offset, (name, color, vals) in zip(offsets, series):
        bars = ax.bar(positions + offset, vals, width=width * 0.92, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(positions, labels)
    ax.set_ylim(0, min(1.05, max(max(s[2]) for s in series) + 0.18))
    ax.set_ylabel("Macro-F1")
    ax.set_title("Random Forest macro-F1: unweighted baseline vs patient-weighted CV", loc="left")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def recall_graph(metrics):
    fig, ax = plt.subplots(figsize=(8.3, 4.5), layout="constrained")
    classes = metrics["cqcc"]["official_test"]["confusion_matrix_labels"]
    for offset, (feat, color) in zip((-0.18, 0.18), FEATURES.items()):
        data = metrics[feat]["official_test"]
        shares, fracs = [], []
        for idx, lbl in enumerate(classes):
            hits = data["confusion_matrix_true_by_predicted"][idx][idx]
            total = data["classes"][lbl]["recordings"]
            shares.append(hits / total)
            fracs.append(f"{hits}/{total}")
        bars = ax.bar(np.arange(len(classes)) + offset, shares, width=0.33,
                      color=color, label=f"RF {feat.upper()} ({metrics[feat]['selected_config']['name']})")
        ax.bar_label(bars, labels=fracs, padding=4)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recall (% of recordings)")
    ax.set_title("Random Forest official-test recall by diagnosis", loc="left")
    ax.legend(loc="upper right")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def confusion_graph(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), layout="constrained")
    for ax, feat in zip(axes, ("cqcc", "mfcc")):
        data = metrics[feat]["official_test"]
        cm = np.array(data["confusion_matrix_true_by_predicted"], dtype=float)
        row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        labels = data["confusion_matrix_labels"]
        ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = int(cm[i, j])
                pct = row_norm[i, j] * 100
                txt_color = "white" if row_norm[i, j] > 0.55 else "#1a1a1a"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_color, fontsize=10)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True diagnosis")
        ax.set_title(f"RF {feat.upper()} · F1={data['macro_f1']:.3f}", loc="left")
    fig.suptitle("Random Forest official-test confusion matrices", fontweight="bold", x=0.02, ha="left")
    return fig


def main():
    style()
    metrics = {f: json.loads((RESULTS / f"{f}_metrics.json").read_text()) for f in FEATURES}
    baseline = {f: json.loads((RESULTS / "baseline" / f"{f}_metrics.json").read_text()) for f in FEATURES}
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    for name, fig in [
        ("macro_f1", macro_f1_graph(metrics, baseline)),
        ("diagnosis_recall", recall_graph(metrics)),
        ("confusion_matrices", confusion_graph(metrics)),
    ]:
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        fig.savefig(dest / f"{name}.png", dpi=160)
        plt.close(fig)
    print("Saved Random Forest figures to", dest)


if __name__ == "__main__":
    main()
