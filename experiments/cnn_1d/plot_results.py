"""Render charts for the 1D CNN CQCC/MFCC baselines and shuffled-frame timing control."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FEATURES = {"cqcc": "#88461d", "mfcc": "#086a84"}
VIEWS = {"official_test": "Official test", "unseen_patients": "Unseen patients"}


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-1d",
    })


def macro_f1_graph(metrics):
    fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    positions = np.arange(len(VIEWS))
    labels = []
    for view, title in VIEWS.items():
        d = metrics["cqcc"][view]
        labels.append(f"{title}\n{d['recordings']} recs · {d['patients']} patients")
    for offset, color, label in [
        (-0.23, FEATURES["cqcc"], "1D CNN CQCC"),
        (0.0, FEATURES["mfcc"], "1D CNN MFCC"),
        (0.23, "#66717b", "Always predict COPD"),
    ]:
        if color == "#66717b":
            vals = [
                2 * metrics["cqcc"][v]["classes"]["COPD"]["recordings"]
                / (metrics["cqcc"][v]["recordings"] + metrics["cqcc"][v]["classes"]["COPD"]["recordings"]) / 3
                for v in VIEWS
            ]
        else:
            feat = "cqcc" if "CQCC" in label else "mfcc"
            vals = [metrics[feat][v]["macro_f1"] for v in VIEWS]
        bars = ax.bar(positions + offset, vals, width=0.21, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Macro-F1")
    ax.set_title("1D CNN performance by test group", loc="left")
    ax.legend(ncols=3, loc="upper center")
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
                      color=color, label=f"1D CNN {feat.upper()}")
        ax.bar_label(bars, labels=fracs, padding=4)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recall (% of recordings)")
    ax.set_title("1D CNN official-test recall by diagnosis", loc="left")
    ax.legend(loc="upper right")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def validation_graph():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2), layout="constrained")
    for feat, color in FEATURES.items():
        with (RESULTS / f"{feat}_history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(r["epoch"]) for r in history]
        losses = [float(r["train_loss"]) for r in history]
        scores = [float(r["validation_macro_f1"]) for r in history]
        best = scores.index(max(scores))
        ls = "-" if feat == "mfcc" else "--"
        ax1.plot(epochs, losses, color=color, marker="o", markersize=4, linestyle=ls, label=feat.upper())
        ax2.plot(epochs, scores, color=color, marker="o", markersize=4, linestyle=ls,
                 label=f"{feat.upper()} · best {scores[best]:.3f} @ ep {epochs[best]}")
        ax2.plot(epochs[best], scores[best], marker="o", markersize=10,
                 markerfacecolor="white", markeredgewidth=2, color=color)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    ax1.set_ylabel("Training loss")
    ax1.set_title("1D CNN training loss", loc="left")
    ax1.legend()
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("Validation macro-F1")
    ax2.set_title("1D CNN validation checkpoint selection", loc="left")
    ax2.legend(loc="lower right")
    return fig


def timing_control_graph(metrics, shuffled):
    fig, ax = plt.subplots(figsize=(8.3, 4.5), layout="constrained")
    groups = ["CQCC", "MFCC"]
    ordered_vals = [metrics["cqcc"]["official_test"]["macro_f1"], metrics["mfcc"]["official_test"]["macro_f1"]]
    shuf_vals = [shuffled["cqcc"]["official_test"]["macro_f1"], shuffled["mfcc"]["official_test"]["macro_f1"]]
    x = np.arange(len(groups))
    b1 = ax.bar(x - 0.18, ordered_vals, width=0.33, color="#086a84", label="Ordered frames")
    b2 = ax.bar(x + 0.18, shuf_vals, width=0.33, color="#b85c38", label="Shuffled frames (control)")
    ax.bar_label(b1, fmt="%.3f", padding=4)
    ax.bar_label(b2, fmt="%.3f", padding=4)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 0.70)
    ax.set_ylabel("Official-test macro-F1")
    ax.set_title("1D CNN timing control: ordered vs shuffled frames", loc="left")
    ax.legend(ncols=2, loc="upper center")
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
        ax.set_title(f"1D CNN {feat.upper()} · F1={data['macro_f1']:.3f}", loc="left")
    fig.suptitle("1D CNN official-test confusion matrices", fontweight="bold", x=0.02, ha="left")
    return fig


def main():
    style()
    metrics = {f: json.loads((RESULTS / f"{f}_metrics.json").read_text()) for f in FEATURES}
    shuffled = {f: json.loads((RESULTS / "shuffle_control" / f"{f}_metrics.json").read_text()) for f in FEATURES}
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    for name, fig in [
        ("macro_f1", macro_f1_graph(metrics)),
        ("diagnosis_recall", recall_graph(metrics)),
        ("validation_curves", validation_graph()),
        ("timing_control", timing_control_graph(metrics, shuffled)),
        ("confusion_matrices", confusion_graph(metrics)),
    ]:
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        fig.savefig(dest / f"{name}.png", dpi=160)
        plt.close(fig)
    print("Saved 1D CNN figures to", dest)


if __name__ == "__main__":
    main()
