"""Generate unified cross-model comparison charts and dataset diagnostics."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-cmp",
    })


def load_models():
    rf_cqcc = json.loads((REPO / "experiments/random_forest/results/cqcc_metrics.json").read_text())
    rf_mfcc = json.loads((REPO / "experiments/random_forest/results/mfcc_metrics.json").read_text())
    c1_cqcc = json.loads((REPO / "experiments/cnn_1d/results/cqcc_metrics.json").read_text())
    c1_mfcc = json.loads((REPO / "experiments/cnn_1d/results/mfcc_metrics.json").read_text())
    c2_v1_cqcc = json.loads((REPO / "experiments/cnn_2d/results/cqcc_metrics.json").read_text())
    c2_v1_mfcc = json.loads((REPO / "experiments/cnn_2d/results/mfcc_metrics.json").read_text())
    c2_v2_cqcc = json.loads((REPO / "experiments/cnn_2d/results/v2/cqcc_metrics.json").read_text())
    c2_ens_mfcc = json.loads((REPO / "experiments/cnn_2d/results/ensemble/mfcc_metrics.json").read_text())["raw_ensemble"]
    pre_2d = json.loads((REPO / "experiments/pretrained_2d/results/logmel_delta_metrics.json").read_text())
    return {
        "Random Forest": {"cqcc": rf_cqcc, "mfcc": rf_mfcc},
        "1D CNN": {"cqcc": c1_cqcc, "mfcc": c1_mfcc},
        "2D CNN (v1)": {"cqcc": c2_v1_cqcc, "mfcc": c2_v1_mfcc},
        "2D CNN (best)": {"cqcc": c2_v2_cqcc, "mfcc": c2_ens_mfcc},
        "Pretrained 2D MIL": {"logmel_delta": pre_2d},
    }


def all_models_macro_f1(models):
    fig, ax = plt.subplots(figsize=(10.2, 4.9), layout="constrained")
    cqcc_mfcc_fams = ["Random Forest", "1D CNN", "2D CNN (v1)", "2D CNN (best)"]
    x = np.arange(len(cqcc_mfcc_fams))
    cqcc_off = [models[m]["cqcc"]["official_test"]["macro_f1"] for m in cqcc_mfcc_fams]
    mfcc_off = [models[m]["mfcc"]["official_test"]["macro_f1"] for m in cqcc_mfcc_fams]
    cqcc_uns = [models[m]["cqcc"]["unseen_patients"]["macro_f1"] for m in cqcc_mfcc_fams]
    mfcc_uns = [models[m]["mfcc"]["unseen_patients"]["macro_f1"] for m in cqcc_mfcc_fams]

    w = 0.19
    b1 = ax.bar(x - 1.5 * w, cqcc_off, width=w * 0.92, color="#88461d", label="CQCC · Official test")
    b2 = ax.bar(x - 0.5 * w, cqcc_uns, width=w * 0.92, color="#c89f81", label="CQCC · Unseen patients")
    b3 = ax.bar(x + 0.5 * w, mfcc_off, width=w * 0.92, color="#086a84", label="MFCC · Official test")
    b4 = ax.bar(x + 1.5 * w, mfcc_uns, width=w * 0.92, color="#7ab2c2", label="MFCC · Unseen patients")

    pre = models["Pretrained 2D MIL"]["logmel_delta"]
    b5 = ax.bar([4 - 0.5 * w], [pre["official_test"]["macro_f1"]], width=w * 0.92, color="#2a9d8f", label="Log-Mel+Δ+Δ² · Official")
    b6 = ax.bar([4 + 0.5 * w], [pre["unseen_patients"]["macro_f1"]], width=w * 0.92, color="#84c7be", label="Log-Mel+Δ+Δ² · Unseen")

    for bars in (b1, b2, b3, b4, b5, b6):
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)
    ax.axhline(0.3223, color="#66717b", linestyle="--", linewidth=1.2, label="Always predict COPD (0.322)")
    ax.set_xticks(range(5), [*cqcc_mfcc_fams, "Pretrained\n2D MIL"])
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Cross-model comparison: RF vs 1D CNN vs 2D CNN vs Pretrained 2D MIL", loc="left")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def recall_heatmap(models):
    row_labels = []
    matrix = []
    for fam, feats in models.items():
        for feat, rep in feats.items():
            d = rep["official_test"]
            pretty = "Log-Mel+Δ+Δ²" if feat == "logmel_delta" else feat.upper()
            row_labels.append(f"{fam} · {pretty}")
            matrix.append([
                d["classes"]["COPD"]["recall"],
                d["classes"]["Healthy"]["recall"],
                d["classes"]["URTI"]["recall"],
                d["macro_f1"],
            ])
    mat = np.array(matrix)
    fig, ax = plt.subplots(figsize=(7.8, 5.2), layout="constrained")
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    col_labels = ["COPD recall", "Healthy recall", "URTI recall", "Macro-F1"]
    ax.set_xticks(range(4), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(len(row_labels)):
        for j in range(4):
            val = mat[i, j]
            txt = f"{val * 100:.1f}%" if j < 3 else f"{val:.3f}"
            color = "white" if val > 0.58 else "#1a1a1a"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontweight="bold" if j == 3 else "normal")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.set_title("Official-test recall & macro-F1 across all models", loc="left")
    return fig


def dataset_overview():
    rows = list(csv.DictReader((REPO / "experiments/cnn_2d/recordings.csv").open()))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), layout="constrained")

    parts = ["train", "validation", "test"]
    part_labels = ["Train\n(49 pts)", "Validation\n(12 pts)", "Official Test\n(45 pts)"]
    colors = {"COPD": "#086a84", "Healthy": "#2a9d8f", "URTI": "#d97706"}
    bottom = np.zeros(len(parts))
    for cls in ("COPD", "Healthy", "URTI"):
        vals = np.array([sum(1 for r in rows if r["partition"] == p and r["diagnosis"] == cls) for p in parts])
        bars = ax1.bar(parts, vals, bottom=bottom, color=colors[cls], label=cls)
        for idx, v in enumerate(vals):
            if v >= 15:
                ax1.text(idx, bottom[idx] + v / 2, str(v), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        bottom += vals
    for idx, tot in enumerate(bottom):
        ax1.text(idx, tot + 8, f"n={int(tot)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(range(len(parts)), part_labels)
    ax1.set_ylim(0, 430)
    ax1.set_ylabel("Recordings")
    ax1.set_title("Class imbalance across splits (851 recs)", loc="left")
    ax1.legend(loc="upper left")
    ax1.set_axisbelow(True)
    ax1.grid(axis="y", color="#dce2e5", linewidth=0.7)

    devices = ["AKGC417L", "Litt3200", "LittC2SE", "Meditron"]
    bottom2 = np.zeros(len(devices))
    for cls in ("COPD", "Healthy", "URTI"):
        vals = np.array([
            sum(1 for r in rows if r["audio_file"].removesuffix(".wav").rsplit("_", 1)[1] == dev and r["diagnosis"] == cls)
            for dev in devices
        ])
        ax2.bar(devices, vals, bottom=bottom2, color=colors[cls], label=cls)
        bottom2 += vals
    for idx, tot in enumerate(bottom2):
        ax2.text(idx, tot + 12, f"n={int(tot)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 720)
    ax2.set_ylabel("Recordings")
    ax2.set_title("Device-diagnosis confounding (100% Healthy/URTI on Meditron)", loc="left")
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def main():
    style()
    OUT.mkdir(exist_ok=True)
    models = load_models()
    for name, fig in [
        ("all_models_macro_f1", all_models_macro_f1(models)),
        ("all_models_recall_heatmap", recall_heatmap(models)),
        ("dataset_overview", dataset_overview()),
    ]:
        fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
        fig.savefig(OUT / f"{name}.png", dpi=160)
        plt.close(fig)
    print("Saved comparison figures to", OUT)


if __name__ == "__main__":
    main()
