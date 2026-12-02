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


def transfer_progression_graph():
    v1 = json.loads((RESULTS / "v1" / "logmel_delta_metrics.json").read_text())
    v2 = json.loads((RESULTS / "logmel_delta_metrics.json").read_text())
    ast = json.loads((RESULTS / "ast" / "ast_metrics.json").read_text())
    fus = json.loads((RESULTS / "fusion" / "fusion_metrics.json").read_text())["oof_weighted_fusion"]

    labels = ["MobileNetV3\nv1 (ImageNet)", "MobileNetV3\nv2 (Freq+Mixup)", "AudioSet AST\n(5-fold MLP)", "OOF-Weighted\nFusion"]
    oof_vals = [v1["oof"]["macro_f1"], v2["oof"]["macro_f1"], ast["oof"]["macro_f1"], fus["oof_macro_f1"]]
    off_vals = [v1["official_test"]["macro_f1"], v2["official_test"]["macro_f1"], ast["official_test"]["macro_f1"], fus["official_test"]["macro_f1"]]
    uns_vals = [v1["unseen_patients"]["macro_f1"], v2["unseen_patients"]["macro_f1"], ast["unseen_patients"]["macro_f1"], fus["unseen_patients"]["macro_f1"]]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.6, 4.7), layout="constrained")
    b1 = ax.bar(x - w, oof_vals, width=w * 0.92, color="#2a9d8f", label="5-fold OOF (61 pts)")
    b2 = ax.bar(x, off_vals, width=w * 0.92, color="#086a84", label="Official test (45 pts)")
    b3 = ax.bar(x + w, uns_vals, width=w * 0.92, color="#7ab2c2", label="Unseen patients (43 pts)")
    for b in (b1, b2, b3):
        ax.bar_label(b, fmt="%.3f", padding=3, fontsize=8.5)
    ax.axhline(0.3223, color="#66717b", linestyle="--", linewidth=1.2, label="Always COPD (0.322)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Transfer learning & multi-representation fusion progression", loc="left")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
    return fig


def ast_and_fusion_cm_graph():
    ast = json.loads((RESULTS / "ast" / "ast_metrics.json").read_text())["official_test"]
    fus = json.loads((RESULTS / "fusion" / "fusion_metrics.json").read_text())["oof_weighted_fusion"]["official_test"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    for ax, title, data in [
        (axes[0], f"AudioSet AST 5-fold · F1={ast['macro_f1']:.3f}", ast),
        (axes[1], f"OOF-Weighted Fusion · F1={fus['macro_f1']:.3f}", fus),
    ]:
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
        ax.set_title(title, loc="left")
    fig.suptitle("AudioSet AST & Multi-Representation Fusion confusion matrices", fontweight="bold", x=0.02, ha="left")
    return fig


def main():
    style()
    report = json.loads((RESULTS / "logmel_delta_metrics.json").read_text())
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    figs = [
        ("macro_f1", overview_graph(report)),
        ("recall_and_cm", recall_and_cm_graph(report)),
        ("cv_folds", fold_graph(report)),
    ]
    if (RESULTS / "ast" / "ast_metrics.json").is_file() and (RESULTS / "fusion" / "fusion_metrics.json").is_file():
        figs.extend([
            ("transfer_progression", transfer_progression_graph()),
            ("ast_and_fusion_cm", ast_and_fusion_cm_graph()),
        ])
    for name, fig in figs:
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        fig.savefig(dest / f"{name}.png", dpi=160)
        plt.close(fig)
    print("Saved Pretrained 2D MIL figures to", dest)


if __name__ == "__main__":
    main()
