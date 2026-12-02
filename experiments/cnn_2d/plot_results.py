"""Render the 2D CNN comparison from saved evaluation metrics and training histories."""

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
RUN_LABELS = {"cqcc": "CQCC (square root)", "mfcc": "MFCC (square root)"}
VIEWS = {"official_test": "Official test", "unseen_patients": "Unseen patients"}


def macro_f1_graph(metrics):
    fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    positions = range(len(VIEWS))
    labels = []
    for view, title in VIEWS.items():
        data = metrics["cqcc"][view]
        labels.append(f"{title}\n{data['recordings']} recordings · {data['patients']} patients")
    for offset, (feature, color) in zip((-0.23, 0, 0.23), [*FEATURES.items(), ("baseline", "#66717b")]):
        scores = []
        for view in VIEWS:
            if feature == "baseline":
                data = metrics["cqcc"][view]
                copd = data["classes"]["COPD"]["recordings"]
                scores.append(2 * copd / (data["recordings"] + copd) / len(data["classes"]))
            else:
                scores.append(metrics[feature][view]["macro_f1"])
        bars = ax.bar([x + offset for x in positions], scores, width=0.21, color=color,
                      label="Always predict COPD" if feature == "baseline" else RUN_LABELS[feature])
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xticks(list(positions), labels)
    ax.set_ylim(0, min(1.1, ax.get_ylim()[1] + 0.14))
    ax.set_ylabel("Macro-F1")
    ax.set_title("2D CNN (v1 square-root) performance by test group", loc="left")
    ax.legend(ncols=3, loc="upper center")
    return fig


def recall_graph(metrics):
    fig, ax = plt.subplots(figsize=(8.3, 4.5), layout="constrained")
    classes = metrics["cqcc"]["official_test"]["confusion_matrix_labels"]
    for offset, (feature, color) in zip((-0.18, 0.18), FEATURES.items()):
        data = metrics[feature]["official_test"]
        shares, fractions = [], []
        for label in classes:
            idx = data["confusion_matrix_labels"].index(label)
            hits = data["confusion_matrix_true_by_predicted"][idx][idx]
            support = data["classes"][label]["recordings"]
            shares.append(hits / support)
            fractions.append(f"{hits}/{support}")
        bars = ax.bar([i + offset for i in range(len(classes))], shares, width=0.33,
                      color=color, label=RUN_LABELS[feature])
        ax.bar_label(bars, labels=fractions, padding=5)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recall (% of recordings correctly classified)")
    ax.set_title("Which diagnoses did the 2D CNN (v1) identify?", loc="left")
    ax.set_xlabel("Official test set · Labels show correct / total recordings")
    ax.legend(ncols=2, loc="upper right")
    return fig


def validation_graph():
    fig, ax = plt.subplots(figsize=(8.3, 4.5), layout="constrained")
    for feature, color in FEATURES.items():
        with (RESULTS / f"{feature}_history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in history]
        scores = [float(row["validation_macro_f1"]) for row in history]
        best = scores.index(max(scores))
        ax.plot(epochs, scores, color=color, marker="o", markersize=4,
                linestyle="-" if feature == "mfcc" else "--",
                label=f"{RUN_LABELS[feature]} · best {scores[best]:.3f} at epoch {epochs[best]}")
        ax.plot(epochs[best], scores[best], marker="o", markersize=10,
                markerfacecolor="white", markeredgewidth=2, color=color)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Checkpoint selection on validation patients (v1)", loc="left")
    ax.legend(loc="lower right")
    return fig


def stage_progression_graph():
    cqcc_eq = json.loads((RESULTS / "cqcc_equal" / "cqcc_metrics.json").read_text())["official_test"]["macro_f1"]
    mfcc_eq = json.loads((RESULTS / "mfcc_equal" / "mfcc_metrics.json").read_text())["official_test"]["macro_f1"]
    cqcc_s1 = json.loads((RESULTS / "cqcc_metrics.json").read_text())["official_test"]["macro_f1"]
    mfcc_s1 = json.loads((RESULTS / "mfcc_metrics.json").read_text())["official_test"]["macro_f1"]
    cqcc_v2 = json.loads((RESULTS / "v2" / "cqcc_metrics.json").read_text())["official_test"]["macro_f1"]
    mfcc_v2 = json.loads((RESULTS / "v2" / "mfcc_metrics.json").read_text())["official_test"]["macro_f1"]
    cqcc_cmn = json.loads((RESULTS / "cmn" / "cqcc_metrics.json").read_text())["official_test"]["macro_f1"]
    mfcc_cmn = json.loads((RESULTS / "cmn" / "mfcc_metrics.json").read_text())["official_test"]["macro_f1"]
    cqcc_ens = json.loads((RESULTS / "ensemble" / "cqcc_metrics.json").read_text())["raw_ensemble"]["official_test"]["macro_f1"]
    mfcc_ens = json.loads((RESULTS / "ensemble" / "mfcc_metrics.json").read_text())["raw_ensemble"]["official_test"]["macro_f1"]
    logmel_v2 = json.loads((RESULTS / "logmel" / "v2" / "logmel_metrics.json").read_text())["official_test"]["macro_f1"]

    stages = ["Stage 0\nEqual", "Stage 1\nSqrt (v1)", "Stage 2\nv2 Arch+Aug", "Stage 3\nPer-rec CMN", "Stage 4\n5-Fold Ens"]
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(9.5, 4.7), layout="constrained")
    b1 = ax.bar(x - 0.19, [cqcc_eq, cqcc_s1, cqcc_v2, cqcc_cmn, cqcc_ens], width=0.35, color=FEATURES["cqcc"], label="CQCC")
    b2 = ax.bar(x + 0.19, [mfcc_eq, mfcc_s1, mfcc_v2, mfcc_cmn, mfcc_ens], width=0.35, color=FEATURES["mfcc"], label="MFCC")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=9)
    ax.axhline(logmel_v2, color="#79618c", linestyle=":", linewidth=1.6,
               label=f"Stage 5: Log-Mel v2 ({logmel_v2:.3f})")
    ax.axhline(0.3223, color="#66717b", linestyle="--", linewidth=1.2, label="Always COPD (0.322)")
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Official-test macro-F1")
    ax.set_title("2D CNN improvement progression across stages", loc="left")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    return fig


def confusion_graph():
    cqcc_best = json.loads((RESULTS / "v2" / "cqcc_metrics.json").read_text())["official_test"]
    mfcc_best = json.loads((RESULTS / "ensemble" / "mfcc_metrics.json").read_text())["raw_ensemble"]["official_test"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    for ax, title, data in [
        (axes[0], f"Best 2D CQCC (v2) · F1={cqcc_best['macro_f1']:.3f}", cqcc_best),
        (axes[1], f"Best 2D MFCC (5-fold v2) · F1={mfcc_best['macro_f1']:.3f}", mfcc_best),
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
    fig.suptitle("Best 2D CNN official-test confusion matrices", fontweight="bold", x=0.02, ha="left")
    return fig


def external_recall_graph(report, cmn_report=None):
    fig, ax = plt.subplots(figsize=(9.0, 4.8), layout="constrained")
    labels = ["COPD", "Healthy"]
    series = [
        ("ICBHI (v1)", FEATURES["mfcc"], report["mfcc"]["overall"]["classes"]),
        ("ICBHI + KAUH (v1)", "#88461d", report["mfcc_kauh"]["overall"]["classes"]),
    ]
    if cmn_report is not None:
        series.extend([
            ("ICBHI + CMN (v2)", "#2b9eb3", cmn_report["mfcc_cmn"]["overall"]["classes"]),
            ("ICBHI + KAUH + CMN (v2)", "#d97706", cmn_report["mfcc_kauh_cmn"]["overall"]["classes"]),
        ])
    width = 0.19 if len(series) == 4 else 0.34
    offsets = np.linspace(-(len(series) - 1) * width / 2, (len(series) - 1) * width / 2, len(series))
    for offset, (title, color, groups) in zip(offsets, series):
        bars = ax.bar(np.arange(len(labels)) + offset, [groups[k]["recall"] for k in labels],
                      width=width * 0.92, color=color, label=title)
        ax.bar_label(bars, labels=[f"{groups[k]['predicted_counts'][k]}/{groups[k]['recordings']}"
                                   for k in labels], padding=3, fontsize=8.5)
    ax.set_xticks(range(len(labels)), [f"{k} ({report['mfcc']['overall']['classes'][k]['patients']} patients)"
                                      for k in labels])
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recording-level recall")
    ax.set_title("BRACETS external transfer: effect of KAUH data and per-recording CMN", loc="left")
    ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.10))
    return fig


def trial_graph(audit):
    with audit.open(newline="") as stream:
        by_view = {(r["split"], r["device"], r["variant"]): float(r["macro_f1"])
                   for r in csv.DictReader(stream) if r["macro_f1"]}
    views = [("oof", "all"), ("official_test", "all"), ("official_test", "Meditron")]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    variants = [("mean", "Current mean pooling", "#086a84"), ("attention", "Attention", "#88461d"),
                ("breath", "Breath supervision", "#79618c")]
    for offset, (variant, label, color) in zip((-0.25, 0, 0.25), variants):
        bars = ax.bar([i + offset for i in range(len(views))],
                      [by_view[split, device, variant] for split, device in views],
                      width=0.23, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(range(3), ["Training folds", "Official test", "Meditron test subset"])
    ax.set_ylabel("Recording-level macro-F1")
    ax.set_ylim(0, 0.82)
    ax.set_title("MFCC architecture trials (v1)", loc="left")
    ax.legend(ncols=3, loc="upper center")
    return fig


def main():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
                         "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-2d"})
    metrics = {f: json.loads((RESULTS / f"{f}_metrics.json").read_text()) for f in FEATURES}
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    figures = [
        ("macro_f1", macro_f1_graph(metrics)),
        ("diagnosis_recall", recall_graph(metrics)),
        ("validation", validation_graph()),
        ("stage_progression", stage_progression_graph()),
        ("confusion_matrices", confusion_graph()),
    ]
    audit = RESULTS / "mfcc_trials" / "device_audit.csv"
    if audit.exists():
        figures.append(("mfcc_trials", trial_graph(audit)))
    external = RESULTS / "mfcc_kauh" / "bracets_metrics.json"
    cmn_external = RESULTS / "mfcc_kauh_cmn" / "bracets_metrics.json"
    if external.exists():
        cmn_rep = json.loads(cmn_external.read_text()) if cmn_external.exists() else None
        figures.append(("bracets_recall", external_recall_graph(json.loads(external.read_text()), cmn_rep)))
    for name, figure in figures:
        if name != "confusion_matrices":
            ax = figure.axes[0]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
        figure.savefig(dest / f"{name}.svg", metadata={"Date": None})
        figure.savefig(dest / f"{name}.png", dpi=160)
        plt.close(figure)
    print("Saved 2D CNN figures to", dest)


if __name__ == "__main__":
    main()
