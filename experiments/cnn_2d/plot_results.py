"""Render the 2D CNN comparison from saved evaluation metrics and training histories."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FEATURES = {"cqcc": "#88461d", "mfcc": "#086a84"}
RUN_LABELS = {"cqcc": "CQCC (equal)", "mfcc": "MFCC (square root)"}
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
    ax.set_title("2D CNN performance by test group", loc="left")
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
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recall (% of recordings correctly classified)")
    ax.set_title("Which diagnoses did the 2D CNN identify?", loc="left")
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
    ax.set_title("Checkpoint selection on validation patients", loc="left")
    ax.legend(loc="lower right")
    return fig


def main():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 16, "axes.titleweight": "bold",
                         "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "icbhi-2d"})
    metrics = {f: json.loads((RESULTS / f"{f}_metrics.json").read_text()) for f in FEATURES}
    dest = RESULTS / "figures"
    dest.mkdir(exist_ok=True)
    figures = [("macro_f1", macro_f1_graph(metrics)), ("diagnosis_recall", recall_graph(metrics)),
               ("validation", validation_graph())]
    audit = RESULTS / "mfcc_trials" / "device_audit.csv"
    if audit.exists():
        figures.append(("mfcc_trials", trial_graph(audit)))
    external = RESULTS / "mfcc_kauh" / "bracets_metrics.json"
    if external.exists():
        figures.append(("bracets_recall", external_recall_graph(json.loads(external.read_text()))))
    for name, figure in figures:
        ax = figure.axes[0]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2e5", linewidth=0.7)
        figure.savefig(dest / f"{name}.svg", metadata={"Date": None})
        plt.close(figure)


def external_recall_graph(report):
    fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    labels = ["COPD", "Healthy"]
    for run, title, offset, color in [("mfcc", "ICBHI training", -0.18, FEATURES["mfcc"]),
                                      ("mfcc_kauh", "ICBHI + KAUH training", 0.18, "#88461d")]:
        groups = report[run]["overall"]["classes"]
        bars = ax.bar([i + offset for i in range(len(labels))], [groups[k]["recall"] for k in labels],
                      width=0.34, color=color, label=title)
        ax.bar_label(bars, labels=[f"{groups[k]['predicted_counts'][k]}/{groups[k]['recordings']}"
                                   for k in labels], padding=4)
    ax.set_xticks(range(len(labels)), [f"{k} ({report['mfcc']['overall']['classes'][k]['patients']} patients)"
                                      for k in labels])
    ax.set_ylim(0, 1.17)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Recording-level recall")
    ax.set_title("Which BRACETS recordings did each model identify?", loc="left")
    ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.09))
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
    ax.set_title("MFCC architecture trials", loc="left")
    ax.legend(ncols=3, loc="upper center")
    return fig


if __name__ == "__main__":
    main()
