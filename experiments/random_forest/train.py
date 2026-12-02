"""Train and score recording-level CQCC and MFCC Random Forests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from experiments.cnn_1d.features import extract
from experiments.cnn_2d.cohort import LABELS, RAW_AUDIO, SEED, read_manifest

FEATURES = ("cqcc", "mfcc")
RESULTS = Path(__file__).resolve().parent / "results"
FOREST_SETTINGS = {"n_estimators": 300, "random_state": SEED, "n_jobs": -1}


def summarize_recordings(rows, audio_dir):
    summaries = {feature: [] for feature in FEATURES}
    for index, row in enumerate(rows, start=1):
        matrices = extract(audio_dir / row["audio_file"])
        for feature, frames in matrices.items():
            means = frames.mean(axis=1, dtype=np.float64)
            deviations = frames.std(axis=1, dtype=np.float64)
            summaries[feature].append(np.concatenate((means, deviations)))
        if index % 100 == 0 or index == len(rows):
            print(f"Summarized {index}/{len(rows)} recordings", flush=True)
    return {feature: np.stack(vectors) for feature, vectors in summaries.items()}


def score(rows, predictions):
    actual = [row["diagnosis"] for row in rows]
    matrix = confusion_matrix(actual, predictions, labels=LABELS)
    classes = {}
    for index, label in enumerate(LABELS):
        label_rows = [row for row in rows if row["diagnosis"] == label]
        correct = int(matrix[index, index])
        classes[label] = {
            "correct": correct,
            "recordings": len(label_rows),
            "patients": len({row["patient_id"] for row in label_rows}),
            "recall": correct / len(label_rows) if label_rows else 0.0,
        }
    return {
        "recordings": len(rows),
        "patients": len({row["patient_id"] for row in rows}),
        "macro_f1": f1_score(actual, predictions, labels=LABELS, average="macro", zero_division=0),
        "classes": classes,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix_true_by_predicted": matrix.tolist(),
    }


def fit(vectors, rows, indices, class_weight):
    model = RandomForestClassifier(**FOREST_SETTINGS, class_weight=class_weight)
    return model.fit(vectors[indices], [rows[index]["diagnosis"] for index in indices])


def run(feature, vectors, rows, output):
    train = [index for index, row in enumerate(rows) if row["partition"] == "train"]
    validation = [index for index, row in enumerate(rows) if row["partition"] == "validation"]
    official_train = [index for index, row in enumerate(rows) if row["official_split"] == "train"]
    test = [index for index, row in enumerate(rows) if row["official_split"] == "test"]
    validation_rows = [rows[index] for index in validation]
    test_rows = [rows[index] for index in test]

    trials = []
    for weight in (None, "balanced"):
        model = fit(vectors, rows, train, weight)
        trials.append({
            "class_weight": weight,
            **score(validation_rows, model.predict(vectors[validation])),
        })
    chosen = max(trials, key=lambda trial: trial["macro_f1"])
    final_model = fit(vectors, rows, official_train, chosen["class_weight"])
    predictions = final_model.predict(vectors[test])

    prediction_path = output / f"{feature}_predictions.csv"
    with prediction_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("recording_name", "patient_id", "true_diagnosis", "predicted_diagnosis"))
        for row, prediction in zip(test_rows, predictions, strict=True):
            writer.writerow((row["recording_name"], row["patient_id"], row["diagnosis"], prediction))

    training_patients = {rows[index]["patient_id"] for index in official_train}
    unseen = [index for index, row in enumerate(test_rows) if row["patient_id"] not in training_patients]
    report = {
        "forest_settings": FOREST_SETTINGS,
        "selected_class_weight": chosen["class_weight"],
        "validation_trials": trials,
        "official_test": score(test_rows, predictions),
        "unseen_patients": score([test_rows[index] for index in unseen], predictions[unseen]),
    }
    (output / f"{feature}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{feature.upper()}: class_weight={chosen['class_weight']}, "
        f"validation macro-F1={chosen['macro_f1']:.4f}, "
        f"official macro-F1={report['official_test']['macro_f1']:.4f}, "
        f"unseen macro-F1={report['unseen_patients']['macro_f1']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=RAW_AUDIO)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = read_manifest()
    summaries = summarize_recordings(rows, args.audio_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for feature, vectors in summaries.items():
        run(feature, vectors, rows, args.output_dir)


if __name__ == "__main__":
    main()
