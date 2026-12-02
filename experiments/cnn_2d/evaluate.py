"""Export one prediction per official test recording and score both test views."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from cohort import LABELS, read_manifest
from features import extract
from model import RecordingCNN, windows
from train import RUNS, dataset, predict, read_matrices, run_settings


def score(rows):
    actual = [r["true_diagnosis"] for r in rows]
    predictions = [r["predicted_diagnosis"] for r in rows]
    recalls = recall_score(actual, predictions, labels=LABELS, average=None, zero_division=0)
    return {
        "recordings": len(rows),
        "patients": len({r["patient_id"] for r in rows}),
        "macro_f1": float(f1_score(actual, predictions, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(actual) == predictions)),
        "classes": {label: {
            "recall": float(recalls[index]),
            "recordings": actual.count(label),
            "patients": len({r["patient_id"] for r in rows if r["true_diagnosis"] == label}),
        } for index, label in enumerate(LABELS)},
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix_true_by_predicted": confusion_matrix(actual, predictions, labels=LABELS).tolist(),
    }


def evaluate(run, audio=None, trial=None):
    feature, _, output = run_settings(run)
    if trial is not None:
        if run != "mfcc" or trial not in ("attention", "breath"):
            raise ValueError("Architecture trials use the square-root MFCC run.")
        output = output / "mfcc_trials" / trial
    torch.set_num_threads(3)
    checkpoint = torch.load(output / f"{feature}_model.pt", map_location="cpu", weights_only=True)
    if checkpoint["feature"] != feature or checkpoint["labels"] != list(LABELS):
        raise ValueError("Checkpoint feature or label order differs from the experiment.")
    variant = checkpoint.get("variant")
    if variant != trial:
        raise ValueError("Checkpoint architecture differs from the requested trial.")
    arch = checkpoint.get("arch", "v1")
    cmn = checkpoint.get("cmn", False)
    drop_c0 = checkpoint.get("drop_c0", False)
    pad_mode = checkpoint.get("pad_mode", "edge")
    model = RecordingCNN(len(LABELS), attention=variant == "attention",
                         breath_supervision=variant == "breath", arch=arch)
    model.load_state_dict(checkpoint["model"])
    mean, std = checkpoint["mean"], checkpoint["std"]
    if audio is not None:
        patches, weights = windows(extract(audio)[feature], mean, std,
                                   cmn=cmn, drop_c0=drop_c0, pad_mode=pad_mode)
        model.eval()
        with torch.inference_mode():
            logits = model(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1)
        print(LABELS[logits.argmax(1).item()])
        return

    manifest = read_manifest()
    test = [r for r in manifest if r["official_split"] == "test"]
    examples = dataset(test, read_matrices(test, feature), mean, std,
                       cmn=cmn, drop_c0=drop_c0, pad_mode=pad_mode)
    rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[prediction])
        for r, prediction in zip(test, predict(model, examples), strict=True)
    ]
    with (output / f"{feature}_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    training_ids = {r["patient_id"] for r in manifest if r["official_split"] == "train"}
    unseen = [r for r in rows if r["patient_id"] not in training_ids]
    report = {"official_test": score(rows), "unseen_patients": score(unseen)}
    (output / f"{feature}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, view in report.items():
        print(f"{feature} {name}: {view['recordings']} recordings, macro-F1 {view['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--trial", choices=["attention", "breath"])
    parser.add_argument("--audio", type=Path, help="Predict one WAV instead of scoring the test set.")
    args = parser.parse_args()
    evaluate(args.run, args.audio, args.trial)
