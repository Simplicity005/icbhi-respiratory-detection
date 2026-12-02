"""Compare the two fixed MFCC checkpoints on the BRACETS external cohort."""

import csv
import json
from collections import defaultdict
from statistics import mean

import torch

from cohort import LABELS
from external_data import combined_rows
from model import RecordingCNN
from train import dataset, predict, read_matrices, run_settings


def summarize(rows, prediction):
    classes = {}
    for diagnosis in ("COPD", "Healthy"):
        group = [r for r in rows if r["true_diagnosis"] == diagnosis]
        if not group:
            continue
        by_patient = defaultdict(list)
        for r in group:
            by_patient[r["patient_id"]].append(r[prediction] == diagnosis)
        classes[diagnosis] = {
            "recordings": len(group),
            "patients": len(by_patient),
            "predicted_counts": {label: sum(r[prediction] == label for r in group) for label in LABELS},
            "recall": mean(r[prediction] == diagnosis for r in group),
            "patient_weighted_recall": mean(mean(hits) for hits in by_patient.values()),
        }
    result = {"classes": classes}
    if len(classes) == 2:
        result["balanced_accuracy"] = mean(v["recall"] for v in classes.values())
        result["patient_weighted_balanced_accuracy"] = mean(v["patient_weighted_recall"] for v in classes.values())
    return result


def main():
    torch.set_num_threads(3)
    external = [r for r in combined_rows() if r["partition"] == "external_test"]
    if {r["source"] for r in external} != {"BRACETS"} or {r["diagnosis"] for r in external} != {"COPD", "Healthy"}:
        raise ValueError("Expected a BRACETS external test cohort with both eligible diagnoses.")
    matrices = read_matrices(external, "mfcc")
    predictions = [dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
                        site=r["site"], true_diagnosis=r["diagnosis"]) for r in external]
    report = {}
    for run in ("mfcc", "mfcc_kauh"):
        feature, _, folder = run_settings(run)
        checkpoint = torch.load(folder / "mfcc_model.pt", map_location="cpu", weights_only=True)
        if checkpoint["feature"] != feature or checkpoint["labels"] != list(LABELS) or checkpoint.get("variant"):
            raise ValueError(f"Unexpected checkpoint for {run}")
        model = RecordingCNN(len(LABELS))
        model.load_state_dict(checkpoint["model"])
        examples = dataset(external, matrices, checkpoint["mean"], checkpoint["std"])
        for row, index in zip(predictions, predict(model, examples), strict=True):
            row[run] = LABELS[index]
        report[run] = {"overall": summarize(predictions, run), "by_site": {
            site: summarize([r for r in predictions if r["site"] == site], run)
            for site in sorted({r["site"] for r in predictions})
        }}
    _, _, output = run_settings("mfcc_kauh")
    with (output / "bracets_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=predictions[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(predictions)
    (output / "bracets_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for run, scores in report.items():
        print(f"{run} BRACETS balanced accuracy {scores['overall']['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
