"""Audit the locked MFCC predictions by patient and recording equipment."""

import csv
from collections import Counter, defaultdict

from sklearn.metrics import f1_score
import torch

from cohort import LABELS, read_manifest
from mfcc_trials import TRIALS, VARIANTS, predictions, write_rows
from model import RecordingCNN
from train import RESULTS, dataset, predict, read_matrices


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def baseline_validation(manifest):
    rows = [r for r in manifest if r["partition"] == "validation"]
    ck = torch.load(RESULTS / "mfcc_model.pt", map_location="cpu", weights_only=True)
    net = RecordingCNN(len(LABELS))
    net.load_state_dict(ck["model"])
    examples = dataset(rows, read_matrices(rows, "mfcc"), ck["mean"], ck["std"])
    write_rows(TRIALS / "mean" / "validation_predictions.csv", predictions(rows, predict(net, examples), 0))


def group_summary(rows):
    counts = Counter(r["patient_id"] for r in rows)
    y = [r["true_diagnosis"] for r in rows]
    p = [r["predicted_diagnosis"] for r in rows]
    patient_weights = [1 / counts[r["patient_id"]] for r in rows]
    result = dict(recordings=len(rows), patients=len(counts), macro_f1="", patient_weighted_macro_f1="")
    if set(y) == set(LABELS):
        result["macro_f1"] = f1_score(y, p, labels=LABELS, average="macro", zero_division=0)
        result["patient_weighted_macro_f1"] = f1_score(y, p, labels=LABELS, average="macro",
                                                       sample_weight=patient_weights, zero_division=0)
    for label in LABELS:
        actual, predicted = y.count(label), p.count(label)
        hits = sum(a == b == label for a, b in zip(y, p))
        result.update({f"{label}_correct": hits, f"{label}_actual": actual, f"{label}_predicted": predicted,
                       f"{label}_precision": hits / predicted if predicted else "",
                       f"{label}_recall": hits / actual if actual else ""})
    return result


def main():
    torch.set_num_threads(3)
    manifest = read_manifest()
    baseline_validation(manifest)
    meta = {r["recording_name"]: r for r in manifest}
    trained_ids = {r["patient_id"] for r in manifest if r["official_split"] == "train"}
    summaries, patients = [], []
    reference_folds = {}
    for variant in VARIANTS:
        folder = TRIALS / variant
        paths = {"oof": folder / "oof_predictions.csv", "validation": folder / "validation_predictions.csv",
                 "official_test": (RESULTS if variant == "mean" else folder) / "mfcc_predictions.csv"}
        for split, path in paths.items():
            rows = read_csv(path)
            expected_partition = {"oof": "train", "validation": "validation", "official_test": "test"}[split]
            expected = {n for n, r in meta.items() if r["partition"] == expected_partition}
            if len(rows) != len(expected) or {r["recording_name"] for r in rows} != expected:
                raise ValueError(f"{path} has missing or duplicate recordings")
            for row in rows:
                source = meta[row["recording_name"]]
                if ((row["true_diagnosis"], row["patient_id"]) != (source["diagnosis"], source["patient_id"])
                        or row["predicted_diagnosis"] not in LABELS):
                    raise ValueError(f"Metadata mismatch: {row}")
                row["device"] = source["audio_file"].removesuffix(".wav").rsplit("_", 1)[1]
                if split == "oof":
                    prior = reference_folds.setdefault(row["patient_id"], row["fold"])
                    if prior != row["fold"]:
                        raise ValueError("Patient fold assignments differ")
            views = {split: rows}
            if split == "official_test":
                views["unseen_test"] = [r for r in rows if r["patient_id"] not in trained_ids]
            for view, examples in views.items():
                by_device, by_patient = defaultdict(list), defaultdict(list)
                for row in examples:
                    by_device[row["device"]].append(row)
                    by_patient[row["patient_id"]].append(row)
                for device, sample in {"all": examples, **by_device}.items():
                    summaries.append(dict(variant=variant, split=view, device=device, **group_summary(sample)))
                for patient, sample in sorted(by_patient.items()):
                    truth = sample[0]["true_diagnosis"]
                    tally = Counter(r["predicted_diagnosis"] for r in sample)
                    patients.append(dict(variant=variant, split=view, patient_id=patient, diagnosis=truth,
                                         devices="|".join(sorted({r["device"] for r in sample})),
                                         recordings=len(sample), correct=tally[truth],
                                         **{f"predicted_{label}": tally[label] for label in LABELS}))
    write_rows(TRIALS / "device_audit.csv", summaries)
    write_rows(TRIALS / "patient_audit.csv", patients)


if __name__ == "__main__":
    main()
