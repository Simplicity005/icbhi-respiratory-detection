"""Run paired, patient-grouped MFCC trials on the original fitting cohort."""

import argparse
import csv

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from cohort import LABELS, SEED, read_manifest
from breath_task import BreathCollator, annotated_breaths, breath_loss
from model import RecordingCNN, feature_stats
from train import RESULTS, dataset, predict, read_matrices, train_epoch, training_loader

TRIALS = RESULTS / "mfcc_trials"
VARIANTS = ("mean", "attention", "breath")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def predictions(rows, predicted, fold):
    return [dict(recording_name=r["recording_name"], patient_id=r["patient_id"], fold=fold,
                 true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
            for r, p in zip(rows, predicted, strict=True)]


def measures(rows):
    y = [r["true_diagnosis"] for r in rows]
    p = [r["predicted_diagnosis"] for r in rows]
    return dict(macro_f1=float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
                urti_precision=float(precision_score(y, p, labels=["URTI"], average=None, zero_division=0)[0]),
                urti_recall=float(recall_score(y, p, labels=["URTI"], average=None, zero_division=0)[0]))


def fit_variant(variant, training, validation, *, fold):
    torch.manual_seed(SEED)
    matrices = read_matrices(training, "mfcc")
    mean, std = feature_stats(matrices)
    fit_set = dataset(training, matrices, mean, std)
    val_set = dataset(validation, read_matrices(validation, "mfcc"), mean, std)
    auxiliary = None
    if variant == "breath":
        breaths = [annotated_breaths(r, x, mean, std) for r, x in zip(training, matrices, strict=True)]
        loader = training_loader(training, list(zip(fit_set, breaths)), 0.5, BreathCollator(SEED))
        auxiliary = breath_loss
    else:
        loader = training_loader(training, fit_set, 0.5)
    net = RecordingCNN(len(LABELS), attention=variant == "attention", breath_supervision=variant == "breath")
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    if fold:
        for _ in range(7):
            train_epoch(net, optimizer, loader, auxiliary)
        return predictions(validation, predict(net, val_set), fold)

    directory = TRIALS / variant
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    best_score, best_epoch = -1, 0
    for epoch in range(1, 26):
        loss = train_epoch(net, optimizer, loader, auxiliary)
        rows = predictions(validation, predict(net, val_set), fold)
        score = measures(rows)["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=loss, validation_macro_f1=score))
        if score > best_score:
            best_score, best_epoch = score, epoch
            state = dict(model=net.state_dict(), mean=mean, std=std, labels=list(LABELS), feature="mfcc",
                         variant=variant, epoch=epoch, validation_macro_f1=score, class_weight_exponent=0.5)
            tmp = directory / "model.tmp"
            torch.save(state, tmp)
            tmp.replace(directory / "mfcc_model.pt")
            write_rows(directory / "validation_predictions.csv", rows)
        if epoch - best_epoch >= 6:
            break
    write_rows(directory / "history.csv", history)
    print(variant, "selected epoch", best_epoch, "validation macro-F1", best_score, flush=True)


def run(variant, final_fit):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    manifest = read_manifest()
    training = [r for r in manifest if r["partition"] == "train"]
    if final_fit:
        validation = [r for r in manifest if r["partition"] == "validation"]
        fit_variant(variant, training, validation, fold=0)
        return
    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in training})
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    output = []
    for fold, (a, b) in enumerate(folds.split(patients, [d for _, d in patients]), 1):
        fit_ids = {patients[i][0] for i in a}
        held_ids = {patients[i][0] for i in b}
        fit = [r for r in training if r["patient_id"] in fit_ids]
        held = [r for r in training if r["patient_id"] in held_ids]
        rows = fit_variant(variant, fit, held, fold=fold)
        print(variant, fold, measures(rows), flush=True)
        output.extend(rows)
    write_rows(TRIALS / variant / "oof_predictions.csv", output)
    print(variant, "pooled", measures(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--final-fit", action="store_true", help="Select a checkpoint on the original validation set.")
    args = parser.parse_args()
    run(args.variant, args.final_fit)
