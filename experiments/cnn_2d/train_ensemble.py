"""Train a 5-fold patient-stratified v2 2D CNN ensemble with OOF logit calibration."""

import argparse
import csv
import json
from itertools import product

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from cohort import LABELS, SEED, read_manifest
from evaluate import score
from model import AugmentedRecordingDataset, RecordingCNN, feature_stats
from train import RESULTS, dataset, predict_logits, read_matrices, train_epoch, training_loader

ENSEMBLE_DIR = RESULTS / "ensemble"
FOLDS = 5
EPOCHS = 22
MIN_EPOCH = 6


def fit_fold(fold_idx, fit_rows, fit_matrices, val_rows, val_matrices, exponent=0.5):
    seed = SEED + fold_idx
    torch.manual_seed(seed)
    mean, std = feature_stats(fit_matrices)
    fit_labels = [LABELS.index(r["diagnosis"]) for r in fit_rows]
    train_set = AugmentedRecordingDataset(
        fit_matrices, fit_labels, mean, std, pad_mode="zero", seed=seed,
    )
    val_set = dataset(val_rows, val_matrices, mean, std, pad_mode="zero")
    loader = training_loader(fit_rows, train_set, exponent, seed=seed)
    model = RecordingCNN(len(LABELS), arch="v2")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    val_targets = [item[-1] for item in val_set]

    best_f1, best_epoch, best_state, best_logits = -1.0, 0, None, None
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, optimizer, loader, label_smoothing=0.05)
        scheduler.step()
        if epoch >= MIN_EPOCH:
            logits = predict_logits(model, val_set)
            f1 = f1_score(val_targets, logits.argmax(1).tolist(), average="macro",
                          labels=list(range(len(LABELS))), zero_division=0)
            if f1 > best_f1:
                best_f1, best_epoch = float(f1), epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_logits = logits.detach().clone()
    return dict(
        fold=fold_idx, epoch=best_epoch, val_macro_f1=best_f1,
        mean=mean, std=std, model=best_state,
    ), best_logits


def tune_logit_bias(oof_logits, oof_targets):
    """Grid-search per-class logit bias on OOF predictions to maximize macro-F1."""
    base_f1 = float(f1_score(oof_targets, oof_logits.argmax(1).tolist(), average="macro",
                             labels=list(range(len(LABELS))), zero_division=0))
    best_bias = [0.0, 0.0, 0.0]
    best_f1 = base_f1
    grid = np.linspace(-1.5, 1.5, 31)
    for b_healthy, b_urti in product(grid, grid):
        bias = torch.tensor([0.0, float(b_healthy), float(b_urti)])
        preds = (oof_logits + bias).argmax(1).tolist()
        f1 = float(f1_score(oof_targets, preds, average="macro",
                            labels=list(range(len(LABELS))), zero_division=0))
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            best_bias = [0.0, float(b_healthy), float(b_urti)]
    return best_bias, base_f1, best_f1


def run_ensemble(feature):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    manifest = read_manifest()
    official_train = [r for r in manifest if r["official_split"] == "train"]
    official_test = [r for r in manifest if r["official_split"] == "test"]
    training_ids = {r["patient_id"] for r in official_train}

    train_matrices = read_matrices(official_train, feature)
    test_matrices = read_matrices(official_test, feature)
    mat_by_name = {r["recording_name"]: m for r, m in zip(official_train, train_matrices, strict=True)}

    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in official_train})
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    fold_ckpts = []
    oof_logits = torch.zeros((len(official_train), len(LABELS)))
    idx_by_name = {r["recording_name"]: i for i, r in enumerate(official_train)}

    for fold_idx, (tr_p, va_p) in enumerate(skf.split(patients, [d for _, d in patients]), 1):
        tr_ids = {patients[i][0] for i in tr_p}
        va_ids = {patients[i][0] for i in va_p}
        fit_rows = [r for r in official_train if r["patient_id"] in tr_ids]
        val_rows = [r for r in official_train if r["patient_id"] in va_ids]
        fit_mats = [mat_by_name[r["recording_name"]] for r in fit_rows]
        val_mats = [mat_by_name[r["recording_name"]] for r in val_rows]
        ckpt, val_logits = fit_fold(fold_idx, fit_rows, fit_mats, val_rows, val_mats)
        fold_ckpts.append(ckpt)
        for row, logit in zip(val_rows, val_logits, strict=True):
            oof_logits[idx_by_name[row["recording_name"]]] = logit
        print(f"{feature} fold {fold_idx}/{FOLDS} | best epoch {ckpt['epoch']:2d} | fold val macro-F1 {ckpt['val_macro_f1']:.4f}", flush=True)

    oof_targets = [LABELS.index(r["diagnosis"]) for r in official_train]
    bias, oof_raw_f1, oof_cal_f1 = tune_logit_bias(oof_logits, oof_targets)
    print(f"{feature} OOF macro-F1: raw {oof_raw_f1:.4f} -> calibrated {oof_cal_f1:.4f} (bias={bias})", flush=True)

    # Average logits across the 5 fold models on the official test set
    test_logits = torch.zeros((len(official_test), len(LABELS)))
    for ckpt in fold_ckpts:
        model = RecordingCNN(len(LABELS), arch="v2")
        model.load_state_dict(ckpt["model"])
        test_set = dataset(official_test, test_matrices, ckpt["mean"], ckpt["std"], pad_mode="zero")
        test_logits += predict_logits(model, test_set) / FOLDS

    def build_rows(logits):
        preds = logits.argmax(1).tolist()
        return [
            dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
                 true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
            for r, p in zip(official_test, preds, strict=True)
        ]

    raw_rows = build_rows(test_logits)
    cal_rows = build_rows(test_logits + torch.tensor(bias))

    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = dict(
        feature=feature, arch="v2", pad_mode="zero", labels=list(LABELS),
        folds=fold_ckpts, logit_bias=bias,
        oof_raw_macro_f1=oof_raw_f1, oof_calibrated_macro_f1=oof_cal_f1,
    )
    torch.save(bundle, ENSEMBLE_DIR / f"{feature}_ensemble.pt")

    for suffix, rows in (("_raw", raw_rows), ("", cal_rows)):
        with (ENSEMBLE_DIR / f"{feature}{suffix}_predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "oof": {"raw_macro_f1": oof_raw_f1, "calibrated_macro_f1": oof_cal_f1, "logit_bias": bias},
        "raw_ensemble": {
            "official_test": score(raw_rows),
            "unseen_patients": score([r for r in raw_rows if r["patient_id"] not in training_ids]),
        },
        "calibrated_ensemble": {
            "official_test": score(cal_rows),
            "unseen_patients": score([r for r in cal_rows if r["patient_id"] not in training_ids]),
        },
    }
    (ENSEMBLE_DIR / f"{feature}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{feature} raw ensemble       | official {report['raw_ensemble']['official_test']['macro_f1']:.4f} | unseen {report['raw_ensemble']['unseen_patients']['macro_f1']:.4f}", flush=True)
    print(f"{feature} calibrated ensemble | official {report['calibrated_ensemble']['official_test']['macro_f1']:.4f} | unseen {report['calibrated_ensemble']['unseen_patients']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature", choices=("cqcc", "mfcc"))
    run_ensemble(parser.parse_args().feature)
