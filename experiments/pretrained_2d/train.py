"""Train and evaluate a 5-fold Pretrained MobileNetV3-Small + Gated Attention MIL ensemble."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cnn_2d.cohort import LABELS, SEED, read_manifest
from experiments.pretrained_2d.model import (
    AugmentedSpecDataset,
    PretrainedMIL2D,
    channel_stats,
    collate,
    to_3ch_spectrogram,
    windows_3ch,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOGMEL_CACHE = REPO / "experiments" / "cnn_2d" / "cache" / "logmel"
FOLDS = 5
EPOCHS = 11
MIN_EPOCH = 4
BATCH_SIZE = 12


def score(rows):
    actual = [r["true_diagnosis"] for r in rows]
    predictions = [r["predicted_diagnosis"] for r in rows]
    recalls = recall_score(actual, predictions, labels=LABELS, average=None, zero_division=0)
    return {
        "recordings": len(rows),
        "patients": len({r["patient_id"] for r in rows}),
        "macro_f1": float(f1_score(actual, predictions, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(actual) == np.asarray(predictions))),
        "classes": {
            label: {
                "recall": float(recalls[index]),
                "recordings": actual.count(label),
                "patients": len({r["patient_id"] for r in rows if r["true_diagnosis"] == label}),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix_true_by_predicted": confusion_matrix(actual, predictions, labels=LABELS).tolist(),
    }


def make_eval_dataset(rows, specs, mean, std):
    return [(*windows_3ch(s, mean, std), LABELS.index(r["diagnosis"])) for r, s in zip(rows, specs, strict=True)]


def predict_logits(model, examples):
    model.eval()
    logits = []
    with torch.inference_mode():
        for patches, weights, owner, y in DataLoader(examples, batch_size=BATCH_SIZE, collate_fn=collate):
            logits.append(model(patches, weights, owner, len(y)))
    return torch.cat(logits, dim=0)


def training_loader(rows, train_set, seed, exponent=0.35):
    recs_per_patient = Counter(r["patient_id"] for r in rows)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in rows})
    weights = [1.0 / (patients_per_label[r["diagnosis"]] ** exponent * recs_per_patient[r["patient_id"]]) for r in rows]
    sampler = WeightedRandomSampler(weights, len(rows), generator=torch.Generator().manual_seed(seed))
    return DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate)


def fit_fold(fold_idx, fit_rows, fit_specs, val_rows, val_specs):
    seed = SEED + fold_idx
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = channel_stats(fit_specs)
    fit_labels = [LABELS.index(r["diagnosis"]) for r in fit_rows]
    train_set = AugmentedSpecDataset(fit_specs, fit_labels, mean, std, seed=seed)
    val_set = make_eval_dataset(val_rows, val_specs, mean, std)
    loader = training_loader(fit_rows, train_set, seed, exponent=0.35)

    model = PretrainedMIL2D(len(LABELS), pretrained=True, freeze_stages=4, preserve_freq=True)
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("features.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.") and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 3e-4},
        {"params": head_params, "lr": 1e-3},
    ], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    val_targets = [item[-1] for item in val_set]

    best_f1, best_epoch, best_state, best_logits = -1.0, 0, None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for patches, weights, owner, labels in loader:
            optimizer.zero_grad()
            emb = model.pooled_embedding(patches, weights, owner, len(labels))
            if len(labels) > 1 and rng.random() < 0.5:
                lam = float(rng.beta(0.3, 0.3))
                perm = torch.randperm(len(labels))
                mixed_emb = lam * emb + (1.0 - lam) * emb[perm]
                logits = model.classifier(mixed_emb)
                loss = (
                    lam * nn.functional.cross_entropy(logits, labels, label_smoothing=0.05)
                    + (1.0 - lam) * nn.functional.cross_entropy(logits, labels[perm], label_smoothing=0.05)
                )
            else:
                logits = model.classifier(emb)
                loss = nn.functional.cross_entropy(logits, labels, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch >= MIN_EPOCH:
            val_logits = predict_logits(model, val_set)
            f1 = float(f1_score(val_targets, val_logits.argmax(1).tolist(), average="macro",
                                labels=list(range(len(LABELS))), zero_division=0))
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_logits = val_logits.detach().clone()
    print(f"fold {fold_idx}/{FOLDS} | best epoch {best_epoch:2d} | fold val macro-F1 {best_f1:.4f}", flush=True)
    return dict(fold=fold_idx, epoch=best_epoch, val_macro_f1=best_f1, mean=mean, std=std, model=best_state), best_logits


def main():
    torch.set_num_threads(4)
    manifest = read_manifest()
    if not LOGMEL_CACHE.is_dir():
        raise FileNotFoundError(f"Log-mel cache missing at {LOGMEL_CACHE}. Run experiments/cnn_2d/logmel_ablation.py first.")
    print("Building 3-channel (Log-Mel, Delta, Delta2) spectrograms...", flush=True)
    specs_by_name = {
        r["recording_name"]: to_3ch_spectrogram(np.load(LOGMEL_CACHE / f"{r['recording_name']}.npy"))
        for r in manifest
    }

    official_train = [r for r in manifest if r["official_split"] == "train"]
    official_test = [r for r in manifest if r["official_split"] == "test"]
    training_ids = {r["patient_id"] for r in official_train}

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
        ckpt, val_logits = fit_fold(
            fold_idx,
            fit_rows, [specs_by_name[r["recording_name"]] for r in fit_rows],
            val_rows, [specs_by_name[r["recording_name"]] for r in val_rows],
        )
        fold_ckpts.append(ckpt)
        for row, logit in zip(val_rows, val_logits, strict=True):
            oof_logits[idx_by_name[row["recording_name"]]] = logit

    oof_rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
        for r, p in zip(official_train, oof_logits.argmax(1).tolist(), strict=True)
    ]
    oof_report = score(oof_rows)
    print(f"5-fold OOF macro-F1: {oof_report['macro_f1']:.4f}", flush=True)

    test_specs = [specs_by_name[r["recording_name"]] for r in official_test]
    test_logits = torch.zeros((len(official_test), len(LABELS)))
    for ckpt in fold_ckpts:
        model = PretrainedMIL2D(len(LABELS), pretrained=False, freeze_stages=4)
        model.load_state_dict(ckpt["model"])
        test_set = make_eval_dataset(official_test, test_specs, ckpt["mean"], ckpt["std"])
        test_logits += predict_logits(model, test_set) / FOLDS

    test_rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
        for r, p in zip(official_test, test_logits.argmax(1).tolist(), strict=True)
    ]
    unseen_rows = [r for r in test_rows if r["patient_id"] not in training_ids]

    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(labels=list(LABELS), preserve_freq=True, folds=fold_ckpts,
                    oof_logits=oof_logits, test_logits=test_logits),
               RESULTS / "mobilenetv3_mil_ensemble.pt")
    with (RESULTS / "logmel_delta_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=test_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(test_rows)

    report = {
        "architecture": "MobileNetV3-Small (ImageNet pretrained) + Gated Attention MIL",
        "representation": "3-channel (40-band Log-Mel, Delta, Delta2)",
        "folds": [{"fold": c["fold"], "epoch": c["epoch"], "val_macro_f1": c["val_macro_f1"]} for c in fold_ckpts],
        "oof": oof_report,
        "official_test": score(test_rows),
        "unseen_patients": score(unseen_rows),
    }
    (RESULTS / "logmel_delta_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Official test macro-F1: {report['official_test']['macro_f1']:.4f} | "
          f"Unseen: {report['unseen_patients']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
