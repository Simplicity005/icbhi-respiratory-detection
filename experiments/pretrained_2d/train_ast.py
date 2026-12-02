"""Extract AudioSet-pretrained AST embeddings (MIT/ast-finetuned-audioset-10-10-0.4593)
and train a 5-fold patient-stratified classifier with Mixup and label smoothing.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from transformers import ASTModel, AutoFeatureExtractor

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cnn_2d.cohort import LABELS, RAW_AUDIO, SEED, read_manifest

HERE = Path(__file__).resolve().parent
AST_CACHE = HERE / "cache" / "ast_16k_10s.npz"
OUT = HERE / "results" / "ast"
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
CROP_SAMPLES = SR * 10
FOLDS = 5
EPOCHS = 40
BATCH_SIZE = 32


def load_centered_10s(path):
    audio, orig_sr = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if orig_sr != SR:
        mono = soxr.resample(mono, orig_sr, SR, quality="HQ")
    mono = mono - mono.mean()
    mono = mono / max(float(np.max(np.abs(mono))), 1e-8)
    if len(mono) > CROP_SAMPLES:
        start = (len(mono) - CROP_SAMPLES) // 2
        mono = mono[start:start + CROP_SAMPLES]
    return mono


def extract_all_embeddings(manifest):
    if AST_CACHE.is_file():
        data = np.load(AST_CACHE)
        return {k: data[k] for k in data.files}

    print(f"Loading AudioSet-pretrained AST ({MODEL_ID})...", flush=True)
    fe = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    ast = ASTModel.from_pretrained(MODEL_ID)
    ast.eval()

    embeddings = {}
    batch_rows, batch_wavs = [], []
    for idx, row in enumerate(manifest, 1):
        batch_rows.append(row["recording_name"])
        batch_wavs.append(load_centered_10s(RAW_AUDIO / row["audio_file"]))
        if len(batch_rows) == 8 or idx == len(manifest):
            inputs = fe(batch_wavs, sampling_rate=SR, return_tensors="pt")
            with torch.inference_mode():
                out = ast(**inputs)
                # Concatenate CLS pooler + mean patch token (1536-dim rich audio representation)
                cls_vec = out.pooler_output
                mean_vec = out.last_hidden_state[:, 2:].mean(dim=1)
                vec = torch.cat((cls_vec, mean_vec), dim=1).numpy().astype("float32")
            for name, v in zip(batch_rows, vec, strict=True):
                embeddings[name] = v
            batch_rows, batch_wavs = [], []
            if idx % 80 == 0 or idx == len(manifest):
                print(f"AST extracted {idx}/{len(manifest)} recordings", flush=True)

    AST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(AST_CACHE, **embeddings)
    return embeddings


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


class ASTHead(nn.Module):
    def __init__(self, in_dim, classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.4),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.3),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.net(x)


def fit_fold(fold_idx, fit_rows, x_fit, val_rows, x_val, exponent=0.4):
    seed = SEED + fold_idx
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mean = x_fit.mean(axis=0, keepdims=True)
    std = np.clip(x_fit.std(axis=0, keepdims=True), 1e-5, None)
    xf = torch.from_numpy(((x_fit - mean) / std).astype("float32"))
    xv = torch.from_numpy(((x_val - mean) / std).astype("float32"))
    yf = torch.tensor([LABELS.index(r["diagnosis"]) for r in fit_rows], dtype=torch.long)
    yv = [LABELS.index(r["diagnosis"]) for r in val_rows]

    recs_per_patient = Counter(r["patient_id"] for r in fit_rows)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in fit_rows})
    weights = [1.0 / (patients_per_label[r["diagnosis"]] ** exponent * recs_per_patient[r["patient_id"]]) for r in fit_rows]
    sampler = WeightedRandomSampler(weights, len(fit_rows), generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(TensorDataset(xf, yf), batch_size=BATCH_SIZE, sampler=sampler)

    model = ASTHead(xf.shape[1], len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_f1, best_epoch, best_state, best_logits = -1.0, 0, None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            xb = xb + torch.randn_like(xb) * 0.05
            if len(yb) > 1 and rng.random() < 0.5:
                lam = float(rng.beta(0.3, 0.3))
                perm = torch.randperm(len(yb))
                logits = model(lam * xb + (1.0 - lam) * xb[perm])
                loss = (
                    lam * nn.functional.cross_entropy(logits, yb, label_smoothing=0.05)
                    + (1.0 - lam) * nn.functional.cross_entropy(logits, yb[perm], label_smoothing=0.05)
                )
            else:
                logits = model(xb)
                loss = nn.functional.cross_entropy(logits, yb, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch >= 8:
            model.eval()
            with torch.inference_mode():
                vl = model(xv)
            f1 = float(f1_score(yv, vl.argmax(1).tolist(), average="macro", labels=[0, 1, 2], zero_division=0))
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_logits = vl.detach().clone()
    print(f"AST fold {fold_idx}/{FOLDS} | best epoch {best_epoch:2d} | fold val macro-F1 {best_f1:.4f}", flush=True)
    return dict(
        fold=fold_idx, epoch=best_epoch, val_macro_f1=best_f1,
        mean=torch.from_numpy(mean.astype("float32")),
        std=torch.from_numpy(std.astype("float32")),
        model=best_state,
    ), best_logits


def main():
    manifest = read_manifest()
    embs = extract_all_embeddings(manifest)

    official_train = [r for r in manifest if r["official_split"] == "train"]
    official_test = [r for r in manifest if r["official_split"] == "test"]
    training_ids = {r["patient_id"] for r in official_train}
    idx_by_name = {r["recording_name"]: i for i, r in enumerate(official_train)}

    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in official_train})
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    fold_ckpts = []
    oof_logits = torch.zeros((len(official_train), len(LABELS)))

    for fold_idx, (tr_p, va_p) in enumerate(skf.split(patients, [d for _, d in patients]), 1):
        tr_ids = {patients[i][0] for i in tr_p}
        va_ids = {patients[i][0] for i in va_p}
        fit_rows = [r for r in official_train if r["patient_id"] in tr_ids]
        val_rows = [r for r in official_train if r["patient_id"] in va_ids]
        x_fit = np.stack([embs[r["recording_name"]] for r in fit_rows])
        x_val = np.stack([embs[r["recording_name"]] for r in val_rows])
        ckpt, val_logits = fit_fold(fold_idx, fit_rows, x_fit, val_rows, x_val)
        fold_ckpts.append(ckpt)
        for row, logit in zip(val_rows, val_logits, strict=True):
            oof_logits[idx_by_name[row["recording_name"]]] = logit

    oof_rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
        for r, p in zip(official_train, oof_logits.argmax(1).tolist(), strict=True)
    ]
    oof_report = score(oof_rows)

    x_test = np.stack([embs[r["recording_name"]] for r in official_test])
    test_logits = torch.zeros((len(official_test), len(LABELS)))
    for ckpt in fold_ckpts:
        model = ASTHead(x_test.shape[1], len(LABELS))
        model.load_state_dict(ckpt["model"])
        model.eval()
        xt = torch.from_numpy(((x_test - ckpt["mean"].numpy()) / ckpt["std"].numpy()).astype("float32"))
        with torch.inference_mode():
            test_logits += model(xt) / FOLDS

    test_rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
        for r, p in zip(official_test, test_logits.argmax(1).tolist(), strict=True)
    ]
    unseen_rows = [r for r in test_rows if r["patient_id"] not in training_ids]

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(labels=list(LABELS), folds=fold_ckpts, oof_logits=oof_logits, test_logits=test_logits),
               OUT / "ast_mil_ensemble.pt")
    with (OUT / "ast_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=test_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(test_rows)

    report = {
        "architecture": f"AudioSet-Pretrained AST ({MODEL_ID}) + 5-fold MLP/Mixup",
        "folds": [{"fold": c["fold"], "epoch": c["epoch"], "val_macro_f1": c["val_macro_f1"]} for c in fold_ckpts],
        "oof": oof_report,
        "official_test": score(test_rows),
        "unseen_patients": score(unseen_rows),
    }
    (OUT / "ast_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"AST 5-fold OOF: {oof_report['macro_f1']:.4f} | Official: {report['official_test']['macro_f1']:.4f} | "
          f"Unseen: {report['unseen_patients']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
