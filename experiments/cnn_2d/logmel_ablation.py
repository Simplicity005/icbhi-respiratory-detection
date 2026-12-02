"""Pre-DCT 40-band log-mel spectrogram ablation for the 2D CNN.

Uses the exact same audio preprocessing, STFT, and 40 Slaney mel bands as features.py,
stopping before the DCT so that vertical neighbors remain adjacent frequency bands.
"""

import csv
import json
import os
import tempfile

import librosa
import numpy as np
import torch
from sklearn.metrics import f1_score

from cohort import LABELS, RAW_AUDIO, SEED, read_manifest
from evaluate import score
from features import BINS_PER_OCTAVE, CACHE, CQT_BINS, FMIN, HOP, RATE, normalized_audio
from model import AugmentedRecordingDataset, RecordingCNN, feature_stats
from train import RESULTS, dataset, predict, train_epoch, training_loader

LOGMEL_CACHE = CACHE / "logmel"
LOGMEL_RESULTS = RESULTS / "logmel"
FMAX = float(librosa.cqt_frequencies(CQT_BINS, fmin=FMIN, bins_per_octave=BINS_PER_OCTAVE)[-1])


def extract_logmel(path):
    mono = normalized_audio(path)
    mel = librosa.feature.melspectrogram(
        y=mono, sr=RATE, n_fft=256, hop_length=HOP, n_mels=40, fmin=FMIN, fmax=FMAX,
    )
    return np.log(np.maximum(mel, 1e-10)).astype("float32")


def ensure_cache(manifest):
    LOGMEL_CACHE.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for idx, row in enumerate(manifest, 1):
        target = LOGMEL_CACHE / f"{row['recording_name']}.npy"
        if target.is_file():
            continue
        mat = extract_logmel(RAW_AUDIO / row["audio_file"])
        with tempfile.NamedTemporaryFile(dir=LOGMEL_CACHE, suffix=".npy", delete=False) as tmp:
            tmp_path = tmp.name
        np.save(tmp_path, mat)
        os.replace(tmp_path, target)
        extracted += 1
        if idx % 200 == 0 or idx == len(manifest):
            print(f"Log-mel cache: {idx}/{len(manifest)} ({extracted} newly extracted)", flush=True)


def load_logmel(rows):
    return [np.load(LOGMEL_CACHE / f"{r['recording_name']}.npy") for r in rows]


def run_variant(name, arch, augment, manifest):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)

    training = [r for r in manifest if r["partition"] == "train"]
    validation = [r for r in manifest if r["partition"] == "validation"]
    test = [r for r in manifest if r["official_split"] == "test"]
    training_ids = {r["patient_id"] for r in manifest if r["official_split"] == "train"}

    train_mats = load_logmel(training)
    val_mats = load_logmel(validation)
    test_mats = load_logmel(test)
    mean, std = feature_stats(train_mats)
    pad_mode = "zero" if augment else "edge"

    if augment:
        train_labels = [LABELS.index(r["diagnosis"]) for r in training]
        train_set = AugmentedRecordingDataset(
            train_mats, train_labels, mean, std, pad_mode=pad_mode, seed=SEED,
        )
    else:
        train_set = dataset(training, train_mats, mean, std, pad_mode=pad_mode)
    val_set = dataset(validation, val_mats, mean, std, pad_mode=pad_mode)
    test_set = dataset(test, test_mats, mean, std, pad_mode=pad_mode)

    loader = training_loader(training, train_set, 0.5)
    model = RecordingCNN(len(LABELS), arch=arch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-5) if augment else None
    val_targets = [item[-1] for item in val_set]

    out = LOGMEL_RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "logmel_model.pt"
    best_f1, best_epoch = -1.0, 0
    min_epoch = 6 if augment else 1
    patience = 10 if augment else 6

    with (out / "logmel_history.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "validation_macro_f1"])
        for epoch in range(1, 26):
            loss = train_epoch(model, optimizer, loader, label_smoothing=0.05 if augment else 0.0)
            if scheduler is not None:
                scheduler.step()
            f1 = f1_score(val_targets, predict(model, val_set), average="macro",
                          labels=list(range(len(LABELS))), zero_division=0)
            writer.writerow([epoch, loss, f1])
            log.flush()
            print(f"logmel_{name} epoch {epoch:2d} | loss {loss:.4f} | val macro-F1 {f1:.4f}", flush=True)
            if epoch >= min_epoch and f1 > best_f1:
                best_f1, best_epoch = float(f1), epoch
                state = dict(model=model.state_dict(), mean=mean, std=std, labels=list(LABELS),
                             feature="logmel", arch=arch, pad_mode=pad_mode,
                             epoch=epoch, validation_macro_f1=best_f1)
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(checkpoint)
            if epoch >= min_epoch and epoch - best_epoch >= patience:
                break

    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    preds = predict(model, test_set)
    rows = [
        dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
             true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
        for r, p in zip(test, preds, strict=True)
    ]
    with (out / "logmel_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    unseen = [r for r in rows if r["patient_id"] not in training_ids]
    report = {"official_test": score(rows), "unseen_patients": score(unseen)}
    (out / "logmel_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"logmel_{name} official_test: macro-F1 {report['official_test']['macro_f1']:.4f} | "
          f"unseen: {report['unseen_patients']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    manifest = read_manifest()
    ensure_cache(manifest)
    run_variant("v1", arch="v1", augment=False, manifest=manifest)
    run_variant("v2", arch="v2", augment=True, manifest=manifest)
