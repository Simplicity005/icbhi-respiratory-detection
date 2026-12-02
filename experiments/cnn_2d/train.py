"""Train one feature representation and select a checkpoint by validation macro-F1."""

import argparse
import csv
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from cohort import HERE, LABELS, SEED, read_manifest
from features import CACHE
from model import (
    AugmentedRecordingDataset,
    RecordingCNN,
    collate,
    feature_stats,
    windows,
)

RESULTS = HERE / "results"
BATCH_SIZE = 12
RUNS = (
    "cqcc", "cqcc_equal", "mfcc", "mfcc_equal", "mfcc_kauh",
    "cqcc_v2", "mfcc_v2",
    "cqcc_cmn", "mfcc_cmn", "mfcc_kauh_cmn",
)


def run_settings(run):
    """Return the feature, class-weight exponent, and artifact directory."""
    if run == "cqcc_equal":
        return "cqcc", 1.0, RESULTS / "cqcc_equal"
    if run == "cqcc":
        return "cqcc", 0.5, RESULTS
    if run == "mfcc_equal":
        return "mfcc", 1.0, RESULTS / "mfcc_equal"
    if run == "mfcc":
        return "mfcc", 0.5, RESULTS
    if run == "mfcc_kauh":
        return "mfcc", 0.5, RESULTS / "mfcc_kauh"
    if run == "cqcc_v2":
        return "cqcc", 0.5, RESULTS / "v2"
    if run == "mfcc_v2":
        return "mfcc", 0.5, RESULTS / "v2"
    if run == "cqcc_cmn":
        return "cqcc", 0.5, RESULTS / "cmn"
    if run == "mfcc_cmn":
        return "mfcc", 0.5, RESULTS / "cmn"
    if run == "mfcc_kauh_cmn":
        return "mfcc", 0.5, RESULTS / "mfcc_kauh_cmn"
    raise ValueError(f"Unknown run: {run}")


def run_options(run):
    """Return architecture, normalization, padding, and regularization options for a run."""
    if run.endswith("_v2"):
        return dict(arch="v2", cmn=False, drop_c0=False, pad_mode="zero",
                    augment=True, label_smoothing=0.05, cosine_lr=True)
    if run.endswith("_cmn"):
        return dict(arch="v2", cmn=True, drop_c0=False, pad_mode="zero",
                    augment=True, label_smoothing=0.05, cosine_lr=True)
    return dict(arch="v1", cmn=False, drop_c0=False, pad_mode="edge",
                augment=False, label_smoothing=0.0, cosine_lr=False)


def read_matrices(rows, feature):
    matrices = []
    for row in rows:
        cache = CACHE / "external" if row.get("source") in ("KAUH", "BRACETS") else CACHE
        with np.load(cache / (row["recording_name"] + ".npz")) as data:
            matrices.append(data[feature])
    return matrices


def dataset(rows, matrices, mean, std, *, cmn=False, drop_c0=False, pad_mode="edge"):
    return [
        (*windows(x, mean, std, cmn=cmn, drop_c0=drop_c0, pad_mode=pad_mode), LABELS.index(r["diagnosis"]))
        for r, x in zip(rows, matrices, strict=True)
    ]


def predict_logits(model, examples):
    model.eval()
    all_logits = []
    with torch.inference_mode():
        for patches, weights, owner, y in DataLoader(examples, batch_size=BATCH_SIZE, collate_fn=collate):
            all_logits.append(model(patches, weights, owner, len(y)))
    return torch.cat(all_logits, dim=0)


def predict(model, examples):
    return predict_logits(model, examples).argmax(1).tolist()


def training_loader(training, train_set, exponent, collate_fn=collate, seed=SEED):
    # Divide each patient's weight across their recordings. The exponent controls class balance.
    recordings_per_patient = Counter(r["patient_id"] for r in training)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in training})
    weights = [1 / (patients_per_label[r["diagnosis"]] ** exponent * recordings_per_patient[r["patient_id"]])
               for r in training]
    sampler = WeightedRandomSampler(weights, len(training), generator=torch.Generator().manual_seed(seed))
    return DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate_fn)


def train_epoch(model, optimizer, loader, auxiliary_loss=None, *, label_smoothing=0.0):
    model.train()
    total_loss = 0
    for batch in loader:
        patches, window_weights, owner, labels = batch[:4]
        optimizer.zero_grad()
        logits = model(patches, window_weights, owner, len(labels))
        loss = nn.functional.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        if auxiliary_loss is not None:
            loss = loss + auxiliary_loss(model, batch[4])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.sampler)


def train(run):
    feature, exponent, output = run_settings(run)
    opts = run_options(run)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if run in ("mfcc_kauh", "mfcc_kauh_cmn"):
        from external_data import combined_rows
        rows = combined_rows()
    else:
        rows = read_manifest()
    training = [r for r in rows if r["partition"] == "train"]
    validation = [r for r in rows if r["partition"] == "validation"]
    matrices = read_matrices(training, feature)
    mean, std = feature_stats(matrices, cmn=opts["cmn"], drop_c0=opts["drop_c0"])
    if opts["augment"]:
        train_labels = [LABELS.index(r["diagnosis"]) for r in training]
        train_set = AugmentedRecordingDataset(
            matrices, train_labels, mean, std,
            cmn=opts["cmn"], drop_c0=opts["drop_c0"], pad_mode=opts["pad_mode"], seed=SEED,
        )
    else:
        train_set = dataset(training, matrices, mean, std,
                            cmn=opts["cmn"], drop_c0=opts["drop_c0"], pad_mode=opts["pad_mode"])
    val_set = dataset(validation, read_matrices(validation, feature), mean, std,
                      cmn=opts["cmn"], drop_c0=opts["drop_c0"], pad_mode=opts["pad_mode"])
    loader = training_loader(training, train_set, exponent)
    model = RecordingCNN(len(LABELS), arch=opts["arch"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-5) if opts["cosine_lr"] else None
    val_targets = [item[-1] for item in val_set]
    best_f1, best_epoch = -1, 0
    patience = 10 if opts["augment"] else 6
    min_epoch = 6 if opts["augment"] else 1
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{feature}_model.pt"
    with (output / f"{feature}_history.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "validation_macro_f1"])
        for epoch in range(1, 26):
            train_loss = train_epoch(model, optimizer, loader, label_smoothing=opts["label_smoothing"])
            if scheduler is not None:
                scheduler.step()
            score = f1_score(val_targets, predict(model, val_set), average="macro",
                             labels=list(range(len(LABELS))), zero_division=0)
            writer.writerow([epoch, train_loss, score])
            log.flush()
            print(f"{run} epoch {epoch:2d} | loss {train_loss:.4f} | validation macro-F1 {score:.4f}", flush=True)
            if epoch >= min_epoch and score > best_f1:
                best_f1, best_epoch = score, epoch
                state = dict(model=model.state_dict(), mean=mean, std=std, labels=list(LABELS),
                             feature=feature, class_weight_exponent=exponent,
                             arch=opts["arch"], cmn=opts["cmn"], drop_c0=opts["drop_c0"],
                             pad_mode=opts["pad_mode"],
                             epoch=epoch, validation_macro_f1=float(score))
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(checkpoint)
            if epoch >= min_epoch and epoch - best_epoch >= patience:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    train(parser.parse_args().run)
