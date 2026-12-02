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
from model import RecordingCNN, collate, feature_stats, windows

RESULTS = HERE / "results"
BATCH_SIZE = 12
RUNS = ("cqcc", "cqcc_equal", "mfcc", "mfcc_equal", "mfcc_kauh")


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
    raise ValueError(f"Unknown run: {run}")


def read_matrices(rows, feature):
    matrices = []
    for row in rows:
        cache = CACHE / "external" if row.get("source") in ("KAUH", "BRACETS") else CACHE
        with np.load(cache / (row["recording_name"] + ".npz")) as data:
            matrices.append(data[feature])
    return matrices


def dataset(rows, matrices, mean, std):
    return [(*windows(x, mean, std), LABELS.index(r["diagnosis"])) for r, x in zip(rows, matrices, strict=True)]


def predict(model, examples):
    model.eval()
    predicted = []
    with torch.inference_mode():
        for patches, weights, owner, y in DataLoader(examples, batch_size=BATCH_SIZE, collate_fn=collate):
            predicted.extend(model(patches, weights, owner, len(y)).argmax(1).tolist())
    return predicted


def training_loader(training, train_set, exponent, collate_fn=collate):
    # Divide each patient's weight across their recordings. The exponent controls class balance.
    recordings_per_patient = Counter(r["patient_id"] for r in training)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in training})
    weights = [1 / (patients_per_label[r["diagnosis"]] ** exponent * recordings_per_patient[r["patient_id"]])
               for r in training]
    sampler = WeightedRandomSampler(weights, len(training), generator=torch.Generator().manual_seed(SEED))
    return DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate_fn)


def train_epoch(model, optimizer, loader, auxiliary_loss=None):
    model.train()
    total_loss = 0
    for batch in loader:
        patches, window_weights, owner, labels = batch[:4]
        optimizer.zero_grad()
        logits = model(patches, window_weights, owner, len(labels))
        loss = nn.functional.cross_entropy(logits, labels)
        if auxiliary_loss is not None:
            loss = loss + auxiliary_loss(model, batch[4])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.sampler)


def train(run):
    feature, exponent, output = run_settings(run)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if run == "mfcc_kauh":
        from external_data import combined_rows
        rows = combined_rows()
    else:
        rows = read_manifest()
    training = [r for r in rows if r["partition"] == "train"]
    validation = [r for r in rows if r["partition"] == "validation"]
    matrices = read_matrices(training, feature)
    mean, std = feature_stats(matrices)
    train_set = dataset(training, matrices, mean, std)
    val_set = dataset(validation, read_matrices(validation, feature), mean, std)
    loader = training_loader(training, train_set, exponent)
    model = RecordingCNN(len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    val_targets = [item[-1] for item in val_set]
    best_f1, best_epoch = -1, 0
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{feature}_model.pt"
    with (output / f"{feature}_history.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "validation_macro_f1"])
        for epoch in range(1, 26):
            train_loss = train_epoch(model, optimizer, loader)
            score = f1_score(val_targets, predict(model, val_set), average="macro",
                             labels=list(range(len(LABELS))), zero_division=0)
            writer.writerow([epoch, train_loss, score])
            log.flush()
            print(f"{feature} epoch {epoch:2d} | validation macro-F1 {score:.4f}", flush=True)
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                state = dict(model=model.state_dict(), mean=mean, std=std, labels=list(LABELS),
                             feature=feature, class_weight_exponent=exponent,
                             epoch=epoch, validation_macro_f1=float(score))
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(checkpoint)
            if epoch - best_epoch >= 6:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    train(parser.parse_args().run)
