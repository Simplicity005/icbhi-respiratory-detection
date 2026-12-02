"""Train the 1D temporal CNN on CQCC or MFCC sequences and select checkpoint by validation macro-F1."""

import argparse
import csv
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from features import CACHE, HERE, LABELS, SEED, read_manifest
from model import RecordingCNN1D, collate, feature_stats, windows

RESULTS = HERE / "results"
BATCH_SIZE = 12
RUNS = ("cqcc", "mfcc")


def run_settings(run, shuffle=False):
    """Return (feature, class_weight_exponent, output_dir)."""
    if run not in RUNS:
        raise ValueError(f"Unknown run: {run}")
    output = RESULTS / "shuffle_control" if shuffle else RESULTS
    # Use square-root class weighting (exponent=0.5) consistently for both CQCC and MFCC
    return run, 0.5, output


def read_matrices(rows, feature):
    matrices = []
    for row in rows:
        with np.load(CACHE / (row["recording_name"] + ".npz")) as data:
            matrices.append(data[feature])
    return matrices


def dataset(rows, matrices, mean, std, shuffle=False, seed=SEED):
    rng = np.random.default_rng(seed) if shuffle else None
    return [
        (*windows(x, mean, std, shuffle_rng=rng), LABELS.index(r["diagnosis"]))
        for r, x in zip(rows, matrices, strict=True)
    ]


def predict(model, examples):
    model.eval()
    predicted = []
    with torch.inference_mode():
        for patches, weights, owner, y in DataLoader(examples, batch_size=BATCH_SIZE, collate_fn=collate):
            predicted.extend(model(patches, weights, owner, len(y)).argmax(1).tolist())
    return predicted


def training_loader(training, train_set, exponent):
    recordings_per_patient = Counter(r["patient_id"] for r in training)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in training})
    weights = [
        1 / (patients_per_label[r["diagnosis"]] ** exponent * recordings_per_patient[r["patient_id"]])
        for r in training
    ]
    sampler = WeightedRandomSampler(weights, len(training), generator=torch.Generator().manual_seed(SEED))
    return DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate)


def train_epoch(model, optimizer, loader):
    model.train()
    total_loss = 0.0
    for patches, window_weights, owner, labels in loader:
        optimizer.zero_grad()
        logits = model(patches, window_weights, owner, len(labels))
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.sampler)


def train(run, shuffle=False):
    feature, exponent, output = run_settings(run, shuffle=shuffle)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)

    rows = read_manifest()
    training = [r for r in rows if r["partition"] == "train"]
    validation = [r for r in rows if r["partition"] == "validation"]

    matrices = read_matrices(training, feature)
    mean, std = feature_stats(matrices)
    train_set = dataset(training, matrices, mean, std, shuffle=shuffle, seed=SEED)
    val_set = dataset(validation, read_matrices(validation, feature), mean, std, shuffle=shuffle, seed=SEED + 1)

    loader = training_loader(training, train_set, exponent)
    model = RecordingCNN1D(len(mean), len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    val_targets = [item[-1] for item in val_set]

    best_f1, best_epoch = -1.0, 0
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{feature}_model.pt"
    tag = f"{feature}{'_shuffled' if shuffle else ''}"

    with (output / f"{feature}_history.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "validation_macro_f1"])
        for epoch in range(1, 26):
            train_loss = train_epoch(model, optimizer, loader)
            score = f1_score(
                val_targets,
                predict(model, val_set),
                average="macro",
                labels=list(range(len(LABELS))),
                zero_division=0,
            )
            writer.writerow([epoch, train_loss, score])
            log.flush()
            print(f"{tag} epoch {epoch:2d} | loss {train_loss:.4f} | validation macro-F1 {score:.4f}", flush=True)
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                state = dict(
                    model=model.state_dict(),
                    mean=mean,
                    std=std,
                    labels=list(LABELS),
                    feature=feature,
                    class_weight_exponent=exponent,
                    shuffled=shuffle,
                    epoch=epoch,
                    validation_macro_f1=float(score),
                )
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(checkpoint)
            if epoch - best_epoch >= 6:
                break

    print(f"Best {tag}: epoch {best_epoch}, validation macro-F1 {best_f1:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle frames within each window (timing control)")
    args = parser.parse_args()
    train(args.run, shuffle=args.shuffle)
