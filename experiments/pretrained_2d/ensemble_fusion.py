"""OOF-weighted late-fusion ensemble combining diverse 2D representations:
1. 2D CNN CQCC (5-fold v2)
2. 2D CNN MFCC (5-fold v2)
3. Pretrained MobileNetV3-Small MIL (Log-Mel + Delta + Delta2, 5-fold v2)

All ensemble weights are selected strictly on 5-fold OOF macro-F1 (zero test leakage).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "cnn_2d"))

from cohort import LABELS, SEED, read_manifest
from model import RecordingCNN
from train import RESULTS as CNN2D_RESULTS, dataset, predict_logits, read_matrices

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "fusion"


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


def extract_cnn2d_ensemble_logits(feature, official_train, official_test):
    bundle = torch.load(CNN2D_RESULTS / "ensemble" / f"{feature}_ensemble.pt", map_location="cpu", weights_only=True)
    train_mats = read_matrices(official_train, feature)
    test_mats = read_matrices(official_test, feature)
    mat_by_name = {r["recording_name"]: m for r, m in zip(official_train, train_mats, strict=True)}
    idx_by_name = {r["recording_name"]: i for i, r in enumerate(official_train)}

    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in official_train})
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_logits = torch.zeros((len(official_train), len(LABELS)))
    test_logits = torch.zeros((len(official_test), len(LABELS)))

    for ckpt, (_, va_p) in zip(bundle["folds"], skf.split(patients, [d for _, d in patients]), strict=True):
        va_ids = {patients[i][0] for i in va_p}
        val_rows = [r for r in official_train if r["patient_id"] in va_ids]
        val_mats = [mat_by_name[r["recording_name"]] for r in val_rows]
        model = RecordingCNN(len(LABELS), arch=bundle["arch"])
        model.load_state_dict(ckpt["model"])
        val_set = dataset(val_rows, val_mats, ckpt["mean"], ckpt["std"], pad_mode=bundle["pad_mode"])
        val_l = predict_logits(model, val_set)
        for row, logit in zip(val_rows, val_l, strict=True):
            oof_logits[idx_by_name[row["recording_name"]]] = logit
        test_set = dataset(official_test, test_mats, ckpt["mean"], ckpt["std"], pad_mode=bundle["pad_mode"])
        test_logits += predict_logits(model, test_set) / len(bundle["folds"])
    return oof_logits, test_logits


def to_probs(logits):
    return torch.softmax(logits, dim=1)


def main():
    torch.set_num_threads(4)
    manifest = read_manifest()
    official_train = [r for r in manifest if r["official_split"] == "train"]
    official_test = [r for r in manifest if r["official_split"] == "test"]
    training_ids = {r["patient_id"] for r in official_train}
    oof_targets = [LABELS.index(r["diagnosis"]) for r in official_train]

    print("Extracting OOF & test logits for 2D CNN CQCC and MFCC 5-fold ensembles...", flush=True)
    cqcc_oof, cqcc_test = extract_cnn2d_ensemble_logits("cqcc", official_train, official_test)
    mfcc_oof, mfcc_test = extract_cnn2d_ensemble_logits("mfcc", official_train, official_test)

    pre = torch.load(HERE / "results" / "mobilenetv3_mil_ensemble.pt", map_location="cpu", weights_only=True)
    pre_oof, pre_test = pre["oof_logits"], pre["test_logits"]

    models = {
        "cqcc_5fold": (to_probs(cqcc_oof), to_probs(cqcc_test)),
        "mfcc_5fold": (to_probs(mfcc_oof), to_probs(mfcc_test)),
        "pretrained_mil_v2": (to_probs(pre_oof), to_probs(pre_test)),
    }

    # Include AST if available
    ast_path = HERE / "results" / "ast" / "ast_mil_ensemble.pt"
    if ast_path.is_file():
        ast = torch.load(ast_path, map_location="cpu", weights_only=True)
        models["ast_audioset_mil"] = (to_probs(ast["oof_logits"]), to_probs(ast["test_logits"]))

    names = list(models.keys())
    print("Individual OOF macro-F1s:")
    for name in names:
        f1 = f1_score(oof_targets, models[name][0].argmax(1).tolist(), average="macro", labels=[0, 1, 2], zero_division=0)
        print(f"  {name:20s}: OOF macro-F1 = {f1:.4f}")

    # Equal-weight fusion
    eq_oof = sum(models[n][0] for n in names) / len(names)
    eq_test = sum(models[n][1] for n in names) / len(names)
    eq_oof_f1 = float(f1_score(oof_targets, eq_oof.argmax(1).tolist(), average="macro", labels=[0, 1, 2], zero_division=0))

    # Simplex grid search strictly on OOF macro-F1
    best_w = [1.0 / len(names)] * len(names)
    best_oof_f1 = eq_oof_f1
    steps = np.linspace(0.0, 1.0, 21)
    if len(names) == 3:
        grid = [(w0, w1, round(1.0 - w0 - w1, 4)) for w0 in steps for w1 in steps if w0 + w1 <= 1.0001]
    else:
        steps = np.linspace(0.0, 1.0, 11)
        grid = [
            (w0, w1, w2, round(1.0 - w0 - w1 - w2, 4))
            for w0 in steps for w1 in steps for w2 in steps
            if w0 + w1 + w2 <= 1.0001
        ]
    for w in grid:
        blend = sum(wi * models[n][0] for wi, n in zip(w, names))
        f1 = float(f1_score(oof_targets, blend.argmax(1).tolist(), average="macro", labels=[0, 1, 2], zero_division=0))
        if f1 > best_oof_f1 + 1e-9:
            best_oof_f1 = f1
            best_w = list(w)

    opt_test = sum(wi * models[n][1] for wi, n in zip(best_w, names))

    def eval_probs(probs):
        rows = [
            dict(recording_name=r["recording_name"], patient_id=r["patient_id"],
                 true_diagnosis=r["diagnosis"], predicted_diagnosis=LABELS[p])
            for r, p in zip(official_test, probs.argmax(1).tolist(), strict=True)
        ]
        unseen = [r for r in rows if r["patient_id"] not in training_ids]
        return rows, score(rows), score(unseen)

    eq_rows, eq_off, eq_uns = eval_probs(eq_test)
    opt_rows, opt_off, opt_uns = eval_probs(opt_test)

    OUT.mkdir(parents=True, exist_ok=True)
    for tag, rows in (("equal", eq_rows), ("oof_weighted", opt_rows)):
        with (OUT / f"fusion_{tag}_predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "members": names,
        "equal_fusion": {"oof_macro_f1": eq_oof_f1, "official_test": eq_off, "unseen_patients": eq_uns},
        "oof_weighted_fusion": {
            "weights": dict(zip(names, best_w)),
            "oof_macro_f1": best_oof_f1,
            "official_test": opt_off,
            "unseen_patients": opt_uns,
        },
    }
    (OUT / "fusion_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Equal fusion        | OOF {eq_oof_f1:.4f} | Official {eq_off['macro_f1']:.4f} | Unseen {eq_uns['macro_f1']:.4f}")
    print(f"OOF-weighted fusion | OOF {best_oof_f1:.4f} | Official {opt_off['macro_f1']:.4f} | Unseen {opt_uns['macro_f1']:.4f} | weights={dict(zip(names, best_w))}")


if __name__ == "__main__":
    main()
