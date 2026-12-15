#!/usr/bin/env python3
"""
train.py - train the sign classifier on landmarks.csv and export it for the website.

Input:  prepared/landmarks.csv (from prepare_data.py or record_signs.py build)
Output: model/tfjs/model.json + weights.bin   load with tf.loadLayersModel('model/tfjs/model.json')
        model/tfjs/labels.json                 output index -> sign
        model/tfjs/normalize.js                the landmark normalization the browser must use
        model/sign_model.keras                 Keras copy, for Python use
        model/report.json                      test accuracy, per-sign accuracy, common mix-ups

Setup
-----
    pip install tensorflow numpy

Usage
-----
    python train.py                          # reads prepared/landmarks.csv, writes model/
    python train.py --data prepared/landmarks.csv --out model --epochs 300

What it does
------------
1. Removes duplicate samples (identical landmarks for the same sign). Some
   downloads contain the whole dataset twice, which would put the same image in
   both train and test and make the test score meaningless.
2. Splits by group instead of by image when it can: images named like
   "hand3_a_left_seg_2.jpeg" are grouped by hand (person), recordings by burst.
   So the test score answers "how well does it work on a hand it has never seen".
   Pass --keep-split to use the split column from the CSV instead.
3. Trains a small dense network (63 -> 128 -> 64 -> N signs) with light
   augmentation: small rotations and jitter of the landmarks.
4. Reports test accuracy, then retrains on ALL the data for the exported model
   (more data = better model; use --no-final to export the evaluated model instead).
5. Exports straight to the TensorFlow.js format (no tensorflowjs package needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

NUM_LANDMARKS = 21
FEATURES = [f"{a}{i}" for i in range(NUM_LANDMARKS) for a in ("x", "y", "z")]
HIDDEN = (128, 64)
DROPOUT = 0.3


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def label_sort_key(label: str):
    return (0 if label.isdigit() else 1 if label.isalpha() else 2, label.zfill(4))


def group_of(source: str) -> str:
    """Which person / recording a sample came from, used to keep groups out of the test set."""
    name = Path(source).name
    m = re.search(r"(hand|user|person|subject|signer)[_\-]?(\d+)", name, re.IGNORECASE)
    if m:
        return f"{m.group(1).lower()}{m.group(2)}"
    if re.fullmatch(r"[^/\\]+_\d{10,}", source):  # record_signs.py burst id
        return source
    return source  # unknown: every image is its own group


def load(path: Path):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        sys.exit(f"{path} is empty.")
    missing = [c for c in ["label", "split", "mirrored", "source"] + FEATURES if c not in rows[0]]
    if missing:
        sys.exit(f"{path} is missing columns: {missing[:5]}")

    # Deduplicate: same sign + identical landmarks = same image.
    seen, originals, dupes = set(), [], 0
    for r in rows:
        if r["mirrored"] != "0":
            continue
        key = (r["label"], tuple(r[f] for f in FEATURES))
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        originals.append(r)
    has_mirrored = any(r["mirrored"] != "0" for r in rows)
    return originals, dupes, has_mirrored


def assign_splits(rows, val: float, test: float, seed: int, keep_split: bool):
    if keep_split:
        return [r["split"] for r in rows], "split column from the CSV"
    rng = random.Random(seed)
    groups_by_label = defaultdict(set)
    for r in rows:
        groups_by_label[r["label"]].add(group_of(r["source"]))
    split_of_group = {}
    by_group = min(len(g) for g in groups_by_label.values()) >= 3
    for label, groups in groups_by_label.items():
        groups = sorted(groups)
        rng.shuffle(groups)
        n = len(groups)
        if by_group:
            n_test = max(1, round(n * test))
            n_val = max(1, round(n * val))
        else:
            n_test, n_val = round(n * test), round(n * val)
        for i, g in enumerate(groups):
            split_of_group[(label, g)] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    how = "by group (hand / recording burst)" if by_group else "by image"
    if by_group and all(group_of(r["source"]) == r["source"] for r in rows):
        how = "by image"
    return [split_of_group[(r["label"], group_of(r["source"]))] for r in rows], how


def to_arrays(rows, label_id):
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)
    y = np.array([label_id[r["label"]] for r in rows], dtype=np.int64)
    return X, y


def mirror(X: np.ndarray) -> np.ndarray:
    P = X.reshape(-1, NUM_LANDMARKS, 3).copy()
    P[:, :, 0] *= -1
    return P.reshape(len(X), -1)


def renormalize(P: np.ndarray) -> np.ndarray:
    """Same steps as normalize_landmarks, for a batch of (n, 21, 3) points."""
    P = P - P[:, :1, :]
    scale = np.max(np.linalg.norm(P[:, :, :2], axis=2), axis=1)
    scale[scale == 0] = 1
    return P / scale[:, None, None]


def augment(X: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """Small in-plane rotations, stretch and jitter, then normalize again."""
    out = [X]
    P0 = X.reshape(-1, NUM_LANDMARKS, 3)
    for _ in range(copies):
        n = len(P0)
        ang = rng.uniform(-math.radians(15), math.radians(15), n)
        c, s = np.cos(ang), np.sin(ang)
        P = P0.copy()
        x, y = P[:, :, 0].copy(), P[:, :, 1].copy()
        P[:, :, 0] = c[:, None] * x - s[:, None] * y
        P[:, :, 1] = s[:, None] * x + c[:, None] * y
        P[:, :, 0] *= rng.uniform(0.9, 1.1, n)[:, None]   # slight aspect change (camera / angle)
        P[:, :, :2] += rng.normal(0, 0.015, P[:, :, :2].shape)
        P[:, :, 2] += rng.normal(0, 0.02, P[:, :, 2].shape)
        out.append(renormalize(P).reshape(n, -1).astype(np.float32))
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(n_classes: int, lr: float):
    import keras
    from keras import layers

    model = keras.Sequential([keras.Input(shape=(len(FEATURES),))])
    for i, units in enumerate(HIDDEN):
        model.add(layers.Dense(units, activation="relu", name=f"dense_{i}"))
        model.add(layers.Dropout(DROPOUT, name=f"dropout_{i}"))
    model.add(layers.Dense(n_classes, activation="softmax", name="output"))
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def export_tfjs(model, labels, out_dir: Path) -> None:
    """Write a TensorFlow.js layers model (model.json + weights.bin) by hand.

    Only Dense layers are exported; Dropout does nothing at prediction time.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dense = [l for l in model.layers if l.__class__.__name__ == "Dense"]
    layer_cfgs, manifest, blobs = [], [], []
    for i, layer in enumerate(dense):
        kernel, bias = [w.astype("<f4") for w in layer.get_weights()]
        cfg = {
            "name": layer.name, "trainable": True, "dtype": "float32",
            "units": int(kernel.shape[1]), "activation": layer.get_config()["activation"],
            "use_bias": True,
            "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
            "bias_initializer": {"class_name": "Zeros", "config": {}},
            "kernel_regularizer": None, "bias_regularizer": None, "activity_regularizer": None,
            "kernel_constraint": None, "bias_constraint": None,
        }
        if i == 0:
            cfg["batch_input_shape"] = [None, int(kernel.shape[0])]
        layer_cfgs.append({"class_name": "Dense", "config": cfg})
        manifest += [
            {"name": f"{layer.name}/kernel", "shape": list(kernel.shape), "dtype": "float32"},
            {"name": f"{layer.name}/bias", "shape": list(bias.shape), "dtype": "float32"},
        ]
        blobs += [kernel.tobytes(order="C"), bias.tobytes()]

    (out_dir / "weights.bin").write_bytes(b"".join(blobs))
    model_json = {
        "format": "layers-model",
        "generatedBy": "sign_to_speach train.py",
        "convertedBy": None,
        "modelTopology": {
            "class_name": "Sequential",
            "config": {"name": "sign_classifier", "layers": layer_cfgs},
            "keras_version": "2.15.0",
            "backend": "tensorflow",
        },
        "weightsManifest": [{"paths": ["weights.bin"], "weights": manifest}],
    }
    (out_dir / "model.json").write_text(json.dumps(model_json))
    (out_dir / "labels.json").write_text(json.dumps(labels))
    (out_dir / "normalize.js").write_text(NORMALIZE_JS)


NORMALIZE_JS = """// Turn MediaPipe's 21 hand landmarks into the 63 numbers the model expects.
// Must match normalize_landmarks() in prepare_data.py / record_signs.py.
// landmarks: array of 21 {x, y, z} from HandLandmarker (results.landmarks[0]).
export function normalizeLandmarks(landmarks) {
  const wx = landmarks[0].x, wy = landmarks[0].y, wz = landmarks[0].z;
  const pts = landmarks.map(p => [p.x - wx, p.y - wy, p.z - wz]);
  let scale = 0;
  for (const [x, y] of pts) scale = Math.max(scale, Math.hypot(x, y));
  if (scale === 0) scale = 1;
  return pts.flatMap(([x, y, z]) => [x / scale, y / scale, z / scale]);
}

// Example:
//   const model = await tf.loadLayersModel('model/tfjs/model.json');
//   const labels = await (await fetch('model/tfjs/labels.json')).json();
//   const probs = model.predict(tf.tensor2d([normalizeLandmarks(hand)])).dataSync();
//   const best = probs.indexOf(Math.max(...probs));  // labels[best], confidence probs[best]
"""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train the sign classifier and export it to TensorFlow.js.")
    ap.add_argument("--data", default="data/out/landmarks.csv")
    ap.add_argument("--out", default="model")
    ap.add_argument("--epochs", type=int, default=300, help="max epochs (stops early when val stops improving)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--augment", type=int, default=4, help="augmented copies of each training sample (default 4)")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-split", action="store_true", help="use the CSV's split column as is")
    ap.add_argument("--no-mirror", action="store_true", help="don't add mirrored (other hand) copies")
    ap.add_argument("--no-final", action="store_true", help="export the evaluated model, don't retrain on all data")
    args = ap.parse_args()

    import keras
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rows, dupes, had_mirror = load(Path(args.data))
    labels = sorted({r["label"] for r in rows}, key=label_sort_key)
    label_id = {l: i for i, l in enumerate(labels)}
    print(f"{len(rows)} unique samples, {len(labels)} signs"
          + (f" (removed {dupes} duplicates)" if dupes else ""))

    splits, how = assign_splits(rows, args.val, args.test, args.seed, args.keep_split)
    print(f"Split {how}: " + ", ".join(f"{s} {splits.count(s)}" for s in ("train", "val", "test")))
    X, y = to_arrays(rows, label_id)
    splits = np.array(splits)
    mirror_on = had_mirror and not args.no_mirror

    def prep_train(Xs, ys):
        if mirror_on:
            Xs, ys = np.concatenate([Xs, mirror(Xs)]), np.concatenate([ys, ys])
        Xa = augment(Xs, args.augment, rng)
        ya = np.tile(ys, args.augment + 1)
        return Xa, ya

    def with_mirror(Xs, ys):
        return (np.concatenate([Xs, mirror(Xs)]), np.concatenate([ys, ys])) if mirror_on else (Xs, ys)

    tr, va, te = (splits == s for s in ("train", "val", "test"))
    if not va.any() or not te.any():
        sys.exit("Not enough data for val/test splits.")
    Xtr, ytr = prep_train(X[tr], y[tr])
    Xva, yva = with_mirror(X[va], y[va])
    Xte, yte = with_mirror(X[te], y[te])

    model = build_model(len(labels), args.lr)
    stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=30, restore_best_weights=True)
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs,
                     batch_size=args.batch, callbacks=[stop], verbose=2)
    best_epoch = int(np.argmax(hist.history["val_accuracy"])) + 1

    pred = model.predict(Xte, verbose=0).argmax(1)
    acc = float((pred == yte).mean())
    per_sign = {l: round(float((pred[yte == i] == i).mean()), 3) for i, l in enumerate(labels) if (yte == i).any()}
    mixups = Counter((labels[t], labels[p]) for t, p in zip(yte, pred) if t != p)
    print(f"\nTest accuracy: {acc:.3f}  (best val epoch {best_epoch})")
    weak = sorted(per_sign.items(), key=lambda kv: kv[1])[:6]
    print("Weakest signs: " + ", ".join(f"{l} {a:.2f}" for l, a in weak))
    if mixups:
        print("Most common mix-ups (true -> predicted): "
              + ", ".join(f"{t}->{p} x{n}" for (t, p), n in mixups.most_common(8)))

    final = model
    if not args.no_final:
        print(f"\nRetraining on all {len(X)} samples for {best_epoch} epochs for the exported model...")
        Xall, yall = prep_train(X, y)
        keras.utils.set_random_seed(args.seed)
        final = build_model(len(labels), args.lr)
        final.fit(Xall, yall, epochs=best_epoch, batch_size=args.batch, verbose=0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final.save(out / "sign_model.keras")
    export_tfjs(final, labels, out / "tfjs")
    report = {
        "test_accuracy": round(acc, 4), "split": how, "best_epoch": best_epoch,
        "samples": len(rows), "duplicates_removed": dupes, "labels": labels,
        "per_sign_test_accuracy": per_sign,
        "top_mixups": [{"true": t, "predicted": p, "count": n} for (t, p), n in mixups.most_common(15)],
        "exported_model": "trained on all data" if not args.no_final else "evaluated model",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out / 'tfjs' / 'model.json'} (TensorFlow.js), {out / 'sign_model.keras'}, {out / 'report.json'}")


if __name__ == "__main__":
    main()
