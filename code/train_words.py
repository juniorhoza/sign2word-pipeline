#!/usr/bin/env python3
"""
train_words.py - train the word model on MS-ASL landmark clips and export it for the website.

Input:  msasl_landmarks/index.csv + clips/*.npz   (from msasl_extract.py)
Output: word_model/tfjs/model.json + weights.bin  copy these and labels.json into the
        word_model/tfjs/labels.json               website's public/word-model/
        word_model/word_model.keras               Keras copy, for Python use
        word_model/report.json                    test accuracy (top-1 / top-5), per word, mix-ups

Setup
-----
    pip install tensorflow numpy

Usage
-----
    python train_words.py --data msasl_landmarks
    python train_words.py --data msasl_landmarks --min-clips 8 --epochs 300

How it works
------------
1. Each clip becomes 30 frames of 151 numbers (body + both hands, see word_features.py).
2. A small sequence model reads the 30 frames in order:
       30x151 -> Dense 128 (per frame) -> LSTM 128 -> Dense N words (softmax)
   The LSTM is what lets it learn movement, which the single-frame letter model can't.
3. Training clips are changed a little every epoch so the model doesn't memorise them:
   mirrored (left-handed signers), slightly rotated, sped up or slowed down, cut a bit
   earlier or later (webcam signs rarely start on the exact frame), and some hand
   detections dropped.
4. MS-ASL's own train / val / test split is used. Its test signers are not in the
   training set, so the test score says how it works for a new person.
5. Then it retrains on all clips for the exported model (use --no-final to skip that).
6. Exports straight to TensorFlow.js layers format (no tensorflowjs package needed).

Expect modest accuracy: published results on MS-ASL100 with body and hand points are
around 50-70% top-1 on new signers, and dead YouTube links leave fewer clips per word.
Words with fewer than --min-clips training clips are dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from word_features import FRAME_DIM, SEQ_LEN, frame_features, mirror_raw  # noqa: E402

DENSE_UNITS = 128
LSTM_UNITS = 128


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class Clip:
    __slots__ = ("pose", "hands", "aspect", "fps", "cs", "ce", "label", "split", "word")

    def __init__(self, path: Path, row: dict):
        with np.load(path) as z:
            self.pose = z["pose"]
            self.hands = z["hands"]
            self.aspect = float(z["aspect"])
            self.fps = float(z["fps"])
            self.cs = int(z["core_start"])
            self.ce = int(z["core_end"])
        self.split = row["split"]
        self.word = row["word"]
        self.label = int(row["label"])


def load_clips(data: Path, min_hand: float, min_pose: float) -> list[Clip]:
    rows = list(csv.DictReader(open(data / "index.csv", newline="")))
    if not rows:
        sys.exit(f"{data / 'index.csv'} is empty. Run msasl_extract.py first.")
    clips, dropped = [], 0
    for r in rows:
        if float(r["hand_frac"]) < min_hand or float(r["pose_frac"]) < min_pose or int(r["core_frames"]) < 4:
            dropped += 1
            continue
        clips.append(Clip(data / r["file"], r))
    print(f"{len(clips)} clips loaded, {dropped} dropped (hands or body found in too few frames).")
    return clips


def window(clip: Clip, rng: np.random.Generator | None) -> np.ndarray:
    """Pick SEQ_LEN frame indices covering the sign (randomly widened or narrowed in training)."""
    cs, ce, n = clip.cs, clip.ce, len(clip.pose)
    if rng is not None:
        core = ce - cs
        pad = int(0.35 * clip.fps)
        cs = cs + int(rng.integers(-min(cs, pad), max(1, int(0.12 * core)) + 1))
        ce = ce + int(rng.integers(-max(1, int(0.12 * core)), min(n - ce, pad) + 1))
        cs, ce = max(0, cs), min(n, ce)
        if ce - cs < 4:
            cs, ce = clip.cs, clip.ce
    return np.floor(np.linspace(cs, ce - 1, SEQ_LEN) + 0.5).astype(int)


def rotate(pose, hands, aspect, angle):
    c, s = math.cos(angle), math.sin(angle)

    def rot(a):
        a = a.copy()
        x = (a[..., 0] - 0.5) * aspect
        y = a[..., 1] - 0.5
        a[..., 0] = (c * x - s * y) / aspect + 0.5
        a[..., 1] = s * x + c * y + 0.5
        return a

    return rot(pose), rot(hands)


def make_sample(clip: Clip, rng: np.random.Generator | None) -> np.ndarray:
    idx = window(clip, rng)
    pose, hands = clip.pose[idx], clip.hands[idx]
    if rng is not None:
        if rng.random() < 0.5:
            pose, hands = mirror_raw(pose, hands)
        pose, hands = rotate(pose, hands, clip.aspect, rng.normal(0, math.radians(6)))
        drop = rng.random((SEQ_LEN, 2)) < 0.06
        if drop.any():
            hands = hands.copy()
            hands[drop] = np.nan
    x = np.stack([frame_features(pose[t], hands[t], clip.aspect) for t in range(SEQ_LEN)])
    if rng is not None:
        x = x + rng.normal(0, 0.01, x.shape).astype(np.float32) * (x != 0)
    return x


def fixed_set(clips: list[Clip], label_id: dict[int, int]):
    X = np.stack([make_sample(c, None) for c in clips]) if clips else np.zeros((0, SEQ_LEN, FRAME_DIM), np.float32)
    y = np.array([label_id[c.label] for c in clips], dtype=np.int64)
    return X, y


def make_dataset_class():
    import keras

    class Augmented(keras.utils.PyDataset):
        def __init__(self, clips, label_id, batch, seed):
            super().__init__()
            self.clips, self.label_id, self.batch = clips, label_id, batch
            self.rng = np.random.default_rng(seed)
            self.order = self.rng.permutation(len(clips))

        def __len__(self):
            return math.ceil(len(self.clips) / self.batch)

        def __getitem__(self, i):
            ids = self.order[i * self.batch : (i + 1) * self.batch]
            X = np.stack([make_sample(self.clips[j], self.rng) for j in ids])
            y = np.array([self.label_id[self.clips[j].label] for j in ids], dtype=np.int64)
            return X, y

        def on_epoch_end(self):
            self.order = self.rng.permutation(len(self.clips))

    return Augmented


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(n_classes: int, lr: float):
    import keras

    model = keras.Sequential(
        [
            keras.Input((SEQ_LEN, FRAME_DIM)),
            keras.layers.Dense(DENSE_UNITS, activation="relu", name="frame_dense"),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(LSTM_UNITS, name="lstm"),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(n_classes, activation="softmax", name="words"),
        ],
        name="word_model",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")],
    )
    return model


def export_tfjs(model, labels: list[str], out_dir: Path) -> None:
    """Write a TensorFlow.js layers model (model.json + weights.bin) by hand.

    Dense -> LSTM -> Dense. Dropout does nothing at prediction time, so it is left out.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dense1 = model.get_layer("frame_dense")
    lstm = model.get_layer("lstm")
    dense2 = model.get_layer("words")
    k1, b1 = [w.astype("<f4") for w in dense1.get_weights()]
    lk, lr_, lb = [w.astype("<f4") for w in lstm.get_weights()]
    k2, b2 = [w.astype("<f4") for w in dense2.get_weights()]

    init = {"class_name": "GlorotUniform", "config": {"seed": None}}
    zeros = {"class_name": "Zeros", "config": {}}
    none = {"kernel_regularizer": None, "bias_regularizer": None, "activity_regularizer": None,
            "kernel_constraint": None, "bias_constraint": None}
    layers = [
        {"class_name": "Dense", "config": {
            "name": "frame_dense", "trainable": True, "dtype": "float32",
            "batch_input_shape": [None, SEQ_LEN, FRAME_DIM],
            "units": int(k1.shape[1]), "activation": "relu", "use_bias": True,
            "kernel_initializer": init, "bias_initializer": zeros, **none}},
        {"class_name": "LSTM", "config": {
            "name": "lstm", "trainable": True, "dtype": "float32",
            "units": int(lr_.shape[0]), "activation": "tanh", "recurrent_activation": "sigmoid",
            "use_bias": True, "unit_forget_bias": True, "return_sequences": False,
            "return_state": False, "go_backwards": False, "stateful": False, "unroll": False,
            "dropout": 0.0, "recurrent_dropout": 0.0, "implementation": 2,
            "kernel_initializer": init, "recurrent_initializer": {"class_name": "Orthogonal", "config": {"gain": 1.0, "seed": None}},
            "bias_initializer": zeros, "recurrent_regularizer": None, "recurrent_constraint": None, **none}},
        {"class_name": "Dense", "config": {
            "name": "words", "trainable": True, "dtype": "float32",
            "units": int(k2.shape[1]), "activation": "softmax", "use_bias": True,
            "kernel_initializer": init, "bias_initializer": zeros, **none}},
    ]
    weights = [
        ("frame_dense/kernel", k1), ("frame_dense/bias", b1),
        ("lstm/kernel", lk), ("lstm/recurrent_kernel", lr_), ("lstm/bias", lb),
        ("words/kernel", k2), ("words/bias", b2),
    ]
    (out_dir / "weights.bin").write_bytes(b"".join(w.tobytes(order="C") for _, w in weights))
    model_json = {
        "format": "layers-model",
        "generatedBy": "sign_to_speach train_words.py",
        "convertedBy": None,
        "modelTopology": {
            "class_name": "Sequential",
            "config": {"name": "word_model", "layers": layers},
            "keras_version": "2.15.0",
            "backend": "tensorflow",
        },
        "weightsManifest": [{"paths": ["weights.bin"], "weights": [
            {"name": n, "shape": list(w.shape), "dtype": "float32"} for n, w in weights]}],
    }
    (out_dir / "model.json").write_text(json.dumps(model_json))
    (out_dir / "labels.json").write_text(json.dumps(labels))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train the MS-ASL word model and export it to TensorFlow.js.")
    ap.add_argument("--data", default="msasl_landmarks")
    ap.add_argument("--out", default="word_model")
    ap.add_argument("--epochs", type=int, default=250, help="max epochs (stops early when val stops improving)")
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-clips", type=int, default=5, help="drop words with fewer training clips than this")
    ap.add_argument("--min-hand", type=float, default=0.3, help="drop clips where a hand is seen in fewer frames")
    ap.add_argument("--min-pose", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-final", action="store_true", help="export the evaluated model instead of retraining on all data")
    args = ap.parse_args()

    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    clips = load_clips(data, args.min_hand, args.min_pose)

    train_count = Counter(c.label for c in clips if c.split == "train")
    keep = sorted(l for l, n in train_count.items() if n >= args.min_clips)
    dropped_words = sorted({c.word for c in clips if c.label not in set(keep)})
    if dropped_words:
        print(f"Dropping {len(dropped_words)} words with under {args.min_clips} training clips: {', '.join(dropped_words)}")
    clips = [c for c in clips if c.label in set(keep)]
    word_of = {c.label: c.word for c in clips}
    labels = [word_of[l] for l in keep]
    label_id = {l: i for i, l in enumerate(keep)}
    split = defaultdict(list)
    for c in clips:
        split[c.split].append(c)
    print(f"{len(labels)} words. Clips: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}.")
    if len(labels) < 2 or not split["val"]:
        sys.exit("Not enough data to train. Download more videos or lower --min-clips.")

    Augmented = make_dataset_class()
    Xv, yv = fixed_set(split["val"], label_id)
    Xt, yt = fixed_set(split["test"], label_id)

    model = build_model(len(labels), args.lr)
    model.summary()
    stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True, mode="max")
    lr_drop = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-5)
    hist = model.fit(Augmented(split["train"], label_id, args.batch, args.seed), validation_data=(Xv, yv),
                     epochs=args.epochs, callbacks=[stop, lr_drop], verbose=2)
    best_epoch = int(np.argmax(hist.history["val_accuracy"])) + 1

    report = {"words": len(labels), "clips": {k: len(v) for k, v in split.items()}, "best_epoch": best_epoch,
              "val_accuracy": round(float(max(hist.history["val_accuracy"])), 4)}
    if len(Xt):
        probs = model.predict(Xt, verbose=0)
        pred = probs.argmax(1)
        top5 = np.argsort(-probs, axis=1)[:, :5]
        report["test_accuracy"] = round(float((pred == yt).mean()), 4)
        report["test_top5"] = round(float(np.mean([yt[i] in top5[i] for i in range(len(yt))])), 4)
        per = {}
        for i, w in enumerate(labels):
            m = yt == i
            if m.any():
                per[w] = {"n": int(m.sum()), "acc": round(float((pred[m] == i).mean()), 3)}
        report["per_word_test"] = dict(sorted(per.items(), key=lambda kv: kv[1]["acc"]))
        mix = Counter((labels[a], labels[b]) for a, b in zip(yt, pred) if a != b)
        report["common_mixups"] = [f"{a} -> {b} ({n})" for (a, b), n in mix.most_common(15)]
        print(f"\nTest (new signers): top-1 {report['test_accuracy']:.1%}, top-5 {report['test_top5']:.1%}")

    if not args.no_final:
        print(f"\nRetraining on all {len(clips)} clips for {best_epoch} epochs for the exported model ...")
        keras.utils.set_random_seed(args.seed)
        model = build_model(len(labels), args.lr)
        model.fit(Augmented(clips, label_id, args.batch, args.seed), epochs=best_epoch, verbose=2)
        report["exported"] = "trained on all clips"
    else:
        report["exported"] = "evaluated model"

    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "word_model.keras")
    export_tfjs(model, labels, out / "tfjs")
    # A known input and its output, so the browser copy can be checked against Keras.
    check = (Xt[:2] if len(Xt) else Xv[:2]).astype(np.float32)
    report["check"] = {"input_sum": float(check.sum()), "first_probs": model.predict(check, verbose=0)[0][:5].round(5).tolist()}
    np.save(out / "check_input.npy", check)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out / 'tfjs'} and {out / 'report.json'}.")
    print("Copy word_model/tfjs/{model.json,weights.bin,labels.json} into the website's public/word-model/.")
    del tf


if __name__ == "__main__":
    main()
