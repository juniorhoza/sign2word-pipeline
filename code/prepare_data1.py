#!/usr/bin/env python3
"""
prepare_data.py - turn the ASL hand sign image dataset into hand-landmark features.

Dataset: https://www.kaggle.com/datasets/jeyasrisenthil/hand-signs-asl-hand-sign-data
         (letters A-Z and digits 0-9, one folder per sign)

What it does
------------
1. Walks the dataset folder. Each image's class is the name of the folder it sits in
   (e.g. .../A/img_001.jpg -> "A", .../7/xyz.png -> "7"). Extra levels such as
   train/ or test/ folders are fine: only the image's direct parent folder counts.
2. Runs MediaPipe Hand Landmarker on every image to get the 21 hand landmarks.
   If no hand is found, it retries with a white or black border, lower confidence,
   boosted contrast, a bigger size and a mirrored copy (tightly cropped or dim
   hand photos often need this).
3. Normalizes the landmarks so they don't depend on where the hand is in the frame
   or how big it is (see normalize_landmarks below). The website must apply the
   SAME normalization to the live webcam landmarks before calling the model.
4. Optionally adds a mirrored copy of each sample, so the model works for
   left and right hands.
5. Splits the samples into train / val / test (stratified per class) and writes:

     <out>/landmarks.csv   one row per sample: label, label_id, split, mirrored,
                           source path, then 63 features x0,y0,z0 ... x20,y20,z20
     <out>/labels.json     label list in id order (the model's output order)
     <out>/skipped.csv     images where no hand was found or that failed to load
     <out>/skipped_preview.jpg  thumbnails of skipped images, to see why they failed
     <out>/summary.json    counts per class and split, and which retry found each hand

Setup
-----
    pip install mediapipe opencv-python numpy
    # download the dataset from Kaggle and unzip it, e.g. into ./asl_data

Usage
-----
    python prepare_data.py --data ./asl_data --out ./prepared
    python prepare_data.py --data ./asl_data --out ./prepared --workers 4 --no-mirror

The MediaPipe model file (hand_landmarker.task, ~7.5 MB) is downloaded
automatically on first run if it is not next to the script or given with --model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil

import requests

# Keep MediaPipe / TensorFlow Lite start-up logging out of the progress output.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import random
import sys
import urllib.request
from collections import Counter, defaultdict
import multiprocessing
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_LANDMARKS = 21
FEATURE_NAMES = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]


# --------------------------------------------------------------------------- #
# Normalization (port this exact function to JavaScript for the website)
# --------------------------------------------------------------------------- #
def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """points: (21, 3) array of MediaPipe landmarks (x, y in 0..1 of the image, z relative depth).

    1. Move the wrist (landmark 0) to the origin.
    2. Divide by the largest wrist-to-landmark distance in x/y, so hand size doesn't matter.
    Returns a flat array of 63 floats: x0, y0, z0, x1, y1, z1, ...
    """
    pts = points.astype(np.float32).copy()
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts /= scale
    return pts.reshape(-1)


def mirror_features(features: np.ndarray) -> np.ndarray:
    """Mirror a normalized sample left<->right (flip the x coordinates)."""
    pts = features.reshape(NUM_LANDMARKS, 3).copy()
    pts[:, 0] *= -1
    return pts.reshape(-1)


# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #
def clean_label(folder_name: str) -> str:
    """'a' -> 'A', 'Sign_7' stays as is, '  B ' -> 'B'."""
    name = folder_name.strip()
    return name.upper() if len(name) == 1 else name


def find_images(data_dir: Path, ignore: set[str]) -> list[tuple[Path, str]]:
    items = []
    for root, dirs, files in os.walk(data_dir):
        dirs.sort()
        root_path = Path(root)
        if root_path == data_dir:
            continue  # images directly in the top folder have no class folder
        label = clean_label(root_path.name)
        if label.lower() in ignore:
            continue
        for f in sorted(files):
            if Path(f).suffix.lower() in IMAGE_EXTS:
                items.append((root_path / f, label))
    return items


# --------------------------------------------------------------------------- #
# Landmark extraction (runs in worker processes)
# --------------------------------------------------------------------------- #
_landmarker = None        # normal confidence, used for the first try
_landmarker_low = None    # low confidence, used only for retries


def _init_worker(model_path: str, min_conf: float, retry_conf: float = 0.1) -> None:
    global _landmarker, _landmarker_low
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    def make(conf):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
        )
        return vision.HandLandmarker.create_from_options(options)

    _landmarker = make(min_conf)
    _landmarker_low = make(min(retry_conf, min_conf))
    globals()["_mp"] = mp


def _detect(rgb: np.ndarray, landmarker=None):
    mp = globals()["_mp"]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = (landmarker or _landmarker).detect(image)
    if not result.hand_landmarks:
        return None
    lm = result.hand_landmarks[0]
    return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)


def _pad(rgb: np.ndarray, frac: float, color=(255, 255, 255)) -> np.ndarray:
    pad = int(max(rgb.shape[:2]) * frac)
    return cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=color)


def _clahe(rgb: np.ndarray) -> np.ndarray:
    """Boost local contrast (helps with dark, washed-out or low-contrast photos)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _resize_min(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if min(h, w) >= size:
        return rgb
    f = size / min(h, w)
    return cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_CUBIC)


def _try_all(rgb: np.ndarray):
    """Try several versions of the image until MediaPipe finds a hand.

    Returns (points, attempt_name) or (None, ""). Landmark x/y are relative to the
    tried image, which is fine because they get normalized afterwards (padding and
    scaling don't change the hand's shape). Flipped tries are flipped back.
    """
    base = _resize_min(rgb, 256)
    attempts = [
        ("plain", base, _landmarker, False),
        ("padded", _pad(base, 0.25), _landmarker, False),
        ("padded_low_conf", _pad(base, 0.25), _landmarker_low, False),
        ("padded_more_low_conf", _pad(base, 0.6), _landmarker_low, False),
        ("black_pad_low_conf", _pad(base, 0.25, (0, 0, 0)), _landmarker_low, False),
        ("contrast_low_conf", _pad(_clahe(base), 0.25), _landmarker_low, False),
        ("bigger_low_conf", _pad(_resize_min(rgb, 512), 0.25), _landmarker_low, False),
        ("flipped_low_conf", _pad(cv2.flip(base, 1), 0.25), _landmarker_low, True),
    ]
    for name, img, lm, flipped in attempts:
        points = _detect(img, lm)
        if points is not None:
            if flipped:
                points[:, 0] = 1.0 - points[:, 0]
            return points, name
    return None, ""


def extract_one(item: tuple[str, str]):
    """Returns (path, label, features or None, reason or attempt name)."""
    path, label = item
    bgr = cv2.imread(path)
    if bgr is None:
        return path, label, None, "could not read image"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    points, how = _try_all(rgb)
    if points is None:
        return path, label, None, "no hand detected"
    return path, label, normalize_landmarks(points), how


def save_contact_sheet(paths: list[str], labels: list[str], out_path: Path, cols: int = 8, size: int = 160) -> None:
    """Save a grid of thumbnails so you can eyeball why images were skipped."""
    tiles = []
    for p, l in zip(paths, labels):
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((size, size, 3), np.uint8)
        h, w = img.shape[:2]
        f = size / max(h, w)
        img = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))))
        tile = np.full((size + 22, size, 3), 255, np.uint8)
        tile[22 + (size - img.shape[0]) // 2: 22 + (size - img.shape[0]) // 2 + img.shape[0],
             (size - img.shape[1]) // 2: (size - img.shape[1]) // 2 + img.shape[1]] = img
        cv2.putText(tile, f"{l}  {Path(p).name[:18]}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 200), 1)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ensure_model(model_arg: str | None) -> str:
    if model_arg:
        if not Path(model_arg).is_file():
            sys.exit(f"Model file not found: {model_arg}")
        return model_arg
    local = Path(__file__).resolve().parent / "hand_landmarker.task"
    if not local.is_file():
        try:
            print(f"Downloading MediaPipe hand model to {local} ...")
            response = requests.get(MODEL_URL, stream=True)
            response.raise_for_status()

            with open(local, "wb") as file:
                shutil.copyfileobj(response.raw, file)
        except Exception as e:
            print(f"Failed to download MediaPipe hand model: {e}")
    return str(local)

def label_sort_key(label: str):
    # digits first (0-9), then letters, then anything else
    return (0 if label.isdigit() else 1 if label.isalpha() else 2, label.zfill(4))


def stratified_split(paths_by_label: dict[str, list[str]], val: float, test: float, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    split_of = {}
    for label, paths in paths_by_label.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        n = len(paths)
        n_test = round(n * test)
        n_val = round(n * val)
        for i, p in enumerate(paths):
            split_of[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split_of


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Extract normalized hand landmarks from an ASL image dataset.")
    ap.add_argument("--data", required=True, help="unzipped dataset folder (one subfolder per sign)")
    ap.add_argument("--out", default="prepared", help="output folder (default: prepared)")
    ap.add_argument("--model", help="path to hand_landmarker.task (downloaded if omitted)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--min-confidence", type=float, default=0.3, help="hand detection confidence (default 0.3)")
    ap.add_argument("--retry-confidence", type=float, default=0.1,
                    help="lower confidence used when retrying images with no hand found (default 0.1)")
    ap.add_argument("--preview", type=int, default=64,
                    help="save a picture of up to N skipped images to skipped_preview.jpg (0 = off)")
    ap.add_argument("--val", type=float, default=0.15, help="validation fraction (default 0.15)")
    ap.add_argument("--test", type=float, default=0.15, help="test fraction (default 0.15)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-mirror", action="store_true", help="don't add mirrored (left-hand) copies")
    ap.add_argument("--limit", type=int, default=0, help="only use N images per class (quick test runs)")
    ap.add_argument("--ignore-folders", default="train,test,valid,val,validation,images,dataset",
                    help="folder names that are not classes (comma separated)")
    args = ap.parse_args()

    data_dir = Path(args.data).resolve()
    out_dir = Path(args.out).resolve()
    if not data_dir.is_dir():
        sys.exit(f"Dataset folder not found: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ignore = {s.strip().lower() for s in args.ignore_folders.split(",") if s.strip()}
    items = find_images(data_dir, ignore)
    if args.limit:
        per = Counter()
        limited = []
        for p, l in items:
            if per[l] < args.limit:
                limited.append((p, l))
                per[l] += 1
        items = limited
    if not items:
        sys.exit("No images found. Point --data at the folder that contains the class folders (A, B, ..., 0, 1, ...).")

    found = Counter(l for _, l in items)
    print(f"Found {len(items)} images in {len(found)} classes: {', '.join(sorted(found, key=label_sort_key))}")

    model_path = ensure_model(args.model)
    work = [(str(p), l) for p, l in items]

    # Load MediaPipe once here so a setup problem stops the script with a clear
    # message instead of making every worker process crash and restart.
    try:
        _init_worker(model_path, args.min_confidence, args.retry_confidence)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not start MediaPipe Hand Landmarker: {e}\n"
                 "Check that 'pip install mediapipe' worked for this Python version.")

    results = []
    # 'spawn' gives each worker a clean process (forking after MediaPipe has
    # started its threads can hang).
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(model_path, args.min_confidence, args.retry_confidence)) as pool:
        for i, r in enumerate(pool.imap(extract_one, work, chunksize=16), 1):
            results.append(r)
            if i % 200 == 0 or i == len(work):
                print(f"  processed {i}/{len(work)}", end="\r", flush=True)
    print()

    ok = [(p, l, f) for p, l, f, _ in results if f is not None]
    how_found = Counter(why for _, _, f, why in results if f is not None)
    skipped = [(p, l, why) for p, l, f, why in results if f is None]

    labels = sorted({l for _, l, _ in ok}, key=label_sort_key)
    label_id = {l: i for i, l in enumerate(labels)}

    paths_by_label = defaultdict(list)
    for p, l, _ in ok:
        paths_by_label[l].append(p)
    split_of = stratified_split(paths_by_label, args.val, args.test, args.seed)

    rows_written = Counter()
    with open(out_dir / "landmarks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "label_id", "split", "mirrored", "source"] + FEATURE_NAMES)
        for p, l, feats in ok:
            split = split_of[p]
            rel = os.path.relpath(p, data_dir)
            variants = [(0, feats)] if args.no_mirror else [(0, feats), (1, mirror_features(feats))]
            for mirrored, f in variants:
                w.writerow([l, label_id[l], split, mirrored, rel] + [f"{v + 0.0:.6f}" for v in f])
                rows_written[(l, split)] += 1

    with open(out_dir / "skipped.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "label", "reason"])
        for p, l, why in skipped:
            w.writerow([os.path.relpath(p, data_dir), l, why])

    if args.preview and skipped:
        # spread the preview across classes instead of showing only the first one
        by_label = defaultdict(list)
        for p, l, _ in skipped:
            by_label[l].append(p)
        picks = []
        while len(picks) < min(args.preview, len(skipped)):
            for l in sorted(by_label, key=label_sort_key):
                if by_label[l] and len(picks) < args.preview:
                    picks.append((by_label[l].pop(0), l))
        save_contact_sheet([p for p, _ in picks], [l for _, l in picks], out_dir / "skipped_preview.jpg")

    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))

    per_class = {}
    for l in sorted(found, key=label_sort_key):
        n_ok = len(paths_by_label.get(l, []))
        per_class[l] = {
            "images": found[l],
            "hand_found": n_ok,
            "detection_rate": round(n_ok / found[l], 3),
            **{s: rows_written[(l, s)] for s in ("train", "val", "test")},
        }
    summary = {
        "images": len(items),
        "hand_found": len(ok),
        "skipped": len(skipped),
        "found_by_attempt": dict(how_found.most_common()),
        "mirror_augmented": not args.no_mirror,
        "num_features": len(FEATURE_NAMES),
        "classes": per_class,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Hand found in {len(ok)}/{len(items)} images ({len(skipped)} skipped, see skipped.csv"
          + (" and skipped_preview.jpg)" if args.preview and skipped else ")"))
    print(f"Found on which try: {dict(how_found.most_common())}")
    weak = [l for l, c in per_class.items() if c["detection_rate"] < 0.7]
    if weak:
        print(f"Low detection rate (<70%) for: {', '.join(weak)}. Check those folders' images.")
    print(f"Wrote {sum(rows_written.values())} rows to {out_dir / 'landmarks.csv'}")
    print(f"Labels ({len(labels)}): {labels}")


if __name__ == "__main__":
    main()
