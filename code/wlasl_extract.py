#!/usr/bin/env python3
"""
wlasl_extract.py - save MediaPipe pose + hand landmarks for every sign in a WLASL
video download (for example the Kaggle "WLASL videos" datasets), so no YouTube is needed.

It writes exactly what msasl_extract.py writes, so train_words.py and the website
work unchanged:  <out>/clips/*.npz  and  <out>/index.csv

Setup
-----
    pip install mediapipe opencv-python numpy

Usage
-----
    python wlasl_extract.py --wlasl ./wlasl --out ./wlasl_landmarks              # 100 most common words
    python wlasl_extract.py --wlasl ./wlasl --out ./wlasl_landmarks --words 300
    python wlasl_extract.py --wlasl ./wlasl --out ./wlasl_landmarks --limit 20   # quick test

--wlasl is the unzipped Kaggle folder. Two layouts are understood, found automatically:

1. WLASL_v0.3.json (anywhere inside) + the videos named <video_id>.mp4 (anywhere inside).
   Uses the official word order (the first 100 glosses = WLASL100), the official
   train / val / test split and each sign's frame_start / frame_end.
2. One folder per word with its videos inside, e.g. wlasl/hello/12345.mp4.
   The 100 words with the most videos are used, each video is one whole sign, and
   videos are split 70 / 15 / 15 at random.

It can be stopped and restarted: clips already saved are skipped.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msasl_extract import _init_worker, build_index, ensure_models, extract_clip  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def all_videos(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT and p.is_file() and p.stat().st_size > 0]



def video_info(path: Path) -> tuple[float, float]:
    """(fps, duration in seconds)"""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return fps, (n / fps if fps else 0.0)


def from_json(json_path: Path, videos: list[Path], words: int):
    data = json.loads(json_path.read_text())
    by_id = {p.stem: p for p in videos}
    items, missing = [], 0
    for label, entry in enumerate(data[:words]):
        for inst in entry["instances"]:
            video = by_id.get(str(inst["video_id"]))
            if video is None:
                missing += 1
                continue
            fps = float(inst.get("fps") or 25.0)
            start = max(0, int(inst.get("frame_start", 1)) - 1) / fps
            end_f = int(inst.get("frame_end", -1))
            end = end_f / fps if end_f > 0 else None
            items.append({
                "name": f"{inst.get('split', 'train')}_{inst['video_id']}",
                "split": inst.get("split", "train"), "label": label, "word": entry["gloss"],
                "signer": inst.get("signer_id", -1), "video": video, "start": start, "end": end,
            })
    print(f"WLASL_v0.3.json: {len(items)} signs of the {words} most common words have a video "
          f"({missing} listed videos are not in the download).")
    return items


def from_folders(root: Path, videos: list[Path], words: int, seed: int):
    by_word: dict[str, list[Path]] = defaultdict(list)
    for v in videos:
        by_word[v.parent.name].append(v)
    ranked = sorted(by_word, key=lambda w: (-len(by_word[w]), w))[:words]
    rng = random.Random(seed)
    items = []
    for label, word in enumerate(ranked):
        vids = sorted(by_word[word])
        rng.shuffle(vids)
        n = len(vids)
        n_test = max(1, round(n * 0.15)) if n >= 4 else 0
        n_val = max(1, round(n * 0.15)) if n >= 4 else 0
        for i, v in enumerate(vids):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            items.append({"name": f"{split}_{word}_{v.stem}".replace(" ", "_"), "split": split, "label": label,
                          "word": word, "signer": -1, "video": v, "start": 0.0, "end": None})
    print(f"Folder layout: {len(by_word)} word folders, using the {len(ranked)} with the most videos "
          f"({len(items)} videos). No signer info, so the split is random.")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract MediaPipe landmarks from WLASL videos.")
    ap.add_argument("--wlasl", required=True, help="the unzipped dataset folder")
    ap.add_argument("--out", default="wlasl_landmarks")
    ap.add_argument("--words", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out = Path(args.wlasl), Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    videos = all_videos(root)
    if not videos:
        sys.exit(f"No videos found under {root}.")
    jsons = sorted(root.rglob("WLASL_v*.json"))
    items = from_json(jsons[-1], videos, args.words) if jsons else from_folders(root, videos, args.words, args.seed)
    if not items:
        sys.exit("Nothing to extract. Check that --wlasl points at the folder with the videos.")

    meta = {it["name"]: {k: it[k] for k in ("split", "label", "word", "signer")} for it in items}
    jobs, whole = [], 0
    for it in items:
        target = out / "clips" / f"{it['name']}.npz"
        if target.exists():
            continue
        start, end = it["start"], it["end"]
        if start > 0 or end is not None:
            # Some uploads ship videos already cut to the sign; then the JSON frame numbers
            # point past the end. Use the whole video in that case.
            _, dur = video_info(it["video"])
            if dur and start >= dur - 0.2:
                start, end = 0.0, None
                whole += 1
        jobs.append({"start_time": start, "end_time": end, "box": None, "fps": None,
                     "video": str(it["video"]), "out": str(target), "name": it["name"]})
    if args.limit:
        jobs = jobs[: args.limit]
    if whole:
        print(f"{whole} videos looked pre-cut, so the whole video is used for them.")
    print(f"{len(jobs)} clips to extract ({len(items) - len(jobs)} already done).")

    model_paths = ensure_models(Path(__file__).resolve().parent)
    failed, t = [], time.time()
    if jobs:
        ctx = multiprocessing.get_context("spawn")  # forking after MediaPipe starts can hang
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(model_paths,)) as pool:
            for n, (status, job, msg) in enumerate(pool.imap_unordered(extract_clip, jobs, chunksize=2), 1):
                if status != "ok":
                    failed.append(f"{job['name']},{Path(job['video']).name},{msg}")
                if n % 25 == 0 or n == len(jobs):
                    rate = n / (time.time() - t)
                    print(f"[{n}/{len(jobs)}] {rate:.1f} clips/s, {len(failed)} failed, "
                          f"~{(len(jobs) - n) / max(rate, 1e-6) / 60:.0f} min left", flush=True)
    if failed:
        (out / "failed.csv").write_text("clip,video,reason\n" + "\n".join(failed) + "\n")
        print(f"{len(failed)} clips failed, see {out / 'failed.csv'}.")
    build_index(out, meta)
    print(f"Next: python train_words.py --data {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
