#!/usr/bin/env python3
"""
msasl_extract.py - cut every MS-ASL sign out of the downloaded videos and save
its MediaPipe pose + hand landmarks, frame by frame.

Setup
-----
    pip install mediapipe opencv-python numpy

Usage
-----
    python msasl_extract.py --msasl ./MS-ASL --videos ./msasl_videos --out ./msasl_landmarks
    python msasl_extract.py ... --words 100 --workers 6

It can be stopped and restarted: clips already saved are skipped.

What it does, for each sign
---------------------------
1. Finds its video and jumps to start_time. It also keeps 0.5 s before and after
   the sign, so training can include a bit of the lead-in and lead-out motion that
   happens on a webcam (train_words.py decides how much to use).
2. Crops to the signer's box from the MS-ASL file (plus a margin), so another
   person in the shot doesn't get picked up.
3. Runs MediaPipe PoseLandmarker (lite) and HandLandmarker (2 hands) in video
   mode, the same models and mode the website uses.
4. Saves the raw landmarks to <out>/clips/<split>_<n>.npz. Features are computed
   from them at training time (word_features.py), so changing the features never
   needs a new extraction.

Output
------
    msasl_landmarks/clips/*.npz     pose (T,33,4), hands (T,2,21,3) with NaN where missing,
                                    aspect, fps, core_start, core_end (the sign itself)
    msasl_landmarks/index.csv       one row per saved clip: split, label, word, signer, frames,
                                    how often a hand and a body were found
    msasl_landmarks/failed.csv      clips that could not be read (missing video, bad times)
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import requests

SPLITS = ("train", "val", "test")
PAD_S = 0.5
BOX_MARGIN = 0.15
MAX_SIDE = 640  # downscale bigger crops; MediaPipe resizes internally anyway
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}


def ensure_models(folder: Path) -> dict[str, str]:
    paths = {}
    for name, url in MODELS.items():
        p = folder / name
        if not p.exists():

            try:
                print(f"Downloading  model to {p} ...")
                response = requests.get(name, stream=True)
                response.raise_for_status()

                with open(p, "wb") as file:
                    shutil.copyfileobj(response.raw, file)
            except Exception as e:
                print(f"Failed to model: {e}")

        paths[name] = str(p)
    return paths


def find_video(videos: Path, vid: str) -> Path | None:
    for ext in (".mp4", ".webm", ".mkv"):
        p = videos / f"{vid}{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
_MODELS: dict[str, str] = {}


def _init_worker(model_paths: dict[str, str]) -> None:
    os.environ.setdefault("GLOG_minloglevel", "2")
    # MediaPipe prints hundreds of harmless C++ warnings per clip; silence the worker's
    # stderr so the progress lines stay readable (Python errors still reach the main process).
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    _MODELS.update(model_paths)


def _make_landmarkers():
    from mediapipe.tasks.python import BaseOptions, vision

    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODELS["hand_landmarker.task"]),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODELS["pose_landmarker_lite.task"]),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    return hands, pose


def extract_clip(job: dict):
    """Returns ("ok", meta) or ("failed", reason)."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(job["video"])
    if not cap.isOpened():
        return "failed", job, "cannot open video"
    fps = cap.get(cv2.CAP_PROP_FPS) or job.get("fps") or 30.0
    if not (1 <= fps <= 120):
        fps = job.get("fps") or 30.0
    t_start = float(job.get("start_time") or 0.0)  # missing start = start of the video
    # end_time None = the sign runs to the end of the video (WLASL's frame_end -1)
    t_end = float(job["end_time"]) if job.get("end_time") is not None else float("inf")
    if t_end <= t_start:
        return "failed", job, "end_time before start_time"
    t0 = max(0.0, t_start - PAD_S)
    t1 = t_end + PAD_S
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)

    frames, times = [], []
    while True:
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, frame = cap.read()
        if not ok:
            break
        if pos > t1:
            break
        if pos + 0.5 / fps < t0:
            continue
        frames.append(frame)
        times.append(pos)
        if len(frames) > fps * 20:
            break
    cap.release()
    if len(frames) < 4:
        return "failed", job, f"only {len(frames)} frames read (video shorter than the times?)"

    h, w = frames[0].shape[:2]
    y0, x0, y1, x1 = job.get("box") or (0.0, 0.0, 1.0, 1.0)
    bw, bh = (x1 - x0), (y1 - y0)
    x0, x1 = max(0.0, x0 - BOX_MARGIN * bw), min(1.0, x1 + BOX_MARGIN * bw)
    y0, y1 = max(0.0, y0 - BOX_MARGIN * bh), min(1.0, y1 + BOX_MARGIN * bh)
    cx0, cx1, cy0, cy1 = int(x0 * w), int(round(x1 * w)), int(y0 * h), int(round(y1 * h))
    if cx1 - cx0 < 32 or cy1 - cy0 < 32:
        cx0, cx1, cy0, cy1 = 0, w, 0, h
    cw, ch = cx1 - cx0, cy1 - cy0
    shrink = min(1.0, MAX_SIDE / max(cw, ch))

    hand_lm, pose_lm = _make_landmarkers()
    T = len(frames)
    pose = np.full((T, 33, 4), np.nan, dtype=np.float32)
    hands = np.full((T, 2, 21, 3), np.nan, dtype=np.float32)
    try:
        for i, frame in enumerate(frames):
            crop = frame[cy0:cy1, cx0:cx1]
            if shrink < 1:
                crop = cv2.resize(crop, (int(cw * shrink), int(ch * shrink)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            ts = int(round(i * 1000.0 / fps))
            pr = pose_lm.detect_for_video(image, ts)
            if pr.pose_landmarks:
                pose[i] = [(p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0) for p in pr.pose_landmarks[0]]
            hr = hand_lm.detect_for_video(image, ts)
            for k, lm in enumerate(hr.hand_landmarks[:2]):
                hands[i, k] = [(p.x, p.y, p.z) for p in lm]
    finally:
        hand_lm.close()
        pose_lm.close()

    times = np.asarray(times)
    core = np.nonzero((times >= t_start - 0.5 / fps) & (times <= t_end + 0.5 / fps))[0]
    core_start, core_end = (int(core[0]), int(core[-1]) + 1) if len(core) else (0, T)
    np.savez_compressed(
        job["out"], pose=pose, hands=hands, aspect=np.float32(cw / ch), fps=np.float32(fps),
        core_start=core_start, core_end=core_end,
    )
    return "ok", job, ""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_index(out: Path, meta: dict[str, dict]) -> None:
    rows = []
    for f in sorted((out / "clips").glob("*.npz")):
        m = meta.get(f.stem)
        if not m:
            continue
        with np.load(f) as z:
            hands, pose = z["hands"], z["pose"]
            cs, ce = int(z["core_start"]), int(z["core_end"])
        core_h = ~np.isnan(hands[cs:ce, :, 0, 0])
        rows.append({
            "file": f"clips/{f.name}", "split": m["split"], "label": m["label"], "word": m["word"],
            "signer": m["signer"], "frames": len(pose), "core_frames": ce - cs,
            "hand_frac": round(float(core_h.any(axis=1).mean()), 3),
            "pose_frac": round(float((~np.isnan(pose[cs:ce, 11, 0])).mean()), 3),
        })
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out / 'index.csv'} ({len(rows)} clips).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract MediaPipe landmarks from MS-ASL clips.")
    ap.add_argument("--msasl", default="MS-ASL")
    ap.add_argument("--videos", default="msasl_videos")
    ap.add_argument("--out", default="msasl_landmarks")
    ap.add_argument("--words", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="only this many clips (quick test)")
    args = ap.parse_args()

    msasl, videos, out = Path(args.msasl), Path(args.videos), Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    classes = json.loads((msasl / "MSASL_classes.json").read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from msasl_download import youtube_id  # same folder

    jobs, meta, missing = [], {}, 0
    for split in SPLITS:
        for i, s in enumerate(json.loads((msasl / f"MSASL_{split}.json").read_text())):
            if s["label"] >= args.words:
                continue
            name = f"{split}_{i:05d}"
            meta[name] = {"split": split, "label": s["label"], "word": classes[s["label"]],
                          "signer": s.get("signer_id", s.get("signer", -1))}
            vid = youtube_id(s["url"])
            video = find_video(videos, vid) if vid else None
            if video is None:
                missing += 1
                continue
            target = out / "clips" / f"{name}.npz"
            if target.exists():
                continue
            jobs.append({**{k: s[k] for k in ("start_time", "end_time", "box")}, "fps": s.get("fps"),
                         "video": str(video), "out": str(target), "name": name})
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(meta)} signs of the {args.words} most common words: {missing} have no downloaded video, "
          f"{len(jobs)} to extract.")

    model_paths = ensure_models(Path(__file__).resolve().parent)
    failed = []
    t = time.time()
    if jobs:
        # 'spawn' gives each worker a clean process (forking after MediaPipe starts can hang).
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(model_paths,)) as pool:
            for n, (status, job, msg) in enumerate(pool.imap_unordered(extract_clip, jobs, chunksize=2), 1):
                if status != "ok":
                    failed.append({"clip": job["name"], "video": Path(job["video"]).name, "reason": msg})
                if n % 25 == 0 or n == len(jobs):
                    rate = n / (time.time() - t)
                    print(f"[{n}/{len(jobs)}] {rate:.1f} clips/s, {len(failed)} failed, "
                          f"~{(len(jobs) - n) / max(rate, 1e-6) / 60:.0f} min left", flush=True)
    if failed:
        with open(out / "failed.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["clip", "video", "reason"])
            w.writeheader()
            w.writerows(failed)
        print(f"{len(failed)} clips failed, see {out / 'failed.csv'}.")
    build_index(out, meta)
    print(f"Next: python train_words.py --data {out}")


if __name__ == "__main__":
    main()
