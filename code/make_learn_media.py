#!/usr/bin/env python3
"""
make_learn_media.py - make the small reference pictures and clips for the Learn section.

It writes everything into the website's public/learn/ folder:
    public/learn/signs/<SIGN>.jpg      one clear photo per letter / number (from your image dataset)
    public/learn/words/<word>.webp     a short looping clip per word (from your WLASL videos)
    public/learn/words/<word>.jpg      a still from the middle of that clip
    public/learn/media.json            the list of what was made (the site reads this)

Setup
-----
    pip install opencv-python numpy pillow

Usage
-----
    python make_learn_media.py --site ../../website/sign-to-speech \
        --letters path/to/asl_dataset \
        --wlasl path/to/unzipped_wlasl

    Either --letters or --wlasl can be left out and run later; media.json keeps both.

--letters  the image dataset used for the letter model: one folder per sign (0-9, a-z).
           For each sign it picks the sharpest, best-lit photo. Change a pick with
           --pick A=hand3_a_bot_seg_2_cropped.jpeg (repeatable).
--wlasl    the same WLASL folder you gave wlasl_extract.py. Words come from
           public/word-model/labels.json if the word model is installed, otherwise the
           100 most common words (same choice as wlasl_extract.py).
           For each word it uses the first video that opens, cut to the sign.
           Change a pick with --pick-video book=12345 (video file name without .mp4).

Everything stays small for a static site: about 10 KB per photo and 100-200 KB per clip.
WLASL is for non-commercial research use: fine for a personal site, check before
publishing widely.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IGNORE = {"train", "test", "valid", "val", "validation", "images", "dataset", "asl_dataset"}


def slug(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", word.lower()).strip("-") or "word"


def clean_label(name: str) -> str:
    name = name.strip()
    return name.upper() if len(name) == 1 else name


# --------------------------------------------------------------------------- #
# Letters and numbers
# --------------------------------------------------------------------------- #
def image_score(path: Path) -> float:
    """Sharp, well lit, not too small: higher is better."""
    img = cv2.imread(str(path))
    if img is None:
        return -1.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    light = 1.0 - abs(gray.mean() - 140) / 140
    size = min(1.0, min(gray.shape) / 300)
    return float(np.log1p(sharp) * max(light, 0.1) * size)


def square_thumb(path: Path, size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def make_letters(root: Path, out: Path, picks: dict[str, str], size: int) -> dict[str, str]:
    by_label: dict[str, list[Path]] = defaultdict(list)
    seen_names: set[tuple[str, str]] = set()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS or not p.is_file() or p.parent == root:
            continue
        label = clean_label(p.parent.name)
        if label.lower() in IGNORE:
            continue
        if (label, p.name) in seen_names:  # the dataset ships its folder twice
            continue
        seen_names.add((label, p.name))
        by_label[label].append(p)
    if not by_label:
        sys.exit(f"No sign folders with images under {root}.")
    (out / "signs").mkdir(parents=True, exist_ok=True)
    result = {}
    for label in sorted(by_label, key=lambda l: (not l.isdigit(), l)):
        files = by_label[label]
        chosen = None
        if label in picks:
            chosen = next((f for f in files if f.name == picks[label] or f.stem == picks[label]), None)
            if chosen is None:
                print(f"  --pick {label}={picks[label]}: no such file, picking automatically")
        if chosen is None:
            chosen = max(files, key=image_score)
        name = f"signs/{label}.jpg"
        square_thumb(chosen, size).save(out / name, quality=82, optimize=True)
        result[label] = name
        print(f"  {label}: {chosen.name}")
    print(f"{len(result)} sign photos saved to {out / 'signs'}")
    return result


# --------------------------------------------------------------------------- #
# Words
# --------------------------------------------------------------------------- #
def word_candidates(root: Path, words: list[str] | None, count: int) -> dict[str, list[tuple[Path, int, int]]]:
    """word -> [(video, first frame, last frame or -1)], best first."""
    videos = [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file() and p.stat().st_size > 0]
    if not videos:
        sys.exit(f"No videos found under {root}.")
    out: dict[str, list[tuple[Path, int, int]]] = defaultdict(list)
    jsons = sorted(root.rglob("WLASL_v*.json"))
    if jsons:
        by_id = {p.stem: p for p in videos}
        data = json.loads(jsons[-1].read_text())
        for entry in data if words else data[:count]:
            for inst in entry["instances"]:
                v = by_id.get(str(inst["video_id"]))
                if v is not None:
                    out[entry["gloss"]].append((v, max(0, int(inst.get("frame_start", 1)) - 1), int(inst.get("frame_end", -1))))
    else:
        for v in sorted(videos):
            out[v.parent.name].append((v, 0, -1))
        if not words:
            ranked = sorted(out, key=lambda w: (-len(out[w]), w))[:count]
            out = defaultdict(list, {w: out[w] for w in ranked})
    if words:
        lower = {k.lower(): k for k in out}
        out = defaultdict(list, {w: out.get(lower.get(w.lower(), w), []) for w in words})
    return out


def read_clip(video: Path, start: int, end: int, fps_out: float, max_s: float, height: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total and start >= total - 2:  # pre-cut videos: JSON frame numbers point past the end
        start, end = 0, -1
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, i, step = [], start, max(1.0, fps / fps_out)
    nxt = float(start)
    while True:
        ok, frame = cap.read()
        if not ok or (end > 0 and i > end):
            break
        if i >= nxt:
            frames.append(frame)
            nxt += step
        i += 1
    cap.release()
    if len(frames) < 4:
        return None
    if len(frames) > fps_out * max_s:  # keep the middle of long clips
        keep = int(fps_out * max_s)
        a = (len(frames) - keep) // 2
        frames = frames[a:a + keep]
    out = []
    for f in frames:
        h, w = f.shape[:2]
        f = cv2.resize(f, (round(w * height / h) // 2 * 2, height), interpolation=cv2.INTER_AREA)
        out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    return out


def make_words(root: Path, out: Path, words: list[str] | None, count: int, picks: dict[str, str],
               fps: float, max_s: float, height: int) -> dict[str, dict]:
    cands = word_candidates(root, words, count)
    (out / "words").mkdir(parents=True, exist_ok=True)
    result, missing = {}, []
    for word, options in cands.items():
        if word in picks:
            options = sorted(options, key=lambda o: o[0].stem != picks[word])
        frames = None
        for video, a, b in options[:6]:
            frames = read_clip(video, a, b, fps, max_s, height)
            if frames:
                break
        if not frames:
            missing.append(word)
            continue
        s = slug(word)
        frames[0].save(out / f"words/{s}.webp", save_all=True, append_images=frames[1:],
                       duration=round(1000 / fps), loop=0, quality=55, method=4)
        frames[len(frames) // 2].save(out / f"words/{s}.jpg", quality=75, optimize=True)
        result[word] = {"clip": f"words/{s}.webp", "still": f"words/{s}.jpg", "source": video.name}
        kb = (out / f"words/{s}.webp").stat().st_size // 1024
        print(f"  {word}: {video.name} ({len(frames)} frames, {kb} KB)")
    print(f"{len(result)} word clips saved to {out / 'words'}")
    if missing:
        print(f"No usable video for: {', '.join(missing)}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Make reference media for the Learn section.")
    ap.add_argument("--site", required=True, help="the sign-to-speech website folder")
    ap.add_argument("--letters", help="image dataset folder (one subfolder per sign)")
    ap.add_argument("--wlasl", help="WLASL videos folder")
    ap.add_argument("--words", type=int, default=100, help="words to use when no word model is installed")
    ap.add_argument("--pick", action="append", default=[], help="SIGN=filename, to choose a sign's photo")
    ap.add_argument("--pick-video", action="append", default=[], help="word=video_id, to choose a word's clip")
    ap.add_argument("--size", type=int, default=240, help="sign photo size in px")
    ap.add_argument("--height", type=int, default=240, help="word clip height in px")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--max-seconds", type=float, default=3.0)
    args = ap.parse_args()
    if not args.letters and not args.wlasl:
        sys.exit("Give --letters, --wlasl or both.")

    site = Path(args.site)
    if not (site / "public").is_dir():
        sys.exit(f"{site} has no public/ folder. Point --site at the sign-to-speech folder.")
    out = site / "public" / "learn"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "media.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"signs": {}, "words": {}}

    if args.letters:
        picks = dict(p.split("=", 1) for p in args.pick)
        manifest["signs"] = make_letters(Path(args.letters), out, {clean_label(k): v for k, v in picks.items()}, args.size)
    if args.wlasl:
        labels_file = site / "public" / "word-model" / "labels.json"
        words = json.loads(labels_file.read_text()) if labels_file.exists() else None
        print(f"Words from {'the word model' if words else f'the {args.words} most common in WLASL'}.")
        picks = dict(p.split("=", 1) for p in args.pick_video)
        manifest["words"] = make_words(Path(args.wlasl), out, words, args.words, picks, args.fps, args.max_seconds, args.height)

    manifest_path.write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Done: {manifest_path} ({total:.1f} MB in public/learn)")


if __name__ == "__main__":
    main()
