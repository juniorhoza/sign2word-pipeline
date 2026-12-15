#!/usr/bin/env python3
"""
msasl_download.py - download the YouTube videos behind MS-ASL.

MS-ASL ships no video, only YouTube links with the start and end time of each sign.
Many videos hold several signs, so this downloads each video once (small 360p
mp4) and msasl_extract.py later cuts every sign out of it. Expect a good share
of the links to be dead or private; they are logged and skipped.

Setup
-----
    pip install yt-dlp

Usage
-----
    python msasl_download.py --msasl ./MS-ASL --out ./msasl_videos            # 100 most common words
    python msasl_download.py --msasl ./MS-ASL --out ./msasl_videos --words 200
    python msasl_download.py ... --workers 4      # parallel downloads (be gentle with YouTube)

Run it again at any time: finished and dead videos are skipped, failed ones retried
(use --retry-dead to try dead ones again too).

Output
------
    msasl_videos/<youtube id>.mp4
    msasl_videos/download_log.csv     id, url, status (ok / dead / error), message

The words are ranked the way MS-ASL does it: classes 0..99 are the 100 most common
words (MS-ASL100), 0..199 the 200 most common, and so on.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SPLITS = ("train", "val", "test")
# One-file mp4 (no ffmpeg merge needed), small: OpenCV only needs ~360p.
FORMAT = (
    "bv*[height<=480][vcodec^=avc1]/bv*[height<=480][ext=mp4]/b[height<=480]"
    "/bv*[height<=480]/bv*[height<=720]/bv*/b"
)
DEAD_HINTS = (
    "video unavailable", "private video", "has been removed", "account associated",
    "terminated", "not available", "copyright", "does not exist", "members-only",
    "sign in to confirm your age", "this video is no longer",
)


def youtube_id(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def load_samples(msasl_dir: Path, words: int) -> list[dict]:
    samples = []
    for split in SPLITS:
        path = msasl_dir / f"MSASL_{split}.json"
        if not path.exists():
            sys.exit(f"Missing {path}. Point --msasl at the unzipped MS-ASL folder.")
        for i, s in enumerate(json.loads(path.read_text())):
            if s["label"] < words:
                samples.append({**s, "split": split, "index": i})
    return samples


def read_log(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in csv.DictReader(open(path, newline=""))}


def download(vid: str, url: str, out_dir: Path) -> tuple[str, str]:
    import yt_dlp

    target = out_dir / f"{vid}.mp4"
    if target.exists() and target.stat().st_size > 0:
        return "ok", "already there"
    opts = {
        "format": FORMAT,
        "outtmpl": str(out_dir / f"{vid}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "socket_timeout": 30,
        "noplaylist": True,
        "overwrites": False,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=True)
            got = Path(ydl.prepare_filename(info))
        if got.suffix != ".mp4" and got.exists():
            got.rename(target)  # OpenCV reads webm too; keep one name
        return ("ok", "") if target.exists() else ("error", "no file written")
    except Exception as e:  # yt-dlp raises DownloadError with YouTube's message
        msg = str(e).replace("\n", " ")[:300]
        low = msg.lower()
        if any(h in low for h in DEAD_HINTS):
            return "dead", msg
        return "error", msg


def main() -> None:
    ap = argparse.ArgumentParser(description="Download MS-ASL YouTube videos.")
    ap.add_argument("--msasl", default="MS-ASL", help="folder with MSASL_train/val/test.json")
    ap.add_argument("--out", default="msasl_videos")
    ap.add_argument("--words", type=int, default=100, help="use the N most common words (default 100)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only try this many videos (for a quick test)")
    ap.add_argument("--retry-dead", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.5, help="pause between downloads per worker, seconds")
    args = ap.parse_args()

    msasl = Path(args.msasl)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(msasl, args.words)

    videos: dict[str, str] = {}
    clips_per_video: dict[str, int] = {}
    for s in samples:
        vid = youtube_id(s["url"])
        if vid:
            videos.setdefault(vid, s["url"])
            clips_per_video[vid] = clips_per_video.get(vid, 0) + 1
    print(f"{len(samples)} signs of the {args.words} most common words, in {len(videos)} YouTube videos.")

    log_path = out / "download_log.csv"
    log = read_log(log_path)
    todo = []
    for vid, url in videos.items():
        prev = log.get(vid, {}).get("status")
        if prev == "ok" and (out / f"{vid}.mp4").exists():
            continue
        if prev == "dead" and not args.retry_dead:
            continue
        todo.append((vid, url))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} to download ({len(videos) - len(todo)} done or known dead).")

    def job(item):
        vid, url = item
        result = download(vid, url, out)
        time.sleep(args.sleep)
        return vid, url, result

    done = 0
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(job, t) for t in todo]
            for f in as_completed(futures):
                vid, url, (status, msg) = f.result()
                log[vid] = {"id": vid, "url": url, "status": status, "message": msg}
                done += 1
                mark = {"ok": "ok  ", "dead": "dead", "error": "ERR "}[status]
                print(f"[{done}/{len(todo)}] {mark} {vid}  {msg[:90]}", flush=True)
                if done % 20 == 0:
                    write_log(log_path, log)
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; run again to continue.")
    finally:
        write_log(log_path, log)

    ok = {v for v, r in log.items() if r["status"] == "ok"}
    usable = sum(n for v, n in clips_per_video.items() if v in ok)
    counts = {}
    for r in log.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\nVideos: {counts}. Signs you can use: {usable} of {len(samples)}.")
    if counts.get("error"):
        print("'error' rows are often rate limits or network trouble: run the script again later to retry them.")
    print(f"Next: python msasl_extract.py --msasl {msasl} --videos {out}")


def write_log(path: Path, log: dict[str, dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "url", "status", "message"])
        w.writeheader()
        w.writerows(log.values())
    tmp.replace(path)


if __name__ == "__main__":
    main()
