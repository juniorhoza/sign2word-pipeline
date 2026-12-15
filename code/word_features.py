"""
word_features.py - turn raw MediaPipe pose + hand landmarks into the numbers the
word model reads. Used by train_words.py and, ported
line by line, by the website (src/lib/wordFeatures.ts). Keep the two identical.

Raw data for one clip (as saved by msasl_extract.py):
    pose   (T, 33, 4)    x, y, z, visibility in [0, 1] image coords; NaN when no person
    hands  (T, 2, 21, 3) x, y, z in [0, 1] image coords; NaN when the slot is empty
    aspect float         image width / height, so x and y can be put on the same scale

Per frame we build FRAME_DIM = 151 numbers:
    [0]        1 if a body was found, else 0 (and the whole frame is zeros)
    [1:19]     9 upper-body points (nose, mouth corners, shoulders, elbows, wrists),
               x and y, relative to the middle of the shoulders, divided by shoulder width
    [19:85]    hand A (the hand nearest the body's left wrist, pose point 15)
    [85:151]   hand B (nearest the body's right wrist, pose point 16)
    each hand: present flag, wrist x/y in the same body units, then the 63-number
               hand shape (wrist-relative, divided by the largest 2D distance from the
               wrist, the same idea as the letter model)

A clip is then resampled to SEQ_LEN = 30 frames.
"""

from __future__ import annotations

import numpy as np

SEQ_LEN = 30
POSE_POINTS = [0, 9, 10, 11, 12, 13, 14, 15, 16]
# MediaPipe pose index of each point after a left-right flip
POSE_FLIP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
             18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]
HAND_DIM = 1 + 2 + 63
FRAME_DIM = 1 + 2 * len(POSE_POINTS) + 2 * HAND_DIM  # 151


def mirror_raw(pose: np.ndarray, hands: np.ndarray):
    """Left-right flip of a whole clip (a left-handed signer becomes right-handed)."""
    pose = pose.copy()
    hands = hands.copy()
    pose[..., 0] = 1.0 - pose[..., 0]
    hands[..., 0] = 1.0 - hands[..., 0]
    return pose[:, POSE_FLIP], hands


def _shape(hand: np.ndarray) -> np.ndarray:
    """(21, 3) -> 63, wrist-relative and scale-free."""
    pts = hand - hand[0]
    scale = float(np.max(np.hypot(pts[:, 0], pts[:, 1])))
    if scale == 0:
        scale = 1.0
    return (pts / scale).reshape(-1)


def frame_features(pose: np.ndarray, hands: np.ndarray, aspect: float) -> np.ndarray:
    """pose (33, 4), hands (2, 21, 3) -> (FRAME_DIM,)"""
    out = np.zeros(FRAME_DIM, dtype=np.float32)
    if pose is None or np.isnan(pose[11, 0]) or np.isnan(pose[12, 0]):
        return out
    sx = np.array([aspect, 1.0, aspect], dtype=np.float64)  # x, y, z scaled like x
    body = pose[:, :3].astype(np.float64) * sx
    center = (body[11, :2] + body[12, :2]) / 2
    scale = float(np.hypot(*(body[11, :2] - body[12, :2])))
    if scale < 1e-6:
        return out
    out[0] = 1.0
    pts = (body[POSE_POINTS, :2] - center) / scale
    out[1 : 1 + 2 * len(POSE_POINTS)] = pts.reshape(-1)

    # Put each detected hand in the slot of the nearest body wrist.
    found = [h.astype(np.float64) * sx for h in hands if not np.isnan(h[0, 0])]
    wrists = [body[15, :2], body[16, :2]]
    slots: list[np.ndarray | None] = [None, None]
    if len(found) == 1:
        h = found[0]
        d = [np.hypot(*(h[0, :2] - w)) for w in wrists]
        slots[int(np.argmin(d))] = h
    elif len(found) >= 2:
        h0, h1 = found[0], found[1]
        keep = (np.hypot(*(h0[0, :2] - wrists[0])) + np.hypot(*(h1[0, :2] - wrists[1])))
        swap = (np.hypot(*(h0[0, :2] - wrists[1])) + np.hypot(*(h1[0, :2] - wrists[0])))
        slots = [h0, h1] if keep <= swap else [h1, h0]

    base = 1 + 2 * len(POSE_POINTS)
    for s, h in enumerate(slots):
        if h is None:
            continue
        o = base + s * HAND_DIM
        out[o] = 1.0
        out[o + 1 : o + 3] = (h[0, :2] - center) / scale
        out[o + 3 : o + HAND_DIM] = _shape(h)
    return out


def clip_features(pose: np.ndarray, hands: np.ndarray, aspect: float) -> np.ndarray:
    """(T, ...) raw -> (T, FRAME_DIM)"""
    return np.stack([frame_features(pose[t], hands[t], aspect) for t in range(len(pose))])


def resample(frames: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
    """Pick `length` evenly spaced frames (nearest frame, no blending), like the website."""
    n = len(frames)
    if n == 0:
        return np.zeros((length, FRAME_DIM), dtype=np.float32)
    idx = np.floor(np.linspace(0, n - 1, length) + 0.5).astype(int)  # round half up, like JS
    return frames[idx]
