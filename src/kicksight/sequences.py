"""Video in Sequenzen zerlegen: zusammenhängende Weitwinkel-Einstellungen, die man analysieren kann."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch import PITCH_LENGTH, PITCH_WIDTH

GOALS = ((0.0, PITCH_WIDTH / 2), (PITCH_LENGTH, PITCH_WIDTH / 2))


@dataclass
class Sequence:
    shot_id: int
    start_frame: int
    end_frame: int
    keyframes: list[int]
    danger: float


def _goal_proximity(frame: dict) -> float:
    """0 (weit weg) … 1 (am Tor): Ball, sonst der torgefährlichste Feldspieler."""
    pts = [d["pitch"] for d in frame["detections"] if d["cls"] == "ball" and d.get("pitch")]
    if not pts:
        pts = [d["pitch"] for d in frame["detections"] if d["cls"] == "player" and d.get("pitch")]
    if not pts:
        return 0.0
    dist = min(float(np.hypot(p[0] - g[0], p[1] - g[1])) for p in pts for g in GOALS)
    return max(0.0, 1.0 - dist / (PITCH_LENGTH / 2))


def find_sequences(data: dict, min_s: float = 3.0, n_keyframes: int = 5) -> list[Sequence]:
    fps = float(data["video"]["fps"])
    runs: list[list[dict]] = []
    cur: list[dict] = []
    for f in data["frames"]:
        if f["wide"] and (not cur or f["shot_id"] == cur[-1]["shot_id"]):
            cur.append(f)
            continue
        if cur:
            runs.append(cur)
        cur = [f] if f["wide"] else []
    if cur:
        runs.append(cur)

    out = []
    for run in runs:
        dur = (run[-1]["index"] - run[0]["index"]) / fps
        calibrated = [f for f in run if f.get("calibrated")]
        if dur < min_s or len(calibrated) < 0.5 * len(run):
            continue
        pool = calibrated
        picks = np.linspace(0, len(pool) - 1, n_keyframes).round().astype(int)
        keyframes = sorted({pool[i]["index"] for i in picks})
        danger = min(1.0, dur / 10.0) + max(_goal_proximity(f) for f in calibrated)
        out.append(Sequence(run[0]["shot_id"], run[0]["index"], run[-1]["index"], keyframes, round(danger, 3)))
    return out


def pick_for_analysis(seqs: list[Sequence], limit: int = 12) -> list[Sequence]:
    best = sorted(seqs, key=lambda s: -s.danger)[:limit]
    return sorted(best, key=lambda s: s.start_frame)
