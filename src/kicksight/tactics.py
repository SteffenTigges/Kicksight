"""Taktische Auswertung auf den Positionsdaten (Meter): Spielrichtung, Ballbesitz, Ketten."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .pitch import PITCH_LENGTH

HALF = PITCH_LENGTH / 2


def team_sides(frames: list[dict], window_s: float = 45.0) -> Callable[[float, int], str | None]:
    """Seite des eigenen Tors je Team und Zeitpunkt – aus Torwart-Sichtungen (erkennt Seitenwechsel).

    Mehrheit aller Sichtungen im Zeitfenster; schnell über Binärsuche + Präfixsummen (viele Aufrufe)."""
    seen: dict[int, list[tuple[float, str]]] = {0: [], 1: []}
    for f in frames:
        for d in f["detections"]:
            if d.get("role") == "goalkeeper" and d.get("team") in (0, 1) and d.get("pitch"):
                seen[d["team"]].append((f["time_s"], "left" if d["pitch"][0] < HALF else "right"))
    times = {t: [s[0] for s in v] for t, v in seen.items()}
    lefts = {}
    for t, v in seen.items():  # Präfixsumme der „links“-Sichtungen
        acc, pre = 0, [0]
        for _, sd in v:
            acc += sd == "left"
            pre.append(acc)
        lefts[t] = pre
    cache: dict[tuple[float, int], str | None] = {}

    def window(team: int, t: float) -> tuple[int, int]:
        ts = times[team]
        lo, hi = bisect.bisect_left(ts, t - window_s), bisect.bisect_right(ts, t + window_s)
        n_left = lefts[team][hi] - lefts[team][lo]
        return n_left, (hi - lo) - n_left

    def nearest(team: int, t: float) -> tuple[float, str] | None:
        ts = times[team]
        if not ts:
            return None
        i = bisect.bisect_left(ts, t)
        cands = [seen[team][j] for j in (i - 1, i) if 0 <= j < len(ts)]
        return min(cands, key=lambda s: abs(s[0] - t))

    def side(t: float, team: int) -> str | None:
        key = (round(t, 2), team)
        if key in cache:
            return cache[key]
        own_l, own_r = window(team, t)
        oth_l, oth_r = window(1 - team, t)
        votes_left, votes_right = own_l + oth_r, own_r + oth_l  # Gegner-Torwart links → eigenes Tor rechts
        if votes_left != votes_right:
            res = "left" if votes_left > votes_right else "right"
        else:
            own, other = nearest(team, t), nearest(1 - team, t)
            if own and (not other or abs(own[0] - t) <= abs(other[0] - t)):
                res = own[1]
            elif other:
                res = "right" if other[1] == "left" else "left"
            else:
                res = None
        cache[key] = res
        return res

    return side


def possession(frames: list[dict], radius_m: float = 2.5, min_frames: int = 3, hold: int = 25) -> list[int | None]:
    """Team in Ballbesitz je Frame; Wechsel erst nach `min_frames` Frames in Folge."""
    out: list[int | None] = []
    current: int | None = None
    candidate, streak, since_ball = None, 0, 10**9
    shot = None
    for f in frames:
        if f.get("shot_id") != shot:  # neuer Kameraschnitt: Besitz neu bestimmen
            shot, current, candidate, streak, since_ball = f.get("shot_id"), None, None, 0, 10**9
        ball = next((d for d in f["detections"] if d["cls"] == "ball" and d.get("pitch")), None)
        owner = None
        if ball is not None:
            bx, by = ball["pitch"]
            best = radius_m
            for d in f["detections"]:
                if d["cls"] == "player" and d.get("pitch") and d.get("team") in (0, 1):
                    dist = float(np.hypot(d["pitch"][0] - bx, d["pitch"][1] - by))
                    if dist <= best:
                        best, owner = dist, d["team"]
        if owner is not None:
            since_ball = 0
            if owner == current:
                candidate, streak = None, 0
            elif owner == candidate:
                streak += 1
            else:
                candidate, streak = owner, 1
            if current is None or streak >= min_frames:
                current, candidate, streak = owner, None, 0
        else:
            since_ball += 1
            if since_ball > hold:
                current = None
        out.append(current)
    return out


@dataclass
class Shape:
    team: int
    defenders: list[int]
    midfielders: list[int]
    line_gap_m: float
    back_width_m: float
    max_lateral_gap_m: float
    lateral_gap_pair: tuple[int, int] | None
    back_depth_m: float
    n_players: int = 0


def depth(x: float, own_side: str) -> float:
    """Abstand zur eigenen Torlinie in Metern."""
    return x if own_side == "left" else PITCH_LENGTH - x


def team_shape(frame: dict, team: int, own_side: str) -> Shape | None:
    dets = frame["detections"]
    idx = [i for i, d in enumerate(dets)
           if d["cls"] == "player" and d.get("role", "player") == "player" and d.get("team") == team and d.get("pitch")]
    if len(idx) < 6:
        return None
    idx.sort(key=lambda i: depth(dets[i]["pitch"][0], own_side))
    n_back = 4 if len(idx) >= 8 else 3
    defenders = idx[:n_back]
    midfielders = idx[n_back:n_back + 4]
    dd = [depth(dets[i]["pitch"][0], own_side) for i in defenders]
    md = [depth(dets[i]["pitch"][0], own_side) for i in midfielders]
    by_y = sorted(defenders, key=lambda i: dets[i]["pitch"][1])
    ys = [dets[i]["pitch"][1] for i in by_y]
    gaps = np.diff(ys)
    k = int(np.argmax(gaps)) if len(gaps) else 0
    return Shape(
        team=team,
        defenders=defenders,
        midfielders=midfielders,
        line_gap_m=float(np.median(md) - np.median(dd)),
        back_width_m=float(ys[-1] - ys[0]),
        max_lateral_gap_m=float(gaps[k]) if len(gaps) else 0.0,
        lateral_gap_pair=(by_y[k], by_y[k + 1]) if len(gaps) else None,
        back_depth_m=float(np.median(dd)),
        n_players=len(idx),
    )


def visible_min_depth(homography, width: int, height: int, own_side: str) -> float:
    """Wie nah ans eigene Tor reicht das Kamerabild? (kleinster sichtbarer Abstand zur Torlinie, m)

    Nur untere Bildhälfte: oben sind meist Tribüne/Werbebanden, die keinen Feldpunkt ergeben.
    """
    from .pitch import to_pitch

    H = np.asarray(homography, float)
    probe = [(0, height), (width, height), (0, height * 0.55), (width, height * 0.55), (width / 2, height)]
    xs = np.clip(to_pitch(H, probe)[:, 0], 0, PITCH_LENGTH)
    return float(min(depth(x, own_side) for x in xs))
