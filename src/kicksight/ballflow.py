"""Wer hatte wann den Ball? Ballbesitz je Spieler, Pässe und Ballverluste – aus den Tracking-Daten.

Damit muss Claude Ballwege nicht aus Standbildern erraten.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Touch:
    """Ein Spieler hat den Ball von `start` bis `end` (Frame-Indizes)."""
    track_id: int
    team: int | None
    start: int
    end: int


def _owner(frame: dict, radius_m: float) -> tuple[int, int | None] | None:
    ball = next((d for d in frame["detections"] if d["cls"] == "ball" and d.get("pitch") and d.get("conf", 0) > 0), None)
    if ball is None:
        return None
    bx, by = ball["pitch"]
    best, who = radius_m, None
    for d in frame["detections"]:
        if d["cls"] == "player" and d.get("pitch") and d.get("track_id") is not None and d.get("role") != "referee":
            dist = float(np.hypot(d["pitch"][0] - bx, d["pitch"][1] - by))
            if dist <= best:
                best, who = dist, (d["track_id"], d.get("team"))
    return who


def ball_touches(frames: list[dict], radius_m: float = 2.0, min_frames: int = 3) -> list[Touch]:
    """Zusammenhängende Ballbesitz-Abschnitte je Spieler. Kurze Zufallsnähe (Ball fliegt über einen
    Spieler hinweg) zählt nicht; das Team eines Abschnitts ist die Mehrheit seiner Zuordnungen."""
    runs: list[list] = []  # [track_id, start, end, frames, team_votes]
    for f in frames:
        who = _owner(f, radius_m)
        if who is None:
            continue
        tid, team = who
        if runs and runs[-1][0] == tid:
            r = runs[-1]
            r[2] = f["index"]
            r[3] += 1
            r[4].append(team)
        else:
            runs.append([tid, f["index"], f["index"], 1, [team]])
    # 1) Einzelbild-Störungen entfernen, 2) gleiche Spieler wieder zusammenfügen, 3) Mindestdauer prüfen
    merged: list[list] = []
    for r in (r for r in runs if r[3] > 1):
        if merged and merged[-1][0] == r[0]:
            m = merged[-1]
            m[2], m[3] = r[2], m[3] + r[3]
            m[4] += r[4]
        else:
            merged.append(list(r))
    out: list[Touch] = []
    for tid, start, end, n, votes in merged:
        if n < min_frames:
            continue
        known = [v for v in votes if v is not None]
        team = max(set(known), key=known.count) if known else None
        out.append(Touch(tid, team, start, end))
    return out


@dataclass
class BallEvent:
    kind: str  # "pass" (gleiches Team) oder "wechsel" (Ballverlust/-gewinn)
    from_tid: int
    to_tid: int
    team_from: int | None
    team_to: int | None
    start: int  # letzter Frame beim Passgeber
    end: int  # erster Frame beim Empfänger


def ball_events(touches: list[Touch]) -> list[BallEvent]:
    ev = []
    for a, b in zip(touches, touches[1:]):
        same = a.team is not None and a.team == b.team
        ev.append(BallEvent("pass" if same else "wechsel", a.track_id, b.track_id, a.team, b.team, a.end, b.start))
    return ev


def ball_path(frames: list[dict], start: int, end: int) -> list[tuple[float, float]]:
    """Ballpositionen (Meter) zwischen zwei Frame-Indizes."""
    pts = []
    for f in frames:
        if start <= f["index"] <= end:
            b = next((d for d in f["detections"] if d["cls"] == "ball" and d.get("pitch") and d.get("conf", 0) > 0), None)
            if b:
                pts.append(tuple(b["pitch"]))
    return pts


def nearest_opponent(frame: dict, det: dict) -> tuple[dict, float] | None:
    if not det.get("pitch") or det.get("team") not in (0, 1):
        return None
    best = None
    for d in frame["detections"]:
        if d["cls"] == "player" and d.get("team") == 1 - det["team"] and d.get("pitch") and d.get("role") != "referee":
            dist = float(np.hypot(d["pitch"][0] - det["pitch"][0], d["pitch"][1] - det["pitch"][1]))
            if best is None or dist < best[1]:
                best = (d, dist)
    return best
