"""Grundformation je Team schätzen – getrennt mit Ball und gegen den Ball.

Methode (wie in der Analyse-Praxis): Feldspieler eines Teams nach Abstand zum eigenen Tor sortieren,
Linien dort trennen, wo eine deutliche Lücke ist, Spieler je Linie zählen (z. B. 4-4-2). Das wird für
jeden geeigneten Moment gemacht; die häufigste Form gewinnt. TV-Bilder zeigen selten alle Spieler –
deshalb nur Momente mit mindestens 9 erkannten Feldspielern, und das Ergebnis bleibt eine Schätzung.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .pitch import PITCH_LENGTH
from .radar import MARGIN, radar_xy, render_radar
from .tactics import possession, team_sides

MIN_PLAYERS, MAX_PLAYERS = 9, 10  # mehr als 10 Feldspieler = Fehlzuordnung → Moment verwerfen
MIN_SPREAD_M = 18.0  # Team muss über die Tiefe verteilt stehen (nicht alle im Strafraum zusammengedrängt)
GAP_REL, GAP_MIN_M = 0.16, 4.0  # Linientrennung relativ zur Tiefenausdehnung des Teams
MIN_MOMENTS = 8  # erst ab so vielen verlässlichen Momenten wird eine Formation genannt


def line_counts(depths: list[float], gap_m: float | None = None) -> list[int]:
    if not depths:
        return []
    d = sorted(depths)
    thr = gap_m if gap_m is not None else max(GAP_MIN_M, GAP_REL * (d[-1] - d[0]))
    counts, cur = [], 1
    for a, b in zip(d, d[1:]):
        if b - a > thr:
            counts.append(cur)
            cur = 1
        else:
            cur += 1
    counts.append(cur)
    return counts


def _outfield(frame: dict, team: int) -> list[dict]:
    return [d for d in frame["detections"] if d["cls"] == "player" and d.get("role") == "player"
            and d.get("team") == team and d.get("pitch")]


def _depth(x: float, side: str) -> float:
    return x if side == "left" else PITCH_LENGTH - x


def frame_formation(frame: dict, team: int, side: str) -> str | None:
    players = _outfield(frame, team)
    if not MIN_PLAYERS <= len(players) <= MAX_PLAYERS:
        return None
    depths = [_depth(d["pitch"][0], side) for d in players]
    if max(depths) - min(depths) < MIN_SPREAD_M:
        return None
    counts = line_counts(depths)
    if not 3 <= len(counts) <= 4 or max(counts) > 5:
        return None
    return "-".join(str(c) for c in counts)


def estimate(data: dict) -> dict:
    """{team: {"mit_ball": [(form, anzahl)], "gegen_ball": [...], "beispiel": {phase: frame_index}}}"""
    frames = data["frames"]
    sides = team_sides(frames)
    owner = possession(frames)
    result = {}
    for team in (0, 1):
        tally = {"mit_ball": Counter(), "gegen_ball": Counter()}
        best: dict[str, tuple[int, int]] = {}
        for f, o in zip(frames, owner):
            if not f.get("calibrated") or o is None:
                continue
            side = sides(f["time_s"], team)
            if not side:
                continue
            form = frame_formation(f, team, side)
            if not form:
                continue
            phase = "mit_ball" if o == team else "gegen_ball"
            tally[phase][form] += 1
            n = len(_outfield(f, team))
            if n > best.get((phase, form), (0, -1))[0]:
                best[(phase, form)] = (n, f["index"])
        entry = {}
        for phase in ("mit_ball", "gegen_ball"):
            if sum(tally[phase].values()) < MIN_MOMENTS:
                entry[phase] = []  # zu wenige verlässliche Momente – lieber nichts behaupten
                continue
            common = tally[phase].most_common(3)
            entry[phase] = common
            if common:
                entry.setdefault("beispiel", {})[phase] = best[(phase, common[0][0])][1]
        result[team] = entry
    return result


def formation_image(frame: dict, team: int, side: str, color: tuple[int, int, int], width: int = 600) -> np.ndarray:
    """Taktiktafel von oben: Spieler des Teams, Linien verbunden, eigenes Tor immer links."""
    players = _outfield(frame, team)
    img = render_radar([], None, width)

    def pos(d):
        x, y = d["pitch"]
        return (x, y) if side == "left" else (PITCH_LENGTH - x, 68 - y)  # Spielrichtung immer nach rechts

    ordered = sorted(players, key=lambda d: _depth(d["pitch"][0], side))
    counts = line_counts([_depth(d["pitch"][0], side) for d in ordered])  # dieselbe Regel wie bei der Zählung
    lines, k = [], 0
    for c in counts:
        lines.append(ordered[k:k + c])
        k += c
    for line in lines:
        pts = [radar_xy(pos(d), width) for d in sorted(line, key=lambda d: pos(d)[1])]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, (255, 255, 255), 2, cv2.LINE_AA)
    for d in players:
        c = radar_xy(pos(d), width)
        cv2.circle(img, c, 8, color, -1, cv2.LINE_AA)
        cv2.circle(img, c, 8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.arrowedLine(img, (MARGIN + 10, img.shape[0] - 6), (MARGIN + 70, img.shape[0] - 6), (255, 255, 255), 2,
                    cv2.LINE_AA, tipLength=0.3)
    return img
