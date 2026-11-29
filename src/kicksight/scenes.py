"""Schlüsselszenen finden: Momente, in denen ein Team gegen den Ball kompakt steht oder Lücken lässt."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .tactics import Shape, possession, team_sides, team_shape, visible_min_depth

COMPACT_GAP_M = 10.0
COMPACT_WIDTH_M = 35.0
LINE_GAP_M = 15.0
LATERAL_GAP_M = 14.0
MIN_DURATION_S = 1.0
MAX_PER_KIND_TEAM = 3
MAX_TOTAL = 30
MIN_SPACING_S = 8.0
MIN_PLAYERS_GAP = 8  # Lücken nur bewerten, wenn genug vom Team im Bild ist
BEHIND_BACK_M = 8.0  # Bild muss so weit hinter die Abwehr reichen, sonst ist die echte Kette evtl. nicht im Bild
MAX_MISSES = 3  # so viele Analyse-Frames ohne Befund unterbrechen eine Szene nicht

Kind = Literal["kompakt", "luecke"]


@dataclass
class Scene:
    kind: Kind
    team: int
    start_frame: int
    end_frame: int
    freeze_frame: int
    value_m: float
    score: float
    sub: Literal["line", "lateral"] = "line"  # Lücke zwischen den Ketten oder in der Abwehrkette


def _value(kind: Kind, s: Shape) -> tuple[float, float, str] | None:
    """(angezeigter Wert in m, Stärke) wenn die Bedingung erfüllt ist, sonst None.

    Stärke: je größer, desto deutlicher (kompakt: wie weit unter 10 m; Lücke: wie weit über der Grenze).
    """
    if kind == "kompakt":
        if s.line_gap_m <= COMPACT_GAP_M and s.back_width_m <= COMPACT_WIDTH_M:
            return s.line_gap_m, COMPACT_GAP_M - s.line_gap_m, "line"
        return None
    over_line = s.line_gap_m - LINE_GAP_M
    over_lat = s.max_lateral_gap_m - LATERAL_GAP_M
    if max(over_line, over_lat) <= 0:
        return None
    return (s.line_gap_m, over_line, "line") if over_line >= over_lat else (s.max_lateral_gap_m, over_lat, "lateral")


def _trustworthy(kind: Kind, shape: Shape, frame: dict, side: str, width, height) -> bool:
    """Ist die Abwehrkette wirklich die Abwehrkette? (bei Teilansichten oft nur die tiefsten Sichtbaren)"""
    if kind == "luecke" and shape.n_players < MIN_PLAYERS_GAP:
        return False
    if width and height and frame.get("homography"):
        reach = visible_min_depth(frame["homography"], width, height, side)
        if reach > max(0.0, shape.back_depth_m - BEHIND_BACK_M):
            return False
    return True


def find_scenes(data: dict) -> list[Scene]:
    frames = data["frames"]
    if not frames:
        return []
    fps = float(data["video"]["fps"])
    width, height = data["video"].get("width"), data["video"].get("height")
    sides = team_sides(frames)
    owner = possession(frames)
    scenes: list[Scene] = []
    for kind in ("kompakt", "luecke"):
        for team in (0, 1):
            run: list[tuple[dict, tuple[float, float, str]]] = []

            def close_run():
                if not run:
                    return
                dur = (run[-1][0]["index"] - run[0][0]["index"]) / fps
                if dur >= MIN_DURATION_S:
                    pick = max(run, key=lambda r: r[1][1])  # deutlichster Moment
                    fi = pick[0]
                    if not fi.get("homography"):
                        with_h = [r for r in run if r[0].get("homography")]
                        if not with_h:
                            run.clear()
                            return
                        fi = min(with_h, key=lambda r: abs(r[0]["index"] - pick[0]["index"]))[0]
                    val, strength, sub = pick[1]
                    score = dur * (strength + 1)
                    scenes.append(Scene(kind, team, run[0][0]["index"], run[-1][0]["index"], fi["index"],
                                        round(val, 1), round(score, 2), sub))
                run.clear()

            prev_shot, misses = None, 0
            for f, own in zip(frames, owner):
                if f["shot_id"] != prev_shot:
                    close_run()
                    prev_shot, misses = f["shot_id"], 0
                side = sides(f["time_s"], team)
                ok = None
                if f.get("calibrated") and side and own is not None and own != team:
                    shape = team_shape(f, team, side)
                    if shape is not None and _trustworthy(kind, shape, f, side, width, height):
                        ok = _value(kind, shape)
                if ok is None:
                    misses += 1
                    if misses > MAX_MISSES:
                        close_run()
                else:
                    misses = 0
                    run.append((f, ok))
            close_run()
    return scenes


def select_scenes(scenes: list[Scene], fps: float) -> list[Scene]:
    chosen: list[Scene] = []
    count: dict[tuple[str, int], int] = {}
    for s in sorted(scenes, key=lambda s: -s.score):
        key = (s.kind, s.team)
        if count.get(key, 0) >= MAX_PER_KIND_TEAM or len(chosen) >= MAX_TOTAL:
            continue
        if any(abs(s.freeze_frame - c.freeze_frame) / fps < MIN_SPACING_S for c in chosen):
            continue
        chosen.append(s)
        count[key] = count.get(key, 0) + 1
    return sorted(chosen, key=lambda s: s.freeze_frame)
