"""Schlüsselszenen finden: Momente, in denen ein Team gegen den Ball kompakt steht oder Lücken lässt."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .tactics import Shape, possession, team_sides, team_shape

COMPACT_GAP_M = 10.0
COMPACT_WIDTH_M = 35.0
LINE_GAP_M = 15.0
LATERAL_GAP_M = 14.0
MIN_DURATION_S = 1.0
MAX_PER_KIND_TEAM = 3
MAX_TOTAL = 30
MIN_SPACING_S = 8.0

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


def _value(kind: Kind, s: Shape) -> tuple[float, float] | None:
    """(angezeigter Wert in m, Stärke) wenn die Bedingung erfüllt ist, sonst None.

    Stärke: je größer, desto deutlicher (kompakt: wie weit unter 10 m; Lücke: wie weit über der Grenze).
    """
    if kind == "kompakt":
        if s.line_gap_m <= COMPACT_GAP_M and s.back_width_m <= COMPACT_WIDTH_M:
            return s.line_gap_m, COMPACT_GAP_M - s.line_gap_m
        return None
    over_line = s.line_gap_m - LINE_GAP_M
    over_lat = s.max_lateral_gap_m - LATERAL_GAP_M
    if max(over_line, over_lat) <= 0:
        return None
    return (s.line_gap_m, over_line) if over_line >= over_lat else (s.max_lateral_gap_m, over_lat)


def find_scenes(data: dict) -> list[Scene]:
    frames = data["frames"]
    if not frames:
        return []
    fps = float(data["video"]["fps"])
    sides = team_sides(frames)
    owner = possession(frames)
    scenes: list[Scene] = []
    for kind in ("kompakt", "luecke"):
        for team in (0, 1):
            run: list[tuple[dict, tuple[float, float]]] = []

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
                    val, strength = pick[1]
                    score = dur * (strength + 1)
                    scenes.append(Scene(kind, team, run[0][0]["index"], run[-1][0]["index"], fi["index"],
                                        round(val, 1), round(score, 2)))
                run.clear()

            prev_shot = None
            for f, own in zip(frames, owner):
                if f["shot_id"] != prev_shot:
                    close_run()
                    prev_shot = f["shot_id"]
                side = sides(f["time_s"], team)
                ok = None
                if f.get("calibrated") and side and own is not None and own != team:
                    shape = team_shape(f, team, side)
                    if shape is not None:
                        ok = _value(kind, shape)
                if ok is None:
                    close_run()
                else:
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
