"""Analyse-Paket je Sequenz: Standbilder mit Spielernummern + Positionsdaten für Claude."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .colors import display_bgr
from .sequences import Sequence
from .tactics import possession, team_sides
from .text import draw_text, text_size
from .video import read_range

IMG_WIDTH = 1100  # reicht für Claude, spart Kontingent


def frames_by_index(data: dict) -> dict[int, dict]:
    return {f["index"]: f for f in data["frames"]}


def seq_frames(data: dict, seq: Sequence) -> list[dict]:
    return [f for f in data["frames"] if seq.start_frame <= f["index"] <= seq.end_frame]


def number_map(data: dict, seq: Sequence) -> dict[int, int]:
    """Nummer (1…N) → Track-ID. Zuerst alle Spieler der Keyframes, dann weitere aus der Sequenz
    (z. B. Passempfänger zwischen zwei Standbildern)."""
    by = frames_by_index(data)
    key_ids = sorted({d["track_id"] for k in seq.keyframes for d in by[k]["detections"]
                      if d["cls"] == "player" and d.get("track_id") is not None})
    from .ballflow import ball_touches

    extra = sorted({t.track_id for t in ball_touches(seq_frames(data, seq))} - set(key_ids))
    return {n: tid for n, tid in enumerate(key_ids + extra, start=1)}


def team_label(data: dict, team) -> str:
    info = data.get("teams", {}).get(str(team)) if team in (0, 1) else None
    return info["name"] if info else "unbekannt"


def team_color(data: dict, team) -> tuple[int, int, int]:
    info = data.get("teams", {}).get(str(team)) if team in (0, 1) else None
    return display_bgr(info["lab"]) if info else (0, 230, 255)


def read_frame(video: Path, index: int, fps: float) -> np.ndarray | None:
    return next(iter(read_range(video, index / fps, index / fps + 1.5 / fps)), None)


def draw_ball(img: np.ndarray, frame: dict) -> np.ndarray:
    """Ball mit weißem Ring und „B“ markieren, damit Claude ihn sicher findet."""
    ball = next((d for d in frame["detections"] if d["cls"] == "ball" and d.get("conf", 0) > 0), None)
    if ball is None:
        return img
    out = img.copy()
    x1, y1, x2, y2 = ball["bbox"]
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    r = max(10, out.shape[0] // 70)
    cv2.circle(out, (cx, cy), r, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r + 3, (0, 0, 0), 1, cv2.LINE_AA)
    size = max(12, out.shape[0] // 50)
    return draw_text(out, "B", (cx + r + 2, cy - r - size), size, (0, 0, 0), bg=(255, 255, 255), pad=2)


def draw_numbers(img: np.ndarray, frame: dict, numbers: dict[int, int], data: dict) -> np.ndarray:
    by_tid = {tid: n for n, tid in numbers.items()}
    out = img.copy()
    size = max(12, out.shape[0] // 45)
    for d in frame["detections"]:
        if d["cls"] != "player" or d.get("track_id") not in by_tid:
            continue
        n = by_tid[d["track_id"]]
        x1, y1, x2, _ = d["bbox"]
        cx, top = int((x1 + x2) / 2), int(y1) - size
        color = team_color(data, d.get("team")) if d.get("role") != "referee" else (0, 230, 255)
        r = int(size * 0.9)
        cv2.circle(out, (cx, top), r, color, -1, cv2.LINE_AA)
        cv2.circle(out, (cx, top), r, (0, 0, 0), 2, cv2.LINE_AA)
        tw, th = text_size(str(n), size)
        txt = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
        out = draw_text(out, str(n), (cx - tw // 2, top - th // 2 - size // 6), size, txt)
    return out


def build_package(video: Path, data: dict, seq: Sequence, out_dir: Path, extra: dict | None = None) -> Path:
    if out_dir.exists():  # Reste früherer Läufe entfernen, sonst liest Claude alte Bilder
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(data["video"]["fps"])
    by = frames_by_index(data)
    numbers = number_map(data, seq)
    by_tid = {tid: n for n, tid in numbers.items()}
    owner = dict(zip([f["index"] for f in data["frames"]], possession(data["frames"])))
    sides = team_sides(data["frames"])
    t_mid = (seq.start_frame + seq.end_frame) / 2 / fps

    from .ballflow import ball_events, ball_touches, nearest_opponent

    frames = seq_frames(data, seq)
    touches = ball_touches(frames)
    nr = lambda tid: by_tid.get(tid)  # noqa: E731
    ballverlauf = [{"nr": nr(t.track_id), "team": team_label(data, t.team), "von_s": round(t.start / fps, 2),
                    "bis_s": round(t.end / fps, 2)} for t in touches]
    ereignisse = [{"art": "Pass" if e.kind == "pass" else "Ballbesitzwechsel", "von_nr": nr(e.from_tid),
                   "zu_nr": nr(e.to_tid), "von_team": team_label(data, e.team_from), "zu_team": team_label(data, e.team_to),
                   "zeit_s": round(e.start / fps, 2)} for e in ball_events(touches)]

    def holder(frame: dict) -> int | None:
        t = next((t for t in touches if t.start <= frame["index"] <= t.end), None)
        return nr(t.track_id) if t else None

    bilder = []
    for k, idx in enumerate(seq.keyframes, start=1):
        frame = by[idx]
        img = read_frame(video, idx, fps)
        if img is None:
            continue
        img = draw_numbers(draw_ball(img, frame), frame, numbers, data)
        scale = IMG_WIDTH / img.shape[1]
        img = cv2.resize(img, (IMG_WIDTH, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        (out_dir / f"bild{k}.jpg").write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        spieler = []
        for d in frame["detections"]:
            if d["cls"] == "player" and d.get("track_id") in by_tid:
                entry = {
                    "nr": by_tid[d["track_id"]],
                    "team": "Schiedsrichter" if d.get("role") == "referee" else team_label(data, d.get("team")),
                    "rolle": {"goalkeeper": "Torwart", "referee": "Schiedsrichter"}.get(d.get("role"), "Feldspieler"),
                    "x": round(d["pitch"][0], 1) if d.get("pitch") else None,
                    "y": round(d["pitch"][1], 1) if d.get("pitch") else None,
                }
                near = nearest_opponent(frame, d)
                if near and near[0].get("track_id") in by_tid:
                    entry["naechster_gegner"] = {"nr": by_tid[near[0]["track_id"]], "abstand_m": round(near[1], 1)}
                spieler.append(entry)
        ball = next((d["pitch"] for d in frame["detections"] if d["cls"] == "ball" and d.get("pitch")), None)
        o = owner.get(idx)
        bilder.append({
            "bild": f"bild{k}.jpg",
            "zeit_s": round(frame["time_s"], 2),
            "ballbesitz_geschaetzt": team_label(data, o) if o is not None else "unklar",
            "ballfuehrer_nr_laut_daten": holder(frame),
            "ball": [round(ball[0], 1), round(ball[1], 1)] if ball else None,
            "spieler": sorted(spieler, key=lambda s: s["nr"]),
        })

    richtung = {}
    for t in (0, 1):
        s = sides(t_mid, t)
        if s:
            richtung[team_label(data, t)] = "verteidigt das Tor links (x = 0)" if s == "left" else \
                "verteidigt das Tor rechts (x = 105)"
    daten = {
        "teams": [team_label(data, 0), team_label(data, 1)],
        "spielrichtung": richtung or "unbekannt",
        "sequenz": {"von_s": round(seq.start_frame / fps, 1), "bis_s": round(seq.end_frame / fps, 1)},
        "ballverlauf_laut_daten": ballverlauf,
        "paesse_und_ballverluste_laut_daten": ereignisse,
        "bilder": bilder,
    }
    if extra:
        daten.update(extra)
    (out_dir / "daten.json").write_text(json.dumps(daten, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "nummern.json").write_text(json.dumps({str(n): t for n, t in numbers.items()}), encoding="utf-8")
    return out_dir
