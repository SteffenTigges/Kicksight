"""Gesamtablauf: Eingabe → Szenen → Erkennung → Teams → Glättung → Spielfeld → Ausgabe."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .debug import DebugOutput
from .detect import DEFAULT_WEIGHTS, BallSmoother, Detector
from .errors import KicksightError
from .ingest import fetch_video
from .models import TEAM_OTHER, FrameResult
from .pitch import KeypointFn, PitchCalibrator, on_pitch, to_pitch
from .shots import ShotTracker, is_wide_shot
from .smooth import TrackSmoother
from .teams import TeamClassifier, TrackTeamVoter, jersey_color
from .video import VideoWriter, probe, read_frames


def _progress(i: int, total: int) -> None:
    pct = int(100 * i / total) if total else 0
    print(f"Frame {i}/{total} ({pct} %)", file=sys.stderr, flush=True)


def _load_keypoints(device: str | None) -> KeypointFn | None:
    from .pitch import yolo_keypoints
    from .weights import ensure_weights

    try:
        return yolo_keypoints(ensure_weights("football-pitch-detection.pt"), device)
    except KicksightError as e:
        print(f"Hinweis: Spielfeld-Modell nicht verfügbar, keine Meter-Angaben.\n  {e}", file=sys.stderr)
        return None


DESCRIPTIONS = {"kompakt": "kompakt gegen den Ball", "luecke": "Lücke zwischen/in den Ketten"}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name).strip("-")


def render_scenes(video: Path, data: dict, result_dir: Path, log=print) -> list[Path]:
    """Schlüsselszenen finden, Clips + Standbilder nach `szenen/` schreiben, Übersicht anlegen."""
    from .clips import render_clip
    from .colors import display_bgr
    from .scenes import find_scenes, select_scenes
    from .tactics import team_sides

    out_dir = result_dir / "szenen"
    out_dir.mkdir(exist_ok=True)
    fps = float(data["video"]["fps"])
    scenes = select_scenes(find_scenes(data), fps)
    sides = team_sides(data["frames"])
    lines, paths = [], []
    for n, sc in enumerate(scenes, start=1):
        info = data.get("teams", {}).get(str(sc.team), {})
        name = info.get("name", f"{sc.team + 1}")
        color = display_bgr(info["lab"]) if "lab" in info else None
        t = sc.freeze_frame / fps
        mm, ss = int(t // 60), int(t % 60)
        path = out_dir / f"{n:02d}_{sc.kind}_team-{_safe(name)}_{mm:02d}m{ss:02d}s.mp4"
        side = sides(t, sc.team)
        try:
            render_clip(video, data, sc, path, name, side, color)
        except Exception as e:  # einzelne kaputte Szene darf die Analyse nicht abbrechen
            log(f"Szene {n} übersprungen: {e!r}")
            continue
        paths.append(path)
        lines.append(f"{n:02d}  {mm:02d}:{ss:02d}  Team {name.capitalize():<12} {DESCRIPTIONS[sc.kind]} ({sc.value_m:.0f} m)")
    text = "\n".join(lines) if lines else "Keine passenden Szenen gefunden."
    header = "Schlüsselszenen (Zeit = Stelle im Video)\n\n"
    (out_dir / "uebersicht.txt").write_text(header + text + "\n", encoding="utf-8")
    return paths


def _assign_goalkeepers(field_players, voter: TrackTeamVoter) -> None:
    """Torwart trägt eigene Farben → Team = das Team, dessen Spieler im Bild näher stehen (x-Mittel)."""
    import numpy as np

    means = {}
    for t in (0, 1):
        xs = [d.foot[0] for d in field_players if d.role != "goalkeeper" and d.team == t]
        if xs:
            means[t] = float(np.mean(xs))
    for d in field_players:
        if d.role != "goalkeeper":
            continue
        if means:
            team = min(means, key=lambda t: abs(means[t] - d.foot[0]))
            d.team = voter.vote(d.track_id, team) if d.track_id is not None else team
        else:
            d.team = voter.current(d.track_id) if d.track_id is not None else None


def run_analysis(
    source: str,
    out_dir: Path = Path("output"),
    max_seconds: float | None = None,
    weights: str = DEFAULT_WEIGHTS,
    device: str | None = None,
    detector: Detector | None = None,
    cache_dir: Path = Path("cache"),
    team_classifier: TeamClassifier | None = None,
    keypoint_fn: KeypointFn | None = None,
    debug: bool = False,
    analysis_fps: float = 25.0,
) -> Path:
    video = fetch_video(source, Path(cache_dir))
    info = probe(video)
    total = info.frame_count
    if max_seconds:
        total = min(total, int(round(max_seconds * info.fps)))
    step = max(1, round(info.fps / analysis_fps))

    if detector is None:
        print("Lade KI-Modelle …", file=sys.stderr)
        from .detect import load_detector

        try:
            detector = load_detector(weights, device)
        except KicksightError:
            raise
        except Exception as e:  # z. B. CUDA-Problem
            raise KicksightError(f"KI-Modell konnte nicht geladen werden: {e}") from e
        if keypoint_fn is None:
            keypoint_fn = _load_keypoints(device)

    result_dir = Path(out_dir) / video.stem
    (result_dir / "daten").mkdir(parents=True, exist_ok=True)

    shots = ShotTracker()
    ball_smoother = BallSmoother()
    smoother = TrackSmoother()
    calibrator = PitchCalibrator(keypoint_fn) if keypoint_fn else None
    teams = team_classifier or TeamClassifier()
    voter = TrackTeamVoter()
    frames: list[FrameResult] = []
    dbg = DebugOutput(result_dir, info.fps, (info.width, info.height)) if debug else None
    if dbg:
        dbg.log(f"Quelle: {source}\nVideo: {asdict(info)}\nAnalyse jeden {step}. Frame")

    players, ball, calibrated = [], None, False
    wide_analysed = calibrated_count = 0
    try:
        with VideoWriter(result_dir / "analyse.mp4", info.fps, (info.width, info.height)) as writer:
            for i, frame in read_frames(video, max_seconds):
                if i % 100 == 0:
                    _progress(i, total)
                writer.write(frame)  # Hauptvideo ohne Overlays (Markierungen kommen in Stufe 4)
                shot_id, cut = shots.update(frame)
                if cut:
                    detector.reset()
                    ball_smoother.reset()
                    voter.reset()
                    smoother.reset()
                    if calibrator:
                        calibrator.reset()
                    players, ball, calibrated = [], None, False
                    if dbg:
                        dbg.log(f"{i / info.fps:7.1f}s  Schnitt → Szene {shot_id}")

                wide = is_wide_shot(frame)
                if i % step != 0:
                    if dbg:
                        dbg.add(FrameResult(i, i / info.fps, shot_id, wide), frame, players if wide else [],
                                ball if wide else None, calibrated)
                    continue

                ai = i // step  # Index in Analyse-Frames (für Glättung/Lücken)
                fr = FrameResult(i, i / info.fps, shot_id, wide)
                if not wide:
                    players, ball, calibrated = [], None, False
                    if calibrator:
                        calibrator.reset()  # Zoom ohne Schnitt: alte Kalibrierung passt nicht mehr
                    frames.append(fr)
                    if dbg:
                        dbg.add(fr, frame, [], None, False)
                    continue

                wide_analysed += 1
                dets = detector.detect(frame)
                players = [d for d in dets if d.cls == "player"]
                field_players = [d for d in players if d.role != "referee"]
                colors = [jersey_color(frame, d.bbox) for d in field_players]
                if not teams.fitted:
                    for d, c in zip(field_players, colors):
                        if c is not None and d.role != "goalkeeper":
                            teams.add_sample(c)
                    if teams.ready:
                        teams.fit()
                if teams.fitted:
                    for d, c in zip(field_players, colors):
                        if c is None:
                            d.team = voter.current(d.track_id) if d.track_id is not None else None
                            continue
                        # Fußball-Modell erkennt Schiri/Torwart selbst → Feldspieler sind immer Team 0 oder 1
                        team = teams.predict(c, allow_other=d.role is None)
                        d.team = voter.vote(d.track_id, team) if d.track_id is not None else team
                _assign_goalkeepers(field_players, voter)
                for d in players:
                    if d.role == "referee":
                        d.team = TEAM_OTHER

                players = smoother.apply(ai, players)
                ball = ball_smoother.update(ai, dets)

                H = calibrator.update(ai, frame) if calibrator else None
                calibrated = H is not None
                if calibrated:
                    calibrated_count += 1
                    # Ball: Unterkante der Box (Bodenpunkt), nicht die Mitte
                    pts = [d.foot for d in players] + ([(ball.center[0], ball.bbox[3])] if ball is not None else [])
                    if pts:
                        for d, p in zip(players + ([ball] if ball is not None else []), to_pitch(H, pts)):
                            d.pitch = (float(p[0]), float(p[1])) if on_pitch(p) else None

                fr.calibrated = calibrated
                if calibrated:
                    fr.homography = [[round(float(v), 8) for v in row] for row in H]
                fr.detections = players + ([ball] if ball is not None else [])
                frames.append(fr)
                if dbg:
                    dbg.add(fr, frame, players, ball, calibrated)

    except BaseException as e:
        # Debug-Ausgaben trotzdem abschließen – genau dieser Lauf soll zurückgeschickt werden
        if dbg:
            dbg.log(f"ABBRUCH bei Frame {len(frames)}: {e!r}")
            dbg.close()
            print(f"Zum Zurückschicken: {result_dir / 'debug.zip'}", file=sys.stderr)
        raise

    _progress(total, total)
    team_info = {}
    if teams.fitted:
        from .colors import color_name

        for t in (0, 1):
            lab = teams.center_lab(t)
            team_info[str(t)] = {"lab": [round(float(v), 1) for v in lab], "name": color_name(lab)}
        if team_info["0"]["name"] == team_info["1"]["name"]:
            light = 0 if team_info["0"]["lab"][0] >= team_info["1"]["lab"][0] else 1
            team_info[str(light)]["name"] += " (hell)"
            team_info[str(1 - light)]["name"] += " (dunkel)"
    data = {"source": source, "video": asdict(info), "analysis_step": step, "teams": team_info,
            "frames": [f.to_dict() for f in frames]}
    (result_dir / "daten" / "tracks.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    print("Suche Schlüsselszenen …", file=sys.stderr)
    try:
        clips = render_scenes(video, data, result_dir, log=(dbg.log if dbg else print))
        print(f"{len(clips)} Schlüsselszenen gefunden → {result_dir / 'szenen'}")
    except Exception as e:  # Analyse-Daten und debug.zip trotzdem behalten
        print(f"Hinweis: Schlüsselszenen konnten nicht erstellt werden ({e!r}).", file=sys.stderr)
        if dbg:
            dbg.log(f"Fehler bei Schlüsselszenen: {e!r}")

    pct = round(100 * calibrated_count / wide_analysed) if wide_analysed else 0
    summary = f"Spielfeld erkannt in {pct} % der Weitwinkel-Szenen."
    print(summary)
    if dbg:
        dbg.log(summary)
        dbg.close()
        print(f"Kontrollvideo: {result_dir / 'debug' / 'analyse_debug.mp4'}")
        print(f"Zum Zurückschicken: {result_dir / 'debug.zip'}")
    return result_dir
