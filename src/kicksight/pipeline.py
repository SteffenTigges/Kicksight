"""Gesamtablauf: Eingabe → Szenen → Erkennung → Teams → Glättung → Spielfeld → Ausgabe."""
from __future__ import annotations

import json
import shutil
import sys
import time

import cv2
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
from .video import probe, read_frames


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


MAX_SCENES = 8
PARALLEL_CLAUDE = 3
STRUCTURE_PHASES = ("Spielaufbau", "Organisierte Verteidigung")
STRUCTURE_SLOTS = 3
NO_CLAUDE = ("Claude Code ist nicht installiert – Schlüsselszenen werden übersprungen.\n"
             "Anleitung: README, Abschnitt „Claude Code einrichten“.")


def _safe(name: str) -> str:
    import re

    return re.sub(r"-+", "-", "".join(c if c.isalnum() else "-" for c in name)).strip("-")


def _scene_text(a: dict, t: float) -> str:
    rows = [a["titel"], "", f"Stelle im Video: {int(t // 60):02d}:{int(t % 60):02d}  |  {a['phase']}  |  "
            f"Tortyp: {a['tortyp']}  |  Im Fokus: {a['team_im_fokus']}", ""]
    for key, label in (("entstehung", "Entstehung"), ("kipp_moment", "Moment, in dem es kippt"), ("gut", "Gut"),
                       ("schlecht", "Schlecht"), ("taktische_idee", "Taktische Idee")):
        if a.get(key):
            rows += [f"{label}:", a[key], ""]
    return "\n".join(rows)


def _formation_overview(data: dict, formations: dict, out_path: Path) -> tuple[Path, list[str]] | None:
    """Bild mit den geschätzten Grundformationen beider Teams (mit/gegen Ball) + Beschreibungszeilen."""
    import numpy as np

    from .colors import display_bgr
    from .formation import formation_image
    from .package import team_label
    from .tactics import team_sides
    from .text import draw_text

    if not formations:
        return None
    by = {f["index"]: f for f in data["frames"]}
    sides = team_sides(data["frames"])
    tiles, lines = [], []
    for team in (0, 1):
        name = team_label(data, team).capitalize()
        info = data.get("teams", {}).get(str(team), {})
        color = display_bgr(info["lab"]) if "lab" in info else (255, 255, 255)
        for phase, label in (("mit_ball", "mit Ball"), ("gegen_ball", "gegen den Ball")):
            common = formations.get(team, {}).get(phase) or []
            idx = formations.get(team, {}).get("beispiel", {}).get(phase)
            if not common or idx is None:
                lines.append(f"Team {name} {label}: zu wenige Momente mit genug Spielern im Bild.")
                continue
            total = sum(n for _, n in common)
            if common[0][1] / total < 0.4:
                lines.append(f"Team {name} {label}: kein eindeutiges Bild – wechselnd "
                             f"{', '.join(f for f, _ in common)} ({total} Momente).")
                continue
            lines.append(f"Team {name} {label}: meist {common[0][0]} ({common[0][1]} von {total} Momenten)"
                         + (f", sonst {', '.join(f for f, _ in common[1:])}" if len(common) > 1 else ""))
            frame = by[idx]
            side = sides(frame["time_s"], team)
            if not side:  # Spielrichtung unklar → lieber keine (womöglich gespiegelte) Grafik
                continue
            img = formation_image(frame, team, side, color)
            head = np.full((44, img.shape[1], 3), 18, np.uint8)
            head = draw_text(head, f"Team {name} – {label}: {common[0][0]}", (10, 8), 24, (255, 255, 255))
            tiles.append(np.vstack([head, img]))
    if not tiles:
        return None
    if len(tiles) == 1:
        out_path.write_bytes(cv2.imencode(".jpg", tiles[0], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        return out_path, lines
    while len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], 18))
    rows = [np.hstack([tiles[i], np.full((tiles[i].shape[0], 16, 3), 18, np.uint8), tiles[i + 1]])
            for i in range(0, len(tiles), 2)]
    grid = np.vstack([r for pair in zip(rows, [np.full((16, rows[0].shape[1], 3), 18, np.uint8)] * len(rows))
                      for r in pair][:-1])
    out_path.write_bytes(cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return out_path, lines


def render_scenes(video: Path, data: dict, result_dir: Path, log=print) -> list[Path]:
    """Sequenzen → Analyse-Pakete → Claude → Clips, Bilder und Texte in `szenen/`."""
    from .analyst import AnalysisFailed, QuotaError, analyse, find_claude
    from .clips import combine_clips, render_clip
    from .layout import compose, title_card
    from .drawing import render_analysis
    from .package import build_package
    from .sequences import find_sequences, pick_for_analysis

    out_dir = result_dir / "szenen"
    if out_dir.exists():  # alte Szenen eines früheren Laufs entfernen
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    text_dir = out_dir / "texte"  # Textdateien getrennt von Videos/Bildern
    text_dir.mkdir()
    header = "Schlüsselszenen (Zeit = Stelle im Video)\n\n"
    claude = find_claude()
    if not claude:
        print(NO_CLAUDE, file=sys.stderr)
        (text_dir / "uebersicht.txt").write_text(header + NO_CLAUDE + "\n", encoding="utf-8")
        return []

    fps = float(data["video"]["fps"])
    by = {f["index"]: f for f in data["frames"]}
    seqs = pick_for_analysis(find_sequences(data))
    results, notes, fails = [], [], []
    analysen_path = result_dir / "daten" / "analysen.json"
    previous = {}
    if analysen_path.is_file():  # bereits analysierte Szenen nicht noch einmal an Claude schicken
        try:
            previous = {e["key"]: e["analyse"] for e in json.loads(analysen_path.read_text(encoding="utf-8"))
                        if "key" in e}
        except (OSError, json.JSONDecodeError, TypeError):
            previous = {}

    def key(seq) -> str:
        return f"{seq.start_frame}-{seq.end_frame}"

    def save():
        analysen_path.write_text(json.dumps(
            [{"key": key(s), "von_s": s.start_frame / fps, "bis_s": s.end_frame / fps, "paket": str(p.name),
              "analyse": a} for s, p, a in results], ensure_ascii=False, indent=1), encoding="utf-8")

    from .formation import estimate
    from .package import team_label

    try:
        formations = estimate(data)
    except Exception as e:  # Schätzung ist Zugabe
        log(f"Formationsschätzung fehlgeschlagen: {e!r}")
        formations = {}
    hint = {"formation_schaetzung": {
        team_label(data, t): {ph: [f"{f} ({n} Momente)" for f, n in v.get(ph, [])] for ph in ("mit_ball", "gegen_ball")}
        for t, v in formations.items()}} if formations else None

    pkgs = []
    for i, seq in enumerate(seqs, start=1):
        try:
            pkgs.append((seq, build_package(video, data, seq, result_dir / "daten" / "pakete" / f"{i:02d}", hint)))
        except Exception as e:  # ein kaputtes Paket darf die anderen nicht verhindern
            log(f"Paket {i} übersprungen: {e!r}")

    # Bis zu 3 Analysen gleichzeitig – spart viel Wartezeit
    from concurrent.futures import ThreadPoolExecutor, as_completed

    stop = False
    done = 0
    reused = sum(1 for seq, _ in pkgs if key(seq) in previous)
    if reused:
        print(f"{reused} Szenen sind schon von Claude analysiert – werden übernommen.", file=sys.stderr)

    def job(i: int, pkg: Path, seq) -> dict:
        if key(seq) in previous:
            return previous[key(seq)]
        if i <= PARALLEL_CLAUDE:
            time.sleep((i - 1) * 4)  # Starts staffeln: Claude Code schreibt beim Start seine Einstellungen
        try:
            return analyse(pkg, claude)
        except AnalysisFailed as e:
            if "Unerwartete Ausgabe" in str(e):  # einmal wiederholen (z. B. Startkonflikt)
                return analyse(pkg, claude)
            raise

    with ThreadPoolExecutor(max_workers=PARALLEL_CLAUDE) as pool:
        futures = {pool.submit(job, i, pkg, seq): (i, seq, pkg) for i, (seq, pkg) in enumerate(pkgs, start=1)}
        for fut in as_completed(futures):
            i, seq, pkg = futures[fut]
            done += 1
            print(f"Claude-Analyse {done}/{len(pkgs)} fertig", file=sys.stderr, flush=True)
            if stop:
                continue
            try:
                a = fut.result()
            except QuotaError as e:
                msg = f"Claude nicht verfügbar (Kontingent aufgebraucht oder nicht angemeldet): {e}"
                print(msg, file=sys.stderr)
                log(msg)
                notes.append("Hinweis: Nicht alle Szenen konnten analysiert werden (Claude-Limit erreicht oder nicht "
                             "angemeldet). Später einfach dasselbe Video noch einmal starten – es geht dann dort weiter.")
                stop = True
                pool.shutdown(wait=False, cancel_futures=True)
                continue
            except (AnalysisFailed, Exception) as e:  # jeder andere Fehler betrifft nur diese Szene
                if not isinstance(e, AnalysisFailed):
                    e = AnalysisFailed(f"Unerwarteter Fehler: {e!r}")
                print(f"  Szene {i} nicht analysiert: {e}", file=sys.stderr)
                log(f"Szene {i}: {e}")
                fails.append(str(e))
                if len(fails) >= 3 and len(set(fails[-3:])) == 1 and not results:
                    notes.append(f"Hinweis: Claude Code hat dreimal denselben Fehler gemeldet – abgebrochen: {e}")
                    print("Dreimal derselbe Fehler – breche die Claude-Analyse ab.", file=sys.stderr)
                    stop = True
                    pool.shutdown(wait=False, cancel_futures=True)
                continue
            results.append((seq, pkg, a))
            save()
    results.sort(key=lambda r: r[0].start_frame)
    save()

    relevant = sorted([r for r in results if r[2].get("relevant")],
                      key=lambda r: (-r[2].get("wichtigkeit", 1), r[0].start_frame))
    # Bis zu 3 Plätze für Aufbau-/Verteidigungsszenen reservieren – nicht nur Torszenen zeigen
    structure = [r for r in relevant if r[2].get("phase") in STRUCTURE_PHASES][:STRUCTURE_SLOTS]
    chosen = structure + [r for r in relevant if r not in structure][:MAX_SCENES - len(structure)]
    chosen.sort(key=lambda r: r[0].start_frame)
    lines, paths, rendered, scene_nos = [], [], [], []
    for n, (seq, pkg, a) in enumerate(chosen, start=1):
        numbers = {int(k): v for k, v in json.loads((pkg / "nummern.json").read_text(encoding="utf-8")).items()}
        k = min(max(1, int(a.get("freeze_bild", 1))), len(seq.keyframes))
        freeze = seq.keyframes[k - 1]
        frame = by[freeze]
        t = freeze / fps
        slug = _safe(a["titel"].lower())[:45] or "szene"
        path = out_dir / f"{n:02d}_{slug}_{int(t // 60):02d}m{int(t % 60):02d}s.mp4"
        try:
            def annotate(img, f=frame, a=a, nb=numbers, n=n):
                marked, legend = render_analysis(img, f, a, nb, data)
                return compose(marked, a["titel"], a.get("bildtext", ""), legend, label=str(n))

            def plain(img, a=a, n=n):
                return compose(img, a["titel"], label=str(n))

            render_clip(video, fps, freeze, annotate, path, min_start_s=seq.start_frame / fps, frame_fn=plain)
        except Exception as e:  # einzelne kaputte Szene darf die Analyse nicht abbrechen
            log(f"Szene {n} übersprungen: {e!r}")
            continue
        (text_dir / path.with_suffix(".txt").name).write_text(_scene_text(a, t), encoding="utf-8")
        paths.append(path)
        rendered.append((path.with_suffix(".jpg"), a, t))
        scene_nos.append(n)
        lines.append(f"{n:02d}  {int(t // 60):02d}:{int(t % 60):02d}  {a['titel']}\n    {a.get('bildtext', '')}")
    from .report import make_pdf

    try:
        form_img = _formation_overview(data, formations, out_dir / "00_grundformationen.jpg")
        make_pdf(rendered, out_dir / "00_analyse.pdf", video.stem, notes, formation=form_img)
    except Exception as e:  # Bericht ist Zugabe – Szenen bleiben auch ohne PDF
        log(f"PDF-Bericht fehlgeschlagen: {e!r}")
    if paths:
        print("Erstelle Gesamtvideo mit allen Szenen …", file=sys.stderr, flush=True)
        try:
            import numpy as np

            # imdecode statt imread: funktioniert unter Windows auch mit Umlauten im Pfad
            first = cv2.imdecode(np.fromfile(str(paths[0].with_suffix(".jpg")), np.uint8), cv2.IMREAD_COLOR)
            csize = (first.shape[1], first.shape[0])
            cards = [(pp, title_card(csize, f"Szene {sn}  ·  {int(tt // 60):02d}:{int(tt % 60):02d}", aa["titel"],
                                     aa.get("bildtext", "")))
                     for sn, pp, (_, aa, tt) in zip(scene_nos, paths, rendered)]
            intro = title_card(csize, "KICKSIGHT – SPIELANALYSE", video.stem, f"{len(paths)} Schlüsselszenen")
            combine_clips(cards, out_dir / "00_gesamtanalyse.mp4", fps, intro)
        except Exception as e:  # Gesamtvideo ist Zugabe
            log(f"Gesamtvideo fehlgeschlagen: {e!r}")
    text = "\n\n".join(lines) if lines else "Keine aussagekräftigen Szenen gefunden."
    if notes:
        text += "\n\n" + "\n".join(notes)
    (text_dir / "uebersicht.txt").write_text(header + text + "\n", encoding="utf-8")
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


def _scenes_and_publish(video: Path, data: dict, result_dir: Path, dbg, publish_cloud: bool) -> None:
    print("Suche Schlüsselszenen …", file=sys.stderr)
    try:
        clips = render_scenes(video, data, result_dir, log=(dbg.log if dbg else print))
        print(f"{len(clips)} Schlüsselszenen gefunden → {result_dir / 'szenen'}")
    except Exception as e:  # Analyse-Daten und debug.zip trotzdem behalten
        print(f"Hinweis: Schlüsselszenen konnten nicht erstellt werden ({e!r}).", file=sys.stderr)
        if dbg:
            dbg.log(f"Fehler bei Schlüsselszenen: {e!r}")

    if publish_cloud:
        from .sync import publish

        try:
            dest = publish(result_dir)
            msg = (f"Szenen liegen auch in OneDrive: {dest}  (auf dem Handy: OneDrive-App → Kicksight)" if dest
                   else "OneDrive nicht gefunden – Szenen nur im output-Ordner.")
            print(msg)
            if dbg:
                dbg.log(msg)
        except OSError as e:  # OneDrive sperrt Datei, offline, Platte voll …
            print(f"Hinweis: Kopieren nach OneDrive hat nicht geklappt ({e}). Szenen liegen im output-Ordner.",
                  file=sys.stderr)


TRACKS_FORMAT = 2  # erhöhen, wenn sich tracks.json so ändert, dass alte Daten nicht mehr passen


def _load_existing(result_dir: Path, max_seconds, step: int) -> dict | None:
    """Videoanalyse eines früheren Laufs wiederverwenden (z. B. nach erreichtem Claude-Limit)."""
    path = result_dir / "daten" / "tracks.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("analysis_step") != step:
        return None
    if "format" not in data:  # Lauf einer älteren Version: nur übernehmen, wenn er das ganze Video abdeckt
        frames = data.get("frames") or []
        total = data.get("video", {}).get("frame_count", 0)
        if max_seconds is not None or not frames or frames[-1]["index"] < 0.95 * total - step:
            return None
        return data
    if data.get("format") != TRACKS_FORMAT or data.get("max_seconds") != max_seconds:
        return None
    return data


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
    analysis_fps: float = 12.5,
    publish_cloud: bool = True,
    debug_video: bool = False,
    force: bool = False,
) -> Path:
    video = fetch_video(source, Path(cache_dir))
    info = probe(video)
    total = info.frame_count
    if max_seconds:
        total = min(total, int(round(max_seconds * info.fps)))
    step = max(1, round(info.fps / analysis_fps))

    existing = None if force else _load_existing(Path(out_dir) / video.stem, max_seconds, step)
    if existing is not None:
        result_dir = Path(out_dir) / video.stem
        print("Videoanalyse vom letzten Mal gefunden – überspringe sie und mache nur die Szenen (spart viel Zeit).")
        print("(Komplett neu analysieren: --neu)")
        t_start = time.time()
        dbg = DebugOutput(result_dir, info.fps, (info.width, info.height), video=False) if debug else None
        _scenes_and_publish(video, existing, result_dir, dbg, publish_cloud)
        msg = f"Dauer: nur Szenen/Claude {(time.time() - t_start) / 60:.1f} min."
        print(msg)
        if dbg:
            dbg.log(msg)
            dbg.close()
            print(f"Zum Zurückschicken: {result_dir / 'debug.zip'}")
        return result_dir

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
    dbg = DebugOutput(result_dir, info.fps, (info.width, info.height), video=debug_video) if debug else None
    t_start = time.time()
    if dbg:
        dbg.log(f"Quelle: {source}\nVideo: {asdict(info)}\nAnalyse jeden {step}. Frame")

    players, ball, calibrated = [], None, False
    wide_analysed = calibrated_count = 0
    try:
        for i, frame in read_frames(video, max_seconds):
            if i % 100 == 0:
                _progress(i, total)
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
                if dbg and dbg.video:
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
    data = {"format": TRACKS_FORMAT, "source": source, "max_seconds": max_seconds, "video": asdict(info),
            "analysis_step": step, "teams": team_info, "frames": [f.to_dict() for f in frames]}
    stale = result_dir / "daten" / "analysen.json"  # neue Videodaten → alte Claude-Analysen passen nicht mehr
    if stale.exists():
        stale.unlink()
    (result_dir / "daten" / "tracks.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    t_video = time.time() - t_start
    _scenes_and_publish(video, data, result_dir, dbg, publish_cloud)

    t_total = time.time() - t_start
    timing = (f"Dauer: Videoanalyse {t_video / 60:.1f} min, Szenen/Claude {(t_total - t_video) / 60:.1f} min, "
              f"gesamt {t_total / 60:.1f} min.")
    print(timing)
    if dbg:
        dbg.log(timing)

    pct = round(100 * calibrated_count / wide_analysed) if wide_analysed else 0
    summary = f"Spielfeld erkannt in {pct} % der Weitwinkel-Szenen."
    print(summary)
    if dbg:
        dbg.log(summary)
        dbg.close()
        print(f"Kontrollvideo: {result_dir / 'debug' / 'analyse_debug.mp4'}")
        print(f"Zum Zurückschicken: {result_dir / 'debug.zip'}")
    return result_dir
