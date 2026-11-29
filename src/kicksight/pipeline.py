"""Gesamtablauf: Eingabe → Szenen → Erkennung → Teams → Overlays → Ausgabe."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .detect import BallSmoother, Detector
from .draw import draw_frame
from .errors import KicksightError
from .ingest import fetch_video
from .models import FrameResult
from .shots import ShotTracker, is_wide_shot
from .teams import TeamClassifier, TrackTeamVoter, jersey_color
from .video import VideoWriter, probe, read_frames


def _progress(i: int, total: int) -> None:
    pct = int(100 * i / total) if total else 0
    print(f"Frame {i}/{total} ({pct} %)", file=sys.stderr, flush=True)


def run_analysis(
    source: str,
    out_dir: Path = Path("output"),
    max_seconds: float | None = None,
    weights: str = "yolo11m.pt",
    device: str | None = None,
    detector: Detector | None = None,
    cache_dir: Path = Path("cache"),
    team_classifier: TeamClassifier | None = None,
) -> Path:
    video = fetch_video(source, Path(cache_dir))
    info = probe(video)
    total = info.frame_count
    if max_seconds:
        total = min(total, int(round(max_seconds * info.fps)))

    if detector is None:
        print("Lade KI-Modell …", file=sys.stderr)
        from .detect import YoloDetector

        try:
            detector = YoloDetector(weights, device=device)
        except Exception as e:  # z. B. Gewichte nicht ladbar, CUDA-Problem
            raise KicksightError(f"KI-Modell konnte nicht geladen werden: {e}") from e

    result_dir = Path(out_dir) / video.stem
    result_dir.mkdir(parents=True, exist_ok=True)

    shots = ShotTracker()
    ball_smoother = BallSmoother()
    teams = team_classifier or TeamClassifier()
    voter = TrackTeamVoter()
    frames: list[FrameResult] = []

    with VideoWriter(result_dir / "analyse.mp4", info.fps, (info.width, info.height)) as writer:
        for i, frame in read_frames(video, max_seconds):
            if i % 100 == 0:
                _progress(i, total)
            shot_id, cut = shots.update(frame)
            if cut:
                detector.reset()
                ball_smoother.reset()
                voter.reset()
            fr = FrameResult(i, i / info.fps, shot_id, is_wide_shot(frame))
            if not fr.wide:
                frames.append(fr)
                writer.write(frame)
                continue

            dets = detector.detect(frame)
            players = [d for d in dets if d.cls == "player"]
            colors = [jersey_color(frame, d.bbox) for d in players]
            if not teams.fitted:
                for c in colors:
                    if c is not None:
                        teams.add_sample(c)
                if teams.ready:
                    teams.fit()
            if teams.fitted:
                for d, c in zip(players, colors):
                    if c is None:
                        d.team = voter.current(d.track_id) if d.track_id is not None else None
                        continue
                    team = teams.predict(c)
                    d.team = voter.vote(d.track_id, team) if d.track_id is not None else team

            ball = ball_smoother.update(i, dets)
            fr.detections = players + ([ball] if ball is not None else [])
            frames.append(fr)
            writer.write(draw_frame(frame, players, ball))

    _progress(len(frames), len(frames))
    data = {
        "source": source,
        "video": asdict(info),
        "frames": [f.to_dict() for f in frames],
    }
    (result_dir / "tracks.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return result_dir
