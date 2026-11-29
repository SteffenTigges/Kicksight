from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 in Pixeln

TEAM_OTHER = 2  # Schiri, Torwart oder nicht zuordenbar


@dataclass
class Detection:
    bbox: BBox
    cls: Literal["player", "ball"]
    conf: float
    track_id: int | None = None
    team: int | None = None
    role: Literal["player", "goalkeeper", "referee"] | None = None
    pitch: tuple[float, float] | None = None  # Position in Metern auf 105×68 m

    @property
    def foot(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, float(y2))

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class FrameResult:
    index: int
    time_s: float
    shot_id: int
    wide: bool
    detections: list[Detection] = field(default_factory=list)
    calibrated: bool = False
    homography: list[list[float]] | None = None  # Bild → Meter, 3×3

    def to_dict(self) -> dict:
        d = asdict(self)
        for det in d["detections"]:
            det["bbox"] = [round(float(v), 1) for v in det["bbox"]]
            det["conf"] = round(float(det["conf"]), 3)
            if det["pitch"] is not None:
                det["pitch"] = [round(float(v), 2) for v in det["pitch"]]
        d["time_s"] = round(self.time_s, 3)
        return d
