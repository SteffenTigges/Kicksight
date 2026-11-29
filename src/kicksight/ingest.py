"""Eingabe: lokale Videodatei oder YouTube-Link (Download per yt-dlp)."""
from __future__ import annotations

import re
from pathlib import Path

import imageio_ffmpeg
import yt_dlp

from .errors import KicksightError

_PARTIAL = re.compile(r"\.f\d+\.mp4$")

FORMAT = "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b"


def _is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _cached(cache_dir: Path, video_id: str) -> Path | None:
    if not cache_dir.is_dir():
        return None
    for p in cache_dir.iterdir():
        # Teilstücke abgebrochener Downloads (z. B. "Titel [id].f137.mp4") ignorieren
        if f"[{video_id}]" in p.name and p.suffix == ".mp4" and not _PARTIAL.search(p.name):
            return p
    return None


def fetch_video(source: str, cache_dir: Path) -> Path:
    if not _is_url(source):
        path = Path(source).expanduser()
        if not path.is_file():
            raise KicksightError(f"Datei nicht gefunden: {source}")
        return path

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": FORMAT,
        "outtmpl": str(cache_dir / "%(title).80s [%(id)s].%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(source, download=False)
            hit = _cached(cache_dir, info["id"])
            if hit:
                print(f"Video schon im Cache: {hit.name}")
                return hit
            print(f"Lade Video herunter: {info.get('title', source)} …")
            done = ydl.extract_info(source, download=True)
            for dl in (done or {}).get("requested_downloads") or []:
                fp = Path(dl.get("filepath", ""))
                if fp.is_file():
                    return fp
    except yt_dlp.utils.DownloadError as e:
        reason = str(e).replace("ERROR: ", "").strip()
        raise KicksightError(
            f"Download fehlgeschlagen: {reason}. Prüfe den Link oder lade das Video manuell herunter."
        ) from e
    hit = _cached(cache_dir, info["id"])
    if not hit:
        raise KicksightError("Download fehlgeschlagen: Datei wurde nicht gespeichert.")
    return hit
