import numpy as np
from PIL import Image

from kicksight.report import make_pdf

A = {"titel": "TEAM DUNKEL – KONTER ZUM 0:1", "bildtext": "Nur zwei sichern ab.", "phase": "Umschalten nach Ballgewinn (Konter)",
     "tortyp": "Konter", "team_im_fokus": "Team Dunkel", "entstehung": "Ballgewinn auf der linken Seite. " * 5,
     "kipp_moment": "Unbedrängt über die Mittellinie.", "gut": "Schnelles Umschalten.", "schlecht": "Restverteidigung zu dünn.",
     "taktische_idee": "Schnell umschalten gegen Team Rot."}


def test_pdf_pages(tmp_path):
    img = tmp_path / "s.jpg"
    Image.fromarray(np.full((1080, 1920, 3), 90, np.uint8)).save(img)
    out = make_pdf([(img, A, 94.0), (img, A, 120.0)], tmp_path / "analyse.pdf", "Bayern – Köln")
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") + data.count(b"/Type/Page") >= 1


def test_pdf_without_scenes(tmp_path):
    out = make_pdf([], tmp_path / "a.pdf", "Spiel", notes=["Claude Code ist nicht installiert"])
    assert out.read_bytes().startswith(b"%PDF")
