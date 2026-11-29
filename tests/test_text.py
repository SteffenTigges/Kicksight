import numpy as np

from kicksight.text import draw_text


def test_draw_text_umlauts():
    img = np.zeros((100, 400, 3), np.uint8)
    out = draw_text(img, "ÄÖÜ ß Lücke", (10, 10), 30, (255, 255, 255), bg=(0, 0, 0))
    assert out[10:50, 10:250].max() > 200
    assert img.max() == 0
