from kicksight.colors import color_name
from kicksight.teams import to_lab


def test_basic_colors():
    assert color_name(to_lab((30, 30, 220))) == "rot"
    assert color_name(to_lab((240, 240, 240))) == "weiß"
    assert color_name(to_lab((20, 20, 20))) == "schwarz"
    assert color_name(to_lab((140, 60, 20))) in {"blau", "dunkelblau"}
    assert color_name(to_lab((0, 220, 240))) == "gelb"
    assert color_name(to_lab((40, 160, 40))) == "grün"


def test_real_navy_from_sportschau():
    # gemessene Teamzentren aus dem ersten echten Lauf (FCB rot, KOE dunkelblau)
    assert color_name((110, 165, 154)) == "rot"
    assert color_name((117, 133, 134)) == "dunkel"
