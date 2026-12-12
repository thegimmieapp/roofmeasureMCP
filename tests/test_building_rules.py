"""US residential building rules added in 0.7.1 (Austin, Dec 12 2026)."""
import numpy as np

from roofmeasure import roofgraph as rg
from roofmeasure import qa
from roofmeasure.pipeline import plane_wireframe_violations


def _scene(flat_rgb=(150, 110, 90), flat_z=3.55):
    h, w = 120, 200
    dsm = np.zeros((h, w)); rgb = np.zeros((h, w, 3), np.uint8)
    pitched = np.zeros((h, w), bool); pitched[10:110, 100:190] = True
    flat = np.zeros((h, w), bool); flat[10:110, 10:100] = True
    dsm[pitched] = 4.2; dsm[flat] = flat_z
    rgb[pitched] = (150, 110, 90)            # tan asphalt shingle
    rgb[flat] = flat_rgb
    return dsm, rgb, pitched, flat


def test_flat_with_same_shingles_at_eave_height_is_not_a_flat_roof():
    dsm, rgb, pitched, flat = _scene()
    keep, why = rg.flat_is_buildable(flat, pitched, dsm, 3.6, 0.1, rgb)
    assert not keep and why["rule"] == "same shingle as pitched roof"


def test_flat_membrane_is_kept():
    dsm, rgb, pitched, flat = _scene(flat_rgb=(200, 200, 205))   # white/grey membrane
    keep, why = rg.flat_is_buildable(flat, pitched, dsm, 3.6, 0.1, rgb)
    assert keep and why["rule"] == "different material"


def test_porch_cover_below_the_eave_is_kept():
    dsm, rgb, pitched, flat = _scene(flat_z=2.9)
    keep, why = rg.flat_is_buildable(flat, pitched, dsm, 3.6, 0.1, rgb)
    assert keep and why["rule"] == "below eave"


def test_outline_corners_are_square_only():
    rep = qa.QAReport()
    # a 45-degree bay: corners of 135 degrees
    ring = np.array([[0, 0], [0, 100], [30, 130], [100, 130], [100, 0]], float)
    qa.check_outline(ring, 0.1, 0.0, rep)
    assert "non_square_corner" in rep.codes("fail")
    rep2 = qa.QAReport()
    sq = np.array([[0, 0], [0, 100], [60, 100], [60, 130], [100, 130], [100, 0]], float)
    qa.check_outline(sq, 0.1, 0.0, rep2)
    assert "non_square_corner" not in rep2.codes()


class _WF:
    def __init__(self, pitches, areas):
        self.face_pitch = pitches; self.face_plan_sqft = areas


class _G:
    unreliable = np.ones((2, 2), bool)


def test_plane_wireframe_violations():
    wf = _WF({1: "0/12", 2: "4/12", 3: "4/12"}, {1: 760.0, 2: 400.0, 3: 400.0})
    assert plane_wireframe_violations(wf, _G())
    ok = _WF({1: "4/12", 2: "4/12"}, {1: 700.0, 2: 700.0})
    assert not plane_wireframe_violations(ok, _G())
    steep = _WF({1: "23/12", 2: "7/12"}, {1: 146.0, 2: 2000.0})
    assert plane_wireframe_violations(steep, None)
