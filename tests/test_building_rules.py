"""US residential building rules and the puzzle layout (0.7.1, Austin, Dec 12 2026)."""
import numpy as np

from roofmeasure import roofgraph as rg
from roofmeasure import qa
from roofmeasure.pipeline import plane_wireframe_violations


def test_outline_corners_are_square_only():
    rep = qa.QAReport()
    ring = np.array([[0, 0], [0, 100], [30, 130], [100, 130], [100, 0]], float)   # 45-degree bay
    qa.check_outline(ring, 0.1, 0.0, rep)
    assert "non_square_corner" in rep.codes("fail")
    rep2 = qa.QAReport()
    sq = np.array([[0, 0], [0, 100], [60, 100], [60, 130], [100, 130], [100, 0]], float)
    qa.check_outline(sq, 0.1, 0.0, rep2)
    assert "non_square_corner" not in rep2.codes()


def test_flat_and_pitched_split_on_one_axis_line():
    h, w = 160, 220
    full = np.zeros((h, w), bool); full[20:140, 20:200] = True
    flat = np.zeros((h, w), bool); flat[20:140, 20:95] = True       # west part flat
    pitched = full & ~flat
    res = rg.split_flat_pitched(full, flat, pitched, 0.0, 0.1)
    assert res is not None
    pp, fp, acc = res
    assert acc > 0.95
    # the cut is one straight line near x = 95, shared by both pieces
    assert abs(fp[:, 1].max() - pp[:, 1].min()) < 2.0
    assert 90 <= pp[:, 1].min() <= 100


def test_core_and_bump():
    # 60 x 100 core with a 20 x 30 bump on the east side
    ring = np.array([[0, 0], [0, 60], [30, 60], [30, 80], [60, 80], [60, 60], [100, 60], [100, 0]], float)
    core, bumps = rg.core_and_bumps(ring, 0.0, 0.1)
    assert len(core) == 4 and len(bumps) == 1
    xs = sorted(set(np.round(core[:, 1])))
    assert xs == [0.0, 60.0]


def test_slope_extension_adds_no_hips_or_valleys():
    # open gable 60 wide (x) x 100 long (y), ridge along y, bump on the east slope
    core = np.array([[0, 0], [0, 60], [100, 60], [100, 0]], float)
    g = rg.build_roof_graph(core, 0.1, 0.1, 4, {0: (0.0, 1.0, 1.0), 2: (0.0, 1.0, 1.0)})
    kinds_before = sorted(e.kind for e in g.edges)
    assert "hip" not in kinds_before
    bump = np.array([[30, 60], [30, 80], [60, 80], [60, 60]], float)
    plan_before = sum(g.face_plan_sqft.values())
    assert rg.add_slope_extension(g, bump, 0.1, 0.1) == 1
    kinds = [e.kind for e in g.edges]
    assert "hip" not in kinds and "valley" not in kinds
    added = sum(g.face_plan_sqft.values()) - plan_before
    assert abs(added - 3.0 * 2.0 * 10.7639) < 1.0          # 3 m x 2 m bump
    eaves = [e for e in g.edges if e.kind == "eave"]
    assert any(min(e.p0[1], e.p1[1]) >= 79 for e in eaves)  # the bump's own lower eave


class _WF:
    def __init__(self, pitches, areas):
        self.face_pitch = pitches; self.face_plan_sqft = areas


def test_plane_wireframe_violations():
    assert plane_wireframe_violations(_WF({1: "23/12", 2: "7/12"}, {1: 146.0, 2: 2000.0}))
    assert not plane_wireframe_violations(_WF({1: "4/12", 2: "0/12"}, {1: 700.0, 2: 700.0}))
