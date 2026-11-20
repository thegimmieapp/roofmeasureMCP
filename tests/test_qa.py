"""Geometry QA: construction rules and the roof-block detector."""
import numpy as np

from roofmeasure import qa, roofgraph as rg


def _hip(outline, rise=6):
    return rg.build_roof_graph(np.array(outline, float), 0.1, 0.1, rise, {})


RECT = [(0, 0), (0, 300), (260, 300), (260, 0)]          # 30 m x 26 m at 0.1 m px


def test_rectangular_hip_passes():
    g = _hip(RECT)
    rep = qa.review(g, np.array(RECT, float), 0.1, 0.0)
    assert rep.passed, rep.to_dict()


def test_hips_are_equal_on_a_square():
    g = _hip([(0, 0), (0, 200), (200, 200), (200, 0)])
    hips = sorted(round(e.length_ft, 1) for e in g.edges if e.kind == "hip")
    assert len(hips) == 4 and max(hips) - min(hips) < 0.2


def test_acute_corner_fails():
    tri = np.array([(0, 0), (0, 300), (200, 100)], float)
    rep = qa.QAReport()
    qa.check_outline(tri, 0.1, 0.0, rep)
    assert "acute_corner" in rep.codes("fail")


def test_off_axis_edge_fails():
    poly = np.array([(0, 0), (0, 300), (150, 300), (260, 120), (260, 0)], float)
    rep = qa.QAReport()
    qa.check_outline(poly, 0.1, 0.0, rep)
    assert any(c in rep.codes("fail") for c in ("off_axis_edge", "acute_corner"))


def test_off_bisector_hip_fails():
    g = _hip(RECT)
    for e in g.edges:
        if e.kind == "hip":
            e.p1 = (e.p1[0], e.p1[1] + 25)                  # drag one hip end off the bisector
            break
    rep = qa.QAReport()
    qa.check_hip_geometry(g, 0.1, rep)
    assert "hip_off_bisector" in rep.codes("fail")


def test_orthogonalize_snaps_to_right_angles():
    noisy = np.array([(0, 0), (3, 300), (260, 297), (258, 2)], float)
    sq = rg.orthogonalize_outline(noisy, 0.0, 0.1)
    assert min(qa.interior_angles(sq)) > 89.0 and max(qa.interior_angles(sq)) < 91.0


def _blocks_dsm():
    """Three hip roofs side by side on one L footprint, each with its own eave
    height (the 231 S Hickory St layout): one L model cannot fit it."""
    n, px = 520, 0.1
    z = np.zeros((n, n))
    ground = np.zeros((n, n))
    yy, xx = np.mgrid[0:n, 0:n]
    def pyramid(y0, y1, x0, x1, ze, tan):
        inside = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        d = np.minimum.reduce([yy - y0, y1 - 1 - yy, xx - x0, x1 - 1 - xx]) * px
        return inside, ze + tan * d
    for box, ze in (((100, 360, 100, 330), 2.8), ((100, 360, 330, 530 - 10), 4.3), ((360, 450, 330, 510), 2.8)):
        ins, h = pyramid(*box, ze, 4 / 12.0)
        z[ins] = h[ins]
    return z, ground, px


def test_three_blocks_are_framed_separately():
    z, ground, px = _blocks_dsm()
    foot = z > 2.0
    g, rep, log = qa.generate_with_qa(z, foot, px, px, 0.0, None, None, ground, np.ones_like(foot))
    assert g.ok
    assert (g.info.get("blocks") or 1) >= 2, log
    assert rep.passed, rep.to_dict()
