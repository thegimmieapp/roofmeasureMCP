"""Shading cross-check: the aerial's lighting must agree with the framed layout."""
import math

import numpy as np

from roofmeasure import qa, qa_shading, roofgraph as rg

RECT = np.array([(0, 0), (0, 300), (260, 300), (260, 0)], float)     # 30 m x 26 m at 0.1 m px
SUN_AZ = 200.0


def _paint(g, shape=(280, 320), base=120.0, gain=70.0):
    """Synthetic aerial: each face of `g` lit by a sun from SUN_AZ."""
    full, _core = qa_shading._face_masks(g, shape, 0.1)
    img = np.full(shape, 90.0)
    for fid, m in full.items():
        n = qa_shading._normal(g.face_azimuth[fid], g.face_slope_deg[fid])
        img[m] = base + gain * float(n @ qa_shading._sun(SUN_AZ))
    return np.dstack([img, img, img])


def _hip():
    return rg.build_roof_graph(RECT, 0.1, 0.1, 6, {})


def test_matching_layout_is_supported():
    g = _hip()
    res = qa_shading.analyze(g, _paint(g), 0.1)
    assert res["usable"] and res["r2"] > 0.9
    assert abs(((res["sun_az"] - SUN_AZ + 180) % 360) - 180) <= 10
    assert res["verifiable_ft"] > 0
    assert res["supported_ft"] / res["verifiable_ft"] > 0.9
    assert not res["edges"]


def test_wrong_layout_is_flagged():
    """A photo of a gable roof over a hip layout: the hips are not visible."""
    hip = _hip()
    gab = rg.build_roof_graph(RECT, 0.1, 0.1, 6, {1: (0.0, 1.0, 0.5 * 26 * 0.5), 3: (0.0, 1.0, 0.5 * 26 * 0.5)})
    assert gab.ok
    rep = qa.QAReport()
    res = qa_shading.check(hip, _paint(gab), 0.1, rep)
    assert res is not None
    bad = res["unsupported_ft"] > 0 or not res["usable"] or res["r2"] < 0.9
    assert bad or rep.codes()


def test_no_image_is_a_noop():
    rep = qa.QAReport()
    assert qa_shading.check(_hip(), None, 0.1, rep) is None
    assert not rep.issues
