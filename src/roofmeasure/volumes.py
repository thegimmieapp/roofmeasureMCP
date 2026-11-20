"""Roof volumes: several hip roofs side by side are not one L-shaped roof.

A single-pitch framing model assumes one eave height and one pitch over the
whole footprint. A house built from adjoining blocks (a taller centre block
with a lower wing on either side, a second storey over a garage) breaks that
assumption: the blocks have their own ridges, their own eave heights and
often their own pitch, and the straight skeleton of the merged footprint
draws one continuous L with a valley that does not exist.

This module tests the alternative. The footprint is cut along the extensions
of its inside (reflex) corners into rectangular blocks, every candidate cut
set is framed block by block (each block gets its own eave height and
pitch), and the cut set whose roof surface agrees with the elevation model
best is kept, but only when it beats the single-volume model by a clear
margin. Blocks are never invented: the elevation data has to prove them.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np

WALL_STEP_M = 0.5      # a neighbour this much taller makes the shared side a wall
PIECE_MIN_M2 = 8.0            # a block smaller than this is a jog, not a roof volume
PIECE_MIN_WIDTH_M = 2.4       # ... and a block narrower than this cannot carry a hip roof
MAX_REFLEX_FULL = 3           # exhaustive cut search up to this many inside corners
ACCEPT_RATIO = 0.70           # partition score must be at most this share of the single-volume score
ACCEPT_ABS_M = 0.12           # ... and better by at least this much (m of rms + 0.5 p90)
MAX_PIECE_RMS_M = 0.55        # a block the framing model still cannot fit is not an improvement


def _poly_xy(outline_px: np.ndarray):
    from shapely.geometry import Polygon
    p = Polygon(np.column_stack([outline_px[:, 1], outline_px[:, 0]]))
    if not p.is_valid:
        p = p.buffer(0)
    return p


def reflex_vertices(outline_px: np.ndarray) -> list[int]:
    """Indices of inside (reflex) corners of a ring given as (y, x) px."""
    P = np.asarray(outline_px, float)
    n = len(P)
    xy = np.column_stack([P[:, 1], P[:, 0]])
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    sgn = 1.0 if area2 > 0 else -1.0
    out = []
    for i in range(n):
        a, b, c = xy[i - 1], xy[i], xy[(i + 1) % n]
        v1, v2 = b - a, c - b
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if cross * sgn < -1e-6 * max(np.hypot(*v1) * np.hypot(*v2), 1e-9):
            out.append(i)
    return out


def cut_specs(outline_px: np.ndarray) -> list[dict]:
    """One spec per extension of a reflex corner's edges into the polygon:
    the start point v, the direction d, and the direction u / length smax
    along which the cut may slide (along the other edge of that corner)."""
    P = np.asarray(outline_px, float)
    n = len(P)
    xy = np.column_stack([P[:, 1], P[:, 0]])
    specs = []
    for i in reflex_vertices(P):
        v = xy[i]
        for other, slide_to in ((xy[i - 1], xy[(i + 1) % n]), (xy[(i + 1) % n], xy[i - 1])):
            d = v - other
            L = float(np.hypot(*d))
            u = slide_to - v
            Lu = float(np.hypot(*u))
            if L < 1e-9 or Lu < 1e-9:
                continue
            specs.append({"v": v, "d": d / L, "u": u / Lu, "smax": Lu, "s": 0.0, "vert": i})
    return specs


def spec_line(spec: dict, poly):
    """The cut as a LineString clipped at the polygon boundary, or None."""
    from shapely.geometry import LineString, Point
    d, v = spec["d"], spec["v"] + spec["u"] * spec["s"]
    big = float(max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])) * 2.0 + 10.0
    seg = LineString([tuple(v + d * 1e-3), tuple(v + d * big)]).intersection(poly)
    if seg.is_empty:
        return None
    geoms = [seg] if seg.geom_type == "LineString" else [g for g in getattr(seg, "geoms", []) if g.geom_type == "LineString"]
    for g in geoms:
        if g.distance(Point(*v)) < 0.5 and g.length > 5.0:
            end = np.array(g.coords[-1])
            return LineString([tuple(v - d * 0.5), tuple(end + d * 0.5)])
    return None


def _split(poly, lines):
    from shapely.ops import polygonize, unary_union
    if not lines:
        return [poly]
    merged = unary_union([poly.boundary] + list(lines))
    pieces = [g for g in polygonize(merged) if poly.buffer(1e-6).contains(g.representative_point())]
    return pieces or [poly]


def pieces_for(poly, specs, px: float):
    """Rings (y, x px) of the blocks the specs cut the polygon into, or None
    when a block is too small or too narrow to carry a hip roof."""
    lines = [ln for ln in (spec_line(sp, poly) for sp in specs) if ln is not None]
    pieces = _split(poly, lines)
    if len(pieces) < 2:
        return None
    rings = []
    for p in pieces:
        if p.area * px * px < PIECE_MIN_M2:
            return None
        r = p.minimum_rotated_rectangle
        xs, ys = r.exterior.coords.xy
        e1 = math.hypot(xs[1] - xs[0], ys[1] - ys[0]) * px
        e2 = math.hypot(xs[2] - xs[1], ys[2] - ys[1]) * px
        if min(e1, e2) < PIECE_MIN_WIDTH_M:
            return None
        c = np.array(p.exterior.coords)[:-1]
        rings.append(np.column_stack([c[:, 1], c[:, 0]]))
    return rings


def candidate_specs(outline_px: np.ndarray) -> list[list[dict]]:
    """Candidate cut sets (before any sliding): every non-empty subset of the
    cuts for up to MAX_REFLEX_FULL reflex corners, else all cuts together."""
    import copy
    specs = cut_specs(outline_px)
    if not specs:
        return []
    verts = sorted({sp["vert"] for sp in specs})
    if len(verts) <= MAX_REFLEX_FULL:
        out = []
        n = len(specs)
        for mask in range(1, 2 ** n):
            out.append([copy.deepcopy(specs[k]) for k in range(n) if mask >> k & 1])
        return out
    return [copy.deepcopy(specs)]


def candidate_partitions(outline_px: np.ndarray, px: float) -> list[list[np.ndarray]]:
    poly = _poly_xy(outline_px)
    if poly.is_empty or poly.geom_type != "Polygon":
        return []
    out, seen = [], set()
    for specs in candidate_specs(outline_px):
        rings = pieces_for(poly, specs, px)
        if rings is None:
            continue
        key = tuple(sorted((round(float(r[:, 0].mean()), 0), round(float(r[:, 1].mean()), 0)) for r in rings))
        if key in seen:
            continue
        seen.add(key)
        out.append(rings)
    return out


def piece_mask(shape, ring_px: np.ndarray, base: np.ndarray) -> np.ndarray:
    from matplotlib.path import Path as MplPath
    h, w = shape
    y0, y1 = int(max(ring_px[:, 0].min() - 1, 0)), int(min(ring_px[:, 0].max() + 2, h))
    x0, x1 = int(max(ring_px[:, 1].min() - 1, 0)), int(min(ring_px[:, 1].max() + 2, w))
    out = np.zeros(shape, bool)
    if y1 <= y0 or x1 <= x0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ins = MplPath(ring_px[:, ::-1]).contains_points(np.column_stack([xx.ravel(), yy.ravel()])).reshape(yy.shape)
    out[y0:y1, x0:x1] = ins
    return out & base


def frame_blocks(dsm, main, outline_px, px_x, px_y, axis_hint, labels, planes, ground, known, single_score: float):
    """Try the candidate block decompositions, slide each cut to where the
    elevation model says the blocks really meet (the footprint's inside
    corner marks one wall, but a taller block can run past it), and keep the
    best decomposition if it clearly beats the single-volume score. Returns
    (graph, info) or (None, info)."""
    from . import roofgraph as rg
    px = (px_x + px_y) / 2.0
    poly = _poly_xy(outline_px)
    memo: dict = {}

    def eval_specs(specs):
        rings = pieces_for(poly, specs, px)
        if rings is None:
            return None
        key = tuple(sorted((round(float(r[:, 0].mean()), 1), round(float(r[:, 1].mean()), 1), len(r)) for r in rings)) + \
            tuple(sorted(round(float(r[:, 0].min()), 1) for r in rings))
        if key in memo:
            return memo[key]
        subs, masks = [], []
        for ring in rings:
            msk = piece_mask(dsm.shape, ring, main)
            if msk.sum() * px * px < rg.PEEL_MIN_M2 * 0.5:
                memo[key] = None
                return None
            # neighbours split by height: a taller block's wall is a wall side
            # for this block (ridge runs into it); a lower block's is not
            ze_here = rg.eave_height(dsm, msk, px, known)
            taller = np.zeros_like(main)
            lower = np.zeros_like(main)
            for ring2 in rings:
                if ring2 is not ring:
                    m2 = piece_mask(dsm.shape, ring2, main)
                    if rg.eave_height(dsm, m2, px, known) - ze_here >= WALL_STEP_M:
                        taller |= m2
                    else:
                        lower |= m2
            # The plane segmentation spans the blocks (it merged them into one
            # L), so its rake / flat hints are not trusted per block: each block
            # is framed from the elevation model alone; walls shared with a
            # neighbouring block are never gable ends.
            sub = rg.generate_roof(dsm, msk, px_x, px_y, axis_hint=axis_hint, depth=0, labels=None, planes=None,
                                   ground=ground, known=known, partition=False, forbid_gable_near=lower, wall_gable_near=taller)
            if not sub.ok or "fit_rms_m" not in sub.info:
                memo[key] = None
                return None
            subs.append(sub); masks.append(msk)
        w = np.array([float(m.sum()) for m in masks])
        rms = np.array([s.info.get("fit_rms_m", 9.9) for s in subs])
        p90 = np.array([s.info.get("p90_m", 9.9) for s in subs])
        if float(rms.max()) > MAX_PIECE_RMS_M:
            memo[key] = None
            return None
        rms_t = float(np.sqrt(np.sum(w * rms ** 2) / w.sum()))
        p90_t = float(np.sum(w * p90) / w.sum())
        score = rms_t + 0.5 * p90_t + 0.03 * (len(subs) - 2)   # every extra block has to pay for itself
        # Geometry QA on the merged framing: a cut position that yields a
        # sliver facet, an off-bisector hip or an acute corner is not a real
        # building, however well the heights fit.
        from . import qa as _qa
        merged = _merge_blocks(subs, masks, px, {"rms_m": rms_t, "p90_m": p90_t})
        rep = _qa.QAReport()
        _qa.check_graph(merged, px, rep)
        _qa.check_hip_geometry(merged, px, rep)
        score += 0.5 * len([i for i in rep.issues if i.severity == "fail"])
        memo[key] = (score, subs, masks, rms_t, p90_t)
        return memo[key]

    def slide(res, specs):
        """Coordinate descent: slide each cut along its wall (0.5 m steps)."""
        improved, rounds = True, 0
        while improved and rounds < 3:
            improved = False; rounds += 1
            for k in range(len(specs)):
                for s_m in np.arange(0.0, specs[k]["smax"] * px - PIECE_MIN_WIDTH_M, 0.5):
                    if abs(s_m / px - specs[k]["s"]) < 1e-6:
                        continue
                    trial = [dict(sp) for sp in specs]
                    trial[k]["s"] = s_m / px
                    r = eval_specs(trial)
                    if r is not None and r[0] < res[0] - 0.02:
                        res, specs = r, trial
                        improved = True
        return res, specs

    best = None
    tried = 0
    for specs in candidate_specs(outline_px):
        r = eval_specs(specs)
        tried += 1
        if r is None:
            # a cut set that is too tight at s=0 may work once slid; skip it
            continue
        r, sp2 = slide(r, specs)
        if best is None or r[0] < best[0][0]:
            best = (r, sp2)
    info = {"tried": tried, "single_score": round(single_score, 3)}
    if best is None:
        return None, info
    (res, specs) = best
    score, subs, masks, rms_t, p90_t = res
    info.update({"blocks": len(subs), "score": round(score, 3), "rms_m": round(rms_t, 3), "p90_m": round(p90_t, 3),
                 "slides_m": [round(sp["s"] * px, 1) for sp in specs]})
    if not (score <= ACCEPT_RATIO * single_score and single_score - score >= ACCEPT_ABS_M):
        return None, info
    return _merge_blocks(subs, masks, px, info), info


def _merge_blocks(subs, masks, px, info):
    from . import roofgraph as rg
    g = rg.RoofGraph()
    ezs = [s.info.get("eave_z", 0.0) for s in subs]
    base = 1000
    for k, (sub, msk) in enumerate(zip(subs, masks)):
        others = np.zeros_like(msk)
        for j, m in enumerate(masks):
            if j != k:
                others |= m
        rg._merge_sub(g, sub, others, px, base * (k + 1))
        # a block's edge on a shared wall stays an eave (drip edge at each level
        # errs long); _merge_sub marked it flashing: restore it
    for e in g.edges:
        if e.kind == "flashing":
            e.kind = "eave"      # eave run along a wall: drip edge errs long
        # a rake or gable edge against a taller wall stays step flashing
    wts = np.array([float(m.sum()) for m in masks])
    bias = float(np.sum(wts * np.array([abs(s.info.get("bias_m", 0.0)) for s in subs])) / wts.sum())
    g.info = {"blocks": len(subs), "eave_z_blocks": [round(z, 2) for z in ezs],
              "fit_rms_m": info["rms_m"], "p90_m": info["p90_m"], "bias_m": round(bias, 2),
              "rise": max((s.info.get("rise", 0) for s in subs), default=0),
              "gables_chosen": {}, "levels": [s.info for s in subs], "partition": True}
    rg._totals(g)
    return g
