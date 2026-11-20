"""Shading cross-check: does the aerial photo agree with the framed layout?

The aerial is lit from one side, so slopes facing away from the sun (north
slopes in the northern hemisphere) are darker and slopes facing it are
lighter. The boundary between two faces of different orientation therefore
shows up as a brightness step in the photo, and the darker slopes give the
clearest ridge and hip lines. This module turns that into a check that runs
beside the geometry rules in qa.py:

  1. Sun fit: brightness of each framed face is fitted with a one-parameter
     lighting model (sun azimuth). A layout whose faces really are the roof's
     planes explains the photo; a wrong layout does not.
  2. Crease support: for every ridge, hip and valley, the brightness step
     across the line is compared with the step the sun model predicts for the
     two faces beside it. Lines whose faces should look different but do not
     are unsupported by the photo.
  3. Unexplained edges: long straight brightness edges inside the roof that
     lie on no framed line are reported (a missing crease, or a wrong one).

Everything is advisory-first: shadows, trees and vents add noise, so most
findings are warnings that lower the attempt's score; only a layout where
most verifiable creases are contradicted by the photo fails.
"""
from __future__ import annotations

import math

import numpy as np

SUN_ELEVATION_DEG = 50.0      # imagery is shot mid-day; only the azimuth matters much
SMOOTH_M = 0.35               # blur before sampling (shingle texture)
ERODE_M = 0.6                 # keep face samples off eaves, walls and creases
CREASE_OFFSET_M = 0.9         # sample this far either side of a crease
SAMPLE_STEP_M = 0.5
MIN_CREASE_FT = 4.0
PRED_MIN = 6.0                # predicted step (gray levels) below this: cannot be verified
SUPPORTED_RATIO = 0.40        # observed >= this share of predicted: crease confirmed
UNSUPPORTED_RATIO = 0.15      # observed below this share: crease not visible
SUN_FIT_MIN_R2 = 0.35         # weaker than this: lighting is not usable (shadows, trees)
FAIL_SUPPORT = 0.35           # supported share of verifiable crease length below this fails
FAIL_MIN_FT = 40.0            # ... when at least this much crease length can be verified
EDGE_MIN_M = 3.0              # an unexplained edge must be at least this long
EDGE_ELONGATION = 4.0
EDGE_GRAD_SIGMA = 3.0         # gradient threshold in robust sigmas


def luminance(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, float)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _face_masks(g, shape, px: float):
    from matplotlib.path import Path
    from scipy import ndimage as ndi
    h, w = shape
    full, core = {}, {}
    it = max(int(round(ERODE_M / px)), 1)
    for fid, poly in g.faces.items():
        P = np.asarray(poly, float)
        if len(P) < 3:
            continue
        y0, y1 = max(int(P[:, 0].min()) - 1, 0), min(int(P[:, 0].max()) + 2, h)
        x0, x1 = max(int(P[:, 1].min()) - 1, 0), min(int(P[:, 1].max()) + 2, w)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ins = Path(np.column_stack([P[:, 1], P[:, 0]])).contains_points(
            np.column_stack([xx.ravel(), yy.ravel()])).reshape(yy.shape)
        m = np.zeros(shape, bool)
        m[y0:y1, x0:x1] = ins
        full[fid] = m
        c = ndi.binary_erosion(m, iterations=it)
        core[fid] = c if c.sum() >= 30 else m
    return full, core


def _normal(az_deg: float, slope_deg: float):
    s, a = math.radians(slope_deg), math.radians(az_deg)
    return np.array([math.sin(s) * math.sin(a), math.sin(s) * math.cos(a), math.cos(s)])


def _sun(alpha_deg: float):
    e, a = math.radians(SUN_ELEVATION_DEG), math.radians(alpha_deg)
    return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])


def fit_sun(face_lum: dict, face_n: dict, normals: dict):
    """Fit lum = a + b * (normal . sun) over faces, weighted by pixel count.
    Returns dict(alpha, a, b, r2) for the best sun azimuth with b > 0, or None."""
    fids = [f for f in face_lum if f in normals]
    if len(fids) < 3:
        return None
    y = np.array([face_lum[f] for f in fids], float)
    w = np.array([face_n[f] for f in fids], float)
    w = w / w.sum()
    best = None
    ybar = float(np.sum(w * y))
    sst = float(np.sum(w * (y - ybar) ** 2))
    if sst < 1e-6:
        return None
    for alpha in range(0, 360, 5):
        s = _sun(alpha)
        x = np.array([normals[f] @ s for f in fids])
        xbar = float(np.sum(w * x))
        vx = float(np.sum(w * (x - xbar) ** 2))
        if vx < 1e-9:
            continue
        b = float(np.sum(w * (x - xbar) * (y - ybar)) / vx)
        if b <= 0:
            continue
        a = ybar - b * xbar
        sse = float(np.sum(w * (y - (a + b * x)) ** 2))
        r2 = 1.0 - sse / sst
        if best is None or r2 > best["r2"]:
            best = {"alpha": float(alpha), "a": a, "b": b, "r2": r2}
    return best


def _sample(img, pts):
    from scipy import ndimage as ndi
    return ndi.map_coordinates(img, [pts[:, 0], pts[:, 1]], order=1, mode="nearest")


def analyze(g, rgb, px: float) -> dict:
    """Run the three shading checks on a framed graph. `rgb` is the aerial on
    the same pixel grid as the graph. Returns a plain dict (see keys below)."""
    from scipy import ndimage as ndi
    lum_raw = luminance(rgb)
    sig = max(SMOOTH_M / px, 0.5)
    lum = ndi.gaussian_filter(lum_raw, sig)
    shape = lum.shape
    full, core = _face_masks(g, shape, px)
    out = {"usable": False, "sun_az": None, "r2": None, "creases": [], "verifiable_ft": 0.0,
           "supported_ft": 0.0, "unsupported_ft": 0.0, "edges": []}
    if len(core) < 3:
        out["reason"] = "too few faces"
        return out
    face_lum, face_n, normals = {}, {}, {}
    for fid, m in core.items():
        face_lum[fid] = float(np.median(lum[m]))
        face_n[fid] = float(m.sum())
        if fid in g.face_azimuth and fid in g.face_slope_deg:
            normals[fid] = _normal(g.face_azimuth[fid], g.face_slope_deg[fid])
    fit = fit_sun(face_lum, face_n, normals)
    if fit is None:
        out["reason"] = "no lighting fit"
        return out
    out["sun_az"], out["r2"] = fit["alpha"], round(fit["r2"], 3)
    pred = {f: fit["b"] * (normals[f] @ _sun(fit["alpha"])) for f in normals}
    out["usable"] = fit["r2"] >= SUN_FIT_MIN_R2
    out["face_lum"] = {int(k): round(v, 1) for k, v in face_lum.items()}
    # ---- crease support ----
    off = CREASE_OFFSET_M / px
    step = max(SAMPLE_STEP_M / px, 1.0)
    for e in g.edges:
        if e.kind not in ("ridge", "hip", "valley") or e.plan_ft < MIN_CREASE_FT:
            continue
        fa = [f for f in e.faces if f in full]
        if len(set(fa)) != 2 or fa[0] not in pred or fa[1] not in pred:
            continue
        a, b = fa[0], fa[1]
        p0, p1 = np.asarray(e.p0, float), np.asarray(e.p1, float)
        L = float(np.hypot(*(p1 - p0)))
        if L < 1e-6:
            continue
        n = max(int(L / step), 2)
        t = np.linspace(0.12, 0.88, n)[:, None]        # stay off the end junctions
        pts = p0 + (p1 - p0) * t
        perp = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / L
        sa, sb = pts + perp * off, pts - perp * off
        def inside(P, fid):
            yy = np.clip(np.round(P[:, 0]).astype(int), 0, shape[0] - 1)
            xx = np.clip(np.round(P[:, 1]).astype(int), 0, shape[1] - 1)
            return full[fid][yy, xx]
        # orient: which side belongs to face a
        if inside(sa, a).sum() + inside(sb, b).sum() >= inside(sa, b).sum() + inside(sb, a).sum():
            pa_, pb_ = sa, sb
        else:
            pa_, pb_ = sb, sa
        ok = inside(pa_, a) & inside(pb_, b)
        if ok.sum() < 3:
            continue
        obs = float(np.median(_sample(lum, pa_[ok]) - _sample(lum, pb_[ok])))
        prd = float(pred[a] - pred[b])
        rec = {"kind": e.kind, "ft": float(e.plan_ft), "pred": round(prd, 1), "obs": round(obs, 1),
               "mid": [float((p0[0] + p1[0]) / 2), float((p0[1] + p1[1]) / 2)], "status": "indeterminate"}
        if abs(prd) >= PRED_MIN:
            ratio = obs / prd
            rec["ratio"] = round(ratio, 2)
            rec["status"] = ("supported" if ratio >= SUPPORTED_RATIO else
                             "unsupported" if ratio < UNSUPPORTED_RATIO else "weak")
            out["verifiable_ft"] += rec["ft"]
            if rec["status"] == "supported":
                out["supported_ft"] += rec["ft"]
            elif rec["status"] == "weak":
                out["supported_ft"] += 0.5 * rec["ft"]
            else:
                out["unsupported_ft"] += rec["ft"]
        out["creases"].append(rec)
    # ---- unexplained long edges ----
    roof = np.zeros(shape, bool)
    for m in full.values():
        roof |= m
    inner = ndi.binary_erosion(roof, iterations=max(int(round(0.8 / px)), 1))
    line = np.zeros(shape, bool)
    for e in g.edges:
        if e.kind in ("ridge", "hip", "valley", "eave", "rake", "flashing", "step_flashing"):
            p0, p1 = np.asarray(e.p0, float), np.asarray(e.p1, float)
            n = max(int(np.hypot(*(p1 - p0))) * 2, 2)
            tt = np.linspace(0, 1, n)[:, None]
            q = np.round(p0 + (p1 - p0) * tt).astype(int)
            q[:, 0] = np.clip(q[:, 0], 0, shape[0] - 1); q[:, 1] = np.clip(q[:, 1], 0, shape[1] - 1)
            line[q[:, 0], q[:, 1]] = True
    near = ndi.distance_transform_edt(~line) * px < 1.0
    sm = ndi.gaussian_filter(lum_raw, max(0.6 / px, 1.0))
    gy, gx = np.gradient(sm)
    gm = np.hypot(gx, gy)
    vals = gm[inner]
    if vals.size > 200:
        med = float(np.median(vals)); mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-6
        thr = med + EDGE_GRAD_SIGMA * mad
        cand = inner & ~near & (gm > thr)
        lab, nl = ndi.label(cand, structure=np.ones((3, 3)))
        for k in range(1, nl + 1):
            ys, xs = np.where(lab == k)
            if len(ys) < 12:
                continue
            C = np.cov(np.vstack([ys, xs]))
            ev = np.sort(np.linalg.eigvalsh(C))[::-1]
            major = 4.0 * math.sqrt(max(ev[0], 0.0)) * px          # ~ full length of a thin line
            elong = math.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9))
            if major >= EDGE_MIN_M and elong >= EDGE_ELONGATION:
                out["edges"].append({"length_ft": round(major * 3.28084, 1),
                                     "mid": [float(ys.mean()), float(xs.mean())]})
    return out


def check(g, rgb, px: float, rep) -> dict | None:
    """Add shading findings to a QAReport. Returns the analysis dict."""
    if rgb is None or getattr(rgb, "shape", None) is None:
        return None
    try:
        res = analyze(g, rgb, px)
    except Exception as exc:                      # a failed photo check never blocks a measurement
        rep.add("shading_check_error", "warn", f"shading check could not run ({type(exc).__name__})")
        return None
    g.info["shading"] = {k: v for k, v in res.items() if k not in ("creases", "edges")}
    if not res["usable"]:
        return res
    ver, sup = res["verifiable_ft"], res["supported_ft"]
    bad = [c for c in res["creases"] if c["status"] == "unsupported"]
    if ver >= FAIL_MIN_FT and sup / ver < FAIL_SUPPORT:
        rep.add("shading_layout_mismatch", "fail",
                f"only {sup:.0f} of {ver:.0f} ft of verifiable ridges/hips show the brightness step the "
                "aerial's lighting predicts: the slope layout disagrees with the photo", None)
    elif bad:
        rep.add("shading_crease_unsupported", "warn",
                f"{len(bad)} ridge/hip line(s) ({sum(c['ft'] for c in bad):.0f} ft) not visible in the aerial lighting",
                tuple(bad[0]["mid"]))
    for ed in res["edges"][:3]:
        rep.add("shading_unexplained_edge", "warn",
                f"a {ed['length_ft']:.0f} ft straight brightness edge in the aerial lies on no framed line "
                "(missing ridge, hip or valley?)", tuple(ed["mid"]))
    return res
