"""Geometry QA gate and iteration loop for the framing model.

A roof diagram has to be something a framer could build. This module checks
a generated roof graph against construction rules, and drives a repair loop:
build, review, and when the review fails, rebuild with the next repair until
the model passes or the options run out (the best attempt is then kept and
flagged for field verification instead of being presented as clean).

Rules (each issue carries a code, severity and message):

  acute_corner        an eave/rake outline corner under 90 degrees (89 with
                      tolerance). No house is framed with a knife-edge corner;
                      a 45 degree bay turns 135 degrees, never 45.
  off_axis_edge       an outline edge that is neither on a building axis nor
                      at 45 degrees to it, longer than 1 m.
  minor_jog           a jog or bump in the eave line smaller than a framer
                      would build (under ~0.9 m deep).
  hip_off_bisector    a hip from a square eave corner that is not at 45/45 degrees:
                      the faces of an equal-pitch hip roof are congruent.
  sliver_facet        a roof facet under 1.5 m2 or narrower than 0.5 m.
  shading_*           the aerial's lighting disagrees with the layout (see qa_shading.py).
  dangling_crease     a ridge, hip or valley end that touches nothing.
  edge_angle          an outline corner in the *graph* (eave/rake meeting
                      eave/rake) under 90 degrees.
  multi_level_suspected  the single-pitch model disagrees with the elevation
                      model by more than 0.5 m rms (or 0.9 m at the 90th
                      percentile): several roof levels or blocks are likely.
  completed_visible_eave  tree-line completion was applied although the eave
                      line is visible.

  non_square_corner   an outline corner that is not 90 (outside) or 270 (inside)
                      degrees. Production US homes are framed square.

Severity "fail" blocks a clean pass; "warn" is reported only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MIN_CORNER_DEG = 89.0
MAX_CORNER_DEV_DEG = 1.0     # outline corners are 90 (outside) or 270 (inside) degrees only
ALLOW_BAY_45 = False          # see wireframe.ALLOW_45_EAVES
OFF_AXIS_TOL_DEG = 8.0
BAY_ANGLE_DEG = 45.0
BAY_TOL_DEG = 5.0
MIN_JOG_M = 0.9
SLIVER_M2 = 1.5
FIT_RMS_FAIL_M = 0.50
FIT_P90_FAIL_M = 0.90


@dataclass
class Issue:
    code: str
    severity: str            # fail | warn
    message: str
    where: tuple | None = None


@dataclass
class QAReport:
    passed: bool = True
    issues: list = field(default_factory=list)
    attempt: str = ""
    score: float = 0.0       # lower is better: 10 per fail, 1 per warn

    def add(self, code, severity, message, where=None):
        self.issues.append(Issue(code, severity, message, where))

    def finish(self):
        self.score = sum(10.0 if i.severity == "fail" else 1.0 for i in self.issues)
        self.passed = not any(i.severity == "fail" for i in self.issues)
        return self

    def codes(self, severity=None):
        return [i.code for i in self.issues if severity is None or i.severity == severity]

    def to_dict(self):
        return {"passed": self.passed, "attempt": self.attempt, "score": self.score,
                "issues": [{"code": i.code, "severity": i.severity, "message": i.message,
                            "where": list(i.where) if i.where else None} for i in self.issues]}


# ------------------------------------------------------------ outline rules

def interior_angles(outline_px: np.ndarray) -> list[float]:
    """Interior angle (degrees, 0..360) at every vertex of a (y, x) px ring."""
    P = np.asarray(outline_px, float)
    n = len(P)
    xy = np.column_stack([P[:, 1], -P[:, 0]])
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    sgn = 1.0 if area2 > 0 else -1.0
    out = []
    for i in range(n):
        a, b, c = xy[i - 1], xy[i], xy[(i + 1) % n]
        v1, v2 = b - a, c - b
        turn = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2)) * sgn   # +: convex
        out.append(180.0 - turn)
    return out


def check_outline(outline_px: np.ndarray, px: float, axis_deg: float | None, rep: QAReport) -> None:
    P = np.asarray(outline_px, float)
    n = len(P)
    if n < 3:
        return
    ang = interior_angles(P)
    for i, a in enumerate(ang):
        if a < MIN_CORNER_DEG:
            rep.add("acute_corner", "fail",
                    f"outline corner of {a:.0f} degrees at ({P[i][1] * px:.1f} m, {P[i][0] * px:.1f} m): "
                    "eave and rake lines may not meet at less than 90 degrees", (P[i][0], P[i][1]))
    for i, a in enumerate(ang):
        dev = min(abs(a - 90.0), abs(a - 270.0))
        if a >= MIN_CORNER_DEG and dev > MAX_CORNER_DEV_DEG + 2.0 and not ALLOW_BAY_45:
            rep.add("non_square_corner", "fail",
                    f"outline corner of {a:.0f} degrees: eaves meet at 90 degrees only (outside 90, inside 270)",
                    (P[i][0], P[i][1]))
    th = math.radians(axis_deg or 0.0)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        d = b - a
        L = math.hypot(*d) * px
        if L < 1.0:
            continue
        ed = math.degrees(math.atan2(d[0], d[1])) - (axis_deg or 0.0)
        off = abs(((ed + 45.0) % 90.0) - 45.0)               # distance to the nearest axis
        if axis_deg is not None and off > OFF_AXIS_TOL_DEG and (not ALLOW_BAY_45 or abs(off - BAY_ANGLE_DEG) > BAY_TOL_DEG):
            rep.add("off_axis_edge", "fail",
                    f"outline edge of {L:.1f} m runs {off:.0f} degrees off the building axes", ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    # jogs: a short edge between two parallel neighbours
    lens = [math.hypot(*(P[(i + 1) % n] - P[i])) * px for i in range(n)]
    for i in range(n):
        if lens[i] < MIN_JOG_M and n > 4:
            u, v = P[i] - P[i - 1], P[(i + 2) % n] - P[(i + 1) % n]
            nu, nv = math.hypot(*u), math.hypot(*v)
            if nu > 1e-9 and nv > 1e-9 and abs((u @ v) / (nu * nv)) > 0.9:
                rep.add("minor_jog", "fail", f"eave-line jog of {lens[i]:.1f} m is smaller than a framer builds",
                        ((P[i][0] + P[(i + 1) % n][0]) / 2, (P[i][1] + P[(i + 1) % n][1]) / 2))


# ------------------------------------------------------------ graph rules

def check_graph(g, px: float, rep: QAReport) -> None:
    pts = {}

    def key(p):
        return (round(p[0] / 2.0), round(p[1] / 2.0))
    out_kinds = ("eave", "rake", "flashing", "step_flashing")
    crease = ("ridge", "hip", "valley")
    node = {}
    for e in g.edges:
        for p in (e.p0, e.p1):
            node.setdefault(key(p), []).append(e)
    # outline corners inside the graph
    for k, es in node.items():
        outs = [e for e in es if e.kind in out_kinds]
        if len(outs) == 2 and not any(e.kind in crease for e in es):
            e1, e2 = outs
            shared = _shared_point(e1, e2)
            if shared is None:
                continue
            v1 = np.array(e1.p1 if e1.p0 == shared else e1.p0) - np.array(shared)
            v2 = np.array(e2.p1 if e2.p0 == shared else e2.p0) - np.array(shared)
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1 @ v2) / (n1 * n2)))))
            if ang < MIN_CORNER_DEG:
                rep.add("edge_angle", "fail",
                        f"{e1.kind} meets {e2.kind} at {ang:.0f} degrees", tuple(shared))
    # dangling creases
    for e in g.edges:
        if e.kind not in crease:
            continue
        for p in (e.p0, e.p1):
            es = node.get(key(p), [])
            others = [o for o in es if o is not e]
            if not others:
                rep.add("dangling_crease", "fail", f"{e.kind} ends at nothing", tuple(p))
    check_hip_geometry(g, px, rep)
    for fid, area in g.face_plan_sqft.items():
        if area < SLIVER_M2 * 10.7639:
            rep.add("sliver_facet", "fail", f"facet {fid} is only {area:.0f} sq ft in plan")


HIP_ANGLE_TOL_DEG = 4.0


def check_hip_geometry(g, px: float, rep: QAReport) -> None:
    """Equal-pitch roof planes meet on a 45 degree line in plan: a hip that
    leaves a 90 degree eave corner has to bisect it, so the two planes it
    separates rise at the same slope (a square pyramid's four faces are
    congruent, and the four hips are equal). A hip off the bisector means
    one of its two planes is steeper than the other: not one pitch, not a
    buildable hip. Applies to hips starting on an outline corner whose two
    eaves are perpendicular; gable and valley geometry is exempt."""
    outline_kinds = ("eave", "rake", "flashing", "step_flashing")
    ends = {}
    for e in g.edges:
        if e.kind in outline_kinds:
            for p in (e.p0, e.p1):
                ends.setdefault((round(p[0] / 2.0), round(p[1] / 2.0)), []).append(e)
    for h in g.edges:
        if h.kind != "hip":
            continue
        for p, q in ((h.p0, h.p1), (h.p1, h.p0)):
            es = ends.get((round(p[0] / 2.0), round(p[1] / 2.0)), [])
            eaves = [e for e in es if e.kind == "eave"]
            if len(eaves) != 2:
                continue
            vs = []
            for e in eaves:
                o = e.p1 if math.hypot(e.p0[0] - p[0], e.p0[1] - p[1]) < 2.5 else e.p0
                vs.append(np.array(o, float) - np.array(p, float))
            n1, n2 = math.hypot(*vs[0]), math.hypot(*vs[1])
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            if abs(float(vs[0] @ vs[1]) / (n1 * n2)) > 0.1:       # corner is not square
                continue
            hv = np.array(q, float) - np.array(p, float)
            nh = math.hypot(*hv)
            if nh < 1e-9:
                continue
            a1 = math.degrees(math.acos(max(-1.0, min(1.0, float(hv @ vs[0]) / (nh * n1)))))
            a2 = math.degrees(math.acos(max(-1.0, min(1.0, float(hv @ vs[1]) / (nh * n2)))))
            if abs(a1 - 45.0) > HIP_ANGLE_TOL_DEG or abs(a2 - 45.0) > HIP_ANGLE_TOL_DEG:
                rep.add("hip_off_bisector", "fail",
                        f"hip leaves a square corner at {a1:.0f}/{a2:.0f} degrees instead of 45/45: "
                        "its two roof planes would not share one slope", tuple(p))
            break


def _shared_point(e1, e2):
    for a in (e1.p0, e1.p1):
        for b in (e2.p0, e2.p1):
            if math.hypot(a[0] - b[0], a[1] - b[1]) < 2.0:
                return a
    return None


def check_fit(g, rep: QAReport, reflex_corners: int) -> None:
    info = g.info or {}
    rms, p90 = info.get("fit_rms_m"), info.get("p90_m")
    if rms is None:
        return
    if rms > FIT_RMS_FAIL_M or p90 > FIT_P90_FAIL_M:
        rep.add("multi_level_suspected", "fail",
                f"the model sits {p90 * 39.37:.0f} in (90th percentile) from the elevation model: "
                "separate roof blocks or levels are likely" + (f" ({reflex_corners} inside corners)" if reflex_corners else ""))


def review(g, outline_px, px: float, axis_deg: float | None, attempt: str = "", rgb=None) -> QAReport:
    from .volumes import reflex_vertices
    rep = QAReport(attempt=attempt)
    if outline_px is not None and len(outline_px) >= 3:
        check_outline(outline_px, px, axis_deg, rep)
    check_graph(g, px, rep)
    try:
        nrx = len(reflex_vertices(outline_px))
    except Exception:
        nrx = 0
    check_fit(g, rep, nrx)
    if rgb is not None:
        from . import qa_shading
        qa_shading.check(g, rgb, px, rep)       # does the aerial's lighting agree with the layout?
    return rep.finish()


# ------------------------------------------------------------ the loop

# failures that mean the chosen gable ends are wrong (lines that end in the
# air, or slopes the aerial's lighting contradicts)
HIP_RETRY_ON = {"shading_layout_mismatch", "dangling_crease"}

ATTEMPTS = (
    ("single volume", {"partition": False}),
    # the same roof with a flat section treated as a lower level instead of
    # a block beside the pitched roof (used when the split layout fails)
    ("flat as lower level", {"partition": False, "flat_split": False}),
    ("roof blocks", {"partition": True}),
    # production-home default when the gable evidence fails the rules: a
    # plain equal-pitch hip roof on the same square eave line (gable ends are
    # only drawn when they survive the QA; a wrong gable guess is worse than
    # a hip, which keeps every line connected and every slope equal)
    ("standard hip roof", {"partition": False, "no_gables": True}),
)


def generate_with_qa(dsm, foot, px_x, px_y, axis_hint, labels, planes, ground, known, max_attempts: int = 4, rgb=None):
    """Build the framed roof, review it, and rebuild with the next repair
    until it passes. Returns (graph, final_report, attempts_log)."""
    from . import roofgraph as rg
    px = (px_x + px_y) / 2.0
    log, best = [], None
    last_fails: list = []
    for name, opts in ATTEMPTS[:max_attempts]:
        if name == "flat as lower level" and not (log and log[0].get("flat_split")):
            continue                       # only when the first attempt split off a flat block
        if name == "roof blocks" and "multi_level_suspected" not in last_fails:
            continue                       # blocks only repair a multi-level misfit
        if name == "standard hip roof" and not (set(last_fails) & HIP_RETRY_ON):
            continue                       # only when the gable layout itself is contradicted
        g = rg.generate_roof(dsm, foot, px_x, px_y, axis_hint=axis_hint, labels=labels, planes=planes,
                             ground=ground, known=known, rgb=rgb, **opts)
        if not g.ok:
            log.append({"attempt": name, "ok": False})
            continue
        ring = g.info.get("outline_px")
        if ring is None:
            ring = _outline_from_edges(g)
        rep = review(g, ring, px, axis_hint, attempt=name, rgb=rgb)
        log.append({"attempt": name, "passed": rep.passed, "score": rep.score, "issues": rep.codes(),
                    "flat_split": bool(g.info.get("flat_split"))})
        if name == "standard hip roof" and not rep.passed:
            continue                       # a hip guess is only used when it passes every rule
        if best is None or rep.score < best[1].score:
            best = (g, rep)
        if rep.passed:
            break
        last_fails = rep.codes("fail")
    if best is None:
        return rg.RoofGraph(), QAReport(passed=False).finish(), log
    g, rep = best
    g.info["qa"] = rep.to_dict()
    g.info["qa_attempts"] = log
    return g, rep, log


def _outline_from_edges(g):
    """Outline ring recovered from the eave/rake/flashing edges (used when the
    graph did not record its outline)."""
    segs = [(e.p0, e.p1) for e in g.edges if e.kind in ("eave", "rake", "flashing", "step_flashing")]
    if not segs:
        return None
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize, unary_union
    try:
        polys = list(polygonize(unary_union(MultiLineString([[(a[1], a[0]), (b[1], b[0])] for a, b in segs]))))
        if not polys:
            return None
        p = max(polys, key=lambda q: q.area)
        c = np.array(p.exterior.coords)[:-1]
        return np.column_stack([c[:, 1], c[:, 0]])
    except Exception:
        return None
