"""Render the framed roof over the aerial photo for the vision-model QA review.

    python -m roofmeasure.qa_overlay <cache.npz> <meta.json> <out.png>

The picture is what a reviewer (a vision-capable Claude model, or a person)
compares against the aerial: do the blocks, ridges, hips and eave line drawn
here sit on what the photo shows? See docs/QA-REVIEW.md for the review prompt.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def render(m, detail, rgb, out_png: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sk = detail.skeleton
    if sk is None or rgb is None:
        raise RuntimeError("no skeleton or aerial to overlay")
    px = detail.px_x
    col = {"ridge": "#e0001b", "hip": "#ff7a00", "valley": "#0050ff", "eave": "#00c8ff", "rake": "#00b050",
           "flashing": "#a020f0", "step_flashing": "#a020f0"}
    ys = [p[0] for e in sk.edges for p in (e.p0, e.p1)]
    xs = [p[1] for e in sk.edges for p in (e.p0, e.p1)]
    pad = 6.0 / px
    y0, y1, x0, x1 = min(ys) - pad, max(ys) + pad, min(xs) - pad, max(xs) + pad
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    for a in ax:
        a.imshow(rgb)
        a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.axis("off")
    ax[0].set_title("aerial")
    for e in sk.edges:
        ax[1].plot([e.p0[1], e.p1[1]], [e.p0[0], e.p1[0]], color=col.get(e.kind, "k"), lw=2.2)
    ax[1].set_title("framed model: red ridge, orange hip, blue valley, cyan eave, green rake")
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    from . import pipeline
    d = np.load(sys.argv[1]); meta = json.load(open(sys.argv[2]))
    m, detail = pipeline.measure_from_rasters(d["dsm"], d["mask"] > 0, float(d["px_x"]), float(d["px_y"]),
                                              meta["address"], meta["lat"], meta["lng"], insights=meta.get("insights"))
    render(m, detail, pipeline.crop_rgb(d["rgb"], detail), sys.argv[3])
