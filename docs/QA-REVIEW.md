# RoofMeasure geometry QA

Every roof goes through two gates before a report is issued.

## Gate 1: rules (automatic, in `qa.py`, runs on every measurement)

Build, review, repair, rebuild until it passes. Attempts: single volume, then separate roof blocks.

Fail rules: acute outline corner (under 90), off-axis edge, jog under 0.9 m, sliver facet,
dangling crease, eave/rake meeting under 90, hip off the 45/45 bisector of a square corner
(equal-pitch faces must be congruent), model more than 0.5 m rms from the elevation model
(separate blocks or levels suspected).

Tree-line completion only runs when the eave is not visible along at least 25 percent of the outline.
A model that never passes keeps the best attempt, is labelled MEDIUM, and lists the failed codes.

## Gate 2: vision review (aerial cross-check)

`python -m roofmeasure.qa_overlay cache.npz meta.json overlay.png` renders the aerial beside the framed
model. Give both panels to a vision-capable Claude model (Fable 5.2 or Opus 5.5) with this prompt:

> Left is the aerial of a house, right is a computed roof framing drawing. Compare them. Count the separate
> roof blocks in each. Check every hip, ridge and valley drawn against a visible roof line, that all four
> hips of a square block are equal, that the eave outline follows the gutters, and that nothing is drawn
> where the aerial shows a tree, driveway or lawn. Reply PASS, or FAIL with each problem and the
> approximate location.

On FAIL, re-run with the stricter option the failure names (blocks, no canopy completion) or send the job
to a person. Do not issue the report on an unresolved FAIL.

## Roof style vocabulary
See docs/ROOF-TYPES.md for the 20 roof types and their geometry rules. The reviewer must name the style of each block (for example Pyramid Hip on a square upper story, Cross Hipped on the lower wings) and fail any block whose faces are not congruent where the style requires it.

## Gate 3: shading cross-check (qa_shading.py, automatic)
Runs inside the QA loop whenever the aerial is available. The aerial is lit from one side, so slopes facing away from the sun (north slopes) are darker and give the clearest ridge and hip lines.
1. Sun fit: each framed face's brightness is fitted with one lighting parameter (sun azimuth). A layout whose faces are the roof's real planes explains the photo (Hickory: fit 0.88, sun from 220 degrees). The earlier all-hips layout scored 0.50.
2. Crease support: the brightness step across every ridge, hip and valley is compared with the step the sun model predicts for the two faces beside it. Lines that should be visible but are not are reported (`shading_crease_unsupported`, warning). If under 35 percent of at least 40 ft of verifiable crease length is confirmed, the layout fails (`shading_layout_mismatch`).
3. Unexplained edges: long straight brightness edges on no framed line are reported (`shading_unexplained_edge`, warning).
Lines between faces the sun lights equally cannot be verified and are skipped. When the lighting fit is weak (trees, heavy shadow) the check is reported as unusable and never fails a roof. The report's notes carry one line: how many feet of ridges and hips the aerial confirms.
