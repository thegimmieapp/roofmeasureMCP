# Roof Types Reference (for defining and diagramming roofs)

Charts: docs/img/roof-types-chart-1-green.png, chart-2-orange.png, chart-3-blue.png (same 20 types). Also saved in the Stronghouse Roofing project as claude/roof-types-reference.md.

## Rule from Austin (Sowemimo, 231 S Hickory St)
A roof can be broken into rectangular blocks, and each block gets its own style. On Hickory only the second story is a Pyramid Hip (four equal slopes meeting at a peak). The lower sections are a Cross Hipped style. Never force one style on the whole footprint, and never allow an unequal slope inside a block that should be symmetric.

## The 20 types and their geometry rules

| Type | Definition | Geometry rule for diagrams and QA |
|---|---|---|
| Hip | All four sides slope down to the eaves. | Equal pitch on every face. Each hip bisects its corner (45/45 on a rectangle). No rakes. |
| Pyramid Hip | Square footprint, four equal triangular faces to one point. | Zero ridge. Four equal hips. Four congruent faces. Any unequal face or off-center peak fails QA. |
| Cross Hipped | Two or more hip roofs meeting at right angles (L, T, U). | Hips at 45 degrees. Valleys where wings meet, also 45 degrees. Wing ridges meet the main ridge. |
| Intersecting / Overlaid Hip | Smaller hip overlapping a larger hip. | Valleys at the intersection. Secondary ridge ends on the main roof. |
| Hip and Valley | Hip roof with valleys where wings join at different heights. | Valleys bisect the inside corner. Each wing keeps its own eave height. |
| Combination | Hip plus gable or another style. | Label each block separately. |
| Open Gable | Two slopes to a ridge, gable walls on the ends. | Two rakes, two eaves, one ridge. No hips. |
| Box Gable | Gable with a boxed-out end overhang. | Same as open gable with a return at the eave. |
| Dormer | Small gable or shed projecting from a slope. | Own ridge and valleys. Never an acute outline corner. |
| M Shaped | Two parallel gables sharing a central valley. | One valley between two ridges. |
| Jerkinhead | Gable with the peak end clipped to a small hip. | Short hip at each gable top. |
| Dutch Gable | Hip roof with a small gable on top. | Small gable sits on a hip base. |
| Gambrel | Two slopes per side, steeper lower slope. | Break line parallel to the ridge. |
| Mansard | Hip with steep lower and shallow upper slope on all sides. | Break line on all four sides. |
| Saltbox | Gable with one side longer and lower. | Ridge off center, unequal slopes by design. |
| Butterfly | Two slopes tilting to a central valley. | Valley in the middle, high eaves outside. |
| Shed | One single slope. | One eave, one high edge, two rakes. |
| Flat | Near zero pitch. | Low slope membrane, not shingle squares. |
| Skillion and Lean-to | Shed roof against a taller wall. | Single plane with step or wall flashing. |
| Hexagonal | Six sided hip. | Six equal faces, six equal hips. |

## Universal rules
1. Eave and rake outline corners are never under 90 degrees interior. Hips and valleys are not outline edges.
2. Equal pitch and overhang means hips and valleys bisect their corners.
3. A symmetric type (Pyramid Hip, Hexagonal, hip on a rectangle) must be symmetric: congruent faces, equal area and slope length.
4. Every ridge, hip and valley ends on another line or an eave. No dangling creases.
5. Each rectangular block can carry its own style, pitch and eave height. Name the style per block in the report.

## Use in the tool
Block detection (volumes.py) splits the footprint into rectangles, each is framed and checked by qa.py. The vision reviewer (docs/QA-REVIEW.md) names the expected type per block and confirms the aerial matches.

## Layout method (how slopes are decided for a multi-block roof)
1. Perimeter and blocks first: the footprint is split into rectangles at the inside corners.
2. Height decides the walls: a block whose neighbour is taller (about 0.5 m or more at the eave) has a WALL SIDE along that neighbour. Its slopes tie into the wall and its ridge runs straight into it (cross-hip wing: hips only at the far end, step flashing along the wall). The tall block keeps hips on all four sides.
3. Imagery is the cross-check: shaded north-facing slopes give the clearest ridge and hip lines in the aerial. The framing must agree with them (ridge position, which end is hipped, which side is a wall). The QA vision reviewer compares the overlay against these cues.
4. Only triangles and rectangles: every facet is a triangle (hip end) or a trapezoid/rectangle (side slope) bounded by eave, rake or wall, hip and ridge. Every hip runs from an outline corner to a ridge end or peak. No floating lines.
5. Equal pitch means hips bisect corners (45 degrees on a rectangle) and the ridge length equals the difference of the block's two sides.
Worked example: 231 S Hickory St. Upper block = pyramid-style hip (short ridge, 29.5 x 26 ft), left wing = E-W ridge into the tall wall, hips on the west end, bottom wing = N-S ridge into the tall wall, hips on the south end.

## Shading check
The layout is verified against the aerial automatically (docs/QA-REVIEW.md, Gate 3). North-facing slopes are darker and give the clearest ridge lines; every ridge and hip the sun model says should be visible must show a brightness step.
