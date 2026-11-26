# Water-year rotation results: presentation list v001

**What this is.** The agreed list of figures and display rules for the water-year rotation results: the baseline against the flood-weighted loss (arm 2), assessment years WY2021-25, development basins. Omri chose each of its 23 rows in chat, 2026-11-24 to 2026-11-26.

**What it is not.** It changes no metric, comparison, population or statistic in `docs/wy_rotation_metric_spec_v001.md`. It decides only how results are shown. Where a display convention differs from the spec's wording (the sign of the quiet-hours guard), the spec's quantity is unchanged and the caption says so.

**No result was seen.** No assessment-year score, WY2026, spatial-holdout or California data was opened or computed while making these choices. All illustrations used synthetic data.

**Sources.**
- Row-by-row record with reasons and arguments against: `CHOICES.md` (same folder).
- Original proposal page: `.scratch_local/control_20261122/presentation_list/rotation_presentation_list.html`.
- Spec: `docs/wy_rotation_metric_spec_v001.md`, as amended by the 2026-11-18 meeting (pass/fail verdict withdrawn).

---

## 0. Words used below

| Term | Meaning |
|---|---|
| Flood pick / NSE pick | The checkpoint epoch chosen on the checkpoint year by the flood score / by NSE |
| C1 | Arm 2 vs baseline, both at the flood pick (the primary comparison) |
| C2 | Arm 2 vs baseline, both at the NSE pick |
| C3 | Baseline flood pick vs baseline NSE pick |
| C4 | Each fixed weight λ ∈ {0.5, 2, 8} vs baseline, flood pick |
| Flood score | Q98-nRMSE (spec primary flood metric; lower = better) |
| Flood gain | flood score(baseline) − flood score(arm 2); up = arm 2 better |
| ΔNSE | NSE(arm 2) − NSE(baseline); up = arm 2 better |
| Quiet-hours change | \|PBIAS below Q98, baseline\| − \|PBIAS below Q98, arm 2\|; up = arm 2 better. This is the spec's guard Δ\|PBIAS\| with its sign flipped for display |
| Flood-hour volume bias gain | \|relative volume bias on Q98+ hours, baseline\| − \|same, arm 2\|; up = arm 2 better |
| Per-basin median | A basin's median over its valid assessment years (needs ≥ 3 valid years) |
| S-years / S-variance | Spec sensitivity checks: WY2021-23 cycles only / lowest decile of observed variance (mm/h) dropped |
| Flashiness group | Quartile of the Richards-Baker index from WY2024 observed flow, frozen reference-panel cut points |

## 1. Rules for every figure

1. **Direction (R2).** On every difference axis, up or right = arm 2 better, including the quiet-hours guard. Every guard caption says: "spec's Δ|PBIAS|, sign flipped for display; the 5 pp ruler shows the spec's reference scale; 5 pp worse lies 5 pp on the 'worse' side of zero".
2. **What a point stands for (R3).** Basin-years for the curves (CDFs), the group breakdowns and the per-cycle plot. Per-basin medians for maps and the scatter. Basins with fewer than 3 valid years are small grey on maps, left out of the scatter, and counted in the caption. Map and scatter captions say "per-basin median over its valid years; not the headline statistic".
3. **Axis and colour limits (R4, P1a).**
   - Level axes are fixed: NSE, KGE and high-flow NSE from −1 to 1, with the count below −1 printed. Flood score from 0 to 2. Signed percentage metrics (both volume biases, peak-hour error, the guard level) from −100% to +100%, with the count beyond printed.
   - Difference axes are symmetric about zero at ± the 95th percentile of |difference| over C1. The value is printed. The same limits apply unchanged to C2, C3 and C4. Points beyond the limit are drawn at the edge and counted.
   - There are two such scales: basin-year for the curves, and per-basin median for maps, breakdowns and the scatter. Scatter position axes use the 99th percentile.
   - The weighting-strength figure and the per-cycle plot are symmetric about zero and wide enough for every interval.
   - Every guard axis reaches at least 5 pp on the worse side, and every ΔNSE axis at least 0.02.
4. **Reference scales (P5c).** No reference line crosses any panel. The two former tolerance numbers appear as small rulers on the axis, starting at zero and pointing to the worse side: "0.02" on every ΔNSE axis and "5 pp" on every quiet-hours axis. Caption: "Rulers show the spec's reference scales (−0.02 NSE, 5 pp quiet-hours bias); the pass/fail verdict was withdrawn, so they decide nothing."
5. **Grid lines (P1b, Omri's condition).** Every figure with plotted axes (not maps) has light grid lines at round values in both directions, clearly visible in print and on screen. The zero line is drawn darker than the grid.
6. **Colour (P2c).** Palettes are colour-blind and greyscale safe. Differences use a blue-red diverging palette with blue = arm 2 better. Levels use a viridis-type ramp in one direction.
7. **Years (P6b).** No figure marks any assessment year differently. The S-years checks show the result without WY2024-25.
8. **Statistics (R6, spec).**
   - Medians, with basin-bootstrap 95% intervals: 2,000 resamples, seed 20261115, basins resampled with all their years.
   - Pairs with a missing value are dropped together.
   - Basin and basin-year counts are printed.
   - The main text has no p-values, stars or yes/no labels.
9. **Two versions.** The interactive results page has switches where stated below. The static version is for the thesis, paper and slides.
10. **Main-text comparisons (R1).** Items 1-3 show C1 and C2 side by side on the same axes, with C1 primary. C3 and C4 copies go in the appendix. Items 5 and 6 show C3/C4 by design. Item 4 is the one exception (P4c).

## 2. Main-text figures

### Item 1: distribution curves (CDFs)
- **Level curves (P1a).** Three panels: NSE, flood score, and relative volume bias on Q98+ hours. Each panel has the baseline and arm 2 at the flood pick and at the NSE pick.
- **Difference curves (P1b).** Two panels: flood gain and ΔNSE. Each has C1 as a solid line and C2 as a dashed line.
- **Per-cycle lines (P1c).** None in the main text; pooled lines only.

### Item 2: maps (P2a-c)
- **Content.** Five maps: flood gain and ΔNSE, each for C1 and C2, plus the baseline's own NSE level at the NSE pick.
- **Interactive.** One large map with two switches: what (flood gain / ΔNSE / baseline NSE) and pick (flood / NSE). It opens on C1 flood gain.
- **Static.** A 2×2 grid (rows: flood gain, ΔNSE; columns: flood pick, NSE pick), with the baseline NSE map as a separate figure beside it.
- **Common to both.**
  - Real US outline and a key explaining filled vs ring dots.
  - Difference maps use the per-basin-median scale from rule 3: one scale per metric, shared by both picks.
  - The baseline map is coloured 0 to 1. Basins below 0 are one outlined grey, with their count printed.
- **Filled vs ring (P2b).** Applies to difference maps only. A dot is filled if at least 80% of the basin's valid years share the sign of its median (3/3, 4/4 and 4/5 are filled; 3/4 and 3/5 are rings). Caption: "Filled = the years mostly agree in sign. Even with no real effect about a third of basins would be filled; look for clusters, not single dots."

### Item 3: group breakdowns (P3a-c)
- **Groupings.**
  - Area tercile × flashiness quartile: 12 cells, frozen reference-panel cut points.
  - Macro-region: 7 regions, versioned HUC02 → macro-region map v1 (`config/stage1_compact_package_selection_v001.yaml`, `geography.macro_regions`).
  - GAGES-II reference vs other.
  - Dryness tercile: HydroATLAS `ari_ix_uav`, existing canonical cut points. The 5 basins without a value are listed and counted in a caption note, not grouped (approved by Omri, 2026-11-26).
  - Snow-affected (`frac_snow ≥ 0.3`) vs other.
- **What each group shows.** Median of flood gain and of ΔNSE, for both picks (switches on the interactive page, side by side in the static version), with intervals and counts (rule 8).
- **Small groups (P3c).** Groups with fewer than 30 basins appear as a hollow dot with a dashed interval and the basin count. Caption: "Hollow = fewer than 30 basins; the interval is unreliable."
- **Reference figure: who is in which group.** It covers regions, dryness and snow, with counts per group. The interactive page shows one map with a switch.
  - Regions are shaded areas from the HUC02 boundaries with names inside. The USGS HUC02 boundary file is not in the project; Omri approved downloading it at build time (2026-11-26), into a project-local data folder with its source and date recorded. If the download fails, the fallback is the union of each region's basin outlines.
  - Dryness and snow are drawn as each basin's own outline (CAMELSH/GAGES-II polygons) filled by group, with smaller basins on top and gaps left empty. No smoothed bands.

### Item 4: gain vs cost scatter (P4a-c)
- **Panels.** Two panels with the same y axis, flood gain. The left panel's x axis is ΔNSE; the right panel's x axis is quiet-hours change. Top-right means good on both.
- **Colour (P4b).** Dots are coloured by flashiness group, on a single-hue ramp from light (calmest) to dark (flashiest). They are slightly transparent and drawn in a fixed seeded random order. The key gives group names and counts.
- **Comparisons (P4c).** The interactive page has a pick switch, opening on the flood pick (C1). The static main text shows C1 only; C2 is an appendix copy with identical axes, colours and drawing order. The caption notes this exception to rule 10.

### Item 5: weighting strength (P5a-b)
- **Layout.** A 2×2 grid. Rows are the flood pick and the NSE pick. Columns are cost = ΔNSE and cost = quiet-hours change. All panels share one flood-gain y axis.
- **Crosses.** One cross per fixed λ (0.5, 2, 8), joined by a dashed line. The centre is the pooled median paired difference; the arms are the basin-bootstrap 95% intervals.
- **Chosen-per-cycle result (C1).** It is drawn as an outlined diamond in a different colour, off the dashed line, labelled "chosen per cycle (not a fourth weight)". Caption: it mixes the weights picked on each cycle's checkpoint year, so it is not a point on the weight scale.

### Item 6: is the result the same in every year? (P6a-b, R5)
- **Panels.** Three: flood gain, ΔNSE and quiet-hours change.
- **Rows.** C1, C2, C3, and C4 for λ 0.5, 2 and 8.
- **Each row.** The pooled median with its 95% interval, the five per-cycle medians as small dots that all look the same, and k/5 (the number of cycles sharing the pooled sign).
- **Sensitivity block.** At the bottom, a separate boxed grey block titled "Sensitivity checks, not the result" holds the S-years and S-variance rows for C1.

## 3. Appendix

- **A1, level curves:** KGE, whole-year PBIAS, high-flow NSE, peak-hour relative error, and the below-Q98 PBIAS level (P1a).
- **A2, difference curves:** C3, and C4 per λ, for flood gain and ΔNSE. Also paired differences of every other metric, including the flood-hour volume bias gain and the quiet-hours change (P1b, R1).
- **A3, per-cycle curves:** for flood gain and ΔNSE, five small panels each, on the main figure's axes, with the pooled curve faint in each (P1c).
- **A4, maps (C1):** flood-hour volume bias gain, and quiet-hours change (P2a).
- **A5, five-year flashiness breakdown:** a copy of the area × flashiness breakdown, with flashiness quartiles taken from each basin's mean Richards-Baker index over WY2021-25. This uses observed flow only, with cut points at the quartiles of that mean over the development basins; area terciles are unchanged. It is a plain figure with no extra tests (P3b).
- **A6, scatter at the NSE pick (C2):** static copy (P4c).
- **A7, sensitivity copies:** items 1 and 6, each under S-years and under S-variance (R5).
- **A8, group test table (R6):** one table, not stars on figures.
  - Within-group p-value against zero, from the same basin bootstrap (2 × the share of resamples across zero).
  - One across-group permutation test per grouping. Group labels are shuffled between basins, a basin's years stay together, 2,000 permutations, and the statistic is the spread of group medians.
  - Holm correction within each grouping, showing raw and corrected values.
  - The same comparisons and metrics as item 3. Groups under 30 basins are flagged.
  - Fixed caption: "Descriptive. Basin-years of one basin are kept together, but neighbouring basins share weather, so these p-values are still somewhat too small. They decide nothing."

## 4. Row-by-row record

| Row | Decides | Choice | Same as the page? |
|---|---|---|---|
| R1 | Comparisons in the main text | (b) C1 and C2 side by side | changed |
| R2 | Direction of difference axes | up/right = arm 2 better everywhere, the guard sign flipped for display | changed (revised during P4a) |
| R3 | What a point stands for | (a) | same |
| R4 | Axis and colour limits | (a) + additions in rule 3 | same, extended |
| R5 | Where the sensitivity checks appear | (b) appendix copies + boxed block in item 6 | changed |
| R6 | Group tests | (a) main + fixed appendix tests | extended |
| P1a | Level-curve metrics | (c) | — |
| P1b | Difference-curve comparisons | (a) + grid-line rule | same |
| P1c | Per-cycle lines | (b) appendix | same |
| P2a | Which maps | (d) five maps, interactive switch + static grid | changed |
| P2b | Filled vs ring | (b) ≥ 80% rule | — |
| P2c | Map colour limits | (a) | same |
| P3a | Groupings | (c) + snow + reference figure | extended |
| P3b | Flashiness definition | (a) WY2024 + five-year appendix copy | extended |
| P3c | Smallest group | (b) draw all, under 30 hollow | changed |
| P4a | Scatter cost axis | (c) ΔNSE and quiet-hours panels | changed |
| P4b | Scatter colour | (a) flashiness group | same |
| P4c | Scatter comparisons | (c) switch; static C1 main, C2 appendix | extended |
| P5a | Weighting-strength panels | (c) 2×2 | changed |
| P5b | Chosen-weight point | (a) outlined diamond, labelled | same |
| P5c | Reference value | (c) axis rulers, no lines | changed |
| P6a | Per-cycle plot | (a) main, three panels | same |
| P6b | Mark WY2024-25 | (b) no marking anywhere | changed |

## 5. Known limits, stated in captions or left for the build

- Neighbouring basins share weather. No test accounts for this (R6 caption).
- Small groups give extreme medians by chance (P3c caption).
- A reader comparing a guard figure with the spec must negate the sign (rule 1 caption).
- The HUC02 boundary file is downloaded at build time; Omri approved this on 2026-11-26 (item 3).
- The 5 development basins without a dryness value are named in a caption note under the dryness breakdown; Omri approved this on 2026-11-26 (item 3).
- Item 6 is the densest main-text figure. If the main text gets heavy, the first cut is to move its quiet-hours panel to the appendix (P6a).
