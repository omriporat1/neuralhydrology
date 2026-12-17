# Held-out basins: analysis plan v001

*Fixed on 2026-12-17, before the held-out opening, approved by Omri (decision log 2026-12-17, "Held-out opening:
Omri's answers…"). Written by the control session from the 2026-12-16 preparation draft, Omri's answers to the
held-out questions (9, 14a-14c), the F1 decision of 2026-12-16 and the WY2026 development results page. Paths under
`.scratch_local/` are local evidence and are not tracked. Nothing sealed was read in writing it. Sizes are estimates
scaled from the development basins.*

**Status.** Descriptive analysis plan for the 250 held-out basins outside California. It does not change how the
opening scores: the frozen procedure v001 (checksum 6bf0bd60…), the 2026-12-15 finalise rule and the held-out
answers of 2026-12-17 are unchanged. Nothing here picks a model, an arm or a checkpoint. Definitions are not
changed after held-out results are seen without a new logged decision. Anything added later is labelled "added
after the opening".

**Frame (Omri, 2026-12-15).** The same two questions as for WY2026:
- **Q1:** do the skills learned on the development basins hold on the unseen held-out basins, compared like with
  like?
- **Q2:** how different are the five models on the same held-out floods?

Method comparisons (arm 2 vs baseline, flood pick vs NSE pick) are secondary: one small panel, same layout as the
development report. Figures show differences at a glance: shared scales, dumbbell or slope charts, maps side by side
with a difference map. Region "pacific_northwest_california" is labelled "Pacific Northwest (non-CA)".

**Alignment with WY2026.** Every analysis the WY2026 development page made is repeated here with the same
definitions and filters, so held-out and development figures sit on the same axes (scripts:
`.scratch_local/wy2026_results_figures_20261216/scripts/`, reusable for another scope). Additions to the
2026-12-16 draft that come from that page are marked *(WY2026 page)*.

## What the opening produces (inputs to this plan)
- **Held-out, own test year** ("rotation-year" scoring): model k on the held-out basins in its own test year
  WY2020+k. Hour-based scores and event scores.
- **Held-out, WY2026:** all five models on the held-out basins in WY2026. Hour-based and event scores.
- **Held-out threshold tables:** main floor 0.02 mm/h (used for scoring), plus 0.01 and 0.05 mm/h tables built in
  the same read of held-out flow (held-out question 9). The two extra tables feed no score in this plan. A
  held-out floor sensitivity using them is a recorded option, to be decided and labelled "added after the
  opening".
- **Development counterparts, already scored:** WY2021-25 own-test-year scores (9abc5c7, floor 0.02) and WY2026
  (opening completed 2026-12-15).
- **Expected sizes:** about 125 two-year floods and about 35 five-year floods in held-out WY2026, similar per
  rotation year. The five-year line, region groups and many per-cycle cells fall under the 30-event minimum and
  report counts only, as the frozen rules already say.

## Q1 — Do development skills hold on held-out basins? (like with like)

**Pairing.** Always the same model, the same water year, the same metric, the same threshold rules and floor.
Only the basins differ:
- held-out own-test-year vs development own-test-year: model k on WY2020+k in both, five pairs;
- held-out WY2026 vs development WY2026: five pairs.

**Metrics.**
- *Hour-based:* the development comparison's metrics (presentation list v001), main one per-basin NSE, also KGE.
  Median over basins per model and year.
- *Event-based, 2-year floods (main):*
  - CSI (main), hit rate (recall), precision and false-alarm ratio, pooled per model and year;
  - **F1** next to them (decision 2026-12-16), read from the saved hit/miss/false-alarm counts by
    `src/baseline/event_score_f1.py` (e6201ee) as set out in
    `.scratch_local/f1_event_score_20261217/F1_FOR_HELDOUT_PLAN.md`; the reading stops if F1 ≠ 2·CSI/(1+CSI)
    anywhere; the one-year-slot case is checked on synthetic data before use;
  - peak timing as the share of hits within ±2 h and ±6 h (2026-12-13), and median peak and rise lag;
  - peak size error among hits (median and interquartile range).
- *Event-based, 5-year floods:* the same; counts only where a cell is under 30 events.

**Computed.**
1. Per model and year: held-out minus development, with a 95 % bootstrap interval over basins. Event metrics
   resample basins with their events. Seed 20261115, 2,000 draws, as in the development reports.
2. **Basin-mix check: one robustness line (14a).** Development basins reweighted to the held-out mix over strata
   of (seven macro-regions) × (development area thirds); a stratum with fewer than 5 held-out basins merges with
   its neighbouring area third in the same region. Dry run on static attributes only
   (`.scratch_local/control_20261217/reweight_dryrun/`): 20 strata, 1 merge, weights 0.75-1.27, effective size
   2,282 of 2,307. Because the mixes nearly match, this is reported as one line under the Q1 table (headline
   metrics, reweighted development value next to the plain one), not as a second version of every table.
3. **Replication summary.** For each metric, in how many of the 10 pairs (5 models × 2 year-types) the held-out
   value lies inside the development value's 95 % interval, below it, or above it. Counts only; no pass/fail.
4. **By region and basin type** *(WY2026 page)*: CSI per macro-region, area third, wetness third and snow class,
   held-out vs development on the same chart; cells under 30 events give counts only.
5. **How typical a flood year** *(WY2026 page)*: observed 2-year floods per 100 basins, nationally and per region,
   for each held-out year next to the development value for the same year. Observations only.
6. **Per-basin persistence** *(WY2026 page)*: Spearman correlation of a held-out basin's CSI in its own test years
   (pooled) with its WY2026 CSI, for basins with ≥ 3 observed 2-year floods in WY2021-25 and ≥ 1 in WY2026 (the
   page's main filter); the page's three other filters (≥2/≥1, ≥3/≥2, ≥5/≥2) as sensitivity rows; per model too.
   Basin counts reported; expected to be small.
7. Per-basin maps: held-out NSE and 2-year CSI (median over models), beside the development map, same colour
   scale.

**Side note, fixed 2026-12-14 (A).** The headline table repeated without the four out-of-range held-out basins
(01311500, 13150430, 08010000, 02295013), labelled "fixed before the opening". It is not a second headline.

## Q2 — How different are the five models on the same held-out floods?

Main data: held-out WY2026, where all five models see the same floods. The rotation-year scoring has one model per
year, so model and year cannot be separated there; it is not used for Q2 except in item 5. Every Q2 figure is also
built for development WY2026, on the same axes, as the reference.

1. **How many models catch each flood.** For each observed 2-year flood, the number of the five models that catch
   it (0-5), read per flood from the score files' matches. Histogram, held-out vs development WY2026, with the
   page's "if the models were independent" reference (each model's national recall) *(WY2026 page)*. Also by flood
   size (peak / 2-year level) and by area and flashiness third, from static attributes.
2. **Spread among the models that catch it.** For floods caught by ≥ 3 models (the page's rule): range across
   those models of peak lag (h), rise lag (h) and predicted peak size (highest / lowest). Lags are not capped,
   as on the page; medians are the main figure.
3. **False alarms, shared vs unique.** False alarms of different models in a basin are grouped into episodes when
   they fall within ±6 h (the scorer's own match pad), and each episode is counted by how many models raised it
   (1 = unique, 5 = all). Built and checked on development WY2026 (Moriah job 47374173: event detection re-run
   with the qualified scorer on the stored predictions, 0 mismatches against the frozen counts). The same
   extraction is run on the held-out WY2026 predictions after the events freeze; its counts must match the
   frozen held-out scores exactly, or this item is not reported.
4. **Per-basin CSI spread (14b).** For held-out basins with at least one observed 2-year flood in WY2026: the
   best-minus-worst CSI across the five models, and the share of basins with a gap ≥ 0.5, as on the page. Basin
   count reported; descriptive, not a headline.
5. **Spread across models vs across years** *(WY2026 page)*: per-basin SD of CSI across the five models on WY2026,
   next to the SD across the five own test years (basins with ≥ 3 cycles having a flood in their own year). Shown
   with the page's caveat: the two are not like for like (same floods vs different floods); no resampling baseline
   is added before the opening.
6. **Shape** *(WY2026 page)*: share of caught floods with a flat observed peak or several pulses, by number of
   models that caught them; near misses (counts only).

## Distance to the nearest development basin vs held-out skill (fixed 2026-12-14, B; minimum fixed 14c)

As logged on 2026-12-14:
- The distance is field `nn` in `.scratch_local/sealed_context_20261214/page/data.json` (sha256 cb5abaa2…).
- The main skill is per-basin hour NSE, baseline arm, flood-aware pick, median over the five models' own-test-year
  scores, on all 250 basins.
- Computed: Spearman over the 250 held-out basins with a bootstrap interval; the same over the 2,307 development
  basins as a yardstick; held-out basins beyond the development 90th-percentile distance vs the rest; one scatter
  with the four out-of-range basins marked.
- Also shown, not main: WY2026, arm 2, the NSE pick, and 2-year event CSI.
- **2-year CSI basins (14c):** at least 3 observed 2-year floods over the basin's five own test years (observed,
  not caught, so the set does not depend on model skill). Count of qualifying basins reported. This leans to wetter
  basins; the NSE version stays the main one.

## Hydrographs: 18-20 held-out floods, picked by rule, all with rain bars

Unchanged from the 2026-12-16 draft. The rule copies the WY2026 rule in
`.scratch_local/wy2026_results_figures_20261216/HYDROGRAPH_RULE.md`, including its category-6 amendment; only tier 1
changes, because the 12 reference basins are development basins. Fixed before the opening, applied mechanically
after the events freeze.
- **Same as WY2026:** held-out WY2026, the five baseline models at the flood-skill checkpoint; frozen observed
  2-year events not touching a data gap; size = observed peak / 2-year level; caught = hit under the frozen match
  rule; one panel per flood with observed flow and the five models (fixed colour and style per model), 72 h before
  to 72 h after (at least 5 days either side of the peak), basin-average hourly MRMS rain as bars from the top, the
  2-year level dashed, UTC. Held-out rain is extracted only for the chosen basins, after the events freeze.
- **Tier 1 (9):** area third × flashiness third (static attributes, development edges); the largest flood in each
  cell; an empty cell is left empty and said so.
- **Tier 2 (7), WY2026 categories in order:** all five catch it; none catch it; two or three catch it; widest
  peak-timing spread (≥ 3 catch it); widest peak-size spread (≥ 3 catch it); most near misses (≥ 1); the
  median-size flood.
- **Tier 3 (up to 4), held-out only:** the largest flood in each of the two held-out basins farthest from the
  development basins (`nn`); the largest flood among the four out-of-range basins, at most 2.
- **Diversity and ties:** no basin repeats; tiers 2-3 do not repeat a region while another region has a candidate;
  ties go to the basin id.

## Operational reading (Omri, 2026-12-17)
Each result is also read from a flood-warning view, and ideas go to `docs/operational_ideas.md`. This adds no
analysis to the plan; it changes no definition here.

## What this plan does not do
- It does not judge any model or method as better on the held-out basins.
- No new metric, threshold, floor or basin subset beyond those listed here.
- It does not read California data.
- It does not re-score anything; the opening's own outputs are used as they are (the false-alarm episodes re-run
  the frozen event detection on stored predictions and must reproduce the frozen counts).

## Strongest argument against (for the record)
The WY2026 development reading is one night old and left open questions (its REPORT.md, "Open questions" 1-10:
the persistence filter, the models-vs-years contrast, the episode window). Freezing the held-out plan now copies
those choices before Omri has settled them for the development basins. The alternative is to wait until they are
settled, which delays the opening past the weekend. If a development choice later changes, the held-out reading
reports both: the frozen one and the changed one, labelled "added after the opening".
