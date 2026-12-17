# Operational ideas (living list)

Ideas that might make the forecasts more useful for a real flood-warning service, written down while they are fresh
(Efrat, meeting 2026-12-16: "write them down while you remember them"). Some can't go into the paper (for example
because they use the test period or tune to it); they are listed anyway. Nothing here is scheduled unless the
decision log says so. Each idea that is tried later must be shown to work forward, on data it was not tuned on.

How to use it:
- Add an idea when a result, a meeting or a figure suggests one. One row each: what, where it came from, what
  evidence points to it, whether it could go in the paper, status.
- When reading any new result, also ask what a warning service would see: missed floods, the false-alarm burden per
  basin, how late the warning comes. Add what that suggests here.
- Review the list at each plan review (next: 2026-12-30) and pick what to try when there is time.

| # | Idea | Source (date) | Evidence so far | Paper? | Status |
|---|---|---|---|---|---|
| 1 | Alarm thresholds from the model's own predicted climatology (quantile mapping), so the model's level, not the observed level, triggers the alarm | Efrat, meeting 2026-12-16 (as in Google's global flood-warning work) | Models under-predict peak volume, so they often cross the observed 2-year level late or not at all | Only if shown forward on test data | Omri had started it; not scheduled |
| 2 | Rain spread inside the basin as inputs (per-hour min, max, SD of the gridded rain, not only the basin average) | Omri; decision-log 2026-12-16, Decision 3 | Small basins and peak timing are the weak spots; the basin average may be a ceiling on skill | Yes (a model change) | Parked until the 2026-12-30 plan review |
| 3 | Correct for the late peak: the models peak about 2-3 h late at 6 h lead, with too little volume. Options: a lower or earlier trigger, a timing or volume correction after the model | Efrat, meeting 2026-12-16 | Median peak lag of caught floods 0-2 h on WY2021-25; late or missed crossings | Maybe (as a post-processing study) | Idea only |
| 4 | Suppress or raise the alarm level in the roughly 100 mostly dry basins that make most of the false alarms, the same ones every year | Event scores WY2021-25 (2026-12-13) | The flood-weighted loss adds false alarms there; the set repeats across years | Operational only, unless set on training years | Idea only |
| 5 | Use agreement between the five rotation models as a confidence level for a warning (how many models call the flood) | WY2026 results, Q2 (2026-12-16) | The five models mostly miss the same floods; agreement among them is high | Maybe | Idea only; check how agreement relates to hits |
| 6 | Basin-size-aware warnings: small basins feel rain error directly, large ones average it out through a slower response, so confidence or the trigger could depend on size | Efrat, meeting 2026-12-16 | Skill differs by basin size; part of it may be data (rain error), not hydrology | Yes (as a reading) | Idea only |
