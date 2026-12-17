# Meeting 2026-12-16: brief

*Drafted automatically on Wed 12-16 morning (one-time scheduled run, moved from Tuesday to include the WY2026 results). Meeting 15:00-16:00. Covers two weeks (since the 12-02 meeting). The WY2026 part is a draft to go through with Omri before the meeting.*

## In one paragraph

The order agreed on 12-02 has been followed to the end. First the flood events were defined: each basin's own 2-year flood (main) and 5-year flood, from its own hourly USGS record. Then the event scores (hit rate, precision, CSI) were computed on WY2021-25. Then WY2026 was opened, once, for the 2,307 development basins, with hour-based and event scores. The event scores confirm the trade-off from 12-02 from another angle: the flood-weighted loss catches more floods but raises many more false alarms, mostly in about 100 dry basins, so its overall event score is lower. WY2026 is now scored. The first reading follows two questions (below): does what we saw on WY2021-25 hold on a new year, and how different are the five models on the same floods. The 250 held-out basins are still sealed; their opening is prepared. The literature review for the next stage is done and has led to a four-arm design for the long-context study.

## Last week's plan

| Task | Status | Note |
|---|---|---|
| 1. Threshold calibration (return periods) | done, differently | Instead of calibrating an envelope fraction, each basin's own 2-year and 5-year floods are computed directly from its hourly record (≥ 15 usable years; 2,306 of 2,307 basins). Decided 12-03, built 12-10. |
| 2. Event-score design note, decision | done | Decided 12-03 and 12-06. The note was not sent; its main choice (the event definition) is first on today's agenda. |
| 3. Event scores on WY2021-25 | done (12-13) | All five years, three dry-basin floors, all checks passed. |
| 4. Open WY2026 once | done (12-14/15) | Development basins only. One stop on a too-strict float check; fixed and documented. |
| 5. IGS abstract draft by Dec 10 | not done | Held back until the event scores were in (Omri, 12-06). Due Dec 31. |
| 6. Bayesian-search note to Efrat; lab-meeting reminder | done / [edit] | Note sent 12-03. Reminder: [edit] Omri to confirm. |
| 7. Groundwater course, classes 1-4 | partly | [edit] Omri: classes done so far. |
| Background: literature review | done | Discussed 12-09: four-arm long-context design (decision 2 below). |

## What was done

- **Flood events defined per basin.** A flood is a rise above the basin's own 2-year flow, from its own hourly record; pulses less than 24 h apart are one flood; a model "catches" it if its own flood overlaps within ±6 h. Very dry basins get a small floor (0.02 mm/h), which changes fewer than 1 % of thresholds.
- **Event scores, WY2021-25: same trade-off, seen as events.** The flood-weighted loss catches more floods but its false alarms rise more, so its CSI is lower than the baseline's in all five years (−0.04). The extra false alarms sit in about 100 mostly dry basins, the same ones every year. Peak timing of caught floods: the median lag is 0-2 h. Report: https://claude.ai/artifact/4YMbi7B2jau7iTWAmvvTxy
- **A check on checkpoint choice.** When each run's checkpoint is chosen by event score (CSI) rather than by flood error, the flood-weighted model ties the baseline instead of losing. It still does not beat it. This is a sensitivity check; the agreed choice is unchanged.
- **Held-back data: one frozen procedure, opened once each.** WY2026 (development basins) and the 250 held-out basins are each scored once, by rules fixed beforehand, and reported separately. Before opening anything, a comparison using basin descriptions only showed:
  - the held-out basins look like a random draw of the development basins: no single description sets them apart, and their distance to the nearest development basin is the same;
  - four held-out basins carry one extreme description value each; they were flagged before any result;
  - the dry, false-alarm-prone kind of basin is not over-represented among the held-out basins;
  - WY2026 was slightly dry (median basin 96 % of its 2021-25 rain), with a few more very heavy rain hours, mostly in the Pacific Northwest and Ohio. Same rain and temperature products as the training years.

  Page: https://claude.ai/artifact/UeaxsBnxwjopgqCGiL9Jhe
- **Held-out basins: still sealed.** The opening is prepared and tested, with 14 small questions for Omri. The analysis plan will be frozen before the opening. Target: late December.

### WY2026 results — [edit] draft — to discuss with Omri before the meeting

*Exploratory reading of the frozen scores, development basins only (not the held-out test). Main view: the five baseline models, each at its flood-picked checkpoint (lowest median error on each basin's top 2 % of hours, Q98, in the checkpoint year), 2-year floods.*

1. **Do the WY2021-25 skills carry over to WY2026?** Each model is compared with itself, its own test year against WY2026, with the same rules and basins.
   - The national flood score (CSI) moved from 0.13-0.26 to 0.15-0.20, so it is broadly the same level.
   - The five models are much closer to each other on WY2026: the spread from best to worst fell from 0.13 to 0.05.
   - Fewer of the models' flood warnings were right (precision fell for 4 of 5 models), while the share of floods caught held. Timing barely changed.
   - Hour-by-hour fit was lower: median NSE fell from 0.31-0.42 to 0.07-0.18. [edit] worth a sentence on why.
   - WY2026 was a modest flood year nationally (50 two-year floods per 100 basins, like WY2022), but unusual by region: few floods in the Northeast and Southeast, many in the Pacific Northwest.
2. **How different are the five models on the same floods?**
   - Of 1,158 floods, 51 % were caught by no model and 11 % by all five. If each model caught a flood like a coin flip at its own overall rate (24-32 %), these shares would be 18 % and 0.2 %. So the models miss and catch the same floods. Part of this is the floods themselves (small floods are hard for all), so the reference is a floor, not a fair null.
   - Large floods (≥ 3× the 2-year level) were caught by all five in 36 % of cases. Floods just above the level were missed by all five in 68 % of cases.
   - False alarms are the opposite: 56 % of false-alarm episodes come from one model only.
3. **Method comparisons (secondary).** These go the same way as on WY2021-25:
   - the flood-weighted loss lowers CSI (−0.050 vs −0.04 before);
   - picking the checkpoint by flood error raises it (+0.022 vs +0.030).
4. **Caveat.** The comparison "spread across models on one year vs across years" is not like for like: different years also mean different floods. A fair baseline is proposed but not built. The figure stays on the page but is out of the meeting set (Omri, 2026-12-16).

## To show

1. **WY2026 results page:** https://claude.ai/artifact/3jRCjdf8JQmLHBcmDy3Dar (meeting record: `journal/meetings/2026-12-16_artifacts/wy2026_results/index.html`). Suggested figures, in `.scratch_local/wy2026_results_figures_20261216/figures/`:
   - `q1_national_dumbbell_q2.png`: each model, its own year vs WY2026. Look at: the same level, and a narrower spread across models.
   - `q1_typical_year.png`: how WY2026 compares as a flood year, by region.
   - `q1_groups_csi_q2.png`: regions and basin types. Look at: the same weak groups on both sides (Colorado/Great Basin, smallest, snow).
   - `q2_caught_by_how_many.png`: how many of the five models caught each flood, against the independent-models reference. Look at: the two ends (none, all five).
   - `hydro_15_01208950.png`: a flood caught by two of the five models (Northeast, 19 km²), with rain bars.
2. **Sealed-context page** (the bottom lines above): https://claude.ai/artifact/UeaxsBnxwjopgqCGiL9Jhe (record: `journal/meetings/2026-12-16_artifacts/sealed_context/`).
3. **Event scores WY2021-25** (if asked): https://claude.ai/artifact/4YMbi7B2jau7iTWAmvvTxy

## Decisions needed

1. **The event definition (Omri wants this first).** Pulses less than 24 h apart make one flood, however deep the dip between them. A flat peak is timed at its first hour. Timing is reported both at the peak and at the threshold crossing.
   - (a) Keep the rule as is, and run a dip-depth splitting rule later as a sensitivity check.
   - (b) Change the rule now, before the held-out opening.
   - Suggested: (a). Changing it would mean re-scoring everything; the held-out opening uses the same frozen rule.
2. **Next stage: the four-arm long-context study.** Same model, basins and scoring; only the history the model sees changes:
   1. 120 h hourly (today's model);
   2. 336 h hourly;
   3. 120 h hourly plus about 9 days of daily steps;
   4. 120 h hourly plus about 360 days of daily steps.

   Several seeds per arm, and event scores. The architecture (how to join the daily and hourly parts) and the daily data source are decided later.
   - (a) Approve the four arms as the next stage's design.
   - (b) Start with arms 1-2 only (the cheaper test), then add the daily arms.
   - Suggested: (a). The literature shows no study that removes the long memory and measures what it adds, so the design is planned so that "no gain" is also a result.
3. **An extra check: score each model against its own flood level?** Today every model is judged against the observed 2-year flood. A model that is biased low would then miss floods it actually "sees" as floods. Proposal: a diagnostic beside the main scores, using the same estimator on observed and modelled flow (as in Nearing et al. 2024).
   - (a) Add it as a labelled diagnostic, after the held-out opening.
   - (b) Not now.
   - Suggested: [edit] Omri.

## Proposed goals for the next two weeks (Dec 17-30)

1. Settle the WY2026 reading with Efrat's comments and record it.
2. Held-out basins: answer the open questions, freeze the analysis plan, open once (late December).
3. IGS poster abstract: draft to Efrat by about Dec 24 (due Dec 31), open-ended, no "winner" wording.
4. Next stage, first step: check the daily rain sources (record length, fit with the hourly radar rain) for the long-context arms.
5. Groundwater course: [edit] next classes.

## Open loose ends

- Omri's own lab presentation: Dec 30.
- Context, not a decision: the dry basins where the flood-weighted loss adds false alarms may later justify targeted fine-tuning for dry areas.
- Every run still uses one seed.

---

# Meeting outcome

Filled by /debrief after the meeting.

# Week plan

Filled by /debrief after the meeting.
