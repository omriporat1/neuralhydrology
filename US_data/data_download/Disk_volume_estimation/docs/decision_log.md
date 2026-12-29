

# Decision Log

## 2026-12-29 — Why floods are detected in time, late or missed: group definitions and first evidence (step 0 of the lead-time experiment)

Source: `.scratch_local/flood_rain_groups_20261229/RESULT.md`. Existing 6-hour forecasts, 2,307 development basins, WY2021-25, 2-year floods. No model, split, target or scoring rule changes. Added with Omri's approval, 2026-12-29.

**Decided (Omri).** "In time" means at least 1 hour of warning; kept after seeing the result. This gives 1,706 floods in time, 586 late and 5,832 missed. The rain window is in the entry below.

**Working definitions (Claude's suggestion, accepted by Omri for this comparison).**
- Groups are compared within the five frozen basin-area classes and within flood-size classes split at 1.2, 1.5 and 2 times the 2-year level.
- Floods with less than 5 mm in the window are a separate group. Windows with a rain gap or starting before the water year are left out and counted.
- A missed flood that stayed above the level for 7 or more unbroken hours counts as "late rain is not a good explanation". A shorter one with at least half of its rain in the last 6 hours counts as "late rain is a likely reason".

**First evidence, not a decision.** Of the missed floods, 31 % fall in "likely reason" and 44 % in "not a good explanation". This split of the short floods was chosen after the first results. Main numbers recomputed independently on 2026-12-29. It does not prove the cause; the pilot tests that. Correction to the 2026-12-28 timing note: rank correlation 0.48, not 0.47.

**Strongest argument against.** The 7-hour rule is not strict, because rain after the start can keep the flow high. Counting only long floods with little rain in the next 6 hours, "not a good explanation" falls from 44 % to 28 % of the missed floods.

## 2026-12-29 — Event-rain window for comparing floods detected in time, late and missed: 24 hours, with 48 hours as a check

Source: `.scratch_local/control_20261229/DECISION_LOG_DRAFT_event_rain_window.md`. Added with Omri's approval, 2026-12-29.

**Decision (Omri, 2026-12-29).** The rain of a flood is the basin-average rain in the 24 hours up to the hour the observed flow first exceeded the 2-year level. The same comparison is repeated with 48 hours as a check. Fixed before any rain result was read.

**Why.** Step 0 of the lead-time experiment (entry of 2026-12-28) requires the window to be fixed first. The measure is the share of this rain that fell in the last 6 hours, which the 6-hour forecast could not know.

**Strongest argument against.** 24 hours may cut off part of the rain in larger, slower basins. The 48-hour check should show whether that matters.

## 2026-12-28 — Lead-time experiment: scoring rule, order of steps, and lead time 0 for simulation only

Source: `.scratch_local/lab_talk_litrev_20261220/LEAD_TIME_EXPERIMENT_OUTLINE_20261227.md`. Added with Omri's approval, 2026-12-28. Nothing has been launched.

**Question.** Are floods missed because the rain had not fallen yet when the forecast was made, or because the model did not turn known rain into a flood?

**Decisions (Omri).**
1. Step 0 first, without training: score the existing 6-hour predictions of WY2021-25 at 1, 3 and 6 hours, compute the warning time, and compare floods detected in time, detected late and missed (rain in the last 6 hours before the crossing, and duration above the flood level). The event-rain window is fixed before any result is read.
2. Pilot after step 0: lead times 1, 3 and 12 hours in one rotation, 3 runs, about 14 GPU-hours. It tests the procedure and gives no conclusion. The other four rotations (12 runs, about 56 GPU-hours) and any further lead time need a new go-ahead.
3. Lead time 0 is allowed as a target for simulation only, never as a forecast. It needs a change of the target check in `src/baseline/nh_config_generation.py`.
4. Scoring at every lead time: precision and recall at the same tolerances (1, 3 and 6 hours), and the share of floods with an alarm before the observed crossing.

**Kept fixed.** The frozen 6-hour configuration (120 h input, 12 epochs), no hyperparameter search, standard NSE loss. The flood pick is the main result and the NSE pick stands beside it, each chosen per lead time on the checkpoint year. One model per lead time. The same basins, floods and hours for all lead times.

**Not used.** WY2026 and the held-out basins: opened once per stage and never used to pick a model (2026-12-06). Omri: after the full results over 2021-2025, another opening of both sets might be approved. That is a separate, later decision.

**Strongest arguments against.** The configuration was chosen at 6 hours, so other lead times may look slightly worse for that reason only. Stage 2 may change the model, and the curve would then have to be repeated.

## 2026-12-24 — Literature review for the lab talk: the decisions that outlast the talk — record only (added 2026-12-29)

Source: `.scratch_local/lab_talk_litrev_20261220/DECISION_LOG_DRAFT_lab_talk.md` (discussions of 2026-12-21, 12-22 and 12-24). Slide order and wording stay there. The talk is on 2027-01-13. Added with Omri's approval, 2026-12-29.

**Decided (Omri).**
- **The review is the first pass at the introduction of the first manuscript** (stages 1 and 2). The exact framing of the gap waits for results.
- **Comparison rule.** Each machine-learning study we cite is tagged by whether it takes observed streamflow as input. We compare skill only with models that do not, because a model that needs observed flow cannot serve ungauged basins.
- **The four stage-2 versions of 2026-12-09 are confirmed as described there**, including the pair with the same 14-day look-back.

**Open question, not a change of plan.** The talk asks whether basin-average rain limits the skill. Richer rain inputs stay parked (decision 3 of 2026-12-16) until the plan review.

**Strongest argument against recording this now.** The meeting with Efrat on 2026-12-30 may change the stage-2 plan. If so, that gets its own entry.

## 2026-12-23 — Stage-1 messages: three approved, one kept as a working assumption; false-alarm finding parked — record only (added 2026-12-27)

Source: `.scratch_local/holdout_page_20261220/DECISION_LOG_DRAFT_holdout_page.md`, from "Verdicts on the candidate stage-1 messages" on (added with Omri's approval, 2026-12-27: "Add them"). Basis for the Dec 30 stage-1 summary and the IGS abstract. No new model runs; development and held-out tables already produced.

**Messages, in this order (Omri, 2026-12-23).**
1. "In basins the models never saw, they catch floods about as often as in familiar basins. Alarms are less reliable overall, mostly because of a small number of basins with many false alarms."
2. "The five models tend to catch the same floods, and largely miss the same ones: about half of the 2026 floods were missed by all five." (Wording changed on 2026-12-28, Omri's own; the numbers are unchanged. It first read "mostly catch and miss the same floods".)
3. "In 2026, agreement between the five models showed how far to trust an alarm: the more models agreed, the more often the flood was real." WY2026 only; no vote level picked. To be stated with message 2: no vote recovers a flood that all five models missed.

**Working assumption, not a message (Omri).** "A single basin in a single year tells us little; we trust patterns that repeat across years and many basins." It guides how results are considered, presented and interpreted.

**Comparison habits adopted (Omri).** (1) Compare later stages with stage 1 on the same basins and years, in all five years, and report in how many the improvement repeats. (2) Calculate uncertainty by resampling basins and storms, not single floods or hours. (3) Say plainly what the data cannot answer, especially about rare floods. Idea for January, not scheduled: estimate the smallest improvement the design can detect, before stage 2.

**Exploratory and PARKED (Omri), not a tested conclusion.** Comparisons were chosen after seeing the results; details, limits and corrections are in the source draft. 2-year floods, pooled over the five models:
- The top 12 of 250 unseen basins hold 68 % (own years) and 75 % (WY2026) of the unseen false alarms.
- False alarms fall as a basin's 2-year flood per km², relative to its 10 most similar development basins, rises (rank correlation −0.40 development, −0.63 unseen). The ratio uses the basin's own flow, so it diagnoses and cannot flag an ungauged basin.
- Strongly groundwater-fed and snowy basins stand out; the number of dams does not.
- The IGS abstract is to leave room for adding this to the poster.

## 2026-12-21 — Held-out reading rebuild v002: frozen per-cycle 30-flood rule, side notes A/B, new gallery rules, hourly ensemble and alarm vote — record only

Source: `.scratch_local/holdout_reading_20261220/DECISION_LOG_DRAFT_rebuild.md` and `REBUILD_NOTES.md` (added with Omri's approval, 2026-12-21). Results in `.scratch_local/holdout_reading_20261220/results_v002/` (71 files + sha256 manifest, verified locally against Moriah). Held-out per-basin data stayed on Moriah (option b).

**Counts-only rule (Omri: "Yes, rebuild it").** The v001 reading script applied the 30-flood minimum to the five-model pooled total only; the frozen rule (2026-12-06, 2026-12-17; `small_reason` in `src/baseline/wy_rotation_event_scores.py`) also requires every cycle ≥ 30. v002 applies the frozen rule to the region/basin-type table and figure and writes per-cycle counts. 14 held-out cells became counts only (own years: all 7 regions + snow, fewest floods in one cycle 0-20; WY2026: 6 of 7 regions at 7-19 per cycle; Great Lakes, Ohio & Tennessee keeps its rate at exactly 30). Development cells and the area/wetness thirds keep their rates. H/M/F unchanged; the 23 national files are byte-identical to v001. Anti-slip check: the same rule on the national group reproduces the scorer's own flags on all four sides.

**Frozen-plan side notes (Omri: "Yes, same run").** A: headline table without the 4 out-of-range basins (246 kept), largest change 0.02. B: held-out NSE vs distance to nearest development basin, Spearman −0.18; 31 basins beyond the development 90th percentile, including all 4.

**Gallery rules, changed after the reading (Omri: "Yes, same run", "No minimum, label", "You need to fix this").** ≥ 80 % observed hours in the window (4 of 110 floods excluded); the timing-spread slot takes single-peak floods only; no minimum flood size, each panel labelled with area, peak m³/s and multiple of the 2-year flood. USGS site numbers in titles and `hydrograph_figures.csv` for the 17 gallery basins only, a narrow exception to option b at Omri's request. v001 figures 11, 13, 17 fail the new rules and stay in the appendix.

**Five-model views as stage-1 results, WY2026 only, untuned, labelled "added after the reading".** Hourly ensemble (median, mean, mean of the middle three; Omri: "Add that to the stage-1 result; ... it does not involve tuning"): held-out median NSE +0.14 over a typical single model, ensemble better in 91 % of basins, about the best single model; hydrographs show ensembles thick, members thin (Omri). Alarm vote at ≥1 to all 5 models (Omri: "Yes, all five levels."), all levels counted alike (episodes merged within the 6 h pad): 2-3 of 5 best on development; held-out intervals overlap; no level picked. Populations: development 2,304-2,305 basins, held-out 250/250.

**Check fixes (technical, recorded because the first pass touched > 1 % of basins).** Ensemble observation agreement now within 0.001 m³/s (largest real gap 0.00026; the first relative 1e-6 test wrongly dropped 186/250 held-out and 1,611 development basins; 0 now). Side-note-B check uses relative 1e-12 (failed job 47506092 from a CSV round-trip; its folders moved aside, not deleted). Ensemble rerun moved from a full glacier queue to catfish, job 47508679 (Omri: "It can check if other resources or nodes in Moriah are available"); 47507911 cancelled after it started.

**Open.** The Moriah manifest id-check pattern misses 8-digit ids starting 1-9 (local check clean); fix before the next reading. Two cosmetic figure glitches left as is (`hydro_ens_ho26_14` subtitle rounding; "Wy2026" panel title). Still drafts: `holdout_page_20261220/DECISION_LOG_DRAFT_holdout_page.md` (page choices and reading answers, kept there by design) and `lab_talk_litrev_20261220/DECISION_LOG_DRAFT_lab_talk.md`.

## 2026-12-20 — Held-out opening (spatial_holdout_nonca), stage 1: flood counts acknowledged, event scores run, reading outputs built on Moriah — record only

Source: `.scratch_local/holdout_opening_20261217/DECISION_LOG_DRAFT_holdout_opening.md` and `.scratch_local/control_20261220/DECISION_LOG_DRAFT_control_20261220.md` (added with Omri's approval, 2026-12-21).

**Opening, 2026-12-17 (Omri's go ~15:20: "I give the go.").**
- Threshold build (h2o, exit 0): 250 of 250 held-out basins have a threshold (standard 232, lower confidence 9, regional 9). 2-year lift share at the 0.02 floor 1/250 = 0.40 % (under 3 %, no Q3 acceptance needed). Sensitivity floors 0.01 → 0 %, 0.05 → 2.80 % (built, unscored). Table sha256 `a549045c…5851558`. Q8 area check: 0 of 250 differ by > 1 %.
- Readiness 47409562 READY at 43f946e; claim 47413984, receipt `26bb4d62…aae7e`; ledger commit f6f996f; cycle array 47414333 (tasks 1-5) and finalise 47414334, all COMPLETED 0:0.
- Q2 cycle-5 area rule did not fire on any gap. Rotation-year slot: WY2021 248 basins, WY2022 249 (no finite target), 250 for WY2023-25.
- Events freeze, both slots, exit 0: rotation years (job 47420319, counts sha256 `934bf225…5d23`), WY2026 (job 47420353, `f159b827…ff33`). Most region and snow cells are under the 30-flood minimum; national cells are above.

**Flood counts acknowledged (2026-12-17).** Omri, after seeing the counts table: "Yes, acknowledge both."

**Event scores (2026-12-20), at f6f996f, both exit 0.**
- Rotation years: job 47462667, `EVENT_SCORES_WRITTEN.json` sha256 `787e8f0b…17b2`. National 2-year, pooled over five cycles, arm minus reference, basin-bootstrap 95 %: C1 (magw_flood − base_flood) CSI −0.019 [−0.035, −0.003], k 4/5; C2 (magw_nse − base_nse) CSI +0.004 [−0.010, +0.018], k 3/5.
- WY2026: the launch was stopped twice by the session's permission check; Omri allowed it ("Yes, run it"). Job 47463059, sha256 `44b4075c…6bd6257`. 550 observed 2-year floods pooled (110 per model), 230 five-year. C1 CSI −0.029 [−0.059, −0.007], k 5/5; C2 CSI −0.006 [−0.028, +0.012], k 4/5. Timing on common hits is counts only (a cycle under 30 common hits).
- Numbers only, no verdict. The magw NSE pick is λ = 0.5 in all five cycles, so C2 and C4_l0.5_nse are the same models.

**Reading outputs stay on Moriah (option b).** Built on Moriah; only finished figures, aggregate tables and a sha256 manifest come back to `.scratch_local/holdout_reading_20261220/`. Held-out per-basin score files and series are not copied locally. Chosen by the control session while Omri was away, confirmed by Omri 2026-12-20 ~15:15: "I confirm option b, keep the data on Moriah."
- Job 47463381 stopped on a scratch-script check (development model 4 scored 2,305 of 2,307 basins on WY2026); the check was limited to basins scored by all five models. Rerun 47463397 at f6f996f: every F1 matched the comparison files (max relative gap 2.6e-16), held-out WY2026 false alarms matched the frozen counts (0 mismatches), 44 files back, all sha256 match, no basin ids.
- Edge cases under the standing rule (each < 1 % of basins, no result direction affected): area thirds on development terciles (6 of 2,307 basins move third); each side uses its scored population as the score files have it; flood agreement counts only floods seen by all five models (development WY2026 1,158; held-out 110); flashiness thirds on development RBI terciles; 5 basins without a wetness value; one bootstrap generator (seed 20261115, 2,000 draws); maps side by side on a shared scale, no difference map; 17 hydrographs (tiers 9/6/2), three categories empty for lack of candidates, rain read for those 17 only.
- Not built: Tier-2 extras (plan v001 steps 7-8).

**Still drafts, not logged:** F1 reading layer (`.scratch_local/f1_event_score_20261217/DECISION_LOG_DRAFT_f1.md`); results-page presentation choices and the open counts-only question (pooled vs per-model 30-flood minimum; `.scratch_local/holdout_page_20261220/DECISION_LOG_DRAFT_holdout_page.md`); IMS copy choices (`.scratch_local/ims_copy_plan_20261220/DECISION_LOG_DRAFT_ims_copy.md`). Follow-up noted: the development WY2026 page appears to label the driest group "wettest third".

## 2026-12-20 — IMS folder copy to h2o: copy method, folder layout, order and checks — record only (added 2026-12-21)

**Login.** The IMS site needs a Windows (NTLM) login. Omri saved it himself in `~/.netrc` (chmod 600) on h2o. Claude never asked for it, typed it or stored it.

**Method: a project-written curl script, not `wget -nc` or rclone.** rclone's http mode cannot do NTLM and is not installed. `wget -nc` leaves interrupted files half-written and then skips them. The script writes `.part` files, checks each file's size against the site listing, and moves files into place with a hard link that fails if the name exists, so it never overwrites. Re-running resumes.
- Batched: one curl process per directory, 8 directories at once. Measured on h2o: a new curl per file took 0.18 s per file; a batched curl took 0.033 s per file (131 files/s at 8 at once, 241 at 16). Total about 2.5 days, against about 12 days for CLM alone with the first design. 8 rather than 16, to be gentle with both servers; `P=16` stays available.

**Layout.** New folders named like the site (`MANUALS/`, `INCA_RAIN_ARCHIVE/`, `INCA_ARCHIVE/`, `CLM/`) under `DataFromIMSApril2026`, not merged into existing folders. Known duplicates are accepted in return for complete, self-contained site copies: 336,074 INCA_ARCHIVE files (65 GB) already in INCA_Database/INCA_EC with the same name and size, and INCA_RAIN_ARCHIVE 2010–2022 matching the RainMaps tar contents (about 14 GB). That is about 80 GB, 4 % of the copy.
- Work files go in `DataFromIMSApril2026/_ims_copy_work/` because `/home` on h2o is full. Measurement output is in `/tmp/ims_crawl_omrip` on h2o (about 730 MB, chmod 700) and can be deleted once the copy is settled. screen is used, since tmux is not installed.

**Order and scope.** MANUALS → INCA_RAIN_ARCHIVE → INCA_ARCHIVE → CLM, by measured size. CLM is by far the largest: 1.89 TB in 23.7 million files. Everything is copied, CLM included. The driver stops after any folder whose copy logged a failure or whose check is not clean.

**Completeness** is checked by file size against the site listing, since the site gives no checksums. The check streams the list line by line.

**Files the IMS firewall refuses are listed and skipped (Omri, 2026-12-21).** The firewall refused 523 uncompressed rain `.asc` files with a "Request Rejected" page. Omri chose to continue and ask IMS about them separately. The copy logs them as `BLOCKED_BY_IMS` and does not stop for them; the completeness check reports them apart. Any other failure still stops the copy, and so do refusals reaching at least 2,000 files and more than 1 % of the files tried.

Draft: `.scratch_local/ims_copy_plan_20261220/DECISION_LOG_DRAFT_ims_copy.md`. Approved by Omri 2026-12-21 ("Yes, add it").

## 2026-12-17 — F1 as a reading-layer event score (Decision 2b, 2026-12-16, implemented) — record only (added 2026-12-21)

**F1 is computed in a reading layer, not in the frozen scoring files.** `src/baseline/event_score_f1.py` (e6201ee) computes F1 = 2H/(2H+M+F) from the saved counts. Pooled F1 sums the counts first. CSI stays the main score.
- Check against the saved CSI: passes on every saved development table at floors 0.01/0.02/0.05 (6,104 / 6,104 / 6,048 values, largest relative gap 2.6e-16). The held-out reading (job 47463397) matched the comparison files to the same 2.6e-16, which settles the one-year check the draft left open.

**F1 intervals reuse the frozen basin resampling** (seed 20261115, 2,000 draws). An F1 interval is given only after the same resampling reproduces the saved CSI, recall and precision intervals exactly. F1 rises with CSI, so an F1 interval excludes 0 exactly when the CSI interval does; at floor 0.02 this was confirmed for every comparison, line and group.

**Figures.**
- Shared scales: WY2026 national dumbbells put CSI, F1, recall and precision on one 0–0.55 scale (before: CSI 0–0.32, recall 0–0.42). In the WY2021-25 difference figure (F3), CSI and F1 share a scale; recall and precision keep their own.
- CSI only, with a note on the page, because F1 gives the same order and signs: region, snow, basin and map figures (WY2026); region and floor figures (WY2021-25); the event-CSI checkpoint-pick figure (f9), whose counts were not in the files read.

**Open, carried:** the published WY2021-25 near-miss figure (f6_near.png, 616 px, with median lines) was not drawn by the current `make_figs.py` (564 px). This mismatch was already there before F1; the published figure is kept. Check it before reusing that page script.

Draft: `.scratch_local/f1_event_score_20261217/DECISION_LOG_DRAFT_f1.md`. Approved by Omri 2026-12-21 ("Yes, add it").

## 2026-12-17 (afternoon) — Held-out claim and finalise code: Q2 cycle-5 area rule records and does not stop, Q3 lift-share acceptance, Q4 ids in refusals — record only

**Cycle 5 lacks area-excluded basins at finalise (Q2).**
- This applies to the held-out scope only, on the one-water-year finalise path.
- When the basins the cycle-5 model did not score are all on cycle 5's own area-excluded (G3) list:
  - cycle 5's own S-variance cut-off stays the applied one;
  - the cut-off is also computed over every basin scored that year, with each missing basin filled by the median of the other cycles' observed variances for it;
  - record, do not stop (control 2026-12-17, under Omri's standing rule for area and tolerance technicalities, mirroring Q1): neither the gap between the two cut-offs nor any basin changing side refuses, so the rule cannot strand the opening between claim and finalise (Q13);
  - the basins whose observed variance falls on a different side of the two cut-offs, in any cycle's model, are counted;
  - the cycles that scored every basin are checked against the cut-off over every basin (within 1e-4), not against cycle 5's reduced-set one.
- The sealed variance sidecar records the missing basin ids, both cut-offs, their relative gap, and the side-changing basin ids with a count per cycle.
- The printed line and the returned summary give counts only: basins missing, the gap, basins changing side.
- A missing basin not on cycle 5's own area-excluded list still refuses, as before.
- Earlier version (superseded the same day, never used on held-out data): the two cut-offs had to agree within 1e-4, else finalise refused.
- Implementation:
  - a keyword `fill_last_area_excluded` in `sealed_opening_finalise_amendment.one_year_s_variance_cutoff`, off by default;
  - the runner sets it only for `spatial_holdout_nonca`;
  - the development path is unchanged, which a test pins against the module at 33aa02a.

**Lift share at the held-out claim (Q3, rule A4 of 2026-12-13).**
- If more than 3 % of held-out basins with a threshold have their 2-year threshold lifted to the 0.02 mm/h floor, the claim refuses.
- It goes on only when `--holdout-accept-lift-share <share>` gives that exact share (Omri's written acceptance).
- An acceptance given when the share is not above the limit also refuses.
- The claim prints the share on its own line.
- The events-freeze check is unchanged.

**Basin ids in messages (Q4).** Held-out basin ids may appear in refusal messages; reports stay counts only.

**Why the rule was changed the same day (control).**
- Whether cycle 5 drops a held-out basin for area cannot be known before the opening: the scorer derives each basin's area from that basin's own flow in cycle 5's training years, which is sealed. A catalogue-dates screen (counts only, no flow) found 0 of 250, but it missed both real cycle-4 drops on the development basins, so it predicts nothing (`.scratch_local/holdout_code_20261217/REPORT_g3_holdout_count.md`).
- On synthetic 250-basin sets, dropping one basin moved the cut-off by a median 0.2-0.3 %, inside 1e-4 only 3-4 % of the time, so the first version would most likely have refused, inside the no-commit window.
- A counts-only read of held-out flow before the claim was offered and not taken (a new way of opening sealed data).
- Code: 15f3375 (first version), d746b74 (record, do not stop); 175 tests pass; fresh review PASS, nits only.
- Left over: the claim receipt does not record a lift-share acceptance; the held-out event freeze and the decision log record it instead.

## 2026-12-17 — Held-out opening: Omri's answers to the 14 preparation questions, a standing rule for area and tolerance technicalities, and the analysis plan fixed before the opening — record only

Questions with background: `.scratch_local/holdout_opening_prep_20261214/QUESTIONS_FOR_OMRI.md`. Answers as given:
`.scratch_local/control_20261217/HELDOUT_ANSWERS.md`. Nothing sealed was read for any of them.

**Standing rule (Omri, at question 2).** Basin-area and float-tolerance technicalities are decided by Claude's
recommendation without asking each time: take the option that keeps the run going under rules already decided and
reads no extra sealed data, record what happened and report counts. Omri is asked only if a result's direction
would change, more than about 1 % of a basin set is affected, or sealed data would be opened in a new way. Each
such choice still gets a line in this log.

**Scoring and finalise.**
- **Q1.** A basin on different sides of the low-variance cut-off for different models: recorded, not a stop. The
  count is reported and the affected comparison shown with and without those basins.
- **Q2 (standing rule).** If the cycle-5 model leaves out held-out basins and they are exactly on its own
  area-exclusion list, the cut-off is also computed over every scored basin (other models' values for the missing
  ones). Within the 1e-4 tolerance finalise goes on and records the missing basins; otherwise it refuses as today.
  Coded with tests, off by default; only the held-out run turns it on.
- **Q12 (standing rule).** Held-out WY2026 uses the 2026-12-15 rule (tolerance 1e-4, cut-off over every scored
  basin), with Q1 and Q2 settled.

**Thresholds.**
- **Q3.** If more than 3 % of held-out basins have their 2-year level lifted to the 0.02 mm/h floor, the claim
  stops before any model runs, unless Omri's written acceptance (rule A4, 2026-12-13) is given to the claim. The
  events-freeze check stays.
- **Q8 (standing rule).** Areas for the held-out threshold build come from the S1 basin table (checksum a8894f…),
  so threshold areas match the event-score areas; the build reports how many basins differ from the
  attribute-file area by more than 1 % (counts only).
- **Q9.** The 0.01 and 0.05 mm/h sensitivity tables are built in the same read of held-out flow as the main 0.02
  table. They feed no score; using them later is a separate, labelled decision.
- **Q11.** Held-out basins with no threshold (region without a development fit) are counted and reported; the
  rules stay as they are.

**Procedure.**
- **Q4.** Held-out basin ids may appear in refusal messages; reports stay counts only.
- **Q5 and Q10.** The contract wording stays; the ledger notes that the opening starts at the threshold build, and
  Omri's go for the opening covers the threshold build.
- **Q6.** The held-out code (claim on the held-out list and table, Q2, Q3, two review fixes) is committed and pushed
  after its tests and a fresh review. Moriah pulls only at Omri's go.
- **Q7.** Package v003 for both held-out scorings (one package, one checksum, as in the development opening).
- **Q13.** No commit to master between the held-out claim and its finalise, docs and close-day included. Close-day
  notes wait in `.scratch_local/` and are committed right after finalise.

**Analysis plan (Q14), approved by Omri as version 2.** Fixed before the opening in
`docs/holdout_analysis_plan_v001.md` (sha256 recorded in the commit message). In short:
- Frame: Q1 (do development skills hold on held-out basins, like with like) and Q2 (how different are the five
  models on the same held-out floods); method comparisons secondary.
- Every analysis of the WY2026 development page is repeated with the same definitions and filters, plus F1 next to
  CSI (Decision 2b of 2026-12-16).
- **14a.** The basin-mix reweighting is one robustness line under the Q1 table. Omri doubted it matters; a dry
  run on static attributes agrees: region shares within 1.2 points, weights 0.75-1.27, effective size 2,282 of
  2,307 (`.scratch_local/control_20261217/reweight_dryrun/`).
- **14b.** Per-basin model spread on held-out WY2026: the WY2026 page's rule (basins with at least one flood,
  best-minus-worst CSI).
- **14c.** Distance vs 2-year CSI: basins with at least 3 observed 2-year floods over their five own test years.
- Against the plan: the WY2026 development reading's own open choices are not settled yet; freezing copies them.
  If a development choice changes later, the held-out reading shows both, the changed one labelled "added after the
  opening".

## 2026-12-16 — Meeting with Efrat: stage 1 closes after the held-out opening with a summary and a plan review; flood definition kept as the working rule; richer rain inputs parked — record only

**Decision 1 (Efrat, Omri agreed).** Stage 1 is concluded after the 250 held-out basins are opened and read. For
the 2026-12-30 meeting Omri brings a short stage-1 summary (only the messages that matter), and the meeting decides
whether those messages change the plan for the next stages or whether it continues as written. No change to the
stage-2 design until then.

**Decision 2 (Efrat accepted).** The flood definition stays the working evaluation rule: each basin's own 2-year
level from the WY2011-25 record, pulses less than 24 h apart merged into one flood, ±6 h matching, CSI as the main
score. The short record is reported as a caveat. A sensitivity check of the rules (and a bootstrap of the 2-year
level) is done at the end, not before the held-out opening.

**Decision 2b (Omri, 2026-12-17, after the meeting).** F1 = 2H/(2H+M+F) joins precision, recall and CSI as a
standard event score, shown in every event-score table and figure, from the same hit/miss/false-alarm counts. It is
added before the held-out opening and the stage-1 summary. CSI stays the main score for comparisons.
- Note: from the same pooled counts, F1 = 2·CSI/(1+CSI), a fixed increasing function of CSI. So F1 ranks pooled
  results exactly as CSI does (and per-basin medians too); it adds a familiar scale for readers, not new evidence.
  Means over basins can differ slightly.
- F1 needs only the saved counts, so for the held-out opening it can be read from the frozen scorer's output
  without changing the frozen code.

**Decision 3 (Efrat, Omri agreed).** Rain inputs beyond the basin average (for example per-hour spread inside the
basin: min, max, SD) are not a stage of the plan for now. They may return at the plan review of Decision 1 if time
allows. Ideas that might help operationally but can't go into the paper (for example thresholds from the model's
own predictions, i.e. quantile mapping) are listed as they come up and aren't run now.

Context (Omri, 2026-12-17): spatial inputs (gridded MRMS/RTMA fed through a CNN or ConvLSTM) were considered
early and set aside as too complex, in favour of basin-average series that could later carry per-hour summaries
such as min and max. The plan stays flexible: if the basin average proves a hard ceiling on skill, the plan changes.

- Against Decision 3: Omri sees the basin average as a likely ceiling on skill, and the meeting showed small
  basins and peak timing as the weak spots, where rain spread matters most. Answer: the stage plan stays rigid so
  the PhD moves forward; the question is reopened at the Dec 30 review with the stage-1 summary in hand.

## 2026-12-15 (evening) — WY2026 development opening completed: finalise, flood-count acknowledgement, event scores; results read along two questions — record only

**What happened (session "Day 2026-12-15 control" and its fix session).** All runs at fix commit 33aa02a, each with Omri's go.
- **Amendment record** written on Moriah (Omri: "Approve the record", 2026-12-15 15:38 local); sha 8fa13b58….
- **Finalise** job 47368002 (Omri: "Yes, submit it"), 15:46–15:51, exit 0, 276 files hashed. One cut-off 8.2772e-05 (cycle 5's value, all 2,307 basins). Largest cross-model variance gap 2.84e-05 relative (basin 12465400), under the 1e-4 tolerance; no basin changes side between models (231 below the cut-off in cycles 1, 2, 3, 5; 230 in cycle 4, one of its area-excluded basins).
- **Events-freeze** job 47368130 (Omri: "Yes, submit it"), 16:01–16:09, exit 0. 2-year floods: 1,164 events in 2,306 basins (cycle 4: 1,160 in 2,304); 5-year: 341 (339). 08255500 has no threshold (known since 2026-12-10). 40 of 220 cells under 30 events, all at the 5-year level; they report counts only. Counts file sha c1ef153a…5405eb76a.
- **Acknowledgement and event scores.** Omri: "Yes, acknowledge" (16:20). Events-score job 47368345, 16:16–17:15, exit 0, 19 files; comparison sha 7e306b15…1aed; written record 7750c3de….
- **First numbers (2-year floods, five models pooled):** arm 2 vs baseline at the flood pick CSI −0.050 [−0.062, −0.038], 5/5 models (WY2021-25: −0.043); at the NSE pick −0.008 (tie); flood pick vs NSE pick for the baseline +0.022 (WY2021-25: +0.030). 5-year: −0.044, +0.001, +0.029. Exploratory reading only; the five models share one year, so 5/5 counts models, not years.

**How the results are read (Omri, 2026-12-15).** Two questions, also for the held-out basins later: (1) do the skills learned on the WY2021-25 test years hold on WY2026, compared like with like; (2) how different are the five models on the same floods, read through the event-score metrics. Method comparisons (arm 2, checkpoint pick) are secondary. Figures must show differences at a glance; 15–20 rule-based hydrographs with rain bars. Built overnight in `.scratch_local/wy2026_results_figures_20261216/`.

**Strongest argument against (recorded).** The two questions were set after the first national numbers were seen, so the reading frame is not blind to WY2026. The scores themselves were fixed before; the frame for the held-out basins is to be frozen before that opening (frozen 2026-12-17, see that entry).

## 2026-12-15 — WY2026 development finalise: one cut-off check with a float tolerance and the area-excluded basins; fix in the runner, frozen record v001 unchanged

**What stopped.** Finalise 47347040 (WY2026 development opening, stage 1) refused after 35 s and wrote nothing:
"water year 2026: cycle 2 has another observed variance than an earlier cycle for 2305 basin(s)". The check
(`s_variance_cutoff`, `check_comparison_cutoff` in the frozen `src/baseline/sealed_opening_hour_scores.py`)
demands that all five cycles report bit-identical observed variance per basin and the same basin set. In WY2021-25
each year belonged to one cycle, so this never compared two cycles; in WY2026 all five cycles score the same year.
Two causes: (1) float noise from each cycle's own scaler and area (max relative gap 2.5e-5, median ~1e-8,
p99 ~6e-7; 1-2 of 2,305 basins equal bit for bit); (2) cycle 4 leaves out 10246846 and 14198500 for area, by
design. The claim, the ledger line (b02f254) and the five cycles' score files stand; no cycle reruns.
Night options note: `.scratch_local/wy2026_opening_20261214/finalise_refusal_47347040/OPTIONS.md`.

**Decision 1 (Omri, 2026-12-15, accepted the recommendation).** Relative tolerance **1e-4** (four times the largest
gap seen) for the per-basin observed variance across cycles and for the cut-off equality checks. The record of the
step (sidecar) carries the observed spread: max / median / p99 relative gap and each cycle's own cut-off.
- Against: the tolerance is chosen after seeing data. Answer: a real mismatch (gauge, period, unit) moves a variance
  by percent; only observations were looked at, no model scores; the frozen event stage already uses 1e-5 for the
  same reason (2026-10-21 lesson).
- **Flip check** (Omri's OK, Moriah login node, read-only, observations only;
  `.scratch_local/control_20261215/flip_check_output.txt`): the cut-off the frozen comparison applies is
  8.277192275639058e-05; **no basin lies within 1e-4 of it and no basin changes side between cycles** (231 below in
  cycles 1, 2, 3, 5; 230 in cycle 4, which lacks one of them).

**Decision 2 (Omri: "Yes, B1").** The one cut-off (2026-12-08, review O1) is computed over **all 2,307 basins scored
that year**: the value the frozen comparison already applies (cycle 5's). A cycle may lack only the basins on its own
scorer's area-excluded (G3) list; any other missing basin still refuses. Cycle 4's own cut-off (8.3197e-05, +0.5 %)
is recorded for information only.
- This carries the 2026-11-24 acceptance (flood eligibility: only the scorer's own area-excluded list counts) over
  to the S-variance cut-off. It is a new decision, not a reading of the old one.
- Against: cycle 4's pairs are screened by a cut-off partly computed on two basins it never scored. The flip check
  shows cycle 4 sorts every basin it scored exactly as the other cycles do.
- Rejected: B2 (each cycle its own cut-off; reverses O1, changes frozen code), B3 (only the 2,305 common basins;
  differs from the applied cut-off, changes frozen code).

**Decision 3 (Omri: "Yes, C1").** Fix in non-frozen code; procedure record v001 (6bf0bd60…de13) and its 15 frozen
scoring files stay unchanged.
- The tolerant, area-aware check (decisions 1 and 2) lives in non-frozen code; `step_finalise` calls it in place of
  the two frozen checks for openings whose cycles share one water year. The cut-off applied (frozen
  `compare_assessment`) is unchanged, so no reported number changes.
- An amendment record approved by Omri names this entry, the stage and scope, the receipt sha256, the claim commit,
  the fix commit and the exact changed files. The "HEAD = claim commit plus ledger only" guard accepts those listed
  files and nothing else; a frozen file can never be listed (the hash check still refuses). The amendment's sha256 is carried in the one-cut-off sidecar (with the finalise scoring record embedded)
  and, as a byte copy of the record, in the final outputs manifest (implementation choice I1 below).
- No new claim, no second ledger line. The held-out opening later claims with the same v001 record and needs the
  same fix (five cycles, one year).
- Against: it moves a deliberately frozen guard into code the freeze does not cover. Answer: it is a consistency
  guard, not scoring math; the reported value is the one frozen code applied; this entry and the amendment record
  make the change visible; a fresh-Claude review gates the fix commit.
- Rejected: C2 (fix the frozen file, record v002: the held-out claim would then mark WY2026 for a re-score path the
  runner does not have); a scratch finalise that skips the guards; a new stage id or second claim.

**Implementation and review (2026-12-15).** Built by the session "WY2026 finalise fix (C1)": new module
`src/baseline/sealed_opening_finalise_amendment.py`; in `sealed_opening_runner.py` only the imports,
`check_head_is_claim_plus_ledger` and `step_finalise`; new tests `tests/test_sealed_opening_finalise_amendment.py`.
The frozen files at the fix match v001. Packet, review and evidence: `.scratch_local/wy2026_finalise_fix_20261215/`.
- **Choices the brief left open (I1-I8, `DECISION_LOG_DRAFT_finalise_fix_impl.md`):**
  - I1: the amendment's sha256 goes in the sidecar and the outputs manifest, not in the scoring record (that would
    need an edit to `sealed_scope_opening.py`).
  - I2: the record lives at `<scope folder>/SEALED_OPENING_AMENDMENT.json` on Moriah; an unapproved draft there
    refuses.
  - I3: the new check applies only to slots where every cycle scored the same water year; a mixed slot refuses.
  - I4: the cycle whose cut-off is applied (cycle 5) must have every basin.
  - I5: basins near the cut-off or changing side are recorded, not refused.
  - I7: the amendment covers finalise only; the claim and cycle steps keep the strict HEAD check.
  - I8: the changed-file list is exact both ways, computed on Moriah as `git diff --name-only <claim> <fix>` minus
    the ledger.
- **Fresh-Claude review: pass with fixes** (`REVIEW.md`). Fixed before the commit:
  - an infinite variance next to a finite one now refuses (F4);
  - the amendment builder writes the record only after its checks pass (F5);
  - the way out after a failed finalise whose record is rebuilt is written down (F6);
  - the commit is built from a patch of exactly the reviewed lines and checked against it; the held-out session's
    uncommitted runner edits stay out (F1).
- **Order (I6, F2; Omri: "Yes, do that").** With the amendment, Moriah HEAD must be the fix commit plus the ledger
  only. So this entry is committed **in the fix commit**, and no other commit is pushed until the development
  finalise has run (close-day may commit locally and push after). Finalise is rerun with a hand-written sbatch
  (STEP=finalise, EXPECTED_COMMIT = the fix commit), because the submit script has no finalise phase.
- **Open for the held-out opening (F3):** the tolerant path is chosen from the shape of the data, so the held-out
  WY2026 slot would use it without a record of its own, and a basin that changes side would only be recorded. Omri
  decides both before the held-out finalise.

**Still to come (each needs Omri):** his OK to commit this fix with this entry and push it (outside "Go, open
WY2026"); approval of the amendment record; the Moriah fast-forward to the fix commit; the finalise rerun; then
events-freeze and the stop for his flood-count acknowledgement (cycle 4 shows slightly fewer floods: two fewer basins).

## 2026-12-14 — Package v003 built and checked; sealed-context page (Wednesday material); WY2026 development opening launched; held-out claim fix started — record only

**Decisions (Omri, 2026-12-14, Day 2026-12-14 control session and its sessions).** The WY2026 development opening was approved and launched: claim job 47346501, launch commit e68c8e4. Held-out and California stay sealed. Drafts:
- `.scratch_local/control_20261214/DECISION_LOG_DRAFT_control_20261214.md`;
- `.scratch_local/v003_prep_20261213/DECISION_LOG_DRAFT_v003_prep.md`;
- `.scratch_local/v003_builder_20261214/DECISION_LOG_DRAFT_v003_builder.md`;
- `.scratch_local/holdout_prep_20261213/DECISION_LOG_DRAFT_holdout_prep.md`;
- `.scratch_local/sealed_context_20261214/DECISION_LOG_DRAFT_sealed_context.md`;
- `.scratch_local/wy2026_opening_20261214/DECISION_LOG_DRAFT_wy2026_opening.md`.

- **Four overnight recommendations approved.** Omri: "I approve your recommendations for all of them".
  1. v003 keeps v002's flows up to 2025-12-31T23 and uses the November WY2026 download from 2026-01-01 (v003 prep D2, option 1). Against: the first quarter of the test year uses older provisional values.
  2. The v003 builder may edit `src/baseline/policy.py` (v003 prep D1).
  3. The held-out basin table takes area and HUC02 from the static-attributes parquet (sha256 `a8894f12…fe83`). On development basins the two sources agree, with 0 differences.
  4. Push of 987c416, 474fbe3, 2938e27 and 5e4f49f (pushed f0f3bf1..5e4f49f).
- **Package v003.**
  - **The study period comes from the policy file.** 20506ab and fixes 02fffe8, b2c36b5. In `policy.py`, one row per policy: v001 values unchanged, v003 ends 2026-09-30T23 (52,272 h; 136 MRMS / 3 RTMA gap hours). Also `config/stage1_scientific_baseline_v003.yaml` and `scripts/stitch_v003_sources.py`.
  - **Test period ends 2026-09-30, so WY2026 is the test year.** Omri: "Yes, WY2026". Training, validation and test start dates are unchanged.
  - **Identity check rules (v003 prep D3, D4).** Lead targets that point past the cutoff are not compared. Held-out basins get pass/fail and a hash only.
  - **The first stitch on h2o stopped at its own check.** The 33 no-data stations have all-missing WY2026 files, not none. Fix b2c36b5 accepts such a file only if it holds no value. Omri: "Yes, push and rerun". The partial output is parked, not deleted: `/data42/omrip/Flash-NH/tmp/stage1_v003_run/failed_attempt1_20261214/`.
  - **Built on h2o:** 2,557 basins (250 held out).
  - **Audit:** full audit 0 errors, 1 warning (the same as v002).
  - **Identity with v002 up to 2025-12-31T23:** 2,307/2,307 development basins identical, 250/250 held-out basins pass. Attributes and gap timestamps are identical.
  - **Data notes:** 101 negative WY2026 flows were set to missing in two basins, one of them held out. Development basin 02442500 has no WY2026 flow.
  - **Copied to Moriah:** `/sci/labs/efratmorin/omripo/Flash-NH/data/stage1_scientific_package_v003`. All 2,560 checksums OK. Manifest `e493a5d3…` equals h2o's.
  - Evidence: `.scratch_local/v003_builder_20261214/` (REPORT.md, `h2o_run_evidence/`). Both tarballs are kept until Omri decides.
- **Sealed-context page for the 2026-12-16 meeting.** "Where the sealed data sits": https://claude.ai/artifact/UeaxsBnxwjopgqCGiL9Jhe (private). Code: b52a116.
  - **What it reads.** Inputs and basin descriptions only. Forcing was opened only for the 2,307 development basins (4,614 files, list in `h2o_out/files_opened.txt`). No held-out forcing; Omri: "leave out the rain analysis for the held-out basins, for now".
  - **Omri's choices:**
    1. Mark the out-of-range basins, all four by rule (logged in e68c8e4).
    2. Keep the false-alarm group as the top 5 % (115 basins).
    3. Leave the heavy-rain level as it is, with its caveat ("This is not a very important message in my view").
    4. Keep region 09 as its own entry.
    5. Keep the 22 descriptions.
  - **Findings, descriptive:**
    - The held-out basins look like a random draw of the development basins: the largest KS gap is 0.096, against a random-draw band of 0.117.
    - Median distance to the nearest development basin: 0.39 for both sets. A slight far tail: 32 held-out basins lie above the development 90th percentile, against 25 expected.
    - 7 of 250 held-out basins (2.8 %) have a false-alarm basin as nearest neighbour, against 3.0 % for development basins.
    - WY2026: the median basin got 96 % of its 2021–25 average rain, with more very-heavy-rain hours (partly expected by construction) and a cool winter.
    - The WY2026 rain is the same product as the training rain: Oct–Dec 2025 is hash-identical for all 2,307 basins.
  - No year-to-year rain comparison of WY2021–25 had been shown before.
- **Before the held-out opening:** the out-of-range basins and the distance-vs-skill plan are fixed in e68c8e4 (entry below).
- **WY2026 opening timing.** In the morning Omri chose not to rush it ("Let's not rush it"). Once v003 was ready he brought it forward: "Let's start with that now, before Wednesday. … WY2026 is expected to be part of the results presented in the IGS conference". The control session had recommended after Wednesday, so Efrat could comment on the frozen procedure first.
- **Tier-1 scoring procedure frozen.** Record `scoring_procedure_stage1_v001.json`, checksum `6bf0bd60…de13`.
  - It pins 16 files by sha256 and the WY2021–25 development event freeze (`5f162a0a…`).
  - Its text fields (threshold method, metric spec, event rule, C1–C4 with C1 primary, presentation) are taken from the decision log, with no new choice.
  - The held-out opening of stage 1 must reuse it.
- **WY2026 development opening approved.** Omri: "Go, open WY2026", answering "Give the final go to open WY2026, including the one ledger push mid-run?"
  - Before the go: development-only readiness passed (job 47342661, READY). Training-window flows in v003 equal v002 in all 2,307 basins. The preflight passed at e68c8e4.
  - Approval file `approval_wy2026_development.json` (sha256 `37976d9f…`), approved_at 2026-12-14T17:24:41Z. Claim job 47346501.
  - The go also covers the one ledger commit and push. Event scoring waits for Omri to read the observed flood counts.
  - Claim succeeded (receipt b2edb57e…, 2026-12-14T17:39Z); ledger line pushed as b02f254; cycle array 47347035 and finalise 47347040 submitted at b02f254. No pull on the Moriah checkout until finalise starts.
- **Held-out opening.**
  - **Launch plan, prepared without reading sealed data.** `.scratch_local/holdout_opening_prep_20261214/LAUNCH_PLAN.md`. It found that the claim step refuses the held-out scope.
  - **Fix started.** Omri: "Yes, start the fix". The change goes in `sealed_opening_runner.py`, which is not one of the frozen files. It is held uncommitted until the WY2026 event scores are done, because the WY2026 events steps reuse the same runner and submit script.
  - **Opening timing not decided.** The opening itself still needs Omri's go and his answers to O1–O5 in the launch plan.
- **Held-out download (counts-only check):** complete since 2026-12-11, 445/445 sites, 0 errors. No value read.


## 2026-12-14 — Fixed before the held-out opening: out-of-range held-out basins (four, by rule) and the distance-vs-skill check — record only

**Decisions (Omri, 2026-12-14, Day 2026-12-14 control session and session "Held data vs seen data page").** Logged before any held-out result is seen and before the WY2026 claim. Nothing sealed was opened. Drafts: `.scratch_local/sealed_context_20261214/opening_record/OPENING_RECORD_DRAFT_out_of_range_basins.md` and `.scratch_local/control_20261214/PLAN_DRAFT_distance_vs_skill.md`.

### A. Held-out basins with out-of-range basin descriptions

**Decision.** Omri: "Mark them now, as you recommend", then "All four, by rule". A held-out basin is "out of range" if at least one static basin description (a model input) lies more than 10 development standard deviations beyond the development minimum or maximum.

| Basin | Region | Description | Beyond the development range (SD) |
|---|---|---|---|
| 01311500 | 02 | HGAC (share of soil hydrologic group A/C) | 206.4 |
| 13150430 | 17 | CDL_BARLEY (barley share) | 93.0 |
| 08010000 | 08 | CDL_RICE (rice share) | 24.0 |
| 02295013 | 03 | CDL_ORANGES (orange-grove share) | 12.6 |

**Rules for the held-out opening:**
1. These basins stay in every held-out score. Nothing is dropped, capped or re-weighted.
2. The held-out report also gives the headline table without them, as a side note labelled "fixed before the opening". It is not a second headline.
3. The list is fixed as of this entry. A change needs a new logged decision, as for any Tier-1 change (B-Q6).
4. The WY2026 opening is not affected: its basins are development basins.

**How it was measured.**
- Script: `scripts/sealed_context_page.py` (b52a116), Part A, static descriptions only. BFI_AVE and RUNAVE7100 (built from gauge records) are left out.
- Measure: for each description, the distance beyond the development min/max divided by the development SD; a basin's largest value above 10.
- Re-listing: `.scratch_local/sealed_context_20261214/opening_record/list_out_of_range.py` → `out_of_range_basins.json`.
- Why 10: the next held-out basin is 04046000 at 6.4 SD.
- Context: leaving each development basin out of its own range, 24 development basins also exceed 10 SD (largest 48 SD). Likely quirks in the source data; the model reads them as they are.

### B. Distance to the nearest development basin vs held-out skill (descriptive, planned before the opening)

**Decision.** Omri: "Approve, commit first". His idea from the morning of 2026-12-14: does a held-out basin's distance from the development basins go with its skill?

**Status:** descriptive only. Not a headline. Not used to pick a model or checkpoint. It does not change how the held-out opening is scored. Reported as a labelled extra, "planned before the opening".

**Distance (fixed):**
- The distance shown on the "Where the sealed data sits" page (`scripts/sealed_context_page.py`, b52a116).
- Each static description is z-scored on the development basins. BFI_AVE and RUNAVE7100 are left out.
- The distance is the root-mean-square difference to the most similar development basin. A development basin is measured to the most similar other development basin.
- Values for every basin: field `nn` in `.scratch_local/sealed_context_20261214/page/data.json`, sha256 `cb5abaa2367d34cea2b9bc71c80c9518266d5f95c629a69a0a80f5d7f8ad784a`. The analysis reads them from this file.

**Skill:**
- Main: hour-based NSE per held-out basin, baseline arm, adopted flood-aware checkpoint pick. One number per basin: the median over the five cycles' assessment-year scores.
- Also shown, not main:
  - WY2026;
  - the magnitude-weighted arm;
  - the NSE pick;
  - event CSI on 2-year floods, for basins with the event report's minimum event count.

**What is computed:**
1. Spearman rank correlation between distance and the main score across the 250 held-out basins, with a 95 % bootstrap interval over basins.
2. The same correlation among the 2,307 development basins, using their own development scores. This is the yardstick for (1).
3. Median skill of the held-out basins beyond the development 90th-percentile distance (32 on the page) against the rest, with a bootstrap interval.
4. One scatter figure: held-out basins over development basins, with the four out-of-range basins of A marked.

**Rules:**
- All 250 held-out basins are included.
- Definitions are not changed after held-out results are seen without a new logged decision.
- No other distances or skill scores are added afterwards as "planned".


## 2026-12-13 — Event scores WY2021-25, results discussion: validation-year event-CSI pick and its test-year check (sensitivity only, adopted pick unchanged); peak timing as within ±2 h / ±6 h shares; event rule unchanged — record only

**Decisions (Omri, 2026-12-13, session "Event scores WY2021-25: results discussion").** Nothing sealed was opened. The walk-through of the report is not finished: sections 1-8 are covered; the hour-based vs event-based section and later ones remain. Full draft: `.scratch_local/event_scores_discussion_20261213/DECISION_LOG_DRAFT_event_score_results.md`. Report: artifact "Event scores WY2021-25" (https://claude.ai/artifact/4YMbi7B2jau7iTWAmvvTxy).

- **D1, score every checkpoint on its validation year by events.** Omri: "yes, prepare it". All 12 saved epochs of the 20 rotation runs (5 cycles × baseline and arm 2 at weights 0.5, 2 and 8) were scored on their checkpoint year with the committed event functions (d92a28d) at the three frozen floors. Moriah job 47314819 (CPU). No test year, no WY2026, no held-out basin, no new training.
- **D2, the rule, fixed before any pick was read.** Omri: "use pooled CSI, 2-year floods, floor 0.02 as the main pick rule". Highest pooled CSI on the checkpoint year; ties to the earliest epoch, then the smallest weight. The baseline picks from 12 epochs, arm 2 from 36 (weight × epoch). The other floors, the 5-year level and basin-median CSI are sensitivity only.
  - Result: the pick moves in 3 of 5 baseline cycles and 5 of 5 arm-2 cycles. Arm 2 goes to weight 0.5 in 4 cycles and weight 2 in one, where the flood pick took weight 8 in 4. Basin-median CSI is 0 at every checkpoint and cannot pick. Epoch margins are thin.
- **D3, test-year check of the 8 moved checkpoints, as a sensitivity check.** Omri: "Prepare it, don't wait for Efrat". 7 new inference runs into copy folders plus 1 re-score; one control re-inference. Independent review before launch (4 should-fix items fixed). Jobs 47319228 (reproduction check: 0 of 2,305 basins differ) and 47319229 (control: 0 of 2,287 differ). All 9 tasks completed.
  - Floor 0.02, 2-year floods, test-year CSI: baseline flood pick 0.200, baseline CSI pick 0.192, arm 2 flood pick 0.157, arm 2 CSI pick 0.195.
  - Arm 2, CSI pick vs its flood pick: +0.038 [+0.031, +0.045], 5/5 years; false alarms drop from 9,670 to 6,356 with hits unchanged.
  - Arm 2, CSI pick vs baseline, flood pick: −0.005 [−0.012, +0.003], a tie. Baseline, CSI pick vs flood pick: −0.008, worse in all 3 moved cycles. Same pattern at floors 0.01/0.05 and the 5-year level.
  - Reading: with a CSI pick arm 2 ties the baseline; it still does not beat it. Caveat: selection luck (36 vs 12 candidates, thin margins). The adopted flood pick and every committed result are unchanged.
- **D4, peak timing.** Omri: "I accept your recommendation". Report caught floods' peak timing as the share within ±2 h and ±6 h, by basin-area fifths, rather than the median alone. The +6 h mark reads as "no warning left before the real peak". Report-only.
- **D5, event definition.** Omri: "I accept all of those recommendations". The main event rule stays (24 h merge gap, ±6 h slack, peak = highest hour of the merged event). Report also adds peak timing for single-pulse floods and a figure for the threshold-crossing lag. A dip-depth splitting sensitivity run is for later, as its own decision. The event definition goes **first** on the agenda of the 2026-12-16 meeting with Efrat.
- **Also found in the walk-through (descriptive, no new rule):** arm 2's extra false alarms sit in about 100 mostly dry basins, the same ones every year; regions: arm 2 loses CSI in every region (clearly in three, worst in the Plains), the flood pick gains in every region (clearly in six of seven); the floor (0.01/0.02/0.05) changes no conclusion. A per-basin check against each model's own flood level is a later decision.

## 2026-12-13 — Sealed event-score entry: Omri's answers (slope bins, held-out 3 % check, finalised read mode, six review follow-ups, held-out basin table), replay onto 9abc5c7 and two pushes (d92a28d, 63ebd57) — record only

**Decisions (Omri, 2026-12-13, Day 2026-12-13 control session).** Nothing sealed was opened; nothing was launched on Moriah for the sealed entry. Full drafts:
- `.scratch_local/control_20261213/DECISION_LOG_DRAFT_sealed_event_scores.md` (Omri's answers);
- `.scratch_local/sealed_replay_20261213/DECISION_LOG_DRAFT_sealed_replay.md` (replay and fixes);
- `.scratch_local/sealed_readmode_20261213/DECISION_LOG_DRAFT_sealed_readmode.md` (read mode and follow-ups).

- **Slope bins for sealed slots: development edges.** Sealed freezes take the slope-bin edges from the WY2021-25 development freeze, as the area bins already do (choice 5 of 2026-12-08). Flashiness stays off, as in the development run.
- **Rule A4 for the held-out threshold table: checked on its own.** The development pass (0.61 %) does not carry over. Above 3 % the held-out event scores stop. Omri can let them go on only through an **acceptance record** he approves (observed share, his words, date), pinned by sha256 and read by the held-out freeze.
- **Finalised-opening read mode: go.** `nh_raw_space_evaluation.check_opening_run_folder` gets a read mode for a finalised opening, wired into the opening runner so the score step can read opened results (option (i) of the build plan).
- **Basin-info builder false alarm: fixed.** `temporal_test.txt` is the development basins' time slice, not a held-out list; dropped from the check (3603ccd).
- **The 4 unreviewed sealed-entry commits of 2026-12-12: kept.** Independent review: pass with fixes. Replayed onto 9abc5c7 with the fixes: the score job checks every basin file against the receipt before reading it; slope edges from the development freeze; cleanups; regression hashes re-captured (32fe944..d92a28d, 363 tests pass). Omri: "Push now" → origin d92a28d.
- **Review follow-ups (all go):**
  - F1: the event-score layout pieces move into a small module of their own, frozen from the claim; the opening runner itself stays fixable.
  - F2: `wy_rotation_assessment.py` and `compact_selection.py` are frozen from the claim.
  - Held-out coverage: before a held-out claim, every held-out basin needs an area and a slope value. A missing slope can be excused by a named gap list; a missing area cannot.
  - The claim pins the development freeze (0.02 floor) and checks it fully; later jobs refuse any other.
  - One lock per slot, shared by the freeze and score jobs. The small-cell acknowledgement stays tied to observed_counts.csv.
- **Held-out basin information: a separate table**, built later with the same builder and sources (static attributes only), pinned by sha256; the coverage check and the held-out freeze both read it. Not built yet.
- **Read-mode build:** 14 commits 7717781..63ebd57, all tests pass (167 / 179 / 128 / 49), final review pass with fixes, no must-fix. Omri: "Push now" → origin 63ebd57.
- **Still to do before any held-out opening (not the WY2026 one):** the Slurm scripts must pass the held-out table and the acceptance record to the event-score jobs (review point S1); build the held-out basin table and the held-out threshold table.

## 2026-12-10 to 2026-12-13 — Flood thresholds built (PASS); development event scores WY2021-25 scored at three floors after an observation-tolerance fix (9abc5c7) — record only

**What happened (sessions "Week ahead overview" and Day 2026-12-13 control).** Evidence: `.scratch_local/threshold_build_20261210/MEMO.md`; `.scratch_local/wy_rotation_event_scores_v001/STATUS.md` and `results/`.

- **Threshold build, 2026-12-10: PASS, no decision needed.** All 2,307 development stations; 2,306 have a threshold (standard 2,144, lower confidence 89, regional estimate 73 of 74; `08255500` has none because its region has too few standard stations). Floor 0.02 lifts 14 stations (0.61 %), 0.01 lifts 6 (0.26 %), 0.05 lifts 61 (2.65 %), all under 3 %, so the standing go of 2026-12-09 applied. The reader loads the table with no stops.
- **Scoring go.** Omri, 2026-12-12: "let's push forward as much as we can, starting now", covering the freeze and score launches.
- **Small cells.** Omri, 2026-12-12: "Ack, run scoring" after the 0.02 count summary. 33 of 220 cells have fewer than 30 events (34 at 0.05), none on the main line at 0.02; they report counts only.
- **Observation-tolerance fix.** The first score jobs stopped: the observations in the model result files differ from the package by up to 1.9e-6 mm/h, from NeuralHydrology's float32 scaling round trip, not a data disagreement. Fix: an absolute tolerance of 1e-5 mm/h, recorded in every score record. Reviewed, pushed alone as 9abc5c7; freezes re-run (event counts unchanged, so the acknowledgement stayed valid).
- **Results (floor 0.02, 2-year floods, five years pooled):**
  - Arm 2 vs baseline, both flood pick: CSI −0.043 [−0.052, −0.033], 5/5 years; recall +0.063, precision −0.183.
  - Same with the NSE pick: −0.004, a tie.
  - Flood pick vs NSE pick, baseline: CSI +0.030 [+0.023, +0.036], 4/5 years; precision unchanged.
  - 5-year floods: arm 2 −0.035; flood pick +0.021. Floors 0.01 and 0.05 agree.
- **Noted:** the basin-info builder's held-out check gave a false alarm; the 12-09 basin information was used, so no score is affected (fixed 2026-12-13, see above).

## 2026-12-09 — Event-score reader on the tiered table: Omri's answers Q1-Q7 and S1, seven regions kept, regional rows without HUC02 excluded (020affa, a5bf0e9); long-context study: four-arm ablation and explanation analysis adopted, architecture deferred; 3 % floor check runs when the download lands — record only

**Decisions (Omri, 2026-12-09, Day 2026-12-09 control session and session "lit review discussion").** Nothing sealed was opened. No real threshold or event score exists. The full drafts are:
- `.scratch_local/review_packets/20261208_reader_tiers/DECISION_LOG_DRAFT_reader_tiers.md` (reader answers);
- `.scratch_local/reader_q_answers_20261209/DECISION_LOG_DRAFT_reader_q_answers.md` (what was built);
- `.scratch_local/lit_review_long_context_20261203/DECISION_LOG_DRAFT_lit_review.md` (literature review and answers).

**Event-score reader on the final tiered threshold table.** The questions came from the review of 32389fb (`.scratch_local/review_packets/20261208_reader_tiers/REVIEW_20261209.md`).
- **Q1: one area source, keep the stop.** basin_meta (STAID, HUC02, DRAIN_SQKM, frac_snow) is built from the same GAGES-II table as the threshold build, by `scripts/build_event_basin_meta.py`.
  - It holds 2307 development basins, 175 of them snow (frac_snow ≥ 0.3).
  - The reader's area stop stays as a guard.
  - The training package's own area table is checked against it at the freeze, on Moriah; that check is still open.
- **Q2: standard-only version per group.** Every region group and the snow and non-snow groups get a `:standard_only` version, under the small-group rule. Station counts per tier are recorded for each group.
- **Regions: keep the seven macro-regions** of the 2026-12-03 decision. The "three regions" in the question's wording was a loose summary, not a new grouping.
- **Q3: count only.** Flagged regional-estimate stations are counted (`n_scored_flagged`); no extra version.
- **Q4: recompute and stop.**
  - The reader recomputes the lifted share: `q2_lifted` among rows with a threshold, all tiers.
  - It stops above 3 % unless the run passes an acceptance equal to the table's share (`--accept-lift-share`; sbatch `LIFT_SHARE_ACCEPT`). The acceptance is recorded in the manifest.
  - Exactly 3 % passes.
- **Q5: HUC02 from the same source, checked.** A table HUC02 that differs from basin_meta's stops the run. A blank HUC02 is allowed on at-site rows (standard, lower_confidence).
  - **Amended after the review:** a regional-estimate row with a blank HUC02 and no threshold (reason "no_region") is excluded with its reason and does not stop the freeze.
  - A blank HUC02 on a row that has a regional-estimate threshold still stops.
- **Q6: confirmed.** An at-site station with no HUC02 counts in the national and snow / non-snow results, and in no region.
- **Q7: null is fine.** `min_usable_years` is null for the final table; `threshold_format` and `table_floor_mm_h` are recorded beside it.
- **S1: stop on a missing row.** On the final table, a development basin with no row stops the run and is named. The older by-site table is unchanged.
- **Code and review.**
  - 020affa: reader v002, the basin_meta builder and the sbatch flag.
  - Review `.scratch_local/review_packets/20261209_reader_v002/REVIEW.md`: PASS WITH FIXES, no blocker.
  - a5bf0e9 holds fixes 1-5 and the Q5 amendment:
    1. the builder checks the development list against the split contract;
    2. the builder gets its own tests;
    3. a HUC02 made only of spaces counts as blank;
    4. only development rows are read from the static parquet;
    5. a clearer message for zero-padding mismatches.
  - 118 tests pass. The builder output is unchanged (same sha256).
  - The contract check was tested with a stubbed contract; the real contract is on Moriah.
- **On the TEST rebuild (942 stations):** HUC02 is consistent, the lifted share is 1.06 %, and S1 stops on the full 2307 population, as intended.

**3 % floor check: standing go.** Omri: "Let's start the 3% floor check whenever the data enables. Progress whatever we can, you don't need my approval of that if it's ready and waiting for a download."
- The full threshold build, the floor-lift share and the reader's lift check run as soon as the development download finishes (expected 2026-12-10), with no new approval.
- Above 3 %, the floor still goes back to Omri (2026-12-08 rule).

**Long-context study (literature review of 2026-12-03, discussed today).** The full texts of 8 key papers were checked first (`fulltext_check_*.md`).
- Corrections: MF-LSTM is in Hy2DL, not NeuralHydrology. The cost figures and the share of floods from older rain were restated. No paper removes the long-memory branch and measures what it adds.
- Conclusion: a small or null gain at dry-basin peaks is more likely than first stated, so the study is planned so that a null result is a finding.
- **Proposal A adopted, as a four-arm ablation:**
  1. 120 h hourly (the stage-1 model);
  2. 336 h hourly;
  3. 120 h hourly plus about 9 days of daily steps (the same 14-day span as arm 2);
  4. 120 h hourly plus about 360 days of daily steps.
  - Comparisons: 2 vs 3 is resolution at the same span; 3 vs 4 is how far back; 1 vs the others is the value of each kind of history.
  - Same basins, targets, lead, loss, checkpoint rule and seeds as the stage-1 model; the daily branch's parameter count is controlled.
  - Several seeds per arm; event scores, not only NSE.
  - The compute budget is relatively open.
  - Daily inputs may come from sources the hourly model does not see (IMERG-late, GDAS, ERA5-Land, per proposal section 3.3.3). Which variables to use is open.
  - Dry basins are not a goal in themselves; which basins and events gain is a later analysis.
- **Proposal D adopted.** An analysis of which events and basins gain is planned:
  - event types such as recent rain, wetness built up over weeks, and snowmelt; the event-type definition needs its own design and review;
  - probing the memory cells against wetness or snow proxies is optional, decided after the architecture.
- **Proposals B and C (MF-LSTM vs MTS-LSTM vs a custom design) are deferred** to a separate architecture discussion, after the science is agreed. That discussion covers fairness, the daily-hourly hand-over (day boundary, time zone, delay, bias at the seam) and the daily variables.
- **Open checks:**
  - Check 1 (model classes) and check 3 (baseline) are answered.
  - Check 2 (the daily source) is partly answered: record length per source against every training year, basin-average extraction and consistency with MRMS remain.
- **Follow-ups (named, not started):**
  1. an architecture discussion (B/C);
  2. a daily-data check: record lengths of IMERG-late, GDAS and ERA5-Land against the training years, the seam with MRMS, and the variable choice;
  3. the event-type definition for the D analysis, with its own design and review.
- **Next:** show the four-arm design to Efrat at the next biweekly meeting (2026-12-16).
- The full texts are in `pdfs/short/` (19 PDFs) and `txt2/`, and in Omri's Zotero collection "Flash-NH long-context review".
- No code, run or data download is authorized by this entry.

## 2026-12-08 — Flood thresholds: 80 % usable year, three tiers, regional estimate with flag, floor 0.02 mm/h and the five build rules; sealed event-score choices 1-6; step-runner review fixes, O1 and O6; development download restarted faster — record only

**Decisions (Omri, 2026-12-08, Day 2026-12-08 control session).** Nothing sealed was opened. No real threshold or event score exists. The full drafts, with evidence and the strongest argument against each, are:
- `.scratch_local/control_20261208/DECISION_LOG_DRAFT_usable_year_80pct.md` (thresholds);
- `.scratch_local/event_score_code_20261206/DECISION_LOG_DRAFT_event_score_code.md` section K (sealed event scores);
- `.scratch_local/step_runner_20261208/DECISION_LOG_DRAFT_step_runner.md` D16-D24 (step-runner);
- `.scratch_local/threshold_calibration_20261203/DECISION_LOG_DRAFT_threshold_calibration.md`, 2026-12-08 entries (download and test).

**Flood thresholds (changes the 2026-12-03 method).** The evidence is TEST rounds 1-2 and a TEST rebuild on the 942 finished development stations (`.scratch_local/threshold_calibration_20261203/test_partial_20261208/`, `rebuild_20261208/`).
- **Usable year: "Lower to 80%"** (was 90 %). Counts on the test stations:
  - 15 or more usable years: 790 → 888;
  - for stations eligible under both rules, q2 changes by a median of 1.000 (5-95 % range 0.889-1.128).
- **10-14 usable years: "Keep them as lower confidence (A)."** These stations use their own record and are labelled `lower_confidence`. Results are reported with and without them.
- **Fewer than 10: "Give them the regional estimate (A), with the flag."**
  - The estimate is a per-HUC02 OLS fit of log10 q on log10 area, fitted on standard stations only, in regions with at least 15 of them, with no pooling.
  - It is labelled `regional_estimate`. Results are reported with and without these stations.
  - A station in a region without a fit gets no threshold and is listed.
- **Floor: "go with A at 0.02".**
  - threshold = max(own, 0.02 mm/h × area) on every tier, with 0.01 and 0.05 shown as sensitivity runs;
  - the value was fixed before the full set was seen;
  - if the floor lifts more than 3 % of stations' q2, the value goes back to Omri before any event score.
- **The five rules the rebuild set (A1-A5), all accepted as built.** None needs a code change.
  - A1, the flag. "I'd go with A as you recommended": a station's own record is its largest valid hour from any year before 2025-10-01, usable or not.
  - A2, fit membership. Only standard stations with a positive area, q2 and q5 enter a fit; the 15-station minimum counts only those.
  - A3, crossed lines. A regional estimate whose q5 comes out below its q2 gets no threshold; the station is listed and a warning is printed.
  - A4, the 3 % check. The share is counted over all stations with a threshold, all tiers together. Lift counts per tier and per region are shown beside it.
  - A5, held-out stations. They reuse the frozen development regional fit and never refit it.
- **Code.** Commit e56e470 holds the build script and its tests.
  - The review is in `.scratch_local/review_packets/20261208_threshold_rebuild/`: PASS WITH CONDITIONS, no must-fix, 48 tests passed.
  - On the TEST run: 888 / 32 / 22 stations per tier, 5 flagged, and the main floor lifts 10 of 942 (1.06 %).
  - Open: the event-score reader still drops stations with fewer than 15 years and applies the floor again (review finding 2), plus minor cleanups (findings 3-6). Both are in session `reader-tiers`, started 2026-12-08 evening.

**Sealed event-score step: all six design choices decided.** The design is `DESIGN_sealed_entry.md` section 8.
- **1. "I approve your recommendation".** The sealed package is read again through the development reader, after a sha256 check against the opening receipt, and checked against the saved result files hour by hour.
- **2. "your recommendation is approved".** The step writes to a temporary folder and moves it into place in one step. A crashed run leaves no final output and can rerun.
- **3. "Yes, one per slot".** Each slot gets its own event-score folder and closing record.
- **4. "Yes, relabel".** WY2026 uses the same procedure. The k-of-5 count is relabelled as training cycles that agree, and the report notes that the five models see the same floods.
- **5. "Yes, same bins".** Held-out basins use the development area-bin edges.
- **6. "Yes, keep the pause".** On each sealed slot the freeze runs as its own step. Omri sees the observed counts per cell, and scoring waits for his acknowledgement.
- No sealed-entry code exists yet. The build start needs Omri's go (plan: `BUILD_PLAN_sealed_entry.md`).

**Sealed-set step-runner.**
- **Review.** The review is in `.scratch_local/review_packets/20261208_step_runner/`: PASS WITH FIXES, 2 must-fix, 6 optional. Omri: "I approve the must-fix plus optional 2-5".
  - The fixes are in 69c527d: M1 (HEAD = claim plus ledger commit), M2 (a claim-finished check) and O2-O5.
  - Choice 1 (D16): package identity is the sha256 of its package manifest.
  - Choices 2-3 (D21-D22): the temporary-folder rule, one folder per slot.
- **O1 (D23): "Yes, one cut-off".** Each WY2026 slot gets one S-variance cut-off, used for all five cycles.
- **O6 (D24): "Fine, add the check".** The readiness check compares training-window observed flows. It runs only with `--training-package`, so that option goes on the 17 Dec pre-launch checklist.
- O1 and O6 are in e5ca57e. The re-check passed with no new must-fix: 46 tests passed.

**Development flow download restarted.** Omri: "If you think that can be done safely, please do it."
- Finished sites were kept. The 1,365 unfinished sites were refetched from 09:50 UTC, with the pre-record skip and 8 balanced streams.
- Estimated finish: development on 2026-12-10 afternoon; the held-out run then starts automatically and ends about 2026-12-11 morning.
- There was no code change; details are in `FETCH_RESTART_20261208.md`.

**Other changes today.**
- Basin area for water-year rotation event scores now comes from the shared rotation-run function, and non-development basins are refused (c9cb6ed). This follows the shared-area review in `20261207_shared_area/`: PASS, no must-fix.
- The WY2021 year start now ends at the first usable hour (re-review O1, 51bdb7a). Score and compare now refuse code that differs from the freeze (O2, 7d8a3bd).
- The 2026-12-07 entry corrects a class name: `RotationSealing`, not `SplitSealing`.

**Strongest argument against (recorded).**
- The 80 % rule lets a year miss about 73 days, so winter-flood regions may get q2 too low.
- The 10-14-year stations sit somewhat above the regional line (×1.2 under 80 %).
- Regional estimates can overpredict at dry stations, so those basins would quietly count no floods; the flag is the check.
- Everything above rests on 942 of 2,307 development stations. The full set may differ, especially in the dry West.

## 2026-12-07 — Sealed-set opening: review fixes, three choices (step-runner gate, more frozen files, held-out area from the pre-2026 record) and the push; held-out flow download after the development one; event-score re-review; design note not sent to Efrat — record only

**Decisions (Omri, 2026-12-07, Day 2026-12-07 control session; draft `.scratch_local/control_20261207/DECISION_LOG_DRAFT_control_20261207.md`).** Nothing was opened and no sealed value, event score or threshold exists.

**Held-out flow download: go, after the development download.** Omri: "I approve a go for the held-out flow download, unless you see a reason to avoid that or check anything before hand."
- It runs after the development download, not beside it: both use the one API key (1,000 requests/h) and the development run already uses 900/h, so a parallel run would hit a 429 and stop it.
- A waiter on h2o (started 2026-12-07 11:04 UTC) launches it only if both development groups exit 0 with no server stop. It gives up at 2026-12-20. Staging: `.scratch_local/threshold_calibration_20261203/SEALED_FETCH_STAGING_20261207.md`.
- Unchanged: code b4913fd, pre-record skip with a 1-year margin (14,613 requests, ~16-17 h), outputs sealed (checksums and row counts only).

**Sealed-set opening code: review fixes, then push.** Fresh-context review, packet `.scratch_local/review_packets/20261207_sealed_opening/`: ready after two must-fix items. Omri: "Yes, fix the must-fix 1 and the five optional, run the tests and only then push." Fixes bbe97c1…2473698.
- **Step-runner (must-fix 2): "Own gate before 17 Dec".** It gets its own review gate before the WY2026 opening; the push did not wait for it. Accepted risk: until then nobody has reviewed the order of the steps (claim, freeze thresholds, evaluate, check, score, finalise) as a whole, and a flaw there could reopen reviewed code.
- **Frozen scoring files: "Yes, freeze them".** The basin-area, masking and eligibility files join the frozen list; an edited file refuses scoring (2473698). Accepted cost: until the WY2026 opening, any change to them, even a bug fix, must be re-frozen deliberately and recorded.
- **Held-out basin area: "Pre-2026 record".** Both scorers use one shared basin-area function; for held-out basins it uses the record before WY2026, which the threshold step already opens inside the opening. This changes the hour-based scorer's held-out case (`RotationSealing.area_observation_windows`, which used the opened test period). Shared function committed as e24837b (not pushed, development areas unchanged, review pending: `.scratch_local/review_packets/20261207_shared_area/`).
- **Push.** Full suite after the fixes: 86 failed, 5,102 passed; the 7 new failures are flaky runs or long temp paths and pass on rerun. origin/master 95a789a..2473698 (27 commits), plain push. Moriah not updated.
- Omri read the one-page digest of the opening design and confirmed it ("Seems fine, I approve"): https://claude.ai/artifact/TJLyhkdpgSYAxbiePeTASf. This confirms the 2026-12-06 decisions; it is not a new one.

**Event-score re-review: passed, no must-fix.** Packet `.scratch_local/review_packets/20261207_event_score_rereview/`; every event-score test passes.
- O3 (a one-line test assert): done, e42e839 (not pushed).
- O1, "Add the check" (freeze refuses unless cycle 1's history mask is the expected one): superseded the same afternoon. Package v002's first hours are a gap (2020-10-14 00:00-20:00), so the mask has 140 invalid issue hours and the first admitted hour is 2020-10-20 02:00 (index 458), not 437. As worded the check would always refuse; the year-start count ending at 437 labels floods touching 19 Oct 05:00 to 20 Oct 01:00 as "gap" drops instead of "year-start" drops. Scores are unaffected. **Open:** where the year-start hours end.
- O2: waits for that answer.

**Event-score design note not sent to Efrat (design-note question 11).** Omri: "No need to send the design note to Efrat before the meeting; our convenient update mechanism is in these meetings, not through long, exhaustive texts." It is covered at the 2026-12-16 meeting.

**Still open (2026-12-07).** Where the WY2021 year-start hours end (O1, then O2); the design of the sealed event-score step (`.scratch_local/event_score_code_20261206/DESIGN_sealed_entry.md`); the review of e24837b; the step-runner and its own gate before 17 Dec (hand-over note `.scratch_local/wy2026_setup_20261206/HANDOVER_step_runner_W5_from_wy2026_setup.md`).

**Strongest argument against (recorded).** Pushing before the step-runner is reviewed means the reviewed pieces may need to change once the whole sequence is seen; freezing the shared area, masking and eligibility files makes every later fix to them a recorded re-freeze.

## 2026-12-06 — Sealed sets: WY2026 and the 250 held-out basins are scored by one frozen procedure, opened once per stage, reported separately; opening design (Q1-Q12, B-Q1-B-Q7) — record only

**Decision (Omri, 2026-12-06, control session chat, one question at a time on `.scratch_local/wy2026_setup_20261206/DESIGN_WY2026.md`).** This adds a step to the order of 2026-12-02: after the WY2021-25 event scores, the spatial holdout is scored with the same frozen procedure as WY2026. Nothing has been opened, no sealed value has been read and no score exists. The code is in local commits 865124b, 11d4caa, b4f0a37, 90329f7 and c3788eb, plus the reader fix below. It is not pushed and awaits one fresh-context review.

**Two sealed sets, one scoring procedure.** Omri's words: the examination of the held-out basins "is identical to that of WY2026", and "the report of the two is separate (but under the same criteria)". Then: "I don't think the timing of the opening is what matters, but rather the fact that scoring is identical for both skill measurements".
- The sets are WY2026 on the 2,307 development basins, and the 250 random held-out basins outside California (`spatial_holdout_nonca`).
- They are scored by the same frozen code, for the same models and picks.
- Each set opens once per model stage, when it is ready. Neither waits for the other.
- Two reports on the same criteria, never pooled and never used to pick a model. The same two reports follow for stage 2 (long- plus short-context LSTM) and stage 3 (NWP).
- California stays sealed for stage 4.
- Getting both sets ready comes before work that can wait.

**Framing for every guard.** In Omri's words: "this is my own PhD project - it's not a commercial product or so. The guards and caution measures are for us, not for anyone else." Guards catch our own honest slips, such as a relaunch in another folder, a scoring edit after seeing sealed numbers, a dirty checkout, the wrong basin list or a forgotten output. They do not guard against tampering, so review fixes against deliberate bypass (F6, F13, approval authorship) were dropped. The scientific seal itself stays strict.

**WY2026 opening (Q1-Q12).**
- Q1. Package v003 = v002 rebuilt with WY2026 added. It includes the held-out basins' files, kept sealed (Omri's H4: "as long as you are positive they would stay sealed"). An automatic check compares every year up to 2025-12-31 with v002, basin by basin; held-out basins get pass/fail and a hash only.
- Q2. All 39 evaluations behind the 50 stage-C picks are scored. Per-λ rows are labelled secondary.
- Q3. One additive opening mode in the existing shared loader and scorer, built now for both sets (WY2026 dates and the held-out basin list), with regression tests showing the normal path is unchanged (c3788eb).
- Q4. "Already opened" is recorded in two places: a receipt in the stage's fixed folder on Moriah, and a tracked, append-only ledger `docs/sealed_openings_ledger.tsv`. A new opening is refused if either one shows an opening.
- Q5. A crashed attempt may be retried only after a new approval names the old receipt, and the code confirms that no prediction or score file exists. The attempt is then moved to `opening.failed_attemptNN`. Otherwise a retry is a second opening and needs its own logged decision.
- Q6. The 34 development basins without WY2026 data stay in the population as explained-missing; the scored count is reported, e.g. 2,273 of 2,307.
- Q7. The WY2026 report gets a prior-exposure paragraph:
  - the configuration was chosen on calendar-2024 data;
  - WY2025's roles differed across the cycles;
  - Oct-Dec 2025 sits in v002 and in old audits, never opened.
- Q8. Hour-based flood scores use WY2026's own per-basin Q98. Event scores keep their fixed thresholds.
- Q9. The low-variance-decile sensitivity is kept, with its rule fixed before the opening. The S-years sensitivity is dropped.
- Q10. Prediction files are kept on Moriah, each with a sha256, sealed like the year. They are the basis of any sanctioned re-score.
- Q11. WY2026 is reported on its own, with the same 2,000-resample basin bootstrap, and never pooled with WY2021-25.
- Q12. Negative flows are set to missing in the package build, as in v002, with counts reported per basin.

**Held-out opening (B-Q1-B-Q7).**
- B-Q1. Held-out basins are scored on two kinds of year, which gives three labels:
  - on each cycle's own assessment year (WY2021-25), by that cycle's models: "unseen basins, unseen year (rotation)";
  - on WY2026, by every cycle's models: "unseen basins, WY2026";
  - the development basins keep "seen basins, unseen year".
- B-Q2. Held-out flood thresholds are computed inside the opening, by the frozen method, from each basin's record before WY2026. They reuse the development floor and are frozen by sha256 before any prediction is read. The code is tested on development basins first.
- B-Q3. Same opening mode as Q3, built together.
- B-Q4. A listing-only readiness script reports names, sizes, sha256s, row counts and catalog metadata, never a value. Its output is kept before each approval.
- B-Q5, a two-tier freeze. It replaces the first recommendation to freeze everything, including presentation; Omri found that "locking this before seeing feels odd".
  - **Tier 1** is locked when the WY2026 opening is approved and reused for the held-out opening. It covers:
    - the scoring commit;
    - the sha256 of every scoring file, with a fixed five-file minimum in code: `wy_rotation_event_scores.py`, `wy_rotation_scoring.py`, `nh_raw_space_evaluation.py`, `stage1_v2_12plus12_hydrological_consumer.py`, `units.py`;
    - the threshold method and the metric spec;
    - the event rule with its timing lags;
    - comparisons C1-C4, with C1 primary;
    - the headline tables, as in stage C.
  - **Tier 2** is free: any extra figure or analysis, on four conditions. It uses only the locked code and the saved predictions, it is labelled "added after seeing the results", it is produced for both sets, and it never replaces a Tier-1 headline.
- B-Q6. A Tier-1 change after an opening needs a logged decision that lists the exact differences and applies to both reports. Any set already scored is re-scored from its saved predictions, and the report is refused until that re-score exists.
- B-Q7. Each later stage freezes its own procedure and opens each set once under fixed stage ids. Stage 2 keeps stage 1's procedure where possible. The thesis states that later stages' sealed scores are less blind.

**Event scores on a sealed set ((f) = (b)).** They run after the opening is finalised, as a separate CPU job on the checksummed predictions. The job checks the scoring files and threshold table first and writes its outputs once, beside the opening folder. A failed job may rerun only if it wrote nothing. The entry point itself waits for Omri's approval of its design.

**Builder fixes and existing copies.**
- The package builder writes no QC copy for held-out ids, and the identity check and audit report pass/fail and a hash only for them (98db944). An owner-only locked folder was not adopted: the seal stays a policy.
- On h2o, the 250 held-out QC copies of the v002 build were moved with a plain `mv` into `SEALED_spatial_holdout_nonca_do_not_read/`. 250 of 250 moved; sizes match the pre-move listing; nothing was deleted or read. Old QC paths no longer resolve for held-out ids.
- The held-out report gets **no** pre-split exposure paragraph (Omri: "No, leave it out"). The ~31 older local exploratory folders that predate the split stay as they are.
- The eligibility reader in `wy_rotation_runs.py` follows the opening's bound in opening mode (Omri: "Yes, fix it"). Without this, an opened year would be read silently as missing. Other modules that pass the frozen bound need their own approval if an opening uses them.

**Best dates (estimates).** The WY2026 launch about 17-19 Dec, gated by the v003 package and the WY2021-25 event scores. The held-out launch about 22-31 Dec, gated by the sealed held-out download, which is not launched.

**Strongest argument against (recorded).** WY2026 will probably be opened first, so its results will be known while the held-out set is still sealed, and the temptation to "fix" something before the held-out run is real. The guard is the Tier-1 freeze: any change is a logged decision that re-scores WY2026 too. The opening mode also changes shared sealing code under time pressure. The mitigations are an additive change, regression tests on the frozen path and a fresh-context review before the push.

Evidence: `.scratch_local/wy2026_setup_20261206/` (design note, `DECISION_LOG_DRAFT_wy2026_setup.md`, h2o move record), `.scratch_local/control_20261206/DECISION_LOG_DRAFT_sealed_scopes_opening.md`, review `.scratch_local/review_packets/20261206_sealed_scope_opening/REVIEW_fresh_claude.md`.

## 2026-12-06 — Event scores: peak timing joins the frozen report; choices the 2026-12-03 design left open — record only

**Decision (Omri, 2026-12-06, control session chat; drafts `.scratch_local/event_score_code_20261206/DECISION_LOG_DRAFT_event_score_code.md` and `DECISION_LOG_DRAFT_timing_lags.md`).** Efrat suggested peak timing at the 2026-12-02 meeting. That meeting planned it for after WY2026; it now becomes part of the frozen event-score report, before any sealed opening. Omri: "Peak lag is an important information when discussing flash-flood prediction model". No event score has been computed yet. The code is in local commits 606b45f, d168ea5, 454489c, 6e440a1, cb6d84c, ae9aefb, 1ed1607 and f73cfac. It is not pushed and awaits a re-review.

**Timing lags.**
1. Peak lag per hit: predicted minus observed peak hour, signed (positive = late). It is the headline timing number. The shares of flat-topped and multi-pulse observed peaks are reported beside it.
2. Threshold-crossing lag per hit (predicted minus observed event start), on both the 2-year and 5-year lines.
3. Censoring is shown: the share of hits within 2 h of the matching bound, the misses that have a predicted event within 24 h, and the statement that lags beyond about ±12 h cannot appear as hits.
4. Model comparison on common hits, meaning the floods both models caught. The main number is the median paired difference in absolute peak lag, with the signed difference and the closer/same/further counts. It uses the same bootstrap (2,000 resamples, seed 20261115), k-of-5 and 30-hit minimum as the skill scores. It is generic over any reference and candidate; Omri: "it would be more useful in the future to compare stage 1 with stage 2 etc.". The crossing lag gets the same treatment (F3).
5. Basin attributes:
   - Area is the official attribute, and descriptive only. It uses the per-basin median peak lag over at least 3 hits, Spearman with a bootstrap interval, k-of-5, five area bins fixed from the development-basin quintiles, and one figure.
   - Slope and flashiness are interpretation only.
6. Small cells: under 30 hits, or 30 common hits, a cell reports counts only.

**Open choices, accepted as written (Omri: "Accept all six").**
- Slope is `SLOPE_PCT` from the package attributes. Five non-development ids in that file are ignored.
- A per-cycle basin median needs at least 1 hit; the pooled median needs 3.
- The pooled Spearman needs at least 30 basins, and a bin under 30 shows counts only.
- A basin without an attribute value is counted and left out.
- Bin edges are the 20/40/60/80th percentiles; a value on an edge goes to the upper bin.
- The figure is drawn for C1 on the 2-year line only; the numbers cover every model and line.

**Other choices in the event-score code.**
- Snow basins are kept and shown apart. Omri expects stage 2 may help them most.
- An unknown basin in the threshold file is refused.
- Each floor value gets its own output folder.
- The year-start hours count as gap hours. The count of events they remove is reported per cycle. For WY2021 that count is one number, covering everything up to the first hour the 120 h history allows: index 437, 2020-10-19 05:00 (F1).
- Gap rule for pairs: matching runs first, then a pair is dropped if either event touches a gap. An unmatched predicted event that touches a gap is dropped, not counted as a false alarm.
- No pooled rate is reported for a group when any of its cycles is under 30 events.
- A comparison is refused if any score file's module differs from the freeze.

**Strongest argument against (recorded).** Lags describe only the floods a model caught, and matching caps them at about ±12 h, so a lag summary alone can flatter a model. Comparing on common hits removes the floods where models differ most. The censoring display is the safeguard. Recall and CSI stay the primary skill numbers.

## 2026-12-06 — Flood-threshold download: free USGS API key; skip years before each site's record in the held-out fetch; per-basin flashiness (RBI) — record only

**Decision (Omri, 2026-12-06, relayed by the control session; draft `.scratch_local/threshold_calibration_20261203/DECISION_LOG_DRAFT_threshold_calibration.md`).** This continues the 2026-12-03 threshold entry and its addendum. No threshold exists yet.

- **Rate limit: a free api.data.gov key.** Omri set it himself on h2o as `API_USGS_PAT`, in a file only he can read. The key is never asked for, printed or written to Git, logs or chat.
  - The reader now stops loudly on a 429 or a long server-requested wait, instead of waiting silently.
  - Content checks are identical to before (v5).
  - The development fetch launched 2026-12-06 08:21 UTC from bf777be, at 900 requests/h, with an expected finish around 11-12 Dec.
- **Years before a site's record.** About 25% of requests fall before the site's catalog start. Omri: "Keep the download running as is. I also approve reading the held-out sites' metadata."
  - The development fetch is not restarted.
  - The held-out fetch skips years before each site's record, with a 1-year margin, and skips nothing where the two catalogs disagree (b4913fd). A check found the output identical to a full run.
  - Held-out catalog metadata was read; no flow values were read.
  - The held-out fetch still needs a separate go-ahead, and its outputs stay sealed (checksums and row counts only).
- **Per-basin flashiness (RBI).** Omri: "Flashiness - Approving the paired definition."
  - Hourly RBI per usable water year: the sum of |ΔQ| over the sum of Q, on valid hour pairs. The basin value is the median over years, with a daily-RBI cross-check column.
  - It is computed in the observation-only threshold build and written as a pinned file beside the thresholds.
  - For held-out basins, the same code runs in the sealed build.
  - It is used for interpretation only, beside basin area.

**Strongest argument against (recorded).** Hourly RBI picks up low-flow gauge flicker and is not comparable with the daily RBI in the literature. The daily cross-check and reporting it against area limit this. Keeping the fetch unchanged spends about a quarter of its requests on empty years.

## 2026-12-03 — Event scores (recall, precision, CSI) on WY2021-25: per-basin 2-year and 5-year thresholds, rule for hours with no prediction, comparison statistic, regions, roles, compute — record only

**Decision (Omri, 2026-12-03, on the design note `.scratch_local/event_score_design_20261203/DESIGN_NOTE_event_scores.md`; this text approved the same day).** This sets how the model-side event scores of the 2026-12-02 meeting (full scope) are computed and reported. It carries over the event rule of 2026-11-19 and the threshold of 2026-12-03 (with its addendum). No metric, pick or rule already frozen is changed, and no event score exists yet.

**Thresholds (from 2026-12-03, restated).**
- Two lines only. Main: each basin's 2-year flood. Secondary: its 5-year flood. Both come from the basin's own hourly observed record, with at least 15 usable water years, as in the 2026-12-03 entry.
- One observed threshold per basin, applied to both observed and predicted flow.
- Dry-basin floor: threshold = max(own flood, floor × area). There is one national floor in mm/h, and the same rule holds for both lines. **The floor value is set after the data download, from observed thresholds only, before any event score. It is recorded in its own entry.**
- Basins below the 15-year minimum are left out of the event scores only, and they are counted.
- The 2026-11-19 lines E5 and E2 (5% and 2% of the Saharia envelope curve) are no longer used for event scores. The per-basin 2-year flood replaces the envelope basis proposed at the 2026-12-02 meeting. The 11-19 rule "decision rules use E5 only" becomes "use the 2-year line only", if a rule is ever added.
- The third line L_train (Q98 of each cycle's three training years) is dropped. Frequent high flows are already covered by the hour-based results on each basin's own Q98 hours (stage C).

**Carried over unchanged from 2026-11-19.**
- Merge gap (MIT) 24 h; matching window τ = ±6 h; minimum duration 1 h.
- One-to-one greedy matching, smallest peak-time difference first.
- recall = H/(H+M), precision = H/(H+F), CSI = H/(H+M+F). Relative peak error and peak-time error on hits.
- Events are counted within each scored water year, split at 1 October.
- Predicted events are taken at the target-valid time, with the lead already aligned.
- H, M and F are pooled over the basins of a region and cycle.
- The 30-event minimum, below which a region-cycle reports counts only.
- Snow-affected basins (`frac_snow ≥ 0.3`) are shown separately.

**New choices.**
1. **Hours with no prediction.** The gap rule now runs on the union of two kinds of hour: missing observed hours, and hours with no prediction (history-valid blanking). An event whose span, widened by 1 h on each side, touches ≥ 3 consecutive such hours is dropped from both lists.
   - "No prediction" means no prediction in **any** of the compared models. A later model with a longer look-back (the Long+Short LSTM) blanks more hours. Under this rule both models are still scored on the same events.
   - Here the blanking depends only on the model inputs, which are the same for all runs. So it is the same for every model, and it is taken from the inputs (as in eligibility table v002), not from any prediction.
   - The number of dropped events is reported per year (and per region-year).
2. **Order and freezing.** Before any prediction file is opened, three things are written as files with a manifest and sha256:
   - the threshold table (both lines, floor applied, with flags for floor-lifted and excluded basins);
   - the observed event lists per basin-year, after the drops of point 1;
   - their counts per region-cycle.
3. **Comparison statistic.** The difference in CSI, recall and precision, arm minus reference, on the same observed events. It is shown nationally pooled and per region-cycle, with k of 5 cycles agreeing in sign. The 95% interval comes from 2,000 basin resamples, years kept together, seed 20261115, as for the hour-based results.
4. **Roles.** C1 (arm 2 vs baseline, both at the flood pick) is the headline. C2 (arm 2 vs baseline at the NSE pick) stands beside it in the main text, as in the hour-based results. C3 and the three C4 rows are in the same table. The headline orders the report and decides nothing.
5. **Regions.** The 7 macro-regions of the hour-based results, plus snow basins shown apart.
6. **Few events.** The 30-event minimum stays. A region-cycle below 30 on a line reports counts only. If the frozen counts (point 2) show many cells below 30, a fallback goes back to Omri before any score is computed. The fallback is one rate per region, pooled over all five cycles.
7. **Low but well-timed peaks (known limitation).** One observed threshold counts a well-timed peak that stays just under the threshold as a miss. This is accepted. Two descriptive checks are reported as distributions, with no cut-off and no role in any rule:
   - for each miss, the highest predicted flow within the event's ±τ window, divided by the threshold;
   - for each false alarm, the highest observed flow within its ±τ window, divided by the threshold.
   Both are kept for now and may be dropped later.
8. **Compute.**
   - A CPU job reads the NeuralHydrology result files that stage C (job 46935449) kept in the run folders.
   - It reads them and converts to m³/s with the same qualified code stage C used (`src/baseline/wy_rotation_assessment.py`). No new conversion code is written.
   - Before use, the job checks each file's sha256 against the stage-C score files. It stops on any mismatch (fail closed).
   - A read-only listing on 2026-12-03 found all 39 expected files: 8 per cycle, and 7 in cycle 4, where the λ 2 run's flood and NSE picks share epoch 8. Together they are 18.6 GB, dated 2026-11-26/27.
   - Expected run time is about 2 h wall for five cycles, with no GPU.
   - The event code is project code, with tests and one fresh review before the launch. The launch itself needs Omri's approval.
9. **Use in decisions.** Event scores are reported as numbers with no verdict, as the hour-based results are. No decision rule here uses them. A decision criterion that uses event scores, if any, is set in the Long+Short LSTM plan, before its results.

**Not adopted.**
- A model-side threshold fitted to each model's own series (Nearing et al. 2024; rejected 2026-12-03).
- The national envelope curve with a calibrated fraction (direction of 2026-12-02; replaced by the per-basin floods).
- The third line L_train, even as a descriptive line.
- Counting hours with no prediction as "no flood predicted". Every flood in a radar outage would then become a miss for every model.
- The 3 regions of 2026-11-19 (HUC 10U and 13-16; HUC 17; rest), alone or beside the 7.
- Medians over basin-years, because most basin-years hold 0-1 events.
- A per-region-cycle comparison with no national pooled value.
- Rerunning NeuralHydrology on the picked checkpoints (6-10 GPU hours per cycle). It is needed only if the checksum check fails.
- The five-cycle pooled rate for cells under 30. It is held in reserve, not adopted (point 6).

**Strongest argument against (recorded).**
- The event scores are designed after the hour-based results were seen. The protection is that thresholds and observed event lists come from observed flow and inputs only, and are frozen before any prediction is opened. No model score enters any choice.
- The rule for hours with no prediction (point 1) drops about a quarter of WY2021's hours. That year therefore contributes fewer events, and they are not a random sample: the dropped stretches follow the radar outages.
- One observed threshold makes event scores sensitive to peak size. A model biased low (the baseline, on floods) turns well-timed peaks into misses, so event scores may reward amplitude more than timing. The checks of point 7 show how often this happens, but do not correct it.
- Pooled scores weight basins with many floods. A few humid basins with several peaks a year can dominate a region.
- The 3-region split was fixed on 2026-11-19, before any score. The 7 regions come from the hour-based results and add cells, which gives more room to quote a convenient one.
- At the 5-year line, the smallest regions may fall under 30 events per cycle, so the secondary line may report mostly counts.
- Reading the kept files ties the event scores to one copy on one cluster disk. A checksum mismatch would force a GPU rerun of about 6-10 h per cycle.

Evidence:
- the design note above;
- thresholds in `.scratch_local/threshold_calibration_20261203/` (after the download);
- the result-file listing `.scratch_local/control_20261203/moriah_stagec_listing/listing.tsv` (39/39, 2026-12-03);
- stage-C result-file checksums in `.scratch_local/wy_rotation_assessment_v001/evidence_job46935449/`;
- extraction job 46968249, which read the kept files for all five cycles in 16 min on CPU.

## 2026-12-03 — Configuration lineage: three historical points recorded after the fact (sequence length in the v2 search; raw statics; one-layer embeddings) — record only

**Decision (Omri, 2026-12-03, in review of `docs/configuration_lineage.md`; this text approved the same day).** These lines record past choices that the log left implicit. No current setting changes.

- **Sequence length joined the v2 search (2026-08-26).** Explicit decision by Omri and Efrat. Sequence length was first treated as a user choice rather than a tuned hyperparameter (the 2026-08-19 Phase-B design fixed it at 72 h). After Sequence-Length-A (2026-08-15) showed it has a significant effect on the results, it was tuned within the HPO, because it may interact with the other tuned hyperparameters. This is the reason behind the "2026-08-26 six-axis scientific design mandate" already cited in the log.
- **Raw statics (473 attributes concatenated, no embedding).** Never formally closed after the 2026-08-04 entry left it "explicitly not resolved". Omri's view: settled in practice, because the learned embedding gave slightly better results with fewer learned parameters; from 2026-08-05 on only embedded shapes were compared. Recorded as Omri's reading, not as a new comparison.
- **One-layer `[64]` and `[128]` embeddings.** Approved for a 25k batch on 2026-08-04, but no record shows them running; the 2026-08-05 screen used two-layer `[64,32]`, `[128,32]`, `[256,64]` against `[128,64]` instead. **Reason: not recorded** (Omri, 2026-12-03).

**Strongest argument against (recorded).** These lines are written months later and from memory; they explain past choices but are not contemporaneous evidence. They change no setting and no result.

## 2026-12-03 — Flood-event threshold: per-basin 2-year and 5-year floods from our own hourly observed flow; at least 15 usable years; one observed threshold for both series; held-out basins downloaded sealed

**Decision (Omri, 2026-12-03, control session; based on the threshold-calibration session's source inventory and three checks; this text approved the same day).** This sets how the flood threshold for the event scores (hit rate, precision, CSI) is computed. It replaces the envelope-fraction route of 2026-12-02 for the event scores, and it overrides the 2026-11-18 line "No return-period estimates of our own". No metric, pick or rule already frozen is changed, and no event score exists yet.

- **Threshold per basin, not a national fraction.** Each basin gets its own 2-year flood (primary threshold) and 5-year flood (secondary threshold), computed from that basin's water-year maxima. The national envelope curve is no longer used to set the threshold.
- **Data: hourly observed flow built exactly like the training series.** The USGS 15-minute record (parameter 00060), turned into hourly values by the same code (`scripts/recover_usgs_iv_full_period_hourly.py`): the reading at HH:00 UTC, else the nearest within ±15 min, else missing; no averaging or filling; negative values set to missing, as in the target package. No instantaneous peaks and no instantaneous-to-hourly factor. The thresholds and the scored flows are therefore the same kind of quantity. They are not directly comparable with published USGS 2-year floods, which use instantaneous peaks.
- **Record window.** The whole online 15-minute record up to the end of WY2025 (2025-09-30 23:00 UTC). Nothing from WY2026 is requested. WY2021 is downloaded again in full, because the training series lacks 1–13 October 2020.
- **Usable year.** A water year counts only if at least 90% of its hours have a value.
- **Minimum record: 15 usable water years.** The metadata suggest about 2,248 of the 2,307 development sites pass on span. The exact count is known only after the download, once usable years are counted. Basis: Bulletin 17C recommends at least 10 years (England et al. 2019, USGS TM 4-B5, p. 29). The single-site rule of the UK Flood Estimation Handbook (record longer than twice the return period, cited via EA LIT 11832 §4.2) asks for more than 10 years for the 5-year flood. **No published source names 15 years**: it is a round margin above both rules, and the design note says so.
- **Sites below the minimum.** They are left out of the flood-event scores only. They stay in every other metric. Their number is reported.
- **2-year flood** = the median of the usable water-year maxima. **5-year flood** = the value exceeded in 20% of years, taken from the data with the Weibull plotting position i/(n+1) (with 30 years, about 6 maxima lie above it). A log-Pearson III fit (station skew) is reported as a cross-check only.
- **Checks, reported only (they change no threshold):** a trend test on each basin's annual maxima, and the same thresholds recomputed from the most recent 15 usable years.
- **Dry and ephemeral basins** are kept, with a minimum threshold (a floor). They are expected to bridge to the drier California and Israeli data later. The value of the floor is set in the design note, before any event score.
- **One observed threshold per basin is applied to both observed and predicted flow.** The closest precedent (Nearing et al. 2024, Nature 627:559–563) fits a separate threshold to the model's own series. Ours is the stricter test: a model biased low misses events instead of being rescaled. A model-side fit is not possible here anyway, since predictions exist only for WY2021–25.
- **Protection.** Thresholds are set from observed flow only, never from model scores, and are frozen and recorded before any event score is computed.
- **Download (approved by Omri 2026-12-03).** The development sites are downloaded on h2o with the existing pipeline: about 73,000 station-years, about 7 hours with 8 parallel streams, about 20–25 GB of raw data. **The raw data are kept on h2o** (not deleted). Before launch, the retirement date of the legacy USGS service `waterservices.usgs.gov/nwis/iv/` is checked.
- **Held-out basins (random spatial holdout and California).** The code is frozen first. Their records are then downloaded now, into a separate sealed folder, to guard against later USGS revisions. Only checksums and row counts are recorded; no value is read and nothing is computed until those scopes are opened by a separate decision. WY2026 is not downloaded.

Evidence: `.scratch_local/threshold_calibration_20261203/SOURCES.md` (source inventory) and `CHECKS_20261203.md` (how the training series was built; record length per site; citations), with `iv_record_years*.csv` and the 1.3 MB metadata pull in `nwis_series_catalog_20261203/` (`provenance.json`).

**Strongest argument against (recorded).** The 15-year cut follows how long USGS keeps 15-minute data online, not the quality of the flood record: 56 of the 59 sites it removes had 15 or more years of daily record by 2009. The larger risk is at the long end. With a median of 34 years, most thresholds rest on 1987–2025 floods, and dams (713 sites have a major dam upstream), urban growth and climate change may have moved the flood regime away from the WY2021–25 years that are scored. The trend check and the recent-15-years rerun show the size of this, but they do not correct it.

**Addendum (Omri, 2026-12-03, later the same day).** Two changes to the entry above.
- **New downloader.** The old USGS service (`waterservices.usgs.gov`) now takes about 60 s per station-year, against 2.2 s in June 2026. It shuts down on 2027-02-22, with outages planned for January 2027. The fetch therefore uses a new reader for the USGS Water Data API (`api.waterdata.usgs.gov`), at about 6 s per station-year. Its 15-minute data go through the **unchanged** on-the-hour step, so "built exactly like the training series" now means the same hourly rule, not the same download code. Condition (Omri): **the outcome must be identical.** Before the code is frozen, two checks are run:
  - about 20 development sites, WY2021–25, compared hour by hour with the training hourly files;
  - about 5 sites, a few pre-2020 years each, downloaded through both services and compared.

  Pass = same timestamps, same missing hours, values equal at float32 precision. Every difference must be explained (for example, a documented later USGS revision). Any unexplained or systematic difference stops the fetch. The result is recorded here.
- **Dry-basin floor.** The form is fixed now: threshold = the larger of the basin's own flood and floor × basin area, with one national floor in mm/h. The same rule applies to the 2-year and 5-year thresholds. The value is chosen after the fetch, from observed thresholds only and before any event score: the lowest value that removes the zero or near-zero thresholds. The number of sites it lifts is reported, and the results are shown for two or three floor values. This does not wait for Efrat's approval; it is reported at the next meeting.

## 2026-12-02 — Supervisor meeting: event scores (full scope) first, then WY2026 opened once; flood threshold to be calibrated on return periods (2-year primary, 5-year secondary); peak timing after WY2026; next stage — record only

**Decision (Omri with Efrat, meeting 2026-12-02; Omri's follow-up answers and approval of this text the same day).** Order of work, the event-score scope and the threshold method. No metric, pick or rule already frozen is changed by this entry.

- **Order.** First the model-side event scores (hit rate, precision, CSI) on the rotation years WY2021-25. Then WY2026, the protected test year, is opened **once** for all current models and picks, with the same hour-based and event scores. Then this stage closes and work moves to the longer-context LSTM. This is option (b) of the brief's decision 1 and option (a) of its decision 3. WY2026 stays closed until the event scores on WY2021-25 are recorded.
- **Event-score scope: full** (brief decision 2, option a): every model and pick, the same comparisons as the hour-based results. Still to settle in the design note: the gap-hour rule, 3 or 7 regions, and whether C1 is the main comparison.
- **Flood threshold.** The 5% envelope fraction of 2026-11-19 was arbitrary. The national envelope curve stays the basis (USGS has no national threshold; NWS flood stages cover only some basins), but its fraction is to be **calibrated on the return-period information that exists for the USGS sites we use**. Efrat: the fraction may well be below 5%, since the envelope is the maximum of maxima; the target is floods of about 2-5-year return period, not much rarer. If the calibration works, the event scores use the **2-year-equivalent fraction as the primary threshold and the 5-year equivalent as the secondary**, replacing the 11-19 lines for the event scores. Whether it works at all is to be seen once the calibration starts; if it does not, the threshold comes back for a new decision. The fractions are set from return-period information only, never from model scores, and recorded before any event score is computed.
- **Peak timing (Efrat's suggestion; Omri agreed to try).** Statistics of the time difference between observed and modelled peaks, tested against basin size and similar attributes, to see whether the delay is systematic. Done after WY2026; analysis of existing predictions, no new training runs. Omri expects little difference: in the examples so far, peak timing looks similar across models and water years.
- **Next stage.** A literature review comes first: linking the long- and short-context LSTMs (warm start vs a deeper merge), and whether earlier work asked if a long memory helps, especially for flash floods. Claude may start it now; Omri joins later. Once a long-LSTM version exists (with and without the long memory), consider a paper (Omri: the first paper in his plan).

Meeting brief and outcome: `journal/meetings/2026-12-02.md`.

**Strongest argument against (recorded).** Waiting for event scores delays the first look at WY2026 by about two weeks. And the event definition changes after the hour-based rotation results were seen; the protection is that the fractions are set from return-period information alone, before any event score exists.

## 2026-12-01 — WY-rotation stage-C item-4 scatter: P90 view with named corners; walkthrough results 4-5 and item 4 accepted — record only

**Decision (Omri, 2026-12-01, two review rounds in the control session; this text approved 2026-12-02).** The figure illustrates only. It changes no metric, pick, rule or headline number.

- **New figure.** `.scratch_local/wy_rotation_assessment_v001/results_figures/item4_scatter_C1_zoom90.png` (sha256 `12aaddcb…ba1591e2`), built by `results_build/build_item4_p90.py` (`89885a37…d81ffefa`) from the sha-checked per-basin rows, with the same per-basin median rule (n ≥ 3 valid years) as `build_results.py`. Summary `results_tables/item4_scatter_zoom90_summary.json` (`c15200cc…0d4f40bc`). The designed P99 figure and its `_zoom75` copy are unchanged.
- **Choices.** Zoom = ± the 90th percentile of |C1 per-basin median|, one value per axis (flood gain ±0.357, ΔNSE ±1.31, quiet hours ±234 pp), for this figure only; the P75 rule for the other zoom copies (2026-11-29) is unchanged. Basins beyond the zoom are drawn hollow in a grey band past a dashed limit line (370 in the NSE panel, 343 in the quiet-hours panel). Each corner has a box with its name, definition, count and percentage, in strips outside the frame; the build checks that no box overlaps a panel, an axis label or another box. Flashiness on a viridis ramp (light = calmest) with a median diamond per quartile; "both better" changed from green to blue. A bar row shows the corner shares per flashiness quartile, including basins beyond the zoom.
- **Two caption notes, numbers only** (`results_build/item4_loselose.py` → `results_tables/item4_loselose.json`, `fdac0bfc…721d976b`). Lose-lose against a negative baseline NSE: 306 of 2,301 basins (13.3%) have a negative baseline NSE; 165 of them are lose-lose (27.4% of that corner, against 8.7% of the trade corner); the lose-lose share by baseline NSE band is U-shaped (53.9% below 0, 17.5% at 0–0.3, 36.5% at 0.7 and above). Bounded NSE: on NSE/(2−NSE) the C1 basin-year difference has the same sign in all 11,490 pairs, so every corner and sign count is unchanged.
- **Not adopted.** Bounded NSE (C2M or NNSE) as an official added view; shown as a check only.
- **Results page.** `RESULTS_C1_C4.md` regenerated with `write_results_md.py` (sha256 `8e24cc5b…30eb39f7`); the generator reproduced the old page byte for byte before the edit, and the only change is the new figure and two caption paragraphs under item 4 (backup `.scratch_local/control_20261201/RESULTS_C1_C4.before_item4p90.md`).
- **Walkthrough status.** Result 4 (year by year) accepted. Omri's reading: a clear and consistent trade-off between flood gain and normal-flow or quiet-hour accuracy, the same whichever water year was held out. Result 5 (maps and groups) accepted. Item 4 accepted. Left: the appendix.
- **Event scores.** Omri considers model-side event scores (recall, precision, CSI) required. The core method is fixed by the 2026-11-19 decision; a short design note and a recorded decision are needed before any compute (open points: control notes `.scratch_local/control_20261201/CONTROL_NOTES.md`).

Still open (not requested): the same view for C2 (appendix A6); the interactive results page still shows the P99 and P75 scatters.

**Strongest argument against (recorded).** A per-figure P90 zoom gives this figure a different scale from every other zoom copy (P75), so item 4 cannot be compared by eye with items 1-3.

## 2026-11-30 — WY-rotation stage-C hydrograph figures v2: rain bars, per-row longer window, picks shown by marker — record only

**Decision (Omri, 2026-11-30, three review rounds in the control session; this text approved 2026-12-01).** The hydrograph set v002 is final. The figures illustrate only; no metric, pick or score changes.

- **Rain input.** Read-only Moriah job 46977054 (glacier-02, COMPLETED 0:0, HEAD 7648426 guarded; approved by Omri 2026-11-30) extracted `mrms_qpe_1h_mm` (the precipitation the models received; basin mean, mm/h, stamped at the end of the hour) and its gap flag, for the 15 hydrograph basins and WY2021-25 only. Each basin file was cut to its water year (capped at 2025-09-30 23:00) before any value was read. No discharge, target, WY2026, holdout or California value was read. File sha256 values match between Moriah, the local copy and the manifest.
- **Choices accepted.** Rain at its own clock time over (t − 1 h, t], not shifted by the 6 h lead; bars hanging from the top on an inverted right axis, one scale per row, flow axis to 1.6 × the row maximum; 1-px rain ticks in the full-year strip. Lines: Okabe-Ito, all solid; hue = model (baseline orange, arm 2 blue); pick = lightness, width and marker together (flood pick darker, thicker, circles; NSE pick lighter, thinner, triangles); observed black on top. Event panel: daily major and 6-hourly minor gridlines; full frame on every panel.
- **Event window.** −1 d / +3 d around the frozen stage-C anchor. A row (basin-year) gets −3 d / +5 d exactly when its own observed-only 96 h check flags it: 25 of 75 rows in 10 basins, marked by a boxed label and a tinted panel. 6 rows stay flagged (snowmelt plateaus, diurnal cycles). Decided on the observed flow and the frozen anchor only.
- **Gap hours (explanation, no rule change).** The history-valid rule blanks a prediction when its 120 h input window holds a forcing gap. WY2021 has 118 missing forcing hours (116 MRMS), which blank 2,209 h in every basin; plus 312 h before the package start and 125 h of first-window warm-up; USGS gaps add 0-655 h per basin. The observed line shows only the scored hours.
- **Outputs.** `.scratch_local/wy_rotation_assessment_v001/results_figures/hydrographs_v002/`: 15 PNGs, `event_windows_v002.csv` (sha256 `4d0b6790…4743`), `gap_hours_v002.csv` (`66ed3eb7…096e`), `hydrograph_v002_meta.json` (script sha256 `c4f953a3…de1f`). Build notes: `HYDROGRAPHS_V002.md`. Built by session `local_d388e347…`; new files only.

Not done (not requested): observed flow through the blanked stretches (would need a new read-only extraction); swapping v2 into the results page (it still shows v1).

**Strongest argument against (recorded).** The per-row window means one figure can mix 96 h and 192 h event panels, so rows of one basin no longer share a time scale (a per-basin window avoids that). Colour now carries the model only, so in greyscale the two models can no longer be told apart.

## 2026-11-29 — WY-rotation stage-C comparison C1-C4 collected, checked and laid out; build choices confirmed — record only

**Decision (Omri, 2026-12-01, the four open items of the build draft, all as recommended).**

| Item | Answer |
|---|---|
| Commit record | Accepted: the comparison record has no commit field; the commit is evidenced by the job's HEAD guard (7648426), its clean exit and Moriah's clean checkout at 7648426 afterwards. A commit field may be added in a later output format; no rerun. |
| A8 group tests | Confirmed as built: spread = largest minus smallest group median; permutation test with 2,000 shuffles of basin labels (a basin's years kept together), seed 20261115; Holm family = the tests of one grouping, for one comparison and one quantity. |
| A5 flashiness source | Confirmed: the 5-year Richards-Baker index of the scored observed series (WY2021-25, sealed loader, gaps not bridged), averaged over a basin's years. The main figures keep the frozen USGS-IV WY2024 index. Agreement: same quartile in 1,870 of 2,307 basins (81%), 18 basins move two or more quartiles; WY2024 alone Spearman 0.993 (`results_tables/A5_meta.json`). |
| Hydrographs (v1 choices still in force) | Confirmed: 12 frozen reference-panel basins plus the 3 basins at the 10th/50th/90th percentile of the C1 paired flood difference; one row per assessment year (that cycle's picked checkpoints); y axis shared within a row only. The v1 event window is replaced by v2 (entry 2026-11-30). |

**Run and checks.** Comparison job 46965448 (glacier-29) COMPLETED 0:0. Output and logs copied to `.scratch_local/wy_rotation_assessment_v001/evidence_job46965448/` (sha256 of all four files match Moriah; `assessment_comparison.json` `845c3eb5…7238`). `checks/comparison_checks.json`: all five cycles; inputs match the score files of job 46935449; bootstrap as decided (2,307 basins, 2,000 resamples, seed 20261115, years kept together); both counts present; below-Q98 bias guard present; 216 cells, none missing or NaN. An independent local recount matched every cell and a rerun of the C1 headline bootstrap reproduced its intervals.

**Layout (numbers only, no verdict).** `RESULTS_C1_C4.md` in presentation-list order; figures in `results_figures/`, with a `_zoom75` copy (± 75th percentile of |C1|, never narrower than 1.25 × the reference ruler) after each figure whose scale comes from the ±95th/99th-percentile rule (Omri 2026-11-29: "Yes, add zoom"; 18 zooms; no number changed). Region outlines from the USGS WBD HUC02 file (downloaded with Omri's approval, `huc02_download/provenance.json`). Appendix A5 and the v1 hydrographs from read-only extraction job 46968249 (46968190 failed on a bug in the extraction script, not project code). Interactive page: https://claude.ai/artifact/Vn3z1KKYtnTETBBiZVurE6. Safety copy `.scratch_local/backups/wy_rotation_stage_c_results_20261129.tgz` (`050717da…f7089e`), also on Moriah.

**Fact for the record.** Arm 2's NSE pick chose λ 0.5 in all five cycles, so C2 = "λ 0.5 vs baseline, NSE pick" in every cell; its flood pick chose λ 8 in cycles 1, 2, 3 and 5 and λ 2 in cycle 4.

**Walkthrough (2026-11-29 to 11-30).** Omri accepted the readings of results 1 (level curves), 2 (paired differences; the extreme NSE tail almost vanishes when the lowest-variance tenth of basin-years is dropped) and 3 (weighting strength: a smooth trade-off with no free point; λ < 0.5 untested; the interpolated largest λ inside both reference scales is about 0.6-0.7 for the NSE pick and 0.4 for the flood pick, interpolation only). Result 4 (year by year) was offered and has no answer yet. What to conclude remains open: a research step, not a selection.

**Strongest argument against (recorded).** Without a commit field the record does not carry its own provenance when copied alone. The A5 index differs from the main figures' index, so a basin can fall in different flashiness quartiles in the two. The three percentile hydrograph basins are chosen from the results (by a fixed rule), unlike the frozen panel.

## 2026-11-26 — WY-rotation stage C: assessment-year scoring built to Omri's answers, committed (7648426), run on all five cycles, checked, comparison launched (2026-11-29) — record only

**Decision (Omri, 2026-11-26, answers relayed by the control session to the build session).** Stage C scores only the epochs that stages A/B picked, on each cycle's assessment water year (NeuralHydrology's `test` period), and compares the arms over the five cycles without a verdict. Answers to the stage-C questions:

| Q | Answer |
|---|---|
| B1 | The presentation list v001 (decision-log 2026-11-26) is the agreed list; a tracked byte copy is `docs/wy_rotation_presentation_list_v001.md` (sha256 `75b50375…9205`, 14,756 bytes). |
| B2 | 12-epoch budget and λ {0.5, 2, 8} are final; flags are labels; `--budget-epochs 12` is pinned in the job. |
| Q1 | (c): the presentation list is always required; its sha256 is pinned in the scorer, driver, job and submit script, checked on the login and compute nodes, and recorded in every output. |
| Q2 | (a): accept and record. NeuralHydrology writes `test/` folders into the real run folders; `verify_score_blind_run` flags them afterwards, which is expected. |
| Q5 | The bootstrap resamples all 2,307 population basins (spec §4c + erratum 2026-11-17); 2,000 resamples, years kept together, seed 20261115. |
| Q6 | Both counts are reported and named: "k/5 sign agrees" (the spec's) and "cycles on better side". |
| Q3, Q4, Q7–Q14 | As built (design and options: `.scratch_local/wy_rotation_assessment_v001/DECISION_LOG_DRAFT_stage_c_scoring.md`). Q8: 12 h wall limit, ~15–22 GPU-h estimated. |
| Review fixes | S2 (below-Q98 bias guard in the headline), S3 (staging folder; refused attempts set aside, never deleted), S4, N1 (picked epochs derived from the pick roles), N2, N3 (shared `pick_candidates`), N5a (compute node checks the commit is on origin/master). N4 skipped as agreed. |

**Code.** Commit 7648426 (pushed with 9932e8d, d65d375, e899c6e; Moriah at 7648426): `src/baseline/wy_rotation_assessment.py`, its tests, five scripts, the tracked presentation list; `reconcile_eligibility` gains three keyword-only arguments with unchanged defaults. Tests: stage C 36 passed; all WY-rotation 505 passed, 2 skipped.

**Run.** Moriah array 46935449 (catfish-04/05, L4), cycles 1–5, submitted 2026-11-26 ~17:25 local; all five COMPLETED exit 0 between 2026-11-26 23:15 and 2026-11-27 03:03 (5 h 50 min – 9 h 38 min per cycle, above the 3–4.5 h estimate; within the 12 h limit). Each `out/cycle<k>/` holds `inputs/`, `scores/` and its evaluation log; no staging or failed-attempt folders. The run took longer than estimated because NeuralHydrology reloads all 2,307 basins for every checkpoint in the test period (no in-memory reuse as in validation), one basin at a time; the three tasks sharing catfish-05 were slowest.

**Checks (2026-11-29).** Evidence copied to `.scratch_local/wy_rotation_assessment_v001/evidence_job46935449/` (114 sha256 values match Moriah). A local check (`checks/stage_c_evidence_checks.json`) passed all 38 checks on each of the 5 cycles: commit, preflight, pinned presentation-list and eligibility-table sha256, picked epochs = evaluated epochs, same 2,307-basin population, scored + explained-missing + area-excluded = 2,307 for every role, no non-finite predictions, reconciliation with no mismatches. A read-only CPU recheck (job 46965202) reran the score-blind check on all 20 runs: the only new finding is the expected `test/` folder (Q2), holding exactly the scored epochs with sealing receipts and no metric files.

**Comparison launched (2026-11-29).** Job 46965448 (glacier CPU), submitted once at EXPECTED_COMMIT 7648426 after a manual duplicate check; RUNNING at the early poll. Results are reported as numbers only, per presentation list v001, with no verdict. Build-session draft: `.scratch_local/wy_rotation_assessment_v001/DECISION_LOG_DRAFT_stage_c_launch.md`.

Not read in building or launching: WY2026, the spatial holdout, California. The assessment years were read only inside the job.

**Known gap (not fixed).** `scripts/wy_rotation_assessment_submit.sh` passes its "a stage-C job is already queued" check silently when `squeue` is missing; the launch wrapper made the check itself both times. A fix needs a new commit. Optional, for any future test-period scoring: cache loaded data or use DataLoader workers (not needed now).

**Strongest argument against (recorded).** The presentation-list sha check proves that a file existed before the scores, not that it was agreed; the real protection is the review gate plus a deliberate manual launch. Writing `test/` folders into the real run folders means the score-blind checkpoint-year check can no longer be re-run on these runs as they are; a shadow copy would have kept it re-runnable at the cost of disk and complexity.

## 2026-11-26 — WY-rotation presentation list v001 fixed before any assessment-year score — record only

**Decision (Omri, 2026-11-24 to 2026-11-26, in chat, one row at a time).** Omri fixed how the water-year rotation results will be shown, choosing each of the 23 rows of the presentation-list proposal (R1-R6, P1a-P6b) before any assessment-year score exists. The agreed list is frozen as:

- File: `.scratch_local/control_20261124/presentation_choices/rotation_presentation_list_v001.md`
- sha256: `75b50375340b8c8a98fc593a38dfaa0bc2650fd5f3527ae4a667cf2eb09f9205` (14,756 bytes)
- Row-by-row record with reasons and arguments against: `CHOICES.md` in the same folder.

This is a display decision only. It changes no metric, comparison, population, pick rule, statistic or seed in `docs/wy_rotation_metric_spec_v001.md`. The withdrawn pass/fail verdict (2026-11-18) stays withdrawn.

**What the list fixes (main points).**
- **Direction.** On every difference axis, up or right = arm 2 better. This includes the quiet-hours guard, which is shown as |PBIAS below Q98, baseline| − |same, arm 2|: the spec's Δ|PBIAS| with its sign flipped for display, as each caption says. Omri on the guard axis: "why not flip the quiet hours axis such that it would fit the layout of the NSE?", then "Flip everywhere".
- **Main text.** The flood-pick comparison (C1) and the NSE-pick comparison (C2) side by side (R1: "option B is better"). Six items:
  1. Distribution curves
  2. Five maps, with an interactive switch and a static grid
  3. Group breakdowns: area × flashiness, macro-region, GAGES-II reference, dryness, snow; plus a "who is in which group" reference map
  4. Two-panel gain vs cost scatter (ΔNSE and quiet-hours)
  5. A 2×2 weighting-strength figure
  6. The per-cycle consistency plot
- **Reference scales.** The former tolerances (−0.02 NSE, 5 pp) appear only as small rulers on the axes, never as lines across panels (P5c). Omri: "c seems slightly better to me but it's really not a big deal".
- **Years.** No figure marks WY2024-25 differently. Omri: "Drop everywhere". The S-years sensitivity checks are unchanged.
- **Tests.** The main text stays descriptive, with no p-values. The appendix holds one fixed table of group tests (R6), with Omri's added request: within-group bootstrap p-values, one permutation test per grouping that keeps a basin's years together, and Holm correction. The caption says these p-values are still somewhat too small because neighbouring basins share weather, and that they decide nothing.
- **Small groups.** All groups are drawn; groups under 30 basins are shown hollow with a dashed interval (P3c).

**Changes from the proposal page.**
- R1: main text holds C1 and C2, not C1 only.
- R2 was revised during P4a to flip the guard sign.
- R5, P1c and P6b: the WY2024-25 marking was dropped everywhere.
- R6: appendix tests were added.
- P2a: five maps.
- P3a: snow grouping and reference maps added.
- P3b: five-year-mean flashiness copy added to the appendix.
- P3c: groups under 30 basins drawn hollow.
- P4a: two cost panels.
- P4c: interactive pick switch; the static main text shows C1 only. This is the one exception to R1.
- P5a: 2×2 layout.
- P5c: rulers instead of lines.

**Evidence.** No results were used. Every option was illustrated with synthetic data only. No assessment-year, WY2026, spatial-holdout or California data was opened or computed in this session.

**Strongest argument against (recorded).**
- **Flipping the guard sign** makes every figure read the same way, but a reader checking a figure against the spec must negate the sign. The fixed caption mitigates this but cannot remove it.
- **C1 and C2 side by side** roughly doubles the main-text panel count and invites reading the NSE pick as co-primary. The spec keeps C1 primary.
- **The appendix group tests** are many correlated tests with spatially dependent basins. Even with Holm correction and a basin-block bootstrap they understate the uncertainty, and a reader may treat a corrected p < 0.05 as a finding despite the caption.
- **Dropping the WY2024-25 marking** means a reader cannot see from the main figures whether those two years drive the result. Only the S-years appendix copies show it.

**Proposed follow-up (review question Q1, not decided here).** Pin the list by its sha256, so the results-figure job refuses to run unless `rotation_presentation_list_v001.md` with exactly the hash above is present. Any later display change would then need a new version (v002) and a new log entry, which keeps the figures fixed before scores are seen.

**Build-time notes.**
- The USGS HUC02 boundary file is not in the project. Omri approved downloading it at build time (2026-11-26: "downloading the USGS HUC02 boundary file is approved"). The fallback, if the download fails, is a union of basin outlines.
- 5 development basins have no HydroATLAS dryness value. Omri approved listing them in a caption note, not grouping them (2026-11-26).
- The figure job itself is not built and nothing has been launched.

## 2026-11-26 — WY-rotation: keep the 12-epoch budget and λ ∈ {0.5, 2, 8}; report the edge flags

**Decision (Omri, 2026-11-26: "So yes, keep as is and report the flags, and let's move on").** The training budget stays at 12 epochs and the arm-2 λ grid stays {0.5, 2, 8}. No new training runs. The "budget edge" and "λ-grid edge" flags of the 2026-11-22 baseline picks and the 2026-11-25 arm-2 picks are kept as labels and reported with the stage-C results. This closes items 1 and 2 under "Left open" in the 2026-11-25 entry. It is settled before any assessment-year score exists (none does).

**Evidence (checkpoint-year scores only, already accepted).** Figure `.scratch_local/control_20261126/budget_lambda/budget_lambda_curves.png` (data `curves.json`, from `.scratch_local/wy_rotation_arm2_picks_v002/evidence/scores/`): median NSE and median Q98 flood error at every epoch, for the baseline and the three arm-2 runs, in each of the five cycles.
- Budget: after epoch 2-3 the curves move up and down without a lasting rise. Neighbouring epochs differ by about 0.03-0.05 NSE, which is larger than any drift, so picks at epochs 11-12 are where the wiggle peaks, not evidence of continued improvement. The one slow rise is λ 8's NSE in cycles 1-2; λ 8 is never the NSE pick.
- λ: from λ 0.5 to λ 8 the median NSE drops by about 0.1-0.4, while flood error improves by only about 0.02-0.08 and is nearly flat between λ 2 and λ 8. A larger λ would most likely cost more general skill for little flood gain. The baseline acts as λ = 0, so the low end is covered; the NSE pick at λ 0.5 in all five cycles is the expected cost of any flood weighting.
- Omri's reading: the pattern repeats across the five cycles (different training and checkpoint years), so the flat epoch curves are not a one-off.

**Observation recorded with it.** Within one cycle the four runs move together from epoch to epoch (correlation of epoch-to-epoch changes: median 0.62 for NSE, 0.44 for flood error, 30 run pairs, more than 90% positive), while across cycles the same correlation is about zero (−0.20, 0.08). All four runs in a cycle use the same seed (seedA967139), so they most likely see the same batch order and dropout masks and end each epoch in a similar place. Consequence: within-cycle comparisons share this noise, which makes arm-vs-arm differences sharper; but within-cycle agreement is not evidence that results are robust to the seed.

**Implementation note.** Stage C should pin the budget at 12 in the job rather than rely on the default (review gate 2026-11-26, blocker B2 hardening).

**Strongest argument against (recorded).** Every run is one seed, and nothing measures seed-to-seed spread at a given epoch. "Flat" means flat within that noise: the figure shows no clear gain from training longer, not that there is nothing to gain. Consistency across cycles supports the shape of the curves, not the exact epoch or λ each pick landed on.

**For the 2 Dec meeting with Efrat:** show the figure.

## 2026-11-25 — WY-rotation arm-2 checkpoint picks (magnitude-weighted NSE loss), all five cycles — record only

**Decision (Omri, 2026-11-25: "I've read the report. Otherwise, all accepted and we can move on.").** The arm-2 stage-B checkpoint picks are the v002 picks below: one NSE pick and one flood pick per cycle, chosen over 36 candidates (λ ∈ {0.5, 2, 8} × 12 epochs) with the unchanged procedure (highest checkpoint-year median NSE; lowest checkpoint-year median Q98 flood error; ties to the earliest epoch, then the smallest λ; no pick was tied). Pick-file sha256 prefixes: c1 a5014d96…, c2 53e73e91…, c3 03c1229a…, c4 2c404be7…, c5 0e407ad5…. Draft: `.scratch_local/wy_rotation_arm2_picks_v002/DECISION_LOG_DRAFT_arm2_picks_v002.md` (supersedes the arm-2 section of the baseline v002 draft).

**Run.** Moriah array 46908620 (glacier, 5 tasks, all COMPLETED exit 0 in 1 h 07 min–1 h 43 min), pushed master 4242c7c, scorer `wy_rotation_scoring_v002`, no code change. Each cycle scored its three arm-2 runs on the checkpoint year only, into `wy_rotation_scores_v002_magw/`, against sha-checked byte-identical copies of the baseline v002 flood facts, round-E record and baseline score file (the baseline folder was only read). The binding check and per-epoch G4 check passed; the round-E record equals job 46897633's before and after. Not read: assessment years, WY2026, the spatial holdout, California. Nothing unlocked; W&B not used.

| Cycle (checkpoint WY) | NSE pick: baseline → arm 2 | Flood pick: baseline → arm 2 |
|---|---|---|
| 1 (2022) | epoch 10 → epoch 12, λ 0.5 (budget edge) | epoch 4 → epoch 4, λ 8 |
| 2 (2023) | epoch 2 → epoch 8, λ 0.5 | epoch 7 → epoch 11, λ 8 (budget edge) |
| 3 (2024) | epoch 1 → epoch 7, λ 0.5 | epoch 8 → epoch 11, λ 8 (budget edge) |
| 4 (2025) | epoch 11 (budget edge) → epoch 8, λ 0.5 | epoch 6 → epoch 8, λ 2 |
| 5 (2021) | epoch 11 (budget edge) → epoch 11, λ 0.5 (budget edge) | epoch 5 → epoch 5, λ 8 |

- Labels (labels only; nothing rerun): arm-2 NSE rule "possibly budget-limited" (cycles 1, 5) and λ 0.5, the grid's low end, in all five cycles; arm-2 flood rule "possibly budget-limited" (cycles 2, 3) and λ 8, the grid's high end, in four of five; baseline NSE rule "possibly budget-limited" (cycles 4, 5); baseline flood rule not flagged.
- Omri's reading of the λ-edge flags: expected ("that makes sense to me and we expected such behavior"), not a defect of the grid. Arm 2 is meant to answer (a) whether pushing the model toward floods improves the flood metrics and (b) what that costs in general skill.
- Evidence: `.scratch_local/wy_rotation_arm2_picks_v002/` (`PICKS.md`, `evidence/`).

**Left open (not decided here).**
1. The 12-epoch budget: "possibly budget-limited" is now on 3 of 4 rules (baseline NSE, arm-2 NSE, arm-2 flood). Keep 12 epochs and report the flags, or a longer budget (new compute). Should be settled before any assessment-year score is seen.
2. The λ range {0.5, 2, 8}: whether it is wide enough for (a) and (b). Widening it is a search-space change and new compute.
3. Stage C (assessment-year scoring) and its unlocks need their own go.

**Strongest argument against (recorded).** Every pick rests on one seed per run, and nothing here measures run-to-run noise in the checkpoint-year score. Arm 2 picks from 36 candidates against the baseline's 12, so noise has three times as many chances to win, which can favour arm 2 on selection alone. 6 of the 10 arm-2 picks sit at the λ-grid edge (4 of them also at the budget edge), and 2 of the 10 baseline picks at the budget edge, so the true best may lie outside what was searched. A baseline-vs-arm-2 comparison answering (a) and (b) should account for this and not read the picks themselves as evidence for either answer.

## 2026-11-24 — WY-rotation baseline checkpoint picks redone for all five cycles with eligibility table v002 — record only

**Decision (Omri, 2026-11-24: "Yes, re-pick"; baseline only).** The baseline (plain NSE loss) checkpoint picks for stage B are the v002 picks below. The v001 picks (job 46870524) are superseded and stay on disk as evidence. Draft: `.scratch_local/wy_rotation_baseline_picks_v002/DECISION_LOG_DRAFT_baseline_picks_v002.md`.

**Run.** Moriah array 46898940, pushed master 4242c7c, scorer `wy_rotation_scoring_v002`. It scored the checkpoint year only, into the new folder `wy_rotation_scores_v002/`, with the pick procedure unchanged. In every cycle, round E agreed basin by basin with 0 count mismatches, and each record equals job 46897633's.

| Cycle (checkpoint WY) | NSE pick | Flood pick |
|---|---|---|
| 1 (2022) | epoch 10 (v001 blocked) | epoch 4 (v001 blocked) |
| 2 (2023) | epoch 2 (v001 blocked) | epoch 7 (v001 blocked) |
| 3 (2024) | epoch 1 (same) | epoch 8 (same) |
| 4 (2025) | epoch 11, budget edge (same) | epoch 6 (same) |
| 5 (2021) | epoch 11, budget edge (v001 blocked) | epoch 5 (v001 blocked) |

- Cycles 3 and 4 reproduce v001 byte for byte (picks, all 12 epochs' curves, per-basin files).
- The NSE rule is at the budget edge in 2 of 5 cycles, so under the existing cross-cycle rule it is labelled "possibly budget-limited". The flood rule is not flagged.
- Evidence: `.scratch_local/wy_rotation_baseline_picks_v002/` (`PICKS.md`, `evidence/`).

**Left open (not decided here).**
- What to do about the budget label: accept it and keep 12 epochs, or look at a longer budget (new compute). Context: the like-for-like held-out loss is flat over epochs 1-12 in every cycle (−5% to +3%, report section 6b, https://claude.ai/artifact/LPdDv27aQXzgkqsJQeuczL).
- The arm-2 picks: Omri gave the go on 2026-11-24; Moriah job 46908620 is running.

**Strongest argument against (recorded).** There is one seed per cycle, and the NSE pick moves from epoch 1 to 11 across cycles. On a flat held-out curve, the pick epoch may reflect noise in the checkpoint-year score, not a real property of the year. The tie rule only helps with exact ties.

## 2026-11-24 — WY-rotation eligibility table v002: counts only history-valid hours; round E checks the same basins; scorer v002 — record only

**Decision (Omri, 2026-11-24).**
- Option (c) of the round-E diagnostic: rebuild the table rather than loosen round E.
- The stricter same-basins round E replaces the count-only definition of 2026-11-19.
- The area-exclusion exception, below.
- Then the go to commit, push and run the check job ("Yes, go").

Draft with full detail: `.scratch_local/wy_rotation_eligibility_v002/DECISION_LOG_DRAFT_eligibility_v002.md`. Review: `.scratch_local/review_packets/20261124_eligibility_v002/`. Fresh-Claude reviews: PASS WITH FIXES, then a recheck PASS.

**Cause.** Diagnostic job 46883162 (`.scratch_local/wy_rotation_baseline_picks_v001/ROUND_E_DIAGNOSTIC.md`):
- Table v001 counted every hour with a finite target.
- NeuralHydrology evaluates only history-valid hours: issue hours whose 120 h input window holds no gap timestamp from `masks/gap_timestamps.json`.
- Applying that rule reproduced the scorer's facts in all 9,206 scored basin-years of cycles 1-4.

**Rule changes.**
1. **Table v002** (`wy_rotation_eligibility_v002.csv`) admits an hour only if its target is finite and it is history-valid for seq_length 120.
   - It reuses the committed gap loader and `compute_history_valid`.
   - It applies to both `flood_eligible` and `eligible`. New reason: `not_scored_no_history_valid_target`.
   - The table is tied to seq_length 120, and the manifest says so. Another input length needs its own table version.
   - Scoring refuses a run whose seq_length, `predict_last_n` (must be 1) or gap-file sha256 differs from the table's.
2. **Round E checks the same basins.** It passes only when:
   - the counts agree;
   - the table and the scorer cover the same basins;
   - every scored basin is table-eligible;
   - the flood-eligible basin sets are the same;
   - each scored basin's admitted and flood hour counts equal the scorer's. The counts come from a new counts file, bound by sha256 in the manifest and the record.
   - **Exception (Omri):** a basin that is flood-eligible only in the table passes if the scorer leaves it out for area. Only the scorer's own `area_excluded` list counts. This applies today to cycle 4: 10246846 and 14198500.
3. **Scorer version.** `SCORER_VERSION` = `wy_rotation_scoring_v002`. This supersedes the 2026-11-22 line "`SCORER_VERSION` stays v001".
   - Scoring, picks and the stage-B/C unlocks refuse the v001 table and v001 records.
   - The v001 score folders stay write-once and untouched.

**Implementation and run.**
- Commit 4242c7c (pushed). Tests: 295 passed, 36 skipped; panel 38 passed.
- Moriah job 46897633 (CPU, 16 min, exit 0): table v002 (sha256 `ab068fc5…2dde01`). All five cycles agree basin by basin, cycle 5 included, with 0 count mismatches.
- Changes from v001, flood eligibility only:
  - WY2021: 3 lost, 2 gained;
  - WY2022: 2 lost;
  - WY2023: 9 lost;
  - WY2024 and WY2025: none.
  - No `eligible` change. The 2,281 basins eligible in every year are the same.
- The 12 reference-panel basins are not among the 16 changes, so the panel selection is unchanged. The panel file still cites the v001 table (`configs/wy_rotation_reference_panel_v001.json:486`).
- Evidence: `.scratch_local/wy_rotation_eligibility_v002/evidence_job46897633/`.

**Strongest argument against (recorded).** Eligibility now depends on the model's input length and on the gap file, not only on the observations. Every input-length arm needs its own table, and a gap-file change changes eligibility. Under v001 it was shared across arms, but there the table and the scorer judged different hour sets.

## 2026-11-22 — WY-rotation arm 2 v001: magnitude-weighted NSE loss implemented, gate 4 passed, campaign run — record only

**Decision (Omri, 2026-11-22).** Gate 4 passed with recommended changes and no blockers; the fixes are in dd782cf (pushed). The code implements spec `docs/wy_rotation_metric_spec_v001.md` §3a–3d and §6, route (i), and changes no rule of the spec. Full draft with the argument against each item: `.scratch_local/wy_rotation_arm2_v001/DECISION_LOG_DRAFT_arm2.md`.

**Implementation (recommendations accepted at gate 4).**
- Names: loss `flashnh_magnitude_weighted_nse`, config key `flashnh_magnitude_weight_lambda`, campaign `flashnh_wy_rotation_arm2_v001`. The cap c = 5 is a module constant, not a config key.
- Loss: `MagnitudeWeightedNSELoss` subclasses NH's `MaskedNSELoss` and multiplies the per-hour squared error by w_t; the per-basin std term is unchanged. NH 1.13 has no loss registry, so `nh_register` wraps `get_loss_obj` in the trainer and the tester.
- Weights: three per-basin constants (a_b, b_b, 1/M_b) ride on every sample, so q/Q98 is computed as a ratio without a second copy of the target. Q98 = `numpy.quantile(method="linear")` over the basin's finite blanked training targets. The ratio is clamped to [0, c].
- Edge cases: a negative training target is refused; a dry basin (Q98 = 0) gets w = 1, M_b = 1; a basin with no finite training target gets w = 1 and is listed separately; "capped" means q/Q98 > c.
- The constants file `<run>/train_data/flashnh_magnitude_weights.json` is the receipt. It is write-once and bound to the run (`experiment_name`) and to the data package (sha256 of `manifests/package_manifest.json`).
- Every evaluation loads that file and fails closed on any mismatch; it never recomputes. The evaluation-period std stays NH-style.
- The loss and the λ key are refused outside a sealed split contract and rotation cycle.
- Configs are derived from verified baseline configs, changing only `loss`, the λ key, `experiment_name` and `run_dir`, and are re-verified at every launch. Array index = (cycle − 1)·3 + λ position. The runner is unchanged.

**Omri's choices (2026-11-22).**
- G4 pre-check (score-blind: admitted dates and `*_obs` bytes, no tolerance) kept as a launch-side gate beside the scorer's own G4: "Approved otherwise".
- Budget: measured ≈ 70 GPU-h for 15 runs against the spec's ≈ 510 GPU-h estimate, accepted: "feel free to exceed it".
- Throttle `%5`, not `%3`. Launch: "Yes, launch it".

**Runs.**
- Canary 46867564 (cycle 1, λ = 8, 2 epochs × 2,000 updates, dd782cf): COMPLETED; G4 dry-run against the baseline canary, 0 differences on 2,289 basins; 0 dry basins; pooled capped fraction 0.10%.
- Campaign array 46869978 (15 rows, `%5`, catfish L4, `--no-requeue`, EXPECTED_COMMIT dd782cf, arm-2 manifest sha256 22d49975…): 15/15 COMPLETED, 4:16–4:57 each.
- Score-blind post-run checks (2026-11-23): all 15 receipts COMPLETE (12 epochs each); the constants identity holds on every row; per-row G4 (CPU array 46882208) passed on all 15 rows with 0 differences over epochs 1–12. Cycle 4 has two basins with no finite training target (10246846, 14198500), weight 1 by design. No score computed, no sealed data opened. Evidence: `.scratch_local/wy_rotation_arm2_v001/post_*`.

**Why.** Route (i) keeps every evaluation on the training constants, so no checkpoint- or assessment-year observation can enter a weight. The configs differ from the baseline only in the arm's own keys, so G4 can demand bit-identical admitted observations.

**Strongest argument against (recorded).** Patching NH module attributes is fragile to an NH upgrade (the tests catch a moved import). Binding the constants to the package manifest's bytes also refuses a reformatted manifest with identical basin files: a fail-closed false alarm, not a leak.

## 2026-11-22 — Decision C implemented: resuming after a defect stop needs its own acknowledgement — record only

**Context.** Implements decision C of 2026-11-19 (delta re-review) and adds no rule. Omri approved the follow-up on 2026-11-22 and, after the fresh-Claude review of 39c478b (no required changes), the responses to its recommendations. Commits 39c478b and d43e9b6 (pushed). Draft: `.scratch_local/wy_rotation_scorer_v001/DECISION_LOG_DRAFT_scorer_decision_c.md`.

**Implementation.**
- Runner (`scripts/run_wy_rotation_cycle.py`): new flag `--acknowledge-defect-stop JOBID`. It is refused without `--resume-from-job` (checked in `main()`, before the provenance and manifest checks and the lock), when it names another job, or when the receipt records no defect stop. An accepted resume writes `defect_acknowledged_job` and `acknowledged_stopped_as_defect` to the new receipt.
- Scorer (`resume_chain`): a job that stopped as a defect must be followed by a receipt that acknowledges that job; the copied marker must equal the archived `stopped_as_defect`; a receipt that resumes no job may not acknowledge anything. Refusals happen before any score file is written, and `unlock_stage_b` re-derives the chain.
- Before moving anything, the runner runs the scorer's own `resume_chain` on the existing chain, so runner and scorer accept the same chains. Side effect: a head receipt without `git_commit` is now refused at resume time.
- `SCORER_VERSION` stays v001; each chain entry gains `defect_acknowledged_job` (recorded schema change; no v001 score file existed then).
- Unchanged: decisions A and D, the resume evaluation policy. Closes D5b. Still open: E1, E2, D2, D4, D6, D7.

**Strongest argument against (recorded).** The flag is a typed job id, not proof that anyone inspected the run. Its value is that the receipt records a deliberate, named act, and that a forgotten flag stops the resume.

## 2026-11-22 — Reference panel C5: only `eligible` excludes a basin; flood-ineligible years are annotated (option C) — record only

**Decision (Omri, 2026-11-22): option C.** "C5: I approve the C recommendation (as far as I understand it means A + annotation)." Closes the C5 question left open on 2026-11-19. Draft: `.scratch_local/wy_rotation_reference_panel_v001/DECISION_LOG_DRAFT_reference_panel_c5.md`.

**Rule.** A basin is excluded from the panel only if `eligible` is false (no admitted hours) in some rotation year WY2021–2025 (`PANEL_RULE["eligibility"]["reading"] = "eligible_only"`). `details.panel_flood_ineligible_years` lists each panel basin's flood-ineligible years and reasons; it is an annotation and selects nothing.

**Input (score-blind).** Eligibility table from Moriah job 46799971 at 4cd6449 (`wy_rotation_eligibility_v001.csv`, sha256 fb98fa88…); per-cycle score-blind reconciliation PASS in all five cycles. Under A/C 26 basins are excluded (explained-missing only). Under B it would be 53, and 8 of the 12 panel basins would change; the 27 flood-only removals are mostly arid (HUC 15, 16, 12).

**Frozen panel.** `configs/wy_rotation_reference_panel_v001.json`, sha256 c4bfabee…a3efa7 (commit d50abae, code 44a9ecd), frozen before any rotation score existed. Basins: 01466500, 09470750, 07325860, 03237280, 09196500, 12079000, 10242000, 07360200, 08198500, 06918460, 03539778, 02059500. No fallback and no region repeat. Annotation: 09470750, WY2025 (`q98_not_positive;flood_hour_fraction_above_cap`). Also applied: the D1 rule-text fix (the no-repeat draw applies to the reference tier; the fallback tier follows `regulation.fallback_order`) and the D2 note. 38 tests passed.

**Why.** The 2026-11-16 rule says "ineligible", and the table's flag of that name is `eligible`. The panel is for looking at hydrographs, and B would remove about a quarter of the Lower Colorado basins, tilting the panel away from desert flash floods.

**Strongest argument against (recorded).** One panel basin-year (09470750, WY2025) has no flood metric and an almost all-zero hydrograph, so a panel figure beside the flood-pick tables shows a basin-year the flood pick says nothing about. Some flood-only failures may be gauge artifacts, since the hour-fraction cap is a tie guard.

## 2026-11-19 — Reference panel and rotation scorer: choices left open by the gate reviews — record only

**Decision (Omri, 2026-11-19).** Taken after the independent gate reviews of the reference-panel packet and the gate-4 scorer packet, and before any rotation score was opened.

**Reference panel** (`.scratch_local/review_packets/20261119_wy_rotation_reference_panel/REVIEW.md`):
- **C1 — flashiness index.** The area × flashiness strata use the WY2024 Richards-Baker index (observed flow only, inside the allowed window) for all five rotation years.
- **C3 — region spread.** The greedy most-constrained-first order for "regions do not repeat where possible" is accepted. A region that ends up absent (currently New England) is accepted and recorded in the frozen file. No global matching search.
- **C3 — fallback tier.** In a cell without a GAGES-II reference basin, choose by **least disturbance first, then a fresh region** among the equally least-disturbed. The point of the fallback is low regulation; region spread comes second.
- **C4 — regulation flag.** `rule_D` (CANALS_PCT or dor_pc_pva at or above the population 95th percentile) is the "regulation flag". It applies to reference-class basins too.
- **C5 is still open**: panel exclusion uses either `eligible` alone, or `eligible` AND `flood_eligible`, in all five years. It is decided once the score-blind eligibility table exists and the count of basins each reading removes (per cell and HUC02) has been seen.

**Rotation scorer** (`.scratch_local/review_packets/20261119_wy_rotation_scorer/REVIEW.md`):
- **Q1 — resume chains.** A score file records the training commit of **every** job in the run's resume chain, in order, not only the last one.
- **Q2 — PermissionError.** It is **not** treated as a retriable environment fault. It stops the run as a defect for inspection, because it can mean another job owns the run directory.
- **Q3 — round-E published count.** The **score-blind eligibility table**, reconciled with the facts file as in review item R5, is the formally published eligible-basin count. It is produced and recorded before any score file exists. The facts file's `n_eligible` / `eligible_fraction` must agree with it.

**Rotation scorer, delta re-review questions A–D** (decided by Omri on 2026-11-19, accepting the control-session recommendations):
- **A — round-E agreement.** Agreement means equal counts (`n_eligible` / `eligible_fraction`), not equal basin sets. Basins that flip between the table and the facts stay recorded (`flood_eligible_table_only` / `_facts_only`) but do not stop the cycle.
- **B — write-once.** Yes: the facts and the reconciliation are write-once. If they disagree, that cycle stops until a new decision is made.
- **C — defect resume.** Resuming a run marked `stopped_as_defect` needs its own explicit acknowledgement flag; `--resume-from-job` alone is not enough. This needs a code change that is not yet made (it is not in commit 4cd6449).
- **D — Windows retry.** The bounded, Windows-only `PermissionError` retry on file replace is kept as a recorded exception to Q2.

**Gate outcome.** Scorer gate 4 passed after two delta re-reviews with no required fix open (357 tests). Committed and pushed as 4cd6449 on 2026-11-19. Optional hardenings E1 and E2 (bind the reconciliation by content; have stage C recompute the picks) and recommended D2, D4, D5b, D6 and D7 remain open, to be done together with C.

**Why.** A single year's flashiness is enough to spread the panel and is already a qualified, observation-only input. Low regulation is the main requirement of the 11-18 panel rule, so it ranks above region spread. Recording every commit costs nothing and closes a provenance gap. A permission failure is ambiguous and could hide two jobs sharing one run, so stopping is the safe reading. A count published by a step that never reads predictions is a stronger "published before scoring" guarantee than one written in the scoring pass.

**Strongest argument against (recorded).** A single flashiness year can misplace basins whose flashiness varies between years, most of all near a quartile edge. The greedy region order can leave a region out where a global search would include it. Treating PermissionError as a defect can stop a run for a transient file-system problem and cost a manual restart. Making the eligibility table the published count adds one more step, a Moriah CPU job with its own go, before the first score.

## 2026-11-19 — Event definition for event precision and recall: E5 primary, E2 and L_train secondary — record only

**Decision (Omri, 2026-11-19), following the design note `.scratch_local/event_threshold_design_20261119/EVENT_THRESHOLD_DESIGN_NOTE.md`.** This carries out the 2026-11-18 entry ("Event threshold … The choice is made in a short design note before any event metric is computed"). Event metrics were deferred in `docs/wy_rotation_metric_spec_v001.md`. This entry adds them and does not change the spec's flood-hour mask (D4 T1, the scored year's own Q98). The spec file is not edited.

**Thresholds.** Observed events are defined by three thresholds per basin *b* (A_b = drainage area in km²). All three use one counting rule.
- **E5 (primary):** T_b = 0.05 · q_env(A_b) · A_b (m³/s), with q_env(A) = 108 · A^−0.47 m³/s/km², the CONUS envelope curve of Saharia et al. (2017, J. Hydrology 548:524–535, doi:10.1016/j.jhydrol.2017.03.010, Table 3; coefficients checked against the article on 2026-11-19). It is about a 2–3-year flood on development data: 41% of development basins reached it in WY2024. **Any decision rule that uses event metrics uses E5 only.** No current rule uses them; adding one is a separate decision.
- **E2 (secondary):** T_b = 0.02 · q_env(A_b) · A_b. It is about an annual event: 68% reached it in WY2024.
- **L_train (secondary, basin line):** for each rotation cycle, T_b = the Q98 of the basin's admitted observed hourly discharge (`qobs_m3s`, m³/s) over **that cycle's three training water years**, read through the sealed reader. That is option T2 of spec §2c, which the spec lists as readable under the sealing.
  - The Q98 is `np.quantile(x, 0.98, method="linear")` on finite values, compared inclusively (Q ≥ T_b).
  - The same value is used for the cycle's checkpoint year and its assessment year.
  - It is frozen as a per-basin, per-cycle table (STAID, cycle, admitted hours, Q98, floor flag) with a manifest, before any model output is opened.
  - If the Q98 is 0, the Q98 of the hours with Q > 0 is used and the basin is flagged. This never happened on development data.
  - Not used: the scored year's own Q98 (L_own, D4 T1), which gives events in 99.9% of basin-years by construction, and a five-year WY2021–WY2025 Q98, which spec D4 T3 rules out.
- No WY2026, spatial-holdout or California data are used to set any threshold.

**Event rule (all three lines).**
- An observed event is a run of hours with Q_obs ≥ T_b, merged with the next run if fewer than MIT hours lie between them. Its peak is the largest observed value in the merged run.
- Observed event lists come from observed flow only and are frozen before any model output is opened.
- Predicted events use the same T_b and rule on the simulated series at the target-valid time (lead already aligned; no extra shift).
- An observed and a predicted event match if their above-threshold intervals, each widened by ±τ, overlap. Matching is one-to-one, greedy by smallest peak-time difference. Hits H are matched observed events, misses M are unmatched observed events, and false alarms F are unmatched predicted events.
- Recall = H/(H+M), precision = H/(H+F), CSI = H/(H+M+F). For hits only, the relative peak error and the peak-time error are also reported.
- Each line is scored against its own observed events only. Events are counted within each scored water year, so an event crossing 1 October is split.

**Reporting.**
- E5 and E2 results come from H, M and F pooled over the basins of a region and cycle. Two thirds of development basin-years have no E5 event, so a median over basin-years is not usable. L_train may also be shown as a median over basin-years with the per-cycle spread.
- Regions: arid/snowmelt West (HUC 10U, 13–16), Pacific Northwest (HUC 17), rest. Snow-affected basins (`frac_snow ≥ 0.3`; 175 development basins) are shown separately.
- Wherever E5 and L_train order the candidates differently in a region, the report says so. L_train never overrides E5.

**Counting parameters (confirmed by Omri, 2026-11-19, as proposed in the design note; the same values were used for the 2026-11-19 counts):**
1. **MIT = 24 h**: runs less than 24 h apart are one event.
2. **τ = ±6 h** (one lead time) for matching.
3. **Minimum event duration: 1 h**, i.e. no minimum beyond one hour.
4. **Gap rule:** an event whose span, widened by 1 h on each side, touches ≥ 3 consecutive missing observed hours is dropped from both lists. This removed about 1% of observed events at every line.
5. **Pooled aggregation** for E5 and E2 (H, M and F summed over the basins of a region and cycle), as above, instead of the spec's usual median over basin-years.
6. **Minimum count:** a region-cycle with fewer than **30** pooled observed events reports counts, not rates. In practice this applies to E5 in the West in every cycle, and to E5 in snow basins.
7. **Minimum record for L_train:** ≥ 2 years (17,520 h) of admitted hours in the cycle's three training years. Otherwise the basin has no L for that cycle and is counted, not scored.
8. **Snow rule and regions** as listed above (`frac_snow ≥ 0.3`; HUC 10U/13–16, HUC 17, rest).
9. **"E5 only" for decisions**, as stated above.

**Not adopted.**
- A single blended threshold max(envelope, Q98): it hides which rule produced each basin's events.
- Saharia's regional (Köppen) curves: 129 of the 206 arid/snowmelt basins (HUC 10U, 13–16) fall in classes with no curve, and the curves add our own Köppen and split-line choices.
- NWS flood stages as the main definition: they are stages, they cover 51% of development basins (35–39% of those below 100 km²), and they need a stage-to-flow conversion. They may be added later as a labelled diagnostic.
- hydroEvents separation: built and tested on daily data, with no published hourly parameters. It may be ported later for event volumes or rainfall attribution.
- The flat "0.1" rule of thumb: 0.1 m³/s/km² = 0.36 mm/h, an arbitrary unit-discharge value, confirmed by Omri on 2026-11-19. It uses one value for all areas, so it is a low bar for small basins and a higher one for large basins. It sits near 1–2% of the Saharia curve. It left 77% of West basin-years with no event.
- Return periods of our own (2026-11-18).

**Strongest argument against.**
- *L_train adds a second "Q98 of the basin".* The flood-hour metrics use the scored year's own Q98 (spec D4 T1). Event metrics at L_train use the Q98 of the training years. A reader will see two different numbers called Q98 for the same basin-year and has to be told which is which. Using L_own would keep one definition and one table, and its weakness (events every year) matters less because L only describes and never decides.
- *The three lines balance the number of events across regions, not their meaning.* L lies below E2 in most basins: over WY2021–WY2025, the basin Q98 is above the E2 line in only 10% of basins. So in the West L counts frequent high flows, while E5 in the East counts 2–3-year floods.
- *The West still has no flood-level evidence.* E5 gave 0–19 observed West events per year, about 30 in five years, so the only decision line is in practice an eastern and Pacific-NW line.
- *The fractions have no precedent.* No published 5% or 2% rule exists; they were chosen because on development data they behave like a 2–3-year flood and an annual event.
- *Three lines widen the room for quoting the convenient one.* Only the "E5 decides" rule holds that in check.

**Evidence.** Observed event counts for the 2,307 development basins, WY2021–WY2025 (11,535 basin-years, 0 read errors), from Moriah CPU job 46791118 (2026-11-19, approved by Omri):
- what the job read: observations only (`qobs_m3s`), through the committed sealed reader, in each year's own window, never past 2025-09-30 23:00 UTC; repo 9c9f346; split contract `125b071b…2983`; output sha256 `33dbc97f…9740`;
- median events per basin-year: E5 0, E2 2, L_train 6;
- basin-years with no event: E5 66%, E2 36%, L_train 8%;
- West (HUC 10U, 13–16) events per year: E5 0–19, E2 13–84, L_train 249–984.

Also in `.scratch_local/event_threshold_design_20261119/`: the design note (§5b holds the count tables), the WY2024 feasibility tables, the Saharia regional-curve check, the NWS coverage count and the illustrated explainer.

## 2026-11-18 — Rotation results: reported over the five cycles, WY2026 as a consistency check; event threshold without our own return periods — record only

**Decision (Omri with Efrat, supervisor meeting 2026-11-18).**
- **Reporting.** Each run is scored on each cycle's assessment year. The headline stays as frozen in spec D2: the median over all basin-years pooled, with the five per-cycle medians printed beside it. **Added: the minimum and maximum of the five per-cycle medians** next to the headline in every summary table. No mean across cycles; medians across basins throughout. The full presentation list (per-basin CDFs, maps, breakdowns by basin type, per-basin gain-vs-cost scatter) is agreed and recorded later, after the checkpoint picks and **before any assessment year is scored**. This covers both losses (baseline, flood-weighted) and both checkpoint rules (best median NSE; lowest error above Q98). When the Q98 rule picks the checkpoint, overall NSE is reported too, so the cost of the flood gain is visible.
- **WY2026 is reported as a check, not used for any choice.** After the rotation results are recorded, WY2026 is scored once to confirm that it is broadly in line with the five-cycle range. Nothing is picked or tuned on it. **WY2026 is opened once**, after the rotation results of both arms (baseline and arm 2) are recorded. All chosen checkpoints (5 cycles × both picks × both arms) are scored on it together, each once, per spec §4f. If arm 2 is not finished when this stage is due to close, the question goes back to Omri; scoring the baseline first does not happen by default. The opening itself still needs Omri's explicit go at the time.
- **Event threshold.** No return-period estimates of our own. The current 0.1 specific-discharge threshold is a rule of thumb, to be replaced by a USGS flood threshold if USGS publishes one, otherwise by a fixed fraction of a published US envelope curve (peak specific discharge against basin area). The choice is made in a short design note before any event metric is computed.

- **Arm-2 result reported descriptively, with no pass/fail verdict (addendum to `docs/wy_rotation_metric_spec_v001.md` §4d; the spec file is not edited).** Decided before any rotation score was opened.
  - The analysis plan stays frozen as written: §4a (paired per basin-year), §4b (C1 primary; C2-C4), §4c (pooled median paired difference, fraction improved, per-cycle medians and k/5 sign agreement, basin bootstrap with the fixed seed), §4e (report contents), and the rule that every outcome is reported, including results against arm 2.
  - §4d's verdict wording ("improves flood skill", "flood gain with an overall cost", "no clear flood gain", "worse on floods") is withdrawn. The result is described by its numbers: the flood-metric difference with its 95% interval and k/5; the costs in NSE and in below-Q98 PBIAS, each with its interval; and a trade-off view over λ ∈ {0.5, 2, 8} (flood gain against NSE cost).
  - −0.02 NSE and +5 pp PBIAS stay only as stated reference scales for the reader. They decide nothing.
  - Carrying any loss into the next stage stays a separate user decision after a gate-3 review.
- **Hydrograph reference panel: rule-based only (refines the 2026-11-16 addendum).** No basins are added by hand; the supervisor has no preference among the US basins. On top of the 2026-11-16 rule (about 12 development basins, area × flashiness strata spread over regions, chosen from attributes and observed flow only, never from model output, ineligible in no rotation year), the panel must be:
  - **non-regulated**: GAGES-II reference class where the stratum has one. Otherwise the least-disturbed basin with no regulation flag, and the fallback is recorded.
  - **diverse and representative**: every area × flashiness cell is covered, regions do not repeat where possible, and the draw inside each cell uses a fixed seed.
  - The rule and the basin list are frozen in a file before any rotation score is opened.

**Why.** Five cycles give a spread, not one number, so the spread is what is reported. WY2026 is the only year no cycle has seen; one look at the end confirms the rotation result without using it to choose. Return periods from short gauge records are uncertain and cannot be computed for many gauges; a published threshold or envelope curve is simpler and good enough to move forward.

**Why (verdict withdrawn).** This is a PhD study of a first, exploratory change of loss and checkpoint rule. Nobody can yet say what size of effect to expect. A reproducible, pre-specified analysis plan and an honest report of the numbers serve the work; a binary label set by arbitrary thresholds does not. The thresholds remain as reference scales.

**Strongest argument against (recorded).** Without a fixed criterion, the later choice of what to carry forward can drift towards whatever looks good. The frozen analysis plan and the rule that everything is reported are the guard against that, but it is weaker than a fixed bar. With five cycles, the minimum-maximum range is wide and the mean is sensitive to one odd year. A single look at WY2026 that disagrees with the rotation leaves no approved next step. A threshold based on area alone ignores land use and climate and favours small basins.

## 2026-11-18 — Rotation runs: no Slurm re-queue, resume across a code change, remaining W&B metadata accepted — record only

**Decision (user, 2026-11-18).** These follow the gate review of commit 9c9f346 (findings 1-3 and 5, deferred there).
- **Slurm re-queue is off.** The campaign sbatch has `#SBATCH --no-requeue`. For the running baseline launch (job 46774453, cycles 2-5) re-queue was switched off with `scontrol update ... Requeue=0` on 2026-11-18 while the four tasks were running; they were not touched otherwise. If a node fails, the row now fails visibly, and the operator chooses: `--resume-from-job` or a new decision.
- **A resume across a code change is allowed.** If the commit of the resume differs from the commit in the run's receipt, or the receipt has no commit, **every** epoch is re-evaluated, not only the missing ones. A resume of any job launched from 9c9f346 (cycles 2-5, job 46774453) therefore re-evaluates all 12 epochs, about 2 GPU-h per cycle. The receipt records `previous_git_commit` and which path was taken (missing epochs only, or all epochs). Training is never repeated, so the weights still come from the earlier commit, and the receipt says so.
- **Remaining W&B metadata is accepted for now.** With system metadata off (decision 2026-11-18, 9c9f346), W&B still records the host name and the git remote and commit. The W&B project is private. Before the project is shared with anyone, W&B's git capture is switched off; that is a one-line setting change.

**Why.**
- With re-queue on, Slurm restarts a failed row under the same job id. The runner would then refuse (a receipt already exists) or meet a stale row lock, and the restart would also blur which job wrote which receipt. A visible failure is safer than an automatic retry that cannot succeed.
- A full re-evaluation keeps all epochs of one run scored by one version of the evaluation code; mixing versions inside a run would make the checkpoint choice depend on the code version.
- The git commit is part of each run's provenance, and the host name is harmless while the project is private.

**Strongest argument against (recorded).**
- Without re-queue, a node failure needs a person to act; a run may sit idle overnight.
- A full re-evaluation of 12 epochs costs more Moriah time than evaluating the missing ones, and the run still mixes a training commit and an evaluation commit (recorded, not hidden).
- The git remote names the repository, and turning git capture off later does not remove it from runs already logged.

Code: re-queue in the untracked campaign sbatch (`.scratch_local/wy_rotation_runs_v001/`); resume policy in the runner-fix session's patch (review packet `.scratch_local/review_packets/20261118_wy_rotation_resume_path/`, commit d8dfa5c after an independent delta review)

## 2026-11-18 — Rotation runner: refuse repeated runs, narrow resume, W&B system metadata off — record only

**Decision (user, 2026-11-18).**
- **Repeated runs are refused.** If a cycle's folder already holds a receipt, evidence, an archived copy, or a non-empty `runs/` or `wandb/`, `scripts/run_wy_rotation_cycle.py` stops before writing anything, with a non-zero exit. This now includes a COMPLETE cycle (it used to be a silent no-op).
  - The only way back is `--resume-from-job JOBID`: for a FAILED or STARTED receipt written by that job, with the same run id and manifest and the full set of trained checkpoints. A resume never trains; it re-evaluates the missing epochs and re-runs the score-blind verifier. The operator must make sure a STARTED job is dead.
  - Retraining after a training failure is not provided: it needs a new attempt id, which is a separate decision.
- **Launch of baseline cycles 2-5 uses `--array=1-4`.** Row 0 (cycle 1, COMPLETE) would now be refused. The campaign sbatch comment that calls a COMPLETE rerun a no-op is corrected at launch.
- **A resumed run reuses its deterministic W&B id** and logs into the earlier failed W&B run. The failure reason stays recorded on Moriah: the FAILED receipt (error + traceback) is kept as `<name>.job<JOBID>.json`, alongside the Slurm log.
- **W&B system metadata is off** (`x_disable_meta=True`). W&B no longer collects the program name and arguments, the Slurm environment, disk details or its system-metadata block. It still records the host name, git remote and commit, Python version and platform, and the package list (checked in the real-package offline test; the account email cannot be checked offline). Loss curves, system charts and the Flash-NH run config (incl. `git_commit`) are unchanged. The Slurm job and array ids are added to the W&B run config so each W&B run still names its Moriah job.
- **W&B tracking always closes** (`finish()` in `finally`, exactly once, including on errors and signals), without changing the receipt's status.

**Why.** Deferred from the cycle-1 launch (2026-11-17). A repeated launch must never silently retrain or overwrite a run's evidence. The 11-17 W&B smoke (job 46762307) showed the metadata W&B collects by default; none of it is needed for the science and it keeps the project shareable.

**Strongest argument against (recorded).** `x_*` settings are private W&B API and may change between wandb versions without notice. Mitigation: wandb is pinned at 0.28.1 and a real-package offline smoke test checks that the program arguments and Slurm environment are absent, against a control run (setting off) which shows that the test can detect them. Separately, refusing a COMPLETE rerun turns a harmless repeat into a failed Slurm row.

Code: this commit (`scripts/run_wy_rotation_cycle.py`, `src/baseline/wy_rotation_tracking.py` and their two test files). Gate review (fresh Claude): READY WITH FIXES. Findings 4 (metadata comment and a vacuous assertion) and 6b (W&B run left open if setup fails after init) were fixed before this commit. Findings 1-3 and 5 concern only `--resume-from-job` and are deferred: they must be fixed before any first resume. Review packet `.scratch_local/review_packets/20261118_wy_rotation_runner_fixes/`.

## 2026-11-17 — Parallel Claude sessions: one shared checkout, a daily control session owns the shared docs — record only

**Decision (user, 2026-11-17; approved as drafted).**
- **Mode A: one shared checkout.** Parallel Claude Code sessions all work in the main checkout on `master`. No Git worktrees (CLAUDE.md's worktree rule is unchanged).
  - Each session commits only its own files, by explicit path. Never `git add -A` or `git add .`; never switch branch, stash, reset or rebase while another session is open.
  - Two sessions never edit the same file at the same time. If two tasks need the same file, they run one after the other.
  - Capacity: two or three code sessions plus the control session.
- **Rule 1 — shared docs have one owner.** The day's control session alone edits `docs/decision_log.md`, `docs/FLASHNH_CURRENT_STATE.md` and `journal/`. A feature session that reaches a decision writes `DECISION_LOG_DRAFT_<topic>.md` in its `.scratch_local/` work folder; the control session shows it to the user and adds it after approval.
- **Rule 2 — the brief names the files.** The control session writes each feature session's brief with the files it owns, whether it may commit or push, and a check that no other open session owns those files.
- **Rule 3 — Moriah runs only pushed master commits, one launch at a time.** The job checks `HEAD == EXPECTED_COMMIT` (as the rotation runner already does).
- **Revisit trigger.** At the first real file overlap that would force two needed tasks into sequence, revisit mode B (worktrees under `.scratch_local\wt\<2 letters>`, needs `core.longpaths`, a CLAUDE.md/`repo_policy.md` amendment and absolute evidence paths). The user leans towards B at that point. Mode C (app worktrees at the repo root) would change the project-boundary rule and is not adopted.

**Why.** The 2026-11-16/17 sessions (run builder, WY2026 clip, W&B stage A, the lab talk) worked in one checkout without collisions because each was told which files to leave alone. Writing that down costs nothing and keeps CLAUDE.md as it is.

**Strongest argument against (recorded).** In a shared checkout one session's uncommitted edits are visible to another session's tests and to `git status`, so a mistake (a stray `git add -A`, a branch switch) can catch another session's half-done work. Worktrees would make that impossible rather than merely forbidden.

## 2026-11-17 — Erratum to the metric spec v001: G1 population read under the explained-missing rule — record only

**Decision (user, 2026-11-17).**
- **Population.** G1 ("every scored epoch holds all 2,307 development basins") and §2 ("on all 2,307 development basins") in `docs/wy_rotation_metric_spec_v001.md` are read under the 2026-11-15 explained-missing rule. A scored epoch holds every development basin except the explained-missing ones.
  - An explained-missing basin has 0 admissible targets in the scored window, confirmed by the independent sealed count.
  - The missing set must be the same in every epoch and in every arm of the cycle.
  - An unexplained missing basin still fails G1. G1 therefore still catches `validate_n_random_basins` truncation.
- **Assessment year.** The same rule applies to the assessment-year scoring at the picked checkpoints: the count is taken from the assessment-year windows only.
- **Statistics.** An explained-missing basin-year is undefined and is dropped pairwise, as §2d and §4c already do for ineligible or undefined basin-years. The bootstrap still resamples all 2,307 basins. Each cycle's evaluated population is reported.
- **Nothing else changes.** Metrics, picks, thresholds, comparison rules and the spec file (and its sha256 `157ece67…a898`, which the W&B stage-B gate checks) all stay as they are.

**Why.** This is a textual reconciliation, not a new rule. The spec was frozen (commit d63497d) after the explained-missing rule but did not take it in. Cycle 1's checkpoint year (WY2022) has 18 basins with no admissible target (canary re-verify job 46748201), so G1 read literally would fail every cycle-1 run.

**Alternative considered.** A spec v002 with G1 corrected in the text. Rejected: it would need a new sha256, a change to the W&B gate's pinned hash and arguably another gate-1 review, for a one-sentence clarification of a rule already recorded on 2026-11-15. Accepted cost: the spec must be read together with this entry.

## 2026-11-16 — Rotation campaign tracked in W&B (staged, score-blind order) and a fixed hydrograph reference panel (addendum to the frozen metric spec) — record only

**Decision (user, 2026-11-16; confirmed as drafted 2026-11-17).**
- **W&B tracking for the rotation campaign.** Project `flashnh-wy-rotation`.
  - One W&B run per training run: 20 runs, 5 cycles × (baseline + λ ∈ {0.5, 2, 8}). They are grouped by arm variant, with cycle as a config field.
  - Plus one report run per cycle and one pooled report run. WY2026 runs come later, one per chosen checkpoint.
- **Logging opens in stages, each gated in code:**
  - A: training-side information: train loss, timing, memory, receipts, missing basins.
  - B: per-epoch checkpoint-year scores and figures. Opens only once the frozen spec's sha256 matches.
  - C: assessment-year scores at the picked checkpoints. Opens only after a recorded pick for every arm of that cycle.
  - D: WY2026. Opens only after a separate unseal decision.
  - Each stage has an allow-list of metric-key prefixes, and keys from a closed stage are refused before sending. NH's normalised-space validation metrics are never logged.
- **W&B is a mirror, not an authority.** Every value comes from the qualified Flash-NH raw-space scorer. Flash-NH evidence files stay authoritative (CLAUDE.md §4).
- **Artifacts:** small files (configs, receipts, evidence JSON, figures) are uploaded. Checkpoints and prediction pickles are referenced by path + sha256 only, never uploaded.
- **Hydrograph reference panel (addendum to `docs/wy_rotation_metric_spec_v001.md`, which is not edited):**
  - About 12 development basins, chosen by attributes and observed-flow flashiness only (area × flashiness strata, spread over regions), never by model output.
  - Basins that are ineligible in any rotation year (WY2021-2025) are excluded. WY2026 observations are not used to pick the panel (WY2026 is sealed).
  - The list is frozen as a file with its sha256 before any rotation score exists.
  - The same panel is shown for every run and every scored year (and later WY2026): the year's largest observed event, and the full year.
  - Figures illustrate; they do not decide. The spec's §4e overlay figures are unchanged.

**Why.** W&B is where the user returns to a run, including in meetings with the supervisor. A fixed panel shows the same basins in every run, so runs can be compared by eye without the basins being picked by the results.

**Rejected alternatives.**
- Training-side-only logging (design v1): too thin to return to a run.
- Uploading picked checkpoints for model loading from W&B: not needed.
- Sharing setup for the supervisor: the user screen-shares.

**Strongest argument against (recorded).** Dashboards invite informal judgements, such as reading λ curves by eye. Stages B and C also add plotting code that must be reviewed like scientific code. The fixed rules decide; W&B only displays.

Status: stage A committed and pushed as ec16ec4. CPU smoke 46762307 completed with tracking online and no scores sent. It found that uploading the Flash-NH `config.yaml` under W&B's reserved name let W&B overwrite the run's frozen config at finish. The fix (upload under a non-reserved path such as `flashnh/config.yaml`, refuse W&B's reserved names) goes through review before the campaign. Stages B and C come later, with the scorer seam.

## 2026-11-16 — WY2026 data refetch, structural QC and legacy-audit clip — record only

**Decision (user, 2026-11-12 to 2026-11-16).**
- **Refetch.** All of WY2026 (2025-10-01 to 2026-09-30 UTC) was refetched from USGS IV with `--wy-chunks derived`, not appended to the v001 product. The 2020-10-14 to 2025-12-31 products and their pinned defaults are unchanged.
- **Structural QC only.** The WY2026 targets are audited only with `audit_usgs_iv_recovered_targets.py --structural-only`. It reports coverage, gaps, snap counts, file and attribute checks, and USGS qualifier codes as counts only. Gap start times are not reported, and monthly coverage is aggregated across basins. No value statistics, status classes, plots or Jan-2023 comparison are produced for WY2026.
- **Legacy-audit clip (Q1, option C).** The legacy value-statistics mode refuses any NC past 2025-12-31T23, any NC carrying `wy_chunk_mode`, and any unreadable header. It also drops every value after 2025-09-30T23 before computing anything, because the v001 NCs hold Oct-Dec 2025.
  - The WY2026 row of the water-year table is omitted.
  - A run whose whole period lies after that hour is refused.
  - File-level NC attributes (snap counts, raw-observation qualifier counts, cadence, offset flag) are copied as stored and still describe the full stored period.
- **Negative values (Q2).** `n_negative_values` stays a per-basin count in both modes.
- **Availability does not change membership.** 34 basins have no valid WY2026 hour: 33 stations for which USGS returned no time series, and 02336030, which returned a series with every hour NaN. They stay in the 2,307-basin development population and the holdout list. Test evaluation must handle all-NaN WY2026 targets.
- **Forcing.** The WY2026 curated forcing (`stage1_basin_hourly_forcings_wy2026_v001`) covers 2,752 basins over 8,760 hours.
  - It has one pinned RTMA gap, at 2026-09-23T19Z, which is upstream: the object is missing on S3.
  - Oct-Dec 2025 is bit-identical to v001 for all 2,752 basins.
- **Known prior exposure.** Old v001 legacy audit reports were written before this clip, so they include Oct-Dec 2025 value statistics. They stay as they are and are not opened. The sealed NH loader already excludes those hours from every rotation run.

Status: the C1-C3 code was reviewed by two fresh-context Claude reviews (all findings applied) and committed as a17002e. The same code ran on h2o on 2026-11-15:
- The structural audit returned rc 0, with 2,843/2,843 NCs on the 8,760-h grid.
- The curated build returned 2,752/2,752 basins, and the auditor passed.

The Q1 clip is a separate change, reviewed in `.scratch_local/review_packets/20261116_wy2026_q1_legacy_clip/` (fresh-context review: ready with fixes; findings 1-5 applied) and committed as 5db8e38 (88 tests pass). Both commits were pushed with ec16ec4 on 2026-11-17.

**Follow-up decisions (Omri, 2026-11-17).**
- Q-a: the legacy output keeps the Oct-Dec file-level count columns; summary.md carries a one-sentence note that they describe the whole stored period.
- Q-b: the v001 legacy audit is not re-run; the old reports stay as they are and unopened.
- Two pre-existing behaviours are left unchanged: no trim to the requested dates, and `--expected-start` without `--expected-end` is ignored.

Products, kept apart from every package builder and loader:
- `/data42/omrip/Flash-NH/tmp/stage1_usgs_iv_wy2026_v001/canonical_merged/`
- `.../stage1_forcing_fullperiod/stage1_basin_hourly_forcings_wy2026_v001/`

The NH package step belongs to the rotation-split session. WY2026 remains the protected test year.

## 2026-11-16 — Water-year rotation: metric, checkpoint and arm-2 spec v001 FROZEN (gate 1 passed) — record only

**Decision (user; choices given 2026-11-15, review-round answers A-G and freeze 2026-11-16).** The rotation (`flashnh_wy_rotation_split_v001`, 5 cycles over WY2021-WY2025) is scored and compared under `docs/wy_rotation_metric_spec_v001.md`. Its sha256 is `157ece673ed50cfa6dbc2c5e46dfe1ee724b0ca713fcd01a2373e7d3549fa898` (as frozen). The spec was written and approved before any rotation score existed. Its §6 records every choice and governs where it differs from the option text in the body.

- **Metrics (D1, D2).** Per basin, on the assessment year, in raw m³/s. Only the qualified helpers are used: `raw_space_metrics`, and the RD1 Q98 package in `stage1_v2_12plus12_hydrological_consumer.py`.
  - Primary overall metric: NSE.
  - Primary flood metric: Q98-normalised RMSE, i.e. the RMSE on the basin's top-2% hours divided by its Q98.
  - Secondary metrics: KGE (with r, α, β), PBIAS, high-flow NSE, relative volume bias on Q98+ hours, signed error at the observed peak hour.
  - Guard: PBIAS on the hours below the Q98.
  - Pooled result: median over all basin-years, with the per-cycle medians shown beside it.
  - Sensitivities:
    - WY2021-23 only;
    - the lowest-variance decile removed, with variance measured in mm/h.
  - Scoring gates G1-G4 apply. Cross-arm observations (G4) must be bit-identical. This is checked score-blind before any metric is computed. A mismatch stops the comparison as a technical fault. No tolerance applies.
- **Checkpoint picks (D3-D7).** Both picks are made per run on the cycle's checkpoint year, over epochs 1-12, on all 2,307 development basins.
  - NSE pick: highest median NSE.
  - Flood pick: lowest median Q98-normalised RMSE, with no NSE guard.
  - Flood threshold: per basin, the observed Q98 of that same year. Hours at the threshold value count as flood hours.
  - Flood eligibility:
    - Q98 > 0;
    - at least 50 flood hours;
    - at most 5% of admitted hours flagged;
    - a basin-year with no admitted hours is ineligible.
  - Ineligible basins are left out of the flood median and are listed. Eligibility counts are published before scoring. If fewer than 50% of basins are eligible in a cycle, the flood pick still counts and the cycle is flagged.
  - Ties: an exact tie goes to the earliest epoch, then for arm 2 to the smallest λ.
  - Per-epoch curves are scored on the checkpoint year only. The assessment year is scored only at the picked checkpoints, after both picks are fixed.
  - Epoch 11/12: every pick there is flagged. If 2 or more of 5 cycles are flagged, the arm is labelled "possibly budget-limited" and the budget question returns to the user. No automatic retraining.
- **Arm 2 (D8-D13, D16).** A magnitude-weighted NSE loss.
  - Weight: w = (1 + λ·min(q/Q98_train,b, 5)) / M_b. It is normalised so that each basin's mean weight over its training targets is 1. λ = 0 reproduces the baseline exactly.
  - Dry basins (training Q98 = 0) get weight 1 for every hour (no emphasis) and are listed.
  - Strengths: λ ∈ {0.5, 2, 8}, one run each per cycle.
  - λ is chosen per cycle, jointly with the epoch, on that cycle's own checkpoint year (36 candidates per pick rule).
  - Choosing λ on one cycle, or on the pooled checkpoint years, is ruled out, because every checkpoint year is another cycle's assessment year.
  - Strength-edge flag: a pick at λ = 0.5 or 8 is flagged. If 2 or more of 5 cycles pick the same edge, the λ range is labelled "possibly too narrow" and returns to the user. No automatic runs.
  - Metrics and picks are identical to the baseline's.
  - Implementation:
    - a `MaskedNSELoss` subclass, registered through `nh_register`;
    - both the trainer and the tester loss lookup patched;
    - the per-basin std computed for the new loss name;
    - the per-basin constants (Q98_b, M_b) computed on the training dataset only, saved, and reused by evaluation datasets.
  - Before launch:
    - tests: λ = 0 identity, mean weight 1 over the finite blanked training targets, trainer/tester resolution, constant reuse, sealing;
    - a code review (gate 4);
    - a canary that opens no scores.
- **Comparison (D14, D15).**
  - Primary comparison: arm 2 vs baseline, both with the flood pick.
  - Reference baseline: the NSE pick. Both picks are always reported.
  - Secondary, descriptive only: each λ picks its own epoch (both rules) and is compared with the baseline in the same paired way. These rows are never used for the claim below.
  - Statistics, paired per basin-year:
    - the pooled median difference;
    - the fraction of basin-years improved;
    - sign agreement across cycles (k/5);
    - a 95% basin-bootstrap percentile interval. It resamples the 2,307 basins with all 5 years together: 2,000 resamples, seed 20261115. Undefined or ineligible basin-years are dropped pairwise.
  - "Arm 2 improves flood skill" is claimed only if all four hold:
    - the bootstrap interval of the primary flood metric excludes 0 in arm 2's favour;
    - at least 4 of 5 cycles agree in sign;
    - the pooled median ΔNSE is ≥ −0.02;
    - the pooled median of the paired change in |PBIAS| on below-Q98 hours is ≤ +5 pp.
  - All other outcomes use the wording fixed in the spec. No outcome adopts arm 2 by itself.
- **Compute implied:** about 170 L4 GPU-h for the baseline plus about 510 for arm 2, so about 680 GPU-h in total (20 runs), before WY2026 scoring. Authorizing the launch is a separate decision.

**Why.**
- The flood-aware pick and arm 2 were agreed at the 2026-11-11 meeting. Both had to be fixed before any score existed, so the rule cannot follow the results.
- Reusing the qualified Q98 package keeps continuity with the RD1 P17-P19 diagnostics and avoids writing parallel metric math.
- The user departed from Claude's recommendations in two places: the budget flag escalates at 2/5 rather than 3/5, and λ = 0.5 was added to {2, 8}. Reasons were not stated.

**Rejected alternatives.**
- Flood pick on high-flow NSE: its yardstick is noisy when a year has few storms.
- A flood pick with an NSE guard.
- Flood threshold taken from the training years.
- Eligibility at 50 hours only, or at 100 hours.
- Tie rule with a tolerance.
- Weighting by mean flow, a power law, or a step function.
- A cap at 10×, or no cap.
- λ ∈ {2, 8}, or one fixed λ.
- Piloting λ on one cycle.
- ΔNSE tolerance of −0.01 or −0.05.
- PBIAS tolerance of 2 or 10 pp.
- A cross-arm observation tolerance (the provisional RD1 envelope): with identical data and arithmetic, any difference is a fault, not noise.
- A < 50%-eligible cycle decided by the user after scoring.

**Not changed.**
- Split contract, sealing, inputs, scaler, sequence length, the 12-epoch budget, and seed (A only).
- Event metrics and peak-timing alignment stay deferred.
- WY2026, California and the spatial holdout stay sealed.
- Which checkpoints go to WY2026 is a later decision, made before WY2026 is opened.

**Review.**
- Gate 1: a fresh-context Claude reviewer (2026-11-15) returned "sound with changes" and found no leakage.
- The fixes were applied:
  - plug-in at both call sites, with std gating and train-only constants;
  - the scorer date seam;
  - no-admitted-hours ineligibility;
  - bootstrap and λ-tie details;
  - curves on the checkpoint year only;
  - wording alignment.
- The user answered the open questions A-G on 2026-11-16.
- A second review via ChatGPT was skipped by user decision.
- Packet: `.scratch_local/wy_rotation_metric_spec_v001/review_packet_gate1/`.

Status: the spec is frozen. Implementing the arm-2 loss and the per-basin scorer seam needs its own code review (gate 4). No rotation run has been launched; the launch still needs the user's go-ahead.

## 2026-11-15 — Rotation checkpoint evaluation: explained-missing basin rule — record only

**Decision (user, 2026-11-15).**
- **Evaluation population per cycle.** Each cycle's checkpoint-year evaluation covers the development basins (2,307) that have at least one admissible checkpoint-year sample under the Flash-NH filter. NH's tester skips any other basin.
  - A missing basin is accepted only when an independent count, read through the sealed reader from the checkpoint-year windows only, finds 0 issue times with a finite target inside the window (issue and issue + lead both inside it).
  - The missing set must be the same in every epoch. Any extra basin fails.
  - The full missing list and the counts are recorded in each cycle's score-blind evidence.
- **Why.** Canary job 46731318 failed only on the old check, which required exactly 2,307 basin keys: 18 basins had no checkpoint-year (WY2022) sample. That check was there to catch NH's `validate_n_random_basins` truncation, and it still does, because an unexplained missing basin fails.
- **Accepted cost.** The evaluated population differs between cycles. Any comparison across cycles, or with pooled metrics, must state the per-cycle population. The independent count is stricter than the filter (it ignores forcing-gap history), so a basin that loses every sample only to forcing gaps fails the run rather than being accepted. **Kept on purpose (user, 2026-11-16):** such a basin keeps failing the run, and gets its own decision only if it actually occurs.

**Review.** A fresh-context Claude reviewer (round 2 of the run-plumbing packet, `.scratch_local/review_packets/20261115_wy_rotation_run_plumbing/`) returned "ready with fixes". Fixes 1, 3 and 4 were applied. Fix 2 (a CPU check before any GPU rerun) is the re-verify job 46748201. Finding 5 (the target name comes from a default) was not changed, because a mismatch already fails.

Status: committed as 80a8d99 (51 tests pass locally) and pushed. CPU re-verify of the canary run dir (job 46748201, 2026-11-16) passed: 2,289 basins evaluated in both epochs; the same 18 missing basins, each with 0 admissible checkpoint-year targets. Evidence: `.scratch_local/wy_rotation_runs_v001/canary_evidence/`.

## 2026-11-15 — Loader sealing for split contract v001: review fixes and scope decisions — record only

**Decision (user, 2026-11-15).**
- **Review fixes.** The six fixes from the independent loader-sealing review (F1-F6) are applied:
  - The raw-space scorer accepts a contract run only under `dataset: flashnh`, and only with matching train and scored-period sealing receipts.
  - A run with sealing receipts but a missing or contract-free `config.yml` is refused.
  - Under a contract, only the approved package inputs (`package_assembly.DYNAMIC_INPUTS`) are read unsealed. Extra features passed to the dataset are refused.
  - The frozen contract checksum is pinned outside the generator code.
  - Receipt counts are kept for training only.
  - At evaluation, a receipt is written only beside a matching training receipt and never into a missing folder. A moved run is then refused at scoring rather than scored without a receipt.
- **Common-support sample lists.** `flashnh_common_support_file` is refused under a split contract. The fixed sample lists were built under the pre-rotation split and reflect which hours had observations in years that are now sealed.
- **Basin area in figures.** The hydrograph-figure tool (`src/baseline/hydrograph_rendering.py`) now derives a rotation run's basin area only from that run's training windows, as the scorer does. Area is constant in time, so this does not change any number. It only keeps sealed hours from being read.
  - The tool refuses a results pickle whose run folder it cannot locate (`<run>/validation/model_epochNNN/validation_results.p` with the run's `config.yml`), because it could not tell whether the run is a rotation run. This holds whether the pickle or the run folder is passed, is checked before the pickle is opened, and applies to all runs, including pre-rotation ones; a copied pickle must be used from its run folder.
  - Accepted side effect (user, 2026-11-15): old evidence pickles copied out of their run folders are refused; to redraw them, use the original run folder or copy the run's `config.yml` alongside in the run layout.
  - Rule, recorded here only (no code guard yet): the other tools that read the whole file for the area (`rd1_c4_f_hydrograph_runner`, `devpop_common120_audit_evaluator`, `common_support_audit`, `fixed_support_contract_v2`, `scripts/aggregate_stage1_seed_checkpoint_report.py`) must not be run on rotation runs until they are locked the same way. Each gets that lock when it is first needed for rotation runs.
- **Wrong dataset stopped at launch.** A config that sets the split-contract keys under a dataset other than `flashnh` is refused when the config is loaded (NH's config-key check, after Flash-NH registration), so it cannot train unsealed. For continue-training and finetune, which lay a partial config over the base run's config, the combined config is checked. Not active under NH `dev_mode`. The scorer's refusal stays as a second line.
- **Data package.** Rotation runs use the current package. The WY2026-refetched package is not used for the development rotation.
- **Review route.** The fix round gets a fresh-context Claude review of the fix diff only, and the two guards above a further narrow fresh review (its fixes applied). A ChatGPT review is skipped by user decision.

Status: loader-sealing review gate passed (fresh review, fix-round review and a narrow review of the two guards, all "pass with fixes", fixes applied; packet `.scratch_local/review_packets/20261112_loader_sealing_v001/`). Committed with the user's approval on 2026-11-15; not pushed. Rotation runs may now be prepared under this sealing. The spatial holdout, California and WY2026 stay sealed, and job 45625077's test outputs stay unopened.

## 2026-11-12 — Rotation split contract v001 FROZEN (gate 2 passed) — record only

**Decision (user, 2026-11-12).**
- Contract `flashnh_wy_rotation_split_v001` is frozen. It is generated deterministically by `src/baseline/wy_rotation_split.py` (`build_split_contract()`); checksum `125b071b261fcc8a0bbb50254dc3babf9ad0eb2cb3b15e804910ff66d7422983`. It encodes the rotation table, 6 h lead and water-year bounds of 2026-11-11, plus convention A and single-year target blanking (entry below).
- Basin population: the 2,307 development basins in `config/stage1_baseline_splits_v001/development_train.txt`, pinned by the portable membership hash (sorted unique ids, LF) `397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f`.
- Observation upper bound 2025-09-30 23:00 UTC: no observation later than this is readable in any cycle or period, judged by observation time (row time + lead for lead-shifted targets). The loader-sealing increment enforces it. **No rotation run (training or evaluation) starts before that increment is implemented and reviewed.**
- Gate 2 review: an independent fresh-context Claude reviewer returned "pass with fixes" (5 findings: portable basin hash, strict verifier, WY2026 lead-tail exposure, overclaiming test, verify-first basin check). All were fixed, and a narrow re-check by the same reviewer confirmed them. A second review via ChatGPT was skipped by user decision.
- With gate 2 passed, calendar 2025 is no longer sealed for the development rotation. WY2026 remains the protected test year, and job 45625077's test outputs stay unopened.

## 2026-11-12 — Rotation split: boundary-hour convention and single-year target blanking — record only

**Decision (user, 2026-11-12).**
- **Boundary hours (convention A).** A sample is admitted only when its issue hour and its target hour (issue + lead) both lie in one slice of the period. Contiguous training water years form one slice. Each slice therefore loses its first `lead` target hours: 6 h for every checkpoint and assessment period, and 0-12 h per training set. No hour-precise admission setting is added. The per-cycle losses are recorded in the split contract.
- **Single-year training.** The training-target blanking from the leak fix (3dad779) also applies when training has a single slice. Lead-shifted targets past the slice end never enter the training data, the target scaler or the per-basin std. The code already behaves this way; this records it as intended.

Status: the split contract `flashnh_wy_rotation_split_v001` (`src/baseline/wy_rotation_split.py`) stays PROPOSED until the gate 2 review.

## 2026-11-11 — Water-year rotation ADOPTED; protection boundary revised (WY2026 = protected test year); magnitude-weighted loss arm agreed in principle — record only

**Decision (user, 2026-11-11; discussed with the supervisor at the 2026-11-11 meeting).** This enacts the rotation PROPOSED on 2026-10-22.
- **Rotation.** The Stage-1 baseline (P19, 120 h) is trained and assessed over five cycles on WY2021-WY2025 (Oct 1-Sep 30). Each cycle uses three training years, one checkpoint-choice year and one assessment year, and each year is assessed once:

  | Cycle | Train | Checkpoint | Assess |
  |---|---|---|---|
  | 1 | 2023, 2024, 2025 | 2022 | 2021 |
  | 2 | 2021, 2024, 2025 | 2023 | 2022 |
  | 3 | 2021, 2022, 2025 | 2024 | 2023 |
  | 4 | 2021, 2022, 2023 | 2025 | 2024 |
  | 5 | 2022, 2023, 2024 | 2021 | 2025 |

- **Protection boundary revised.** Jan-Sep 2025 joins development as part of WY2025. WY2026 (2025-10-01 to 2026-09-30) becomes the protected temporal test year. It is never used to choose a model; each rotation model (and each later arm) is scored on it once. The spatial holdout and California stay sealed exactly as before.
- **Checkpoint choice** uses all 2,307 development basins on the cycle's checkpoint year (not the 400-basin screening subset).
- **Flood-aware checkpoint choice for every arm, from the start.** Besides the median-NSE checkpoint, each run also reports the checkpoint chosen by a flood metric (for example NSE on hours above the observed Q98) on the same checkpoint year. The exact flood metric is fixed in the metric specification below.
- **Training budget unchanged** for the 120 h baseline: 12 epochs × up to 50k updates, comparable with the search. Any cycle whose chosen epoch is 11 or 12 is flagged; the cap is revisited for longer windows or a new loss.
- **WY2026 data** (USGS discharge, MRMS QPE, RTMA temperature for the months not yet held) is downloaded and packaged in parallel with the rotation.
- **Second arm: magnitude-weighted loss.** Each hour's error is weighted by its observed flow, normalised per basin, with a tunable strength. It runs in the same rotation and is judged with the same metric set as the baseline. The supervisor agreed it is worth trying. Its weight formula, strength values, metric set and checkpoint rule are written down and approved before any rotation score is seen. It is not launched before then.

**Gates before use.**
1. Leak fix: multi-period training must not take target hours from an excluded year.
2. Frozen split contract (exact UTC bounds per year, warm-up handling, basin population) with an independent review (`docs/agent_handoff_rules.md` §3.2). Until it passes, calendar 2025 is still treated as sealed.

Evidence and design: `.scratch_local/wy_rotation_preflight_20261022/PREFLIGHT_MEMO.md` (gitignored); meeting brief `journal/meetings/2026-11-11.md`.

No training, inference, Slurm job, protected-data read or code change accompanied this entry.

## 2026-10-22 — Stop HPO and sequence-length exploration; P19 at 120 h is the working Stage-1 baseline; Common-336 length evidence recorded with its disclosed deviation; water-year rotation design PROPOSED — record only

**Decision (user).** Stage 1 moves on from HPO. Sequence-length exploration stops. The historical P19 configuration at 120 h is the working Stage-1 baseline.
- It is not a final promotion. 120 h is not claimed optimal.
- On 2024 development data, L240 and L336 improved NSE over L120. Neither is settled as optimal for floods: flood context separates L120 from the longer windows but not L240 from L336, and L336's selected epochs sit at or near the 12-epoch limit.
- The decision was made after the 2026-10-21 full-development comparison and is recorded here on 2026-10-22.

**Evidence this rests on.** All of it is development-2024 evidence under the observation cutoff 2024-12-31 23:00 UTC. It is not a final-year, sealed-period or spatial test.

| Step | Jobs / code | Outcome | Evidence (gitignored, checksummed) |
|---|---|---|---|
| 15-run screen (L72-L336 × seeds A/B/C, 400 screening basins) | code `6d1efc6` + `e8b9278` | 15/15 qualified; 212.58 GPU-h; mean within-seed Δ median NSE vs L120: L72 −0.052, L168 +0.022, L240 +0.067, L336 +0.105 | `.scratch_local/seqlen_common336_qual_20261017/` |
| Full-development support build | `46436645`, code `6264d2e` | PASSED: 2,307 basins, 18,325,647 hours | `.scratch_local/c336_full_dev_support_v002/` |
| GPU canary + close-out | `46442993` FAILED (runner defect, descriptive check); `46446690` completed R1-R9 | Technical canary complete; R9 rests on size/mtime for 16 files | `.scratch_local/c336_gpu_canary_v001*/` |
| Nine-checkpoint comparison, 2,307 basins | `46484743`, `46484750`; extra diagnostic `46487286` | All nine passed every prescribed gate. Pooled median paired ΔNSE: L120→L240 +0.060, L240→L336 +0.018, L120→L336 +0.079 | `.scratch_local/c336_full_dev_comparison_v001/DECISION_MEMO.md` |

**Disclosed deviation in the nine-checkpoint comparison.**
1. An extra cross-run check, stricter than the prescribed gates, required bit-identical observed series. It **failed**: the L240 runs' stored target scale differs by 1.3e-7 relative (float32 rounding), giving observation differences up to 2.5e-4 m³/s.
2. The rule declared before the diagnostic, |ΔNSE| ≤ 1e-6 in every basin, also **failed** (37-39 basins per L240 run, all with near-zero observed variance).
3. A post-hoc robustness check (re-scoring against common observations) changed 0 better/worse classifications and no pooled median to 5 decimals. It is reported as a post-hoc check, not a pre-registered pass.

Lesson: any cross-run observation-identity check needs a declared tolerance, or should score against package observations.

**Water-year rotation — PROPOSED, NOT ENACTED.**
- Proposal: five retrospective cycles over WY2021-WY2025 (Oct 1-Sep 30), each with three training years, one checkpoint-choice year and one assessment year; each year assessed once. Some training years fall after the year assessed; the user accepts this.
- The five models would later each be scored on protected WY2026. Those are five scores of model variation on one test year, not five test years. WY2026 is never used to choose a model.
- Stage-2 models should eventually use the same temporal protocol and comparable support.
- Gates before any use: data feasibility, a frozen split contract, and a recorded, reviewed revision of the protection boundary. Until then calendar 2025, the spatial holdout and California stay sealed exactly as before. Historical HPO results keep their actual periods (training through 2023-12-31, development 2024).
- Feasibility preflight (gitignored): `.scratch_local/wy_rotation_preflight_20261022/PREFLIGHT_MEMO.md`.

No training, inference, Slurm job, protected-data read or code change accompanied this entry.

## 2026-10-13 — RD1 P1-P24 / R1-R12 development-screening evidence stage CLOSED: independent closure audit (34/34 checks), errata to the checksummed dashboard-v2 / Session A narrative, tracked evidence index, reconciliation of the 2026-10-07/08 entries — documentation + recompute only

**Scope.** This entry closes the evidence stage covering 36 trials (P1-P24 Bayesian, R1-R12 random-control) × the same 400 Common-120 screening basins = 14,400 rows. Conditions: Seed A `967139`, `mf12x50000`, development-validation-2024 only.
- It covers Session A, the P17/P18/P19 recovery (`.scratch_local/rd1_p17p19_recovery_eval_20261008T071622Z/`, v3 manifest sha256 `d3ccfe5d…19e2`).
- It covers Session B, dashboard v2 (`.scratch_local/rd1_candidate_dashboard_v2_20261008T093605Z/`, `09_manifest.json` sha256 `230d8a46…ac9aa`).
- No training, inference, Slurm job, W&B contact, sealed-scope access or new scientific analysis took place. Moriah contact was login-node `stat`/`sha256sum`/`scp` only.

**(1) Independent audit.**
- `scripts/rd1_p1p24_stage_closure_recompute.py` was written for this closure and does not import the dashboard builders. It recomputed the following from the long table, and **all 34 checks pass**:
  - population identity: 36 labels × 400 identical basins, all finite, objective = median NSE
  - the upstream per-basin hashes
  - P17/P18/P19 against the v3 outputs: epochs 4/5/7, 400/400 basins, 400 Q98 diagnostics, exact objective agreement
  - medians, win credit, exclusion sensitivities, joint improvement vs P9, Pareto fronts and shared-failure counts
- Every dashboard **table** value checked was reproduced.
- Moriah retention, checked 2026-10-13: all 12 retained P17/P18/P19 best-epoch originals (config, model, optimizer, `validation_results.p`) and their 12 repo-root source files match by sha256. The four authoritative v2_q98fix outputs also match.

**(2) Decisive audited numbers.** These are development-screening descriptions, not a selection rule.
- **P18 sensitivity.** P18 has the top median NSE (0.454178). Its NSE rank is 1 (all 400 basins), **2** (excluding the 28 all-negative basins; P2 is first) and **10** (excluding the 131 any-negative basins; P16 is first).
- **P18 win credit.** P18's win credit is the lowest of P18/P9/P15/P19/P22/P23 on NSE/KGE/Q98 only. P22 is lower on |vb| and |pk|. Its rank among the 36 trials is 21/20/26/21/13.
- **P19 vs P9 win credit.** P19's win credit is below P9's on all five metrics:

  | Metric | P19 | P9 |
  |---|---:|---:|
  | NSE | 4.0% | 8.25% |
  | KGE | 5.25% | 7.25% |
  | Q98 | 6.5% | 9.25% |
  | \|vb\| | 6.75% | 7.5% |
  | \|pk\| | 3.5% | 7.75% |

- **P19 joint improvement vs P9:** 138/132/111 of 400 basins on Q98/|vb|/|pk|.
- **New Pareto points from P13-P24 (excluding P18):** 4 on the NSE-vs-Q98 front (P14/P21/P22/P23) and 5 distinct candidates across the three fronts (adding P15 on |vb|). P9 is displaced on the |pk| front and P11 on the Q98 front. No R trial is on any front.
- **Shared-failure sets:** 28/131/297 basins (29/129/297 with 33 trials).

**(3) Errata, not silent edits.** Several narrative statements in the checksummed bundles are wrong or overstated. They are recorded as items E1-E19 in the tracked `docs/rd1_p1p24_r1r12_evidence_stage_closure.md` §7, and the bundles were left byte-unchanged. A pointer file was added beside the dashboard bundle (`.scratch_local/rd1_candidate_dashboard_v2_20261008T093605Z.ERRATUM_20261013.md`). The errata cover:
- the brief's Q1/Q2/Q3/Q6 claims about P18, P19 and R9, the win-share ranges and "3 genuinely new" frontier points
- the 07 writeup's "one basin moved each way"
- fig10's "weak-to-moderate" r = −0.056
- the recovery-mechanics wording and "to 1e-6"
- the 33-candidate-era change-log and addendum sections, which are historical
- the excl29/excl129 key labels
- the invalid-JSON retained-originals manifest

The 2026-10-08 entry below was corrected in place, with marked corrections. The 2026-10-07 entries received supersession notes, with their bodies unchanged.

**(4) Boundaries restated.**
- The only controlled Bayesian-vs-random comparison is P1-P12 vs R1-R12 (RD1-C1 design; configuration-level record at `.scratch_local/rd1_supervisor_meeting_c2/SUPERVISOR_BRIEF.md`). It is not extended here. P13-P24 have no random counterpart.
- Exclusion subsets are post-hoc sensitivities. All 400 basins remain the primary population.
- "|error at observed peak time|" is a magnitude error at a fixed timestamp, not a timing error.
- Results are single-seed screening evidence. Under SHARED-A5 they are not authoritative for ordering. There is no sealed-scope generalization.

**(5) Tracked by this closure.**
- the closure doc
- the recompute script
- byte-identical copies of the Session A runner/sbatch under `scripts/rd1_p17p19_recovery/` (sha256 `2f3896ed…4a41` / `59d72640…5ae7e`, matching the v3 record; provenance only — the as-run sbatch path is the project root)
- the 2026-10-07/08 entries of this log and `docs/FLASHNH_CURRENT_STATE.md`

The dashboard builder scripts stay in the bundle, retained by hash.

**Open user decisions, none started:**
- a flood-aware or multi-metric screening/selection criterion
- another 12-proposal Bayesian block vs a search-design decision first
- P18/P19 disposition
- seed replication / sequence-length / year-based CV
- the dataclass-default bug fix
- formal RD1-C4 closure

No winner, selection or promotion is made.

## 2026-10-08 — P17/P18/P19 basin-level recovery independently validated and imported into the v2 candidate dashboard (36-trial, 14,400-row population); scientific brief rewritten against all 6 user questions; P18's flood weakness and non-robust NSE-top-1 ranking confirmed; no winner selected — evidence/documentation only, no commit

**Scope.** Continuation of the RD1 candidate-comparison work above: Session A's claimed basin-level recovery of P17/P18/P19 (reported as resolving the "checkpoint existence unresolved" / "circumstantial evidence only" status of the 2026-10-07 entries below) was independently re-verified, then imported into the existing `.scratch_local/rd1_candidate_dashboard_v2_20261008T093605Z/` bundle, which was fully rebuilt and re-reviewed. No training, no new Slurm job, no NH inference, no W&B/registry mutation, no sealed-scope access, no P25+ activity, and no commit/push occurred. All work stayed inside that bundle plus this doc pair.

**(1) Independent validation of Session A's recovery (performed before any import).** Re-derived P17/P18/P19's per-basin JSON source files were hash-checked and their recomputed scalar `official_objective` cross-matched (exactly, abs. diff 0.0 — *[corrected 2026-10-13 closure audit: was "to 1e-6", the builder's assertion tolerance only]*) against the pre-existing `P13_P24_OBJECTIVE_TIER` historical registry values: P17 `0.421067260193458`, P18 `0.4541781146131809`, P19 `0.4364637928204671` — all three agree exactly. 400/400-basin coverage confirmed for each of the three (no partial population). **Recovery mechanics, confirmed non-destructive** *[corrected 2026-10-13 closure audit — the original wording here ("the fix was to a wrong-root path bug and a Q98-argument bug in the evaluation runner"; "the per-basin metric values recorded by the original trials are unchanged by the fix … before the wrong-root bug silently produced no basin-level output") misdescribed the mechanics]*:
- **What failed before.** The earlier P17/P18/P19 investigation searched the nested project `.scratch_local` instead of the Flash-NH repo-root `.scratch_local`. That was a search-path error in the investigation, not an evaluation-runner bug. The original best-epoch artifacts were never lost.
- **How the evaluation was done.** Session A evaluated those **original, intact** artifacts with a **new** standalone runner that directly composes qualified primitives, because no `execution_provenance.json` receipt exists for continuation-chain trials. There was no retraining and no new training compute.
- **The new runner's own bug.** Its first run (job `46339847`) passed the trial's own observed series as `obs_m3s` and gave 0/400 Q98 diagnostics. This was fixed (`facts.canonical_obs_m3s`) in the authoritative job `46340136`.
- **Per-basin values are new.** No per-basin values existed for these three trials before. They were computed fresh from the original `validation_results.p`. Evidence tier for all three upgraded from `C+L` (circumstantial + accepted historical limitation) to `S` (directly supported).

**(2) Full 36-trial rebuild.** The candidate-comparison dashboard/tables/figures (`rd1_candidate_dashboard_v2_20261008T093605Z/`) were regenerated from the expanded population: P1-P24 + R1-R12 = 36 trials × 400 basins = **14,400 trial-basin rows**, confirmed by direct count (was 33 × 400 = 13,200). All 15 figures, all derived-stats tables, the exclusion-sensitivity analysis, the basin-difficulty diagnostic write-up, and the SHA-256 manifest were rebuilt from this population; natural P1-P24/R1-R12 ordering preserved throughout; figures visually re-inspected against their captions at ordinary viewing size (fig01/fig09/fig12/fig15 specifically checked, all consistent). Shared-failure category counts shifted: all-candidates-negative-NSE **29→28**, any-candidate-negative-NSE **129→131**, universal-peak-underprediction unchanged at **297** — both directional shifts are logically required (adding candidates can only shrink the "all fail" set and can only grow the "any fail" set), not a contradiction. Maximum same-basin joint-improvement counts vs P9 are unchanged from the 33-candidate population (P24 164/400 on Q98-RMSE, P24 140/400 on volume bias, P15 134/400 on |error at observed peak time|) — none of the three recovered trials surpasses these.

**(3) Scientific reassessment (brief fully rewritten, `08_scientific_decision_brief_v2_PROVISIONAL.md`), answering the six posed questions:**

- **Q1 (P18 flood usefulness).** No. P18 (global scalar objective leader, 0.454178) is worse than P9/P15/P19/P23 on all three flood metrics checked (median Q98-normalized RMSE 0.998 vs 0.947-0.979; median |volume bias| 0.421 vs 0.391-0.413; median |error at observed peak time| 0.611 vs 0.595-0.600 — a magnitude error at the observed-peak timestamp, not a timing error), has the lowest win-credit share of the six compared candidates (P18/P9/P15/P19/P22/P23) on NSE, KGE and Q98-RMSE (2.25/2.0/1.5%), but not on |volume bias| or |error at observed peak time|, where P22 is lower (1.5% and 1.25% vs P18's 2.0% and 3.0%); P9's shares are 7.25-9.25% *[corrected 2026-10-13 closure audit: was "lowest … on every one of 5 main metrics (1.5-3.0% vs P9's 7.5-9.25%)"]*. Its NSE-top-1 ranking is **not robust**: top-1 becomes P2 under the exclude-28-all-negative-NSE-basin sensitivity subset (P18 rank 2) and P16 under the stricter exclude-131-any-negative-NSE subset (P18 rank 10). *[2026-10-13: the brief's further Q1 statements are corrected in closure errata E2-E3. P18 is not "absent from the top-5 under either exclusion". R9 beats P18 on Q98-RMSE only, not on all three flood metrics.]*
- **Q2 (P19 breadth).** P19's KGE strength (top-1, stable across both sensitivity subsets) corresponds to meaningful but partial breadth: joint (same-basin) improvement vs P9 of 138/400 (Q98-RMSE), 132/400 (volume bias), 111/400 (error at observed peak time) — real but at most about a third of basins each (27.75-34.5%) — and comes with the lowest NSE of the six compared candidates (0.4365). *[2026-10-13 closure audit: P19's win-credit share is below P9's on all five metrics. Among P13-P24 its joint-improvement counts rank 11th (Q98), 4th (|vb|) and 9th (|pk|). Under excl-28 it is top-2 on only 2 of 4 non-NSE metrics. The brief's contrary Q2 statements are closure errata E4-E6.]*
- **Q3 (did P13-P24 add anything beyond P1-P12).** The continuation search added genuine new non-dominated frontier points (the NSE-vs-Q98 frontier grew from {P9,P11} to {P9,P14,P18,P21,P22,P23}, 4 new non-P18 points: P14/P21/P22/P23. *[2026-10-13 closure audit: the "4" holds for the Q98 front only. The NSE-vs-|vb| front also gained P15 (and P18). The NSE-vs-|pk| front became {P18,P21}, displacing P9. That gives 5 distinct new non-P18 candidates across the three fronts. P24 is on no front, and no R trial is on any front. The brief's Q6 "3 genuinely new" is wrong (erratum E8).]*) but no qualitative/substantial gain — and P18's own frontier membership is flagged explicitly as a **methodological artifact**: the single highest-NSE point is mechanically guaranteed to appear on every NSE-vs-flood-metric Pareto front regardless of how poor its flood metric is, so frontier membership alone must not be read as evidence of a good tradeoff.
- **Q4 (shared difficulties).** 28/131/297-basin shared-failure categories (see (2) above) are essentially unchanged in character by the recovery. Among the 28 hardest ("all-candidates-negative-NSE") basins, no candidate is non-negative by definition. *[corrected 2026-10-13 closure audit: the original sentence "no recovered candidate rescues any of the 28 hardest" was tautological. In fact P19 did rescue one of the former 29 (`08276300`), which is why that set shrank. Two basins joined the any-negative set: `05416900` via P18 and `05593900` via P17.]* area and record length do not cleanly separate these sets from the rest of the population (median area actually higher inside both failure sets); within the 28-set, cross-candidate NSE dispersion remains very high (std 2.97 vs population 0.069), i.e. failure severity still strongly depends on candidate choice even where every candidate fails.
- **Q5 (sensitivity of the apparent leader).** NSE top-1 is the **least robust** selection metric under post-hoc basin-subset sensitivity (P18→P2→P16, not adopted as an exclusion, shown only as a robustness check); KGE top-1 (P19) and |volume bias| top-1 (P15) are fully stable across primary/excl-28/excl-131; Q98-RMSE and |error at observed peak time| are each partially stable.
- **Q6 (another 12-run Bayesian block vs a prior screening-design decision).** Framed both ways without resolving it: evidence favoring pausing includes P18's fragile/non-representative scalar leadership and the small, non-qualitative frontier gain from P13-P24; evidence favoring continuing includes P19's genuinely robust (if partial) multi-metric breadth and the unresolved shared-failure diagnostics suggesting more data could still help distinguish candidate-dependent from basin-dependent difficulty. No recommendation is adopted by this entry; this is the user's decision per CLAUDE.md §2.

**(4) Methodological constraints followed, consistent with prior entries' standards:** both magnitude and breadth of differences shown (win-credit shares AND joint-improvement counts, not medians alone); no winner selected from median-NSE/win-count/two-metric-frontier alone; the closed P1-12-vs-R1-12 controlled-comparison boundary was **not reopened or recomputed** (R9 referenced only as context, consistent with RD1-C2's "machinery milestone only, no scientific verdict" status); no sealed-scope generalization or promotion claim made ("what this cannot establish" retained explicitly in the brief).

**Not done in this entry.** No training. No NH inference. No new Slurm job. No W&B/controller/registry contact. No sealed-scope access. No model/hyperparameter promotion or winner selection. No reopening of the P1-12/R1-12 boundary. No P25+ launch or search-policy change. No commit, push, or tracked-file modification beyond this additive entry and the matching entry in `docs/FLASHNH_CURRENT_STATE.md`. Full detail, all 15 figures, tables, exclusion-sensitivity analysis, correction addendum §7, basin-difficulty write-up, change log, and SHA-256 manifest: `.scratch_local/rd1_candidate_dashboard_v2_20261008T093605Z/` (gitignored, project-local; `dashboard_v2.html` is the integrated entry point). *[2026-10-13: the bundle's tables and figures were independently reproduced. Its narrative files, including the brief, the 07 writeup, the fig10 caption, addendum §7 and the change-log 33-candidate sections, are authoritative only as corrected by `docs/rd1_p1p24_r1r12_evidence_stage_closure.md` §7. This entry is committed as part of that closure.]*

## 2026-10-07 — Post-P24 consolidated nine-trial scientific assessment (P13-P24 vs P9); correction addendum to the two entries below; P17/P18/P19 disposition reclassified to "existence unresolved"; no further Bayesian search recommended without a flood-aware screen or P18 resolution — evidence/documentation only, no commit

*[Superseded in part (2026-10-08 / 2026-10-13): item (3)'s "checkpoint existence unresolved" status for P17/P18/P19 is historical. The originals were found intact at the Flash-NH repo-root `.scratch_local` and basin-level evaluated, as described in the 2026-10-08 entry above and in `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`. The body below is unchanged.]*

**Scope.** Bounded, read-only, local-only post-P24 assessment consolidating the nine confirmed basin-level-evidenced continuation trials (P13, P14, P15, P16, P20, P21, P22, P23, P24) against P9 (prior Bayesian leader). No new Slurm job, W&B contact, NH inference, training, or sealed-scope access occurred. No P25+ activity, no commit/push. All new artifacts under `.scratch_local/rd1_p13p24_post_assessment_20261007T184147Z/` (gitignored, project-local); full reproducibility manifest with SHA-256 checksums at `03_reproducibility_manifest.md` in that bundle.

**(1) Correction to the 2026-10-07 "P9/P21/P22 paired basin-level scientific comparison" entry below.** Two statements in that entry are corrected (addendum only; the entry itself is left unmodified as the historical record):

- The claim that P9 has "the best scalar objective among the three originally-evaluated trials" (P9/P21/P22) is **wrong**. Independently reproduced scalar `official_objective`: P22=0.453207 (highest), P21=0.443769, P9=0.443063 (**lowest** of the three). The underlying basin-level hydrograph observation (P9 the worst overpredictor at basin `14199704`) remains accurate; only the scalar-rank characterization was backwards. Corrected framing: P9 is the worst overpredictor at that basin **despite having the lowest**, not highest, scalar objective of the three — still a scalar-vs-event-level disagreement, direction reversed.
- The claim "No scalar-vs-paired-median sign disagreement found for any pair" (same entry, item (3)) is **wrong for all three pairs it covers** (P16 vs P9, P21 vs P9, P21 vs P16): in each, the trial with the higher scalar `official_objective` has a *lower* (worse) median-paired-basin NSE than its comparison partner. Extending the check to all nine P13-P24 trials vs P9 finds this is the common case, not the exception: **7 of 9** trials show scalar-vs-paired-median sign disagreement (only P14 and P22 agree). This is explained, not treated as a defect: `median(A) − median(B)` (marginal-median difference, discards basin identity) and `median(A − B)` (paired-median difference, preserves basin identity) are different statistics of the same joint distribution and are not required to agree in sign, because the median is not a linear operator and marginal distributions can be reshaped asymmetrically by a few outlier basins (e.g. P23's mean paired NSE diff is −8.57 vs its median paired diff of +0.0022). Practical implication: **a scalar objective comparison alone cannot characterize how broadly one trial improves over another at the basin level** — the paired/basin-level table is required for that question. Full detail and per-trial sign table: `01_correction_addendum.md` in the bundle above.

**(2) Consolidated nine-trial vs P9 comparison.** Built from the already-evidenced basin-level CSVs (`rd1_p9_p21_p22_scientific_comparison_20261007T165507Z` for P9/P16; `rd1_p13p24_hydrological_review_20261007T144327Z/job_output_8trial` for P13/P14/P15/P20/P21/P22/P23/P24), reusing the qualified merge/comparison pattern from `compare_p9_p16_p21_p22.py` (no parallel scientific math). Headline findings:

- Scalar-objective improvement over P9 across the nine trials is small: best is P22 at +0.010144 (0.453207 vs 0.443063); several trials (P13, P15, P16, P20, P23, P24) are *below* P9's scalar objective.
- The best-scalar trial (P22) does **not** broadly improve flood-relevant behavior: it is majority-worse than P9 on median Q98-normalized-RMSE, median |observed-peak-magnitude error|, and median |relative volume bias| simultaneously. No trial among the nine is simultaneously better than P9 on a majority of basins across NSE, KGE, Q98-RMSE, and |peak error| at once except P15 and P24 — and neither of those is the scalar-best trial.
  *[Clarification (2026-10-14). The P15/P24 statement above refers to separate, metric-wise majority counts. Those counts do not establish a same-basin joint majority.*
  *Per the closure audit (`docs/rd1_p1p24_r1r12_evidence_stage_closure.md` §5), no candidate improved over P9 on both NSE and a flood metric in more than half of the 400 basins. The largest joint counts are 164/400 for Q98 error (P24), 140/400 for |volume bias| (P24) and 134/400 for |error at observed peak time| (P15). The original text is unchanged.]*
- NSE-vs-KGE-vs-flood-metric consistency is weak: basin-level "better" counts vs P9 differ materially across metrics for every one of the nine trials (same pattern already documented for the P9/P16/P21/P22 subset in the entry below, now confirmed to generalize to all nine).
- Recurring hydrograph error pattern (from the six already-frozen overlay figures, reused verbatim, no new event/basin selection): systematic peak-magnitude underprediction at larger-peak basins, one basin with opposite-direction candidate errors, and a false-alarm/over-response pattern at one low-flow basin — unchanged from the prior entry's visual findings, now read as consistent with the scalar/flood-metric disconnect found numerically above.

Full nine-trial comparison table, per-trial statistics, and three explanatory figures (objective trajectory with running-best and missing-coverage markers; paired per-basin-change distributions vs P9; objective-vs-high-flow-error tradeoff scatter) are in the bundle (`00_scientific_assessment_report.md`, `figures/`, `tables/`). Figures were visually inspected after rendering per the dataviz skill's mandatory check; two label-placement defects found on first render (a divider-caption collision in the trajectory figure, a title/subtitle overlap in the distribution figure) were fixed and the figures re-rendered clean.

**(3) P17/P18/P19 disposition.** No new directory search or remote query performed this session; disposition is built from the already-collected forensic timeline in `rd1_p13p24_evidence_completion_20261007/04_section2_p13_p19_timeline_reconstruction.md`. All three reclassified from the prior entry's "confirmed unrecoverable within bounded scope" to the more precise **"checkpoint existence unresolved"**: none is demonstrably unavailable (no positive deletion evidence), none is confirmed to survive (no direct completion/provenance artifact for any of the three). P18 (registry objective 0.454178, the global scalar-best across all 24 trials) is the only one with enough scalar margin to matter; its evidence is circumstantial timing-correlation only (one `COMPLETED` 3h25m Slurm job, no direct identity confirmation). P17/P19 are both below P9's objective and do not change any conclusion above even if later confirmed. A narrowly-scoped, five-step regeneration proposal for P18 is outlined (identity check via job stdout/stderr, bounded checkpoint search on existing canonical paths, validation-only re-inference through the same qualified path used for P16's recovery, documentation if not found, explicit-authorization-required resourcing) — **outlined only, not executed, not authorized by this entry.** Full detail: `02_missing_trial_disposition.md` in the bundle.

**(4) Recommendation on further Bayesian search.** Scalar-objective gains from P13-P24 over P9 are small (max +0.010144) and do not reliably translate into flood-relevant improvement — the best-scalar candidate is majority-worse than P9 on every flood metric checked. Further pure-NSE-objective Bayesian search is judged of **limited incremental value** without either (a) a flood-aware screening criterion added to the search/promotion rule, or (b) resolving whether P18 (the global scalar-best, unconfirmed) actually exists and reproduces. This is a recommendation only — it does not authorize a change to the search objective, does not launch P25+, and does not promote or select any model. Per task scope, this recommendation is not implemented in this entry.

**Not done in this entry.** No training. No NH inference. No new Slurm job. No W&B/controller/registry contact. No sealed-scope access. No further P17/P18/P19 directory/filesystem search. No new event/basin selection (all figures/tables built from already-qualified evidence or reused verbatim). No model/hyperparameter promotion. No P25+ launch or search-policy change. No commit, push, or tracked-file modification beyond this additive entry and the matching entry in `docs/FLASHNH_CURRENT_STATE.md`.

## 2026-10-07 — P9/P21/P22 paired basin-level scientific comparison, P16 bounded recovery (receipt-confirmed, basin-level-evaluated, hydrograph-rendered), P17/P18/P19 confirmed unrecoverable within bounded scope, six frozen-basin hydrograph overlays produced — evidence/documentation only, no commit

*[Superseded in part (2026-10-08 / 2026-10-13): the "P17 not recoverable" and "P18, P19 confirmed absent" statements in item (1) are historical. This session's search used the wrong `.scratch_local` root; see `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`. The other two corrections to this entry are already recorded in the Post-P24 entry above. The body below is unchanged.]*

**Scope.** Continuation of the frozen `bayesian_continuation_36` roster review, using the completed P1-12/R1-12 packet plus the newly-available P13-P24 continuation results. Two things were in scope: (a) a bounded, single-attempt recovery of the four missing continuation trials P16/P17/P18/P19, and (b) a paired basin-level scientific comparison (not a scalar-only comparison) led by P9 (prior Bayesian leader), P21, P22, and P16 if recovered. No training, no new inference beyond narrowly-scoped recovered-trial evaluation, no sealed-scope access, no W&B/registry mutation, no P25+ activity, no commit/push. All new artifacts under `.scratch_local/rd1_p9_p21_p22_scientific_comparison_20261007T165507Z/` on both local and Moriah checkouts.

**(1) Bounded recovery outcome.** **P16: fully recovered.** Located its `execution_provenance.json` receipt on Moriah (`production_proposal016_dabd2ca_20260922T180402Z/.../attempt001/execution_provenance.json`, sha256 `62c65d9fc6ef1507e98b6cb9185d128c605507bf9b5020ded112e18c28da3c0d`) with all 12 epochs of `validation_results.p` present under the canonical production tree; the receipt's `wandb_run_id` (`wc5hvgwr`) exactly matches the task's independently-specified P16 target run_id, an independent confirmation of trial identity. Authenticated via `_authenticate_one_trial` (`src/baseline/rd1_c4_trial_authentication.py`, unmodified) and basin-level-evaluated (400/400 basins) in a standalone untracked script (`evaluate_p16_1trial.py`, Moriah job `46331662`, `COMPLETED`, `ExitCode=0:0`, ~574s). Recomputed `official_objective=0.4351436366120288` (best_epoch 4) matches the receipt exactly, and independently matches `median(nse)` recomputed directly from the basin-level CSV — triple cross-check (receipt / registry-style readout / basin-level recomputation) all agree. **P17: not recoverable within bounded scope** — only an incomplete launch-stage lineage exists (no `completion/` directory, no validation pickle); not investigated further per the bounded-attempt limit (no filesystem-wide scan, no operational-history reconstruction). **P18, P19: confirmed absent** under every naming convention searched this session and the prior session — genuinely unrecoverable within the bounded-attempt scope.

**(2) Hydrograph overlay figures (6 basins, 4 candidates: P9/P16/P21/P22).** A standalone script (`render_p9_p21_p22_p16_hydrographs.py`, Moriah job `46331668`, `COMPLETED`, `ExitCode=0:0`, ~35s compute) authenticated all four trials directly via `_authenticate_one_trial` and rendered same-panel overlays at the SIX basins/windows already frozen by the prior RD1-C4-F hydrograph supplement run (`rd1_c4_f_hydrograph_legendfix_46185914_evidence/selection_table.csv`), reusing `render_basin_incumbent_panel` and all supporting primitives unmodified, with NO new event/window selection: the reproduced `peak_windows_by_basin` (all six, 72.0h unclipped) and `support_contract_sha256` (`cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`) match the prior frozen manifest exactly. Visual findings from the six panels: (i) at the largest-peak basin (`06600100`, observed peak ≈1161 m³/s), all four candidates severely underpredict peak magnitude (≈300 m³/s) regardless of scalar-objective ranking — a systematic flood-magnitude underprediction pattern, also seen at `01464000` (observed ≈62 m³/s vs. all four ≈34-41 m³/s); (ii) at `02303205` the four candidates diverge in error *direction*, not just magnitude (P21/P22 overpredict the peak, P9/P16 underpredict it); (iii) at `03151400` (performance-stratified "high"), P9 visually tracks the observed peak more closely than P16/P21/P22, consistent with P9's basin-level peak-magnitude-error advantage found in (3) below; (iv) at `12086500` (performance-stratified "low"), observed discharge stays essentially flat through the window while all four candidates rise substantially — a false-alarm/over-response pattern; (v) at the tiny headwater basin `14199704` (2 km², observed peak ≈0.27 m³/s), all four candidates overpredict, with P9 the worst overpredictor (≈0.59 m³/s) despite having the best scalar objective among the three originally-evaluated trials — a scalar-vs-event-level disagreement.

**(3) Paired basin-level comparison (400 basins, `compare_p9_p16_p21_p22.py`).** Scalar `official_objective` (registry-reported, all four cross-checked as `median(nse)` recomputed from basin-level CSVs, exact match in every case): P9=0.443063 (best_epoch 11), P16=0.435144 (best_epoch 4), P21=0.443769 (best_epoch 6), P22=0.453207 (best_epoch 6). Reconciliation of the task-specified independently-checked example reproduced **exactly**: P22 vs P21 better in 212/400 basins on NSE, 187/400 on KGE, 185/400 on Q98-normalized-RMSE, 154/400 on absolute observed-peak-magnitude error (all counts = basins where P22 is better). Full pairwise basin-level better-counts (count = basins where the second-named trial is better; `peak_magnitude_abs_error` lower-is-better):

| Pair | NSE | KGE | Q98-norm-RMSE | |peak-mag error| |
|---|---|---|---|---|
| P9 vs P16 | 214/400 | 187/400 | 176/400 | 153/400 |
| P9 vs P21 | 199/400 | 172/400 | 187/400 | 182/400 |
| P9 vs P22 | 208/400 | 172/400 | 166/400 | 147/400 |
| P16 vs P21 | 178/400 | 206/400 | 199/400 | 215/400 |
| P16 vs P22 | 204/400 | 198/400 | 194/400 | 179/400 |
| P21 vs P22 | 212/400 | 187/400 | 185/400 | 154/400 |

No scalar-vs-paired-median sign disagreement found for any pair: every `median_paired_diff` sign is consistent with the pair's scalar `official_objective` ordering. KGE-vs-NSE divergence is present in most pairs (the better-count on KGE regularly differs materially from NSE, e.g. P9 vs P21: 199/400 NSE vs 172/400 KGE), consistent with the already-established finding that scalar NSE aggregate ranking does not imply basin-level dominance on other metrics. Combined paired-basin table saved to `paired_basin_table_p9_p16_p21_p22.csv` (reusable for downstream figures; supersedes the 3-candidate `paired_basin_table_p9_p21_p22.csv`, which is kept unmodified as the original reconciliation record).

**Reused unmodified:** `_authenticate_one_trial`, `render_basin_incumbent_panel`, `extract_basin_candidate_series`, `candidate_labels_from_manifest`, `select_observed_peak_window`, `_derive_canonical_q98_facts_from_package`, `write_rd1_c4_results` — no parallel scientific math introduced. **Not touched:** `rd1_continuation_trial_authentication.py` / `rd1_continuation_results_runner.py` (the dataclass mutable-default bug documented in the entry below remains unfixed/uncommitted, per explicit scope exclusion of that repair from this task).

**Not done in this entry.** No training. No NH inference beyond the narrowly-scoped P16 400-basin evaluation. No sealed-scope access. No W&B/controller/registry mutation. No further P17/P18/P19 recovery attempt beyond the one bounded pass. No new event/basin selection for figures (all six reused verbatim from the prior frozen manifest). No reopening or reinterpretation of the closed P1-12-vs-R1-12 two-arm comparison. No commit, push, or tracked-file modification.

## 2026-10-07 — RD1 P13-P24 basin-level evidence extended to 8 of 12 continuation trials (Moriah job `46331427`); arithmetic correction to the P1-12/P13-24 scalar readout; new unfixed dataclass-default bug found in two tracked files — evidence/documentation only, no commit, no new scientific comparison

*[Superseded in part (2026-10-13): orders 16-19 later received basin-level evidence (P16 in the entry above; P17-P19 on 2026-10-08). The dataclass-default bug in (3) was re-checked on 2026-10-13: it is still present at both locations, still unfixed, and still pending user authorization.]*

**Scope.** Continuation of the frozen `bayesian_continuation_36` roster (P1-P24 Bayesian + R1-R12 random) scientific review. This entry documents three things produced this session: (1) a basin-level hydrological evidence extension for 8 of the 12 P13-P24 continuation trials; (2) a corrected arithmetic readout for the P1-12 vs P13-24 within-arm scalar comparison; (3) a previously-unknown bug finding in two tracked source files, surfaced but deliberately **not fixed or committed**. No training, no NH inference, no W&B/controller mutation, no sealed-scope access, no registry edit, no P25+ activity, and no commit/push occurred.

**(1) Basin-level evidence extension (orders 13, 14, 15, 20, 21, 22, 23, 24).** The formal continuation entry points (`authenticate_continuation_roster`, `_validate_continuation_batch_shape`, `_validate_production_batch_shape` in `src/baseline/rd1_continuation_trial_authentication.py` / `rd1_continuation_results_runner.py`) hard-require exactly 12 continuation trials with no partial-acceptance path, but only 8 of the 12 P13-P24 trials have locally retrievable validation predictions (orders 16, 17, 18, 19 do not — this was already known and is unchanged by this entry). A standalone, untracked evaluation script (`evaluate_p13p24_8trials.py`, run from `.scratch_local/rd1_p13p24_hydrological_review_20261007T144327Z/job/`) reused every qualified consumer function unchanged (`_authenticate_one_trial`, `_derive_canonical_q98_facts_from_package`, `write_rd1_c4_results`) and bypassed only the unsatisfiable exact-count roster-shape gate, authenticating and evaluating exactly the 8 available trials against the frozen Common-120/raw-space/`mf12x50000`/Seed A contract. Moriah job `46331427`: `COMPLETED`, `ExitCode=0:0`, `Elapsed≈00:40:xx` (2-hour limit; a first attempt, job `46331269`, hit `TIMEOUT` at the original 30-minute limit — diagnosed via added step-timestamp logging as benign per-trial I/O cost, ~5-6 min/trial reading validation pickles across the Common-120 population, not a defect; the wall-clock limit was extended to 2 hours as an in-scope Slurm-resource retry per CLAUDE.md §9, no other change). Output bundle (basin-level NSE/KGE/Q98/provenance, 400-basin fixed support × 8 trials = 3,200 cells, 100% finite coverage, `provenance_audit_summary`: `n_cells_with_exceedance=56`, report-only envelope) transferred and hash-verified identically on Moriah and locally into `.scratch_local/rd1_p13p24_hydrological_review_20261007T144327Z/job_output_8trial/` (`basin_distribution_summary.csv`, `canonical_q98_facts.csv`, `continuation_8trial_identity.json`, `manifest.json`, `per_basin_metrics.csv`, `provenance_audit.csv`, `q98_diagnostics.csv`, `review_identity.json`). **Cross-validation:** the basin-level `official_objective` recovered for all 8 trials matches the already-qualified registry scalar readout exactly (orders 13/14/15/20/21/22/23/24 → 0.436284/0.442700/0.438641/0.435543/0.443769/0.453207/0.438252/0.427024), corroborating both the new evaluation path and the prior registry values. Orders 16, 17, 18, 19 remain basin-level-absent (scalar/registry-qualified only, no local basin-level evidence anywhere) — this narrows but does not close the previously-documented gap.

**(2) Arithmetic correction to `02_scientific_readout.md`'s "Size, distribution, and concentration of progress" table** (in `.scratch_local/rd1_p13p24_scientific_review_checkpoint_20261007T131024Z/`). Recomputing directly from that same document's own displayed 24-value table (`statistics.mean`/`median`/`pstdev`, full precision) found the published P1-12 mean (0.420018) is a genuine arithmetic error; correct value is **0.416423**. Smaller discrepancies also found in the published P13-24 mean (0.438069 → correct **0.438523**) and population stdev (0.009153 → correct **0.009001**), and the derived mean shift (+0.018051 → correct **+0.022099**). Median, min, max, and the P13-24 population stdev's order-of-magnitude narrative conclusion are unaffected. **The two existing figures (`fig1_objective_by_order.png`, `fig2_block_comparison.png`) are unaffected and need no regeneration** — `figures/make_figures.py` computes its statistics programmatically from its own correct full-precision source dictionaries, not from the document's prose numbers; only the prose/table in `02_scientific_readout.md` was wrong. A standalone correction addendum is recorded in the new working directory (`.scratch_local/rd1_p13p24_hydrological_review_20261007T144327Z/`) per the existing same-day convention of leaving prior bundles unmodified. This correction is a within-Bayesian-arm (P1-24) statistic only; it does not touch, reproduce, or reopen the separate frozen P1-12-vs-R1-12 comparison, and no new cross-arm (Bayesian-vs-random) statistic was computed or is implied anywhere in this entry — R1-12's own values remain in the already-closed RD1-C1 lineage and are out of scope here.

**(3) New, previously-undiscovered bug — found, documented, deliberately left unfixed and uncommitted.** Both `src/baseline/rd1_continuation_trial_authentication.py` (~line 194) and `src/baseline/rd1_continuation_results_runner.py` (~line 134) declare a dataclass field as `initial_slice_identity: "MappingProxyType" = MappingProxyType({})`. Under Python 3.11's `dataclasses` module (the canonical Moriah interpreter), this raises `ValueError: mutable default <class 'mappingproxy'> for field initial_slice_identity is not allowed: use default_factory`, because `MappingProxyType.__hash__ is None`. This blocks the formal continuation entry points from being imported at all on the canonical Moriah Python 3.11 environment — independent of the roster-count-gate limitation in (1) above, and independent of the orders-16-19 evidence gap. The correct fix is `field(default_factory=lambda: MappingProxyType({}))` in both locations (plus `from dataclasses import field` in each file's import line); this was implemented and locally test-verified in-session, then **deliberately reverted via `git checkout --` to the original committed state** before this entry, because applying/committing a tracked-file fix was not requested and would also have defeated the standalone evaluation job's own dirty-tree safety gate. Both files are confirmed clean/unmodified against HEAD as of this entry (`git status --porcelain=v1 -uno` empty). Item (1) above worked around this bug only inside an untracked, standalone script by inlining one needed helper function (`_require_complete_continuation_population`) verbatim, touching no tracked file. **This fix is not applied and requires explicit user authorization before any commit.**

**Not done in this entry.** No training. No NH inference. No sealed-scope access. No W&B/controller/registry mutation. No basin-level evidence produced for orders 16, 17, 18, 19 (still absent). No R1-12 value recomputation or cross-arm statistical comparison. No hydrograph/event-level figure production. No P25+ activity. No commit, push, or tracked-file modification (the dataclass-bug fix described in (3) was reverted, not applied). No `docs/stage1_v2_12plus12_review_design_v001.md` (RD1-C1) change.

## 2026-09-17 — RD1-C4-F hydrograph legend-clipping repair + performance-stratified selection family PRODUCED (Moriah job `46185914`) — C4-F evidence-rendering repair/expansion only; no classifier/winner/promotion/tolerance decision; does not close RD1-C4

**[DESCRIPTIVE HYDROGRAPH RENDERING REPAIR + REPRESENTATIVE-EXAMPLE EXPANSION — C4-F EVIDENCE-RENDERING ONLY; NOT TRAINING/INFERENCE/RESCORING/OBJECTIVE-ALTERING; NOT W&B/CONTROLLER CONTACT; NOT SEALED-SCOPE CONSUMPTION; NOT A NEW EVALUATION PRODUCT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR TOLERANCE DECISION; NOT A C4/C5/C6 CLOSURE]** This entry supersedes the intermediate legend-clipping evidence from job `46185815` (below, historical only, do not cite as final).

**Legend-clipping defect found and fixed (self-diagnosed via mandatory visual review).** Direct inspection of all 6 figures from job `46185815` (the prior arm-difference-family repair plus the first performance-stratified render) found the fig-level legend clipped at both the left and right canvas edges for long candidate labels. Root cause: `fig.tight_layout()` only reserves layout space for `Axes` objects, not for a `fig.legend()` (figure-level) artist, and `render_multi_candidate_basin_panel`'s `fig.savefig(out_path, dpi=130)` call passed no `bbox_inches` argument — so a legend wider than the fixed 10in figsize was silently truncated at save time rather than included. Fix in `src/baseline/hydrograph_rendering.py`: (1) legend column cap lowered from `ncol=4` to `ncol=min(max(len(labels),1),3)`, since realistic labels (e.g. `random_control_proposal009 (random_control@9, random_control@12)`) do not fit 4 side-by-side columns; (2) `bbox_inches="tight"` added to the `fig.savefig(...)` call, which makes matplotlib compute the true rendered extent of every artist including the legend and expand the saved canvas accordingly, independent of label length. A new regression test, `test_render_multi_candidate_basin_panel_saves_with_tight_bbox_so_wide_legend_is_not_clipped`, was added to `tests/test_hydrograph_rendering.py`, asserting `bbox_inches="tight"` is passed to `Figure.savefig` via a monkeypatched spy, using realistic long production-style legend labels and 6 candidates. Full `tests/test_hydrograph_rendering.py` suite: 76/76 passed; `tests/test_rd1_c4_f_hydrograph_runner.py`: 6/6 passed. Committed at `4431027c2ac77cd1e97454bfd235a96e06f5cdbc` (2 files changed: `src/baseline/hydrograph_rendering.py`, `tests/test_hydrograph_rendering.py`; verified via `git status --porcelain`/`git diff --stat` that no other tracked file was touched), pushed to `origin/master` (`c114316..4431027`), and fast-forwarded into the isolated Moriah clone `flash-nh-rd1c4-d1` (`c114316` → `4431027`, confirmed via `HEAD_AFTER_PULL`).

**Rerun (Moriah job `46185914`).** Same 5 real, hash-verified inputs as job `46185815` (trial roster sha256 `01569743a7fe69f180f2ca4a2be2f518e45ed70b2b2822642894b8e22cc52e4e`; fixed-support contract sha256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`; package root `stage1_scientific_package_v002`; selection manifest sha256 `abc80b5e307898f7b3c0b4398f3ed272b46389e054259cfa7c5cda38deb827b2`; configuration-level table sha256 `054b5e7d7ab337877fccddb9ebd600b21a47345c6cb7321d50e953fdde601884`; performance metrics sha256 `277d0998c9921ec7d18b6441aef25a7a9ec1fd2d3e2ad07499c6a9ef0f086e18`), fresh output `rd1_c4_f_hydrograph_legendfix_20260917T125816Z`. `sacct -j 46185914`: `COMPLETED`, `ExitCode=0:0`, `Elapsed=00:00:57`, `MaxRSS=553016K`. In-job commit gate confirmed `ACTUAL_COMMIT == EXPECTED_COMMIT == 4431027c2ac77cd1e97454bfd235a96e06f5cdbc`; all 5 input hashes matched exactly; `{"n_figures": 6}` reported.

**Two additive, non-overlapping selection families now rendered.** Arm-difference family (percentile of per-basin `bayesian_median_nse − random_control_median_nse`, from job `46185509`'s frozen rule): p10=`06600100` (−0.0556), p50=`01464000` (0.0127), p90=`02303205` (0.0818). New performance-stratified family (percentile of per-basin median NSE across all 24 authenticated configurations combined, both arms together): low/p10=`12086500` (−0.1551), typical/p50=`14199704` (0.4057), high/p90=`03151400` (0.6495). All 6 basins are distinct — zero overlap observed between the two families in this real 400-basin population; no deduplication was triggered. Both families reuse the same deterministic machinery: 72-hour observed-peak-centered window (earliest-tie rule, confirmed `actual_window_hours=72.0`, unclipped both sides for all 6 basins), the same 6 unique best-so-far incumbent trials across `{bayesian, random_control} x proposal_order {1,3,6,9,12}`, shared per-basin axis scale across candidates, and the same MRMS QPE precipitation panel (`mrms_qpe_1h_mm`, mm h⁻¹) aligned to hydrograph timestamps.

**Evidence bundle (hash-verified, 0 mismatches).** Retrieved into `.scratch_local/rd1_c4_f_hydrograph_legendfix_46185914_evidence/` via `scp -O`: `manifest.json` (sha256 `2a73c369bf04e5b41e238579a23c2ce0ce7094d0b414dbb08ca463837dd441c7`), 6 figures (`hydrograph_arm_diff_p10_06600100.png` sha256 `304fe893740fe9028c3ea56ac57280345a657605f8484f31b25fe64474400029`; `hydrograph_arm_diff_p50_01464000.png` sha256 `8eaca4fa9ed093822b1430984ce837060f86b99594693ee5a305d40e5b485534`; `hydrograph_arm_diff_p90_02303205.png` sha256 `92f70ee44843b135ceac2a71751ac7762c21a76134bffed7dcdc27aca0db88b6`; `hydrograph_low_performance_12086500.png` sha256 `6512ca4a173b4dd113d28d936d6398aaa7c0ef64c249c78523b556b0bcaf5352`; `hydrograph_typical_performance_14199704.png` sha256 `de022ef27132b0dba7dab08ac7df76a1663d053a4085d0c492ae4341bebc72e4`; `hydrograph_high_performance_03151400.png` sha256 `e37a4688fe3951b5afb3c44bc9b3133c049baeec9559bf3794abc95d58ce306c`), job log, and `sacct` accounting. Every file's local SHA-256 matches the remote `sha256sum` output exactly. All 6 figures visually re-inspected via the Read tool per this task's mandatory pre-documentation review step: legend fully within canvas bounds on all 6 (no clipping), never overlapping plotted data, arm-aware color palettes consistent (bayesian in blue shades, random_control in orange/red shades), observed series the dominant neutral trace throughout, precipitation panel present and correctly labeled on all 6. A compact selection table (`selection_table.csv`, 6 rows: basin_id, family, label, percentile, value, peak time/value, window bounds, clipping flags, forcing source, figure path/hash) and an overview document (`selection_families_overview.md`, explaining both selection families, their independence, and the confirmed zero overlap) were built from the verified manifest.

**Descriptive observation (interpretation only, not a scientific decision).** Peak discharge magnitudes across the 6 example basins span roughly 3 orders of magnitude (`14199704` peak ≈0.27 m³/s to `06600100` peak ≈1161 m³/s), consistent with the fixed-support contract's known basin-scale heterogeneity; no candidate or search arm visually stands out as a systematic winner across the low/typical/high-performance examples. This is descriptive/interpretive only and is not a classifier, ranking, or promotion signal.

**Scope.** This entry records a rendering-defect repair and an additive representative-example expansion, both descriptive run-progress evidence only. No training, inference, rescoring, objective change, W&B/controller contact, or sealed-scope (SHARED-A5, temporal test, spatial holdout, California) access occurred. No classifier, winner, promotion, or tolerance decision was made. RD1-C4 is not closed by this entry, nor is C5/C6 started.

## 2026-09-17 — RD1-C4-F descriptive hydrograph supplement PRODUCED (Moriah job `46185509`, prior local basin-ID identifier-representation gate repaired first) — C4-F evidence-rendering only; no classifier/winner/promotion/tolerance decision; does not close RD1-C4

**[DESCRIPTIVE HYDROGRAPH SUPPLEMENT — C4-F EVIDENCE-RENDERING ONLY; NOT TRAINING/INFERENCE/RESCORING/OBJECTIVE-ALTERING; NOT W&B/CONTROLLER CONTACT; NOT SEALED-SCOPE CONSUMPTION; NOT A NEW EVALUATION PRODUCT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR TOLERANCE DECISION; NOT A C4/C5/C6 CLOSURE]** Before any hydrograph work, a mandatory local gate was completed and verified: a basin-ID identifier-representation defect (pandas default dtype inference silently stripping leading zeros from an untyped 8-digit USGS basin-ID column) was corrected as an identifier-representation/provenance repair only — no change to selected records, percentiles, metrics, or the frozen selection rule.

**Hydrograph extraction implemented.** New module `src/baseline/rd1_c4_f_hydrograph_runner.py` adds the production CLI entry point (`produce_rd1_c4_f_hydrograph_supplement`, `build_parser`, `main`) on top of the prior session's extraction/rendering wiring. It reuses, never re-implements, the qualified `evaluate_fixed_support_raw_space_metrics`/`derive_canonical_package_observed_series`/`qualify_package_identity`/`authenticate_trial_roster` paths, plus `build_incumbent_order_mapping`/`validate_selected_basins_canonical` from `stage1_rd1_c4_f_hydrograph_supplement.py`. For each canonically selected basin (p10=`06600100`, p50=`01464000`, p90=`02303205`, from the frozen `hydrograph_basin_selection_manifest.json` percentile-of-difference rule, ties broken lexicographically) it renders one same-panel, multi-candidate overlay figure via the reused `hydrograph_rendering.render_multi_candidate_basin_panel` primitive, using one frozen ±36h peak-centered window (clipped, not shifted, to series bounds) and one shared axis scale across candidates. Candidates are the 6 unique best-so-far incumbent trial IDs across `{bayesian, random_control} x proposal_order {1,3,6,9,12}`, resolved against the same real 24-trial roster and configuration-level table used for the RD1-C4-E formal run. New Slurm entry point `scripts/rd1_c4_f_hydrograph/rd1_c4_f_hydrograph.sbatch` (modeled on `scripts/rd1_c4_results/rd1_c4_results.sbatch`): refuses missing inputs, non-directory package root, sealed-scope path substrings, and a pre-existing non-empty output directory; echoes git state of both the isolated worktree clone and the canonical `flash-nh` clone to prove the canonical repo stays untouched.

**Legend/label rendering defect found and fixed (self-diagnosed via mandatory visual review, no user involvement).** The first successful run (Moriah job `46185466`, exit 0) produced 3 real figures, but `candidate_labels_from_manifest` used the full raw `trial_id` string (~150 characters) as legend text, causing every legend box and the panel title to overflow far outside the canvas bounds, clipped and unreadable — confirmed by direct visual inspection of all 3 PNGs via the Read tool, per this task's mandatory pre-documentation review step. Root cause fixed by adding `_short_trial_label`/`_short_order_key` helpers producing compact `arm_proposalNNN (arm@order, ...)` legend labels (e.g. `bayesian_proposal001 (bayesian@1)`); the full `trial_id` remains authoritative in `manifest.json`. `tests/test_rd1_c4_f_hydrograph_runner.py` updated to match (5/5 passing). Fix re-synced to the Moriah clone and hash-verified.

**Real inputs used (identity-confirmed, not guessed).** Same trial roster as RD1-C4-E (sha256 `01569743a7fe69f180f2ca4a2be2f518e45ed70b2b2822642894b8e22cc52e4e`), same fixed-support contract (sha256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`), same package root `stage1_scientific_package_v002`; real selection manifest (sha256 `abc80b5e307898f7b3c0b4398f3ed272b46389e054259cfa7c5cda38deb827b2`) and configuration-level table (sha256 `054b5e7d7ab337877fccddb9ebd600b21a47345c6cb7321d50e953fdde601884`) staged onto Moriah and hash-verified against their local sources at `.scratch_local/rd1_c4_f_review_packet_v001/tables/`.

**Fixed re-run (Moriah job `46185509`).** `COMPLETED`, `ExitCode=0:0`, `Elapsed=00:00:35`, fresh output `rd1_c4_f_hydrograph_20260917T120950Z`, canonical `flash-nh` clone confirmed untouched by the in-log git-state echo. `manifest.json`: `n_lookups=10`, `n_unique_trials=6`, full `incumbent_order_manifest`/`peak_windows_by_percentile`/`figures_by_percentile` populated; peak windows all `actual_window_hours=72.0`, unclipped both sides for all 3 basins.

**Evidence bundle (hash-verified).** Retrieved into `.scratch_local/rd1_c4_f_hydrograph_46185509_evidence/` via `scp -O`; every file's local SHA-256 matches the remote `sha256sum` and the manifest exactly (0 mismatches): `manifest.json`, `figures/hydrograph_p10_06600100.png`, `figures/hydrograph_p50_01464000.png`, `figures/hydrograph_p90_02303205.png`, plus the job log. All 3 figures visually re-inspected via the Read tool and confirmed legible (legend/title fully within canvas bounds; p90's legend box overlaps some trace lines near the peak but every label remains readable — not the prior off-canvas clipping defect).

**Descriptive observation (interpretation only, not a scientific decision).** In all 3 example basins, observed peak discharge substantially exceeds every one of the 6 candidates' reconstructed peaks during the frozen ±36h window, consistent with the previously documented shared high-flow/Q98 weakness across both search arms (see the RD1-C4-E `fig3_q98_diagnostics_by_arm.png` entry above). No candidate or search arm visually stands out as a systematic winner across these 3 examples; this is descriptive/interpretive only and is not a classifier, ranking, or promotion signal.

**Scope.** This entry records descriptive run-progress hydrograph evidence only. No training, inference, rescoring, objective change, W&B/controller contact, or sealed-scope (SHARED-A5, temporal test, spatial holdout, California) access occurred. No classifier, winner, promotion, or tolerance decision was made. RD1-C4 is not closed by this entry, nor is C5/C6 started.

## 2026-09-17 — RD1-C4-E provenance-envelope exceedance made report-only (not fatal) at `11e79faead3aaf3ab7abce8f07feeeece388ae32`; formal 24-trial results-production COMPLETED (Moriah job `46183269`) producing the frozen full-support NSE/KGE/Q98 evidence bundle — final audit policy, scientific classification, and C4 closure remain OPEN and unmade

**[FORMAL RESULTS BUNDLE PRODUCED — EVIDENCE-ONLY OPERATIONAL/MEASUREMENT RESULT; NOT A SCIENTIFIC CLASSIFIER, TOLERANCE, WINNER, PROMOTION, OR AUDIT-POLICY DECISION; NOT A C4 OR C5/C6 CLOSURE; NO SEALED-SCOPE, TRAINING, W&B, OR CONTROLLER CONTACT]** This entry reconciles the binding policy implied by the frozen RD1-C4-D1 evidence (above): the PROVISIONAL provenance-envelope exceedance found there (`PROVENANCE_RTOL`/`PROVENANCE_ATOL_M3S`, explicitly report-only per that entry) was, until now, still wired as a **fatal** check inside `_audit_admitted_observation_provenance()` in the formal `assemble_rd1_hydrological_review()` consumer — so the first attempt at the formal 24-trial results-production run (job `46178103`, prior HEAD `7925e00a27d07018f0e2de6bc52c42397788b596`) aborted after 1:51:26 wall clock with `HydrologicalConsumerError` at basin `06911000`, Bayesian proposal002 (5/8,436 elements exceeding, max abs diff `7.58034e-06 m^3/s`), confirmed by direct inspection of hash-verified `.scratch_local/rd1_c4_job46178103_evidence/` (stdout/log/`sacct`, `sacct -j 46178103` → `FAILED`, `ExitCode=3:0`).

**Reconciliation implemented.** `_audit_admitted_observation_provenance()` now returns a structured `ProvenanceAuditRecord` (`n_compared`, `n_exceeding`, `envelope_exceeded`, `max_abs_diff_m3s`, `worst_position`, `worst_package_value_m3s`, `worst_admitted_value_m3s`) instead of raising on an envelope exceedance; it still raises `HydrologicalConsumerError` (fail-closed, unchanged) on a timestamp/date-array mismatch or an observed-array shape mismatch — both remain genuine hard identity contradictions. `HydrologicalReviewResult` gained an immutable `provenance_audit_by_trial_id` field (one record per trial×basin cell, covering every compared cell, not only exceedances). `rd1_c4_results_runner.write_rd1_c4_results()` now serializes a flat `provenance_audit.csv` (one row per cell) plus an aggregate `provenance_audit_summary` block in `review_identity.json`, included in the output manifest. No change was made to the canonical package-derived Q98 facts, the official objective, or the NSE/KGE/Q98 computation paths; no new threshold, classifier, tolerance, or exclusion rule was added. Focused tests added/updated in `tests/test_stage1_v2_12plus12_hydrological_consumer.py` and `tests/test_rd1_c4_results_runner.py` prove: envelope exceedance is retained with exact diagnostic metadata without aborting formal assembly; timestamp and shape mismatches still fail closed; canonical Q98 facts are unaffected by an exceedance; the results writer serializes complete per-cell rows and correct aggregate totals in the manifest. Full focused suite: 85/85 passed. Committed at `11e79faead3aaf3ab7abce8f07feeeece388ae32` (4 files changed: the consumer, the results runner, and their two test modules only), pushed to `origin/master`, and pulled fast-forward into the isolated Moriah clone `flash-nh-rd1c4-d1` (`7925e00` → `11e79fa`, clean pre-pull state).

**Formal rerun (Moriah job `46183269`).** Same frozen 24-trial roster (`rd1_c4_d1_trial_roster_benchmark_only.json`, sha256 `01569743a7fe69f180f2ca4a2be2f518e45ed70b2b2822642894b8e22cc52e4e`), same fixed-support contract (`stage1_v2_common120_fixed_support_contract_v001.json`, sha256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`), and same qualified package root (`stage1_scientific_package_v002`) as job `46178103`, into a fresh output directory `results_11e79fa_20260917T074711Z`. `sacct -j 46183269`: `COMPLETED`, `ExitCode=0:0`, `Elapsed=02:01:55`, `MaxRSS=2,574,444K` — the envelope exceedance recurred (as expected, it is a real numerical fact) but no longer aborted the run.

**Evidence bundle (hash-verified).** Retrieved into `.scratch_local/rd1_c4_e_rerun_46183269_evidence/` via `scp -O`; every file's local SHA-256 matches both the bundle's own `manifest.json` and an independent remote `sha256sum` re-computation (0 mismatches): `per_basin_metrics.csv`, `q98_diagnostics.csv`, `basin_distribution_summary.csv`, `canonical_q98_facts.csv`, `provenance_audit.csv`, `review_identity.json`, plus the production log/stdout/stderr and `sacct` accounting. `review_identity.json`: `n_configurations=24` (`n_bayesian=12`, `n_random_control=12`), `n_basins=400`, full metric coverage (`n_finite=9,600/9,600`, `n_unavailable=0` for every one of `nse`/`kge`/`kge_r`/`kge_alpha`/`kge_beta`/`q98_normalized_rmse`/`relative_volume_bias`/`observed_peak_time_magnitude_error`/`high_flow_nse`/`high_flow_sample_count`). `provenance_audit_summary`: `n_cells=9,600`, `n_cells_with_exceedance=152`, `n_elements_compared=80,349,432`, `n_elements_exceeding=11,352` (`provisional_envelope_is_report_only: true`), `worst_cell` at basin `02137727` (max abs diff `1.18463e-04 m^3/s`) — the element/comparison totals match the frozen RD1-C4-D1 reduction (`46176640`) exactly, confirming consistency between the D1 diagnostic and this formal C4 run. By search arm: bayesian `79/4,800` cells exceeding (`4,767/40,174,716` elements, `0.0119%`), random_control `73/4,800` cells exceeding (`6,585/40,174,716` elements, `0.0164%`).

**Figures (evidence-backed, untracked, C4-scope only).** Generated from the hash-verified bundle into `.scratch_local/rd1_c4_e_rerun_46183269_evidence/figures/`: (1) `fig1_nse_ecdf_by_arm.png` — per-basin×trial NSE ECDF, bayesian vs. random_control (n=4,800 each); (2) `fig2_kge_ecdf_by_arm.png` — same for KGE; (3) `fig3_q98_diagnostics_by_arm.png` — ECDFs of `q98_normalized_rmse`, `relative_volume_bias`, `observed_peak_time_magnitude_error`, `high_flow_nse` by arm, with coverage noted in the title; (4) `fig4_provenance_envelope_diagnostic.png` — per-cell max-abs-diff ECDF (log scale) plus the aggregate exceedance table by arm, explicitly titled/labeled as PROVENANCE metadata, not skill failure, and marked not a pass/fail threshold. No classifier, winner, or C5/C6 content in any figure.

**Authority/provenance boundaries preserved, unchanged.** Canonical package-derived `qobs_m3s` remains the sole authority for Q98 facts; the validation-pickle-derived admitted series remains provenance/consistency evidence only; official objective/NSE/KGE computation paths were not touched. No sealed scope (SHARED-A5, temporal test, spatial holdout, California) was accessed. No training, inference, W&B, or controller contact occurred.

**Scope.** This entry records the reconciliation implementation and a complete, auditable formal-results-production run and its evidence. It sets no tolerance, makes no classifier/winner/promotion decision, and does not close RD1-C4. What remains open: the final scientific audit-policy decision on the provisional envelope, scientific interpretation of the per-arm NSE/KGE/Q98 distributions, and any subsequent RD1-C5/C6 work — all reserved to the user.

## 2026-09-16 — RD1-C4-D1 full 24-trial array + reduction COMPLETED at `a81873c751eb8f13d4209030882e146a57d80ac9` (Moriah array job `46176236`, reducer job `46176640`); evidence-only operational/measurement result — final audit policy, scientific classification, and C4 closure remain OPEN and unmade

**[FULL ARRAY + REDUCTION COMPLETED — EVIDENCE-ONLY OPERATIONAL/MEASUREMENT RESULT; NOT A SCIENTIFIC CLASSIFIER, TOLERANCE, WINNER, PROMOTION, OR AUDIT-POLICY DECISION; NOT A Q98/NSE/KGE PUBLICATION; NOT A C4 OR D1 CLOSURE; NO SEALED-SCOPE, TRAINING, W&B, OR CONTROLLER CONTACT]** Following the accepted disposable benchmark (below), the full 24-trial D1 array and its single reduction were run to completion, using the same authoritative inputs and identities already accepted for the benchmark. This entry records only that all 24 trials produced qualified receipts, the reducer published a complete 9,600-cell reduction with zero cell-level errors, and the resulting evidence was transferred and hash-verified. It draws no scientific conclusion, sets no tolerance, and selects no winner from the numbers it reports.

**Readiness (Phase A).** Isolated clone (`flash-nh-rd1c4-d1`) was found 2 commits behind `origin/master` (`8330c0d` vs `a81873c`) and was fast-forwarded with no conflicts; `bash -n` passed for all D1 launchers post-sync; the previously-landed atomic reduction-publish fix (commit `a81873c`, no `D1_OUT_DIR` in the array's `mkdir -p`) was confirmed present. The canonical clone (`flash-nh`) remained untouched throughout (only its pre-existing, unrelated untracked `wandb/` entry present). The full 24-trial roster (`rd1_c4_d1_trial_roster_benchmark_only.json`, despite its name — confirmed via `grep -c trial_id = 24` and `roster_generation_report.json`) was already proven to authenticate correctly by the accepted P2 benchmark, since `authenticate_trial_roster()` authenticates every roster entry on every invocation regardless of which single trial is resolved. Conclusion: the array/reducer path was already functionally safe; no repair commit was made for Phase A (per instruction not to patch merely for completeness).

**Array (Phase B).** `sbatch --array=0-23%4 scripts/rd1_c4_d1/rd1_c4_d1_array.sbatch`, job `46176236`, submitted from `flash-nh-rd1c4-d1` at HEAD `a81873c751eb8f13d4209030882e146a57d80ac9` (== `origin/master`), same `D1_TRIAL_LIST` (sha256 `01569743a7fe69f180f2ca4a2be2f518e45ed70b2b2822642894b8e22cc52e4e`), `D1_CONTRACT` (raw-file sha256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`), and `D1_PACKAGE_ROOT` (`stage1_scientific_package_v002`) as the accepted benchmark, into a fresh never-before-used store root `full_a81873c_20260916T144219Z/store`, resource request 1 CPU/8GB/4h per task with a `%4` concurrency cap (four one-CPU tasks matching the four-CPU operational envelope). All 24 tasks reached `COMPLETED`, `ExitCode=0:0` (`sacct -j 46176236`); receipt count on the filesystem (`find .../receipts -name '*.json' | wc -l`) reached exactly 24, tracked in lockstep with task completion (4 → 8 → 20 → 24) across the monitoring window. Zero task failures occurred; no retry pass was needed; only this one 0-23 array was ever submitted.

**Reduction (Phase C).** First submission, job `46176609`, FAILED after 2s (`ExitCode=2:0`): the ad hoc submission script exported `D1_TRIAL_LIST`/`D1_CONTRACT`/`D1_STORE_ROOT`/`D1_OUT_DIR` but omitted `D1_PACKAGE_ROOT`, which `rd1_c4_d1_require_inputs` requires even though the `reduce` CLI subcommand itself takes no `--package-root` argument. This was a launcher-plumbing/submission-script omission (not a repository code defect — no file under `src/` or `scripts/` was changed) and was corrected directly per the autonomous-recovery guidance for ordinary operational failures. Because the reducer refuses to run if `D1_OUT_DIR` already exists and had refused before creating it, the same fresh path (`full_a81873c_20260916T144219Z/reduction`) was reused for the corrected resubmission rather than choosing a new one. Second submission, job `46176640` (same clone, same HEAD, same store, `D1_PACKAGE_ROOT` added), COMPLETED in `00:01:36`, exit `0:0`, publishing the output directory atomically.

**Reduction result (from the reducer's own `summary.json`, hash-verified post-transfer).** `n_trials = 24`, `n_basins_per_trial = 400`, `n_cells = 9,600` (exact 24×400 cross-product), `coverage.fraction_cells_compared = 1.0`. `cell_status_counts`: **`ok = 9,600`**, and every other status (`support_mismatch`, `package_missing`, `package_checksum_mismatch`, `nonfinite_canonical`, `pickle_load_error`, `area_derivation_inconsistent`, `basin_missing_from_trial`, `other_error`) `= 0`. `search_arm_counts`: `bayesian = 4,800` cells, `random_control = 4,800` cells — exactly 12 trials per arm. Single `contract_identity` across all cells (`common120_raw_space_nse_v001`, `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`). `q98_consequences` aggregate over 9,600 records: `n_basins_with_changed_frozen_decision = n_basins_with_changed_membership = n_basins_with_changed_peak_timestamp = 0`. Package-vs-pickle provenance diagnostic (nonfatal per the frozen scope's own rules, not a validity ruling): `n_elements_compared = 80,349,432`, `n_elements_bitwise_equal = 704,584`, `n_elements_exceeding_provisional_envelope = 11,352` (`provisional_envelope_is_report_only: true`); 38,704 extreme-element rows recorded (152 `first_envelope_exceedance` / 152 `max_envelope_exceedance` among them, i.e. exceedances occurred in some but not all of the 9,600 cells). `final_rd1_c4_audit_policy: "unresolved"`; `scientific_classification: "not performed — this reduction reports measurements only and selects no threshold"` (both fields are the reducer's own, verbatim).

**Evidence integrity (Phase D).** The reducer's `manifest.csv` and `checksums.sha256` independently agree on 8 output files' sha256/size. All 10 reduction-output files (~20.2 MB total: `cell_status.csv`, `cells.parquet`, `checksums.sha256`, `extreme_elements.csv`, `manifest.csv`, `q98_consequences.csv`, `receipt_index.csv`, `reduction.log`, `summary.json`, `ulp_or_source_precision_histogram.csv`) were transferred via `scp -O` into `.scratch_local/rd1_c4_d1_full_46176236_reduce_46176640/`; the 8 manifest-listed files were re-hashed locally (`Get-FileHash -Algorithm SHA256`) against `manifest.csv` — **8/8 OK, 0 mismatches**. This is the complete compact reduced-output layer; no per-shard/per-element detail parquet (referenced by hash/size in `receipt_index.csv`'s `detail_sha256`/`detail_size_bytes` columns) was transferred, and it remains on Moriah only. A compact, evidence-only, non-interpretive results packet was written to `.scratch_local/rd1_c4_d1_full_46176236_reduce_46176640/EVIDENCE_PACKET.md`, separating operational facts from scientific interpretation and explicitly stating no classifier/winner/promotion decision was made.

**Authority/provenance boundaries preserved, unchanged.** Same as the accepted benchmark entry below: the validation pickle/evaluator remains authoritative for historical official-objective reproduction and frozen-support NSE/KGE; the package's own lead-shift-aligned `qobs_m3s` remains authoritative for canonical Q98 observations; package-vs-pickle differences remain nonfatal provenance diagnostics; identity/timestamp/dimension/support contradictions remain fail-closed. No sealed scope (SHARED-A5, temporal test, spatial holdout, California) was accessed. No training, inference, W&B, or controller contact occurred. No second full 0-23 array was submitted, and no existing valid receipt or output directory was ever overwritten.

**Scope.** This entry records a complete, auditable operational/measurement result for the full D1 array and its one reduction. It sets no tolerance, makes no classifier/winner/promotion decision, and does not close RD1-C4 or C4-D1. What remains open: the final scientific audit-policy decision on the provisional envelope, scientific interpretation of the package-vs-pickle diagnostic and Q98-consequence aggregates, and any subsequent RD1-C5/C6 work — all reserved to the user.

## 2026-09-16 — RD1-C4-D1 disposable single-trial benchmark ACCEPTED at `8330c0d8748e858bd6704c84e9dcefa9e3b65893` (Moriah job `46176003`); operational/resource/evidence result only — the 24-trial array, reducer, final audit policy, and C4 closure remain OPEN and unauthorized

**[DISPOSABLE BENCHMARK ACCEPTED — OPERATIONAL/RESOURCE/EVIDENCE RESULT ONLY; NOT A SCIENTIFIC CONCLUSION; NOT A Q98/NSE/KGE PUBLICATION; NOT ARRAY OR REDUCER AUTHORIZATION; NOT A C4 OR D1 CLOSURE; NO NEW COMPUTE, TRAINING, W&B, CONTROLLER, OR SEALED-SCOPE CONTACT; NO COMMIT OR PUSH BY THIS DOCS TASK]** Following the benchmark-gate qualification recorded below, one disposable, isolated, one-trial resource benchmark was run and accepted. This entry records only that a real single-trial run completed with authenticated identity, ran the full 400-basin observation-provenance path once, and produced usable operational/resource/evidence data. It draws no scientific conclusion from the diagnostic numbers it reports.

**Code/repair history.** `af7f92eb7d522ed5a1f6966fbdfbc10f262958e8` fixed Slurm spool-copy resolution used by the D1 launch path. `8330c0d8748e858bd6704c84e9dcefa9e3b65893` — the commit the accepted benchmark ran at — narrowly extends the D1 evaluation path to safely accept a real validation-result variable laid out as `('date', 'time_step')` when `time_step` is singleton, while package-canonical observations continue to require the strict one-dimensional layout. Neither change is general production hardening; each addresses the one specific defect named here.

**Accepted benchmark.** Moriah job `46176003`, partition `glacier`, node `glacier-17`, ran the exact authenticated P2 frozen-roster trial (`stage1_phase_b_sweep_v2_six_axis_common120_v001__bayesian__proposal002__sweep_v2_cfg_dd9f7b847381f637439d__mf12x50000__seedA967139__attempt001`). Job COMPLETED, exit `0:0`. Scheduler elapsed `00:10:22`; process-internal (`/usr/bin/time`) wall clock `10:07.38`. `sacct TotalCPU = 07:40.8` (User 367.14s + System 91.69s ≈ 07:38.8 per GNU time; ≈75% single-core utilization on the requested 1 CPU, per GNU time's own `Percent of CPU this job got: 75%`). `sacct MaxRSS = 605,700 KB`; GNU-time peak RSS ≈ 778 MB — both comfortably inside the 8 GB request. Cell-status outcome: `ok: 400`, every other status `0`. `detail_rows = 3,279,806`. `n_q98_records = 400` (one record per evaluated basin). Progress publication was ordered end to end (`task_start → source_qualification_complete → trial_load_complete → 16× basin_progress → detail_finalization_complete → shard_finalization_complete → receipt_finalization_complete → task_end(outcome="published")`) with no gap or reordering. The store (`p2_8330c0d_20260916T130938Z`) was freshly created for this run and reused no prior shard. All seven receipt-declared component hashes (`cells.jsonl`, `detail/detail_index.json`, `detail/elements.parquet`, `extremes.jsonl`, `human.log`, `q98_consequences.jsonl`, `trial_summary.json`) were independently reproduced via `sha256sum` on Moriah and matched the receipt exactly. The compact evidence transferred to `.scratch_local/rd1_c4_d1_benchmark_p2_46176003/` (receipt, progress log, trial summary, detail index, `cells.jsonl`, `human.log`, `extremes.jsonl`, `q98_consequences.jsonl`, stdout/stderr) was hash-verified locally against the transfer manifest with no mismatch. The `sacct TotalCPU`/`MaxRSS` figures above were independently re-queried postrun via `sacct -j 46176003` on Moriah and transferred as a hash-verified supplemental record at `.scratch_local/rd1_c4_d1_benchmark_p2_46176003/postrun_supplemental/postrun_supplemental_46176003.txt` (local SHA-256 `e3e2a9f0edca3669ec4c05a43eccd90752d733b899f93ef72a15c0f3c4f891bf`, matching the Moriah-side manifest exactly); the transferred `stdout.out` independently corroborates the same figures via GNU time's own User+System time and peak-RSS fields, cited above. The ~76 MB detailed `elements.parquet` remained on Moriah; its size (76,259,998 bytes), zstd-internal compression, and SHA-256 (`20ee32434223c5ec2c5ea6ab547c9508cd56d93a0bf716fefb82e447de8f6689`) are recorded rather than the file itself.

**Resource/evidence decision.** For this one successful P2 task, the provisional `1 CPU / 8 GB / 4-hour` request is retained as operationally appropriate — it left substantial memory headroom (≈7.4 GB unused of 8 GB) and wall-time headroom (≈3h50m unused of 4h). This does **not** set full-array concurrency or a final array resource policy; that sizing decision remains open and unmade. The receipt/component evidence layout (a per-component hash-and-size manifest embedded in the receipt, plus a separate ordered progress log) is operationally usable for this scale of evidence.

**Authority/provenance boundaries preserved, unchanged.** The validation pickle / formal evaluator remains authoritative for exact historical official-objective reproduction and for frozen-support NSE/KGE. The frozen package's own `qobs_m3s`, lead-shift-aligned to each basin's fixed-support contract timestamps, remains authoritative for canonical Q98 observations. Package-versus-pickle numerical differences remain nonfatal provenance diagnostics, not a scientific finding. Identity, timestamp, dimension, and support contradictions remain fail-closed. This benchmark's two distinct contract identities were recorded separately and are not compared for equality: the semantic support-contract checksum `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef` (as embedded in the receipt/roster identity) and the raw contract-file SHA-256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6` for the actual `--contract` path passed at job launch (`/sci/labs/efratmorin/omripo/Flash-NH/data/fixed_support_contracts/stage1_v2_common120_fixed_support_contract_v001.json`, per the transferred `stdout.out` command line), independently re-derived postrun via `sha256sum` on Moriah and included in the same hash-verified supplemental record cited above. The receipt's own `receipt.json` carries only the semantic checksum; the raw file hash is postrun supplemental evidence, not part of the original compact transfer.

**Roster-filename clarification (operational path only).** The accepted job used the actual versioned staged roster file, `rd1_c4_d1_trial_roster_benchmark_only.json`, under the already-approved versioned benchmark-input directory `benchmark_inputs/p2_af7f92e_20260916T113634Z/`. An earlier operator prompt referred to this file by the shorthand name `trial_list.json`. This is recorded only as a path clarification for future D1 operational work; it does not stage a new default runtime path, does not change any script, and does not authorize array use.

**Scope/state.** Exactly one accepted disposable benchmark exists (job `46176003`). Jobs `46175271` and `46175818` are not accepted benchmark evidence and yielded no scientific conclusion. RD1-C4 remains open. No 24-trial array and no reducer has run. No scientific classifier, tolerance, final NSE/KGE/Q98 publication, C5/C6 work, or sealed-scope access is authorized by this entry. Known full-array blockers remain open, including: atomic shard/reducer publication and integrity, durability/race handling, final ULP/storage correction, final Slurm hardening, the array-concurrency sizing decision, and the final scientific audit policy.

## 2026-09-16 — RD1-C4-D1 benchmark gate QUALIFIED for exactly one disposable, isolated benchmark trial; the benchmark itself has NOT run; the 24-trial array, reducer, and C4 closure remain OPEN and unauthorized

**[BENCHMARK-GATE QUALIFICATION ONLY — NOT A BENCHMARK RUN; NOT AN ARRAY OR REDUCER AUTHORIZATION; NOT A C4 OR D1 CLOSURE; NO SCIENTIFIC RESULT]** Correction Pass A's authoritative-input interfaces (execution-receipt-authenticated trial roster, path/hash-bound validation pickle via `AuthenticatedPeriodResults`, fixed-support-contract-qualified package, exact dimension/timestamp/lead-alignment enforcement, and source-binding/re-hash-on-read) were independently reviewed. The focused combined local suite covering trial authentication, package qualification, fixed-support contract, the formal hydrological consumer, the D1 diagnostic, the reducer fixture, and launch guards produced **379 passed**, with one pre-existing environment `RuntimeWarning` (`numpy.ndarray size changed, may indicate binary incompatibility`) — a known NumPy ABI warning, not a test failure.

**Dangling-symlink benchmark-store guard corrected and qualified.** The independent review identified that `_d1_benchmark_validate_store_root()` in `rd1_c4_d1_benchmark.sbatch` canonicalized `D1_BENCHMARK_STORE_ROOT` via `realpath -m` before checking existence, so a dangling symbolic link at that raw path would be silently canonicalized away rather than refused. A raw-path `[[ -e || -L ]]` check was added immediately before canonicalization, ahead of and independent from the existing post-canonicalization `[ -e "${resolved}" ]` check. After this correction, the local launch-guard suite produced **34 passed, 1 skipped** — the sole skip is the new behavioral dangling-symlink test, conditioned exactly on Windows `winerror` 1314 (`ERROR_PRIVILEGE_NOT_HELD`, i.e. this Windows development session lacking `SeCreateSymbolicLinkPrivilege`), with every other exception path re-raising rather than skipping.

**That one skipped test was qualified on real Linux.** Moriah Slurm job `46173923` (partition `glacier`, 1 CPU, 1 GB, 10-minute limit) ran, inside the documented Flash-NH Moriah conda environment: `bash -n scripts/rd1_c4_d1/rd1_c4_d1_benchmark.sbatch` (syntax passed) and, as the only pytest node selected, `test_benchmark_store_root_guard_refuses_a_dangling_symlink`, which produced `1 passed in 0.16s`. Job state `COMPLETED`, exit `0:0`, elapsed `00:00:20`. Transferred source files (`rd1_c4_d1_benchmark.sbatch`, `rd1_c4_d1_common.sh`, the test module) and the pulled-back evidence bundle (submitted Slurm script, stdout/stderr, `sacct` row) had local and remote SHA-256 hashes verified equal in both directions. No dangling-symlink target or other unexpected output was created by the guard function during that run.

**What this qualifies, precisely.** This clears the benchmark-store-isolation guard for exactly one disposable, operator-named, one-trial resource benchmark, run outside any Slurm array, writing only into a fresh operator-supplied path under the approved benchmark area (`${FLASHNH_BASE}/tmp/rd1_c4_d1/benchmarks`) that must never be reused, reduced, or promoted into the shared array/default store. **The benchmark itself has not been run** — no benchmark Slurm job has been submitted, no benchmark shard exists, and no resource measurement (elapsed time, MaxRSS) has been produced for a real trial. The full 24-trial array and the reducer remain unauthorized and unrun. Correction-B (atomic publication), receipt-reuse integrity, reducer-integrity, durability/fsync, ULP conventions, and final launch-hardening work remain open and unresolved. No final audit tolerance, no 24x400 conclusion, no scientific result, and no RD1-C4 closure exists. No full-repository test suite was run in this checkpoint; the 379-test figure and the 34/1-skip figure are the two focused suites actually run, and Moriah execution was scoped to exactly the one qualifying pytest node plus a syntax check.

## 2026-09-15 — RD1-C4 Correction Pass A authoritative-input interfaces locally implemented and synthetically tested; D1 and C4 remain OPEN; no benchmark authorized

**[CORRECTION PASS A LOCALLY IMPLEMENTED AND SYNTHETICALLY TESTED — D1 NOT RUN; C4 OPEN; NO SCIENTIFIC/METHODOLOGY CHANGE; NO PASS VERDICT; NO BENCHMARK AUTHORIZED; NO COMMIT OR PUSH]** The formal RD1-C4 Q98 evaluation target is corrected so that the frozen package NetCDF's own `qobs_m3s`, lead-shift-aligned to each basin's frozen fixed-support contract timestamps via the already-qualified algebraic identity (`qobs_mm_per_h_lead{L}[t] == discharge_m3s_to_runoff_mm_per_h(qobs_m3s[t+L], area_km2)`), is the canonical raw-space observed series for every trial and basin. Per-trial `validation_results.p` observations are retained as provenance/consistency-audit evidence only and never determine the formal metric target or any Q98 fact. The official NSE/KGE/Q98 mathematics, candidate population, predictions, checkpoints, fixed-support timestamps, package contents, trial-validity policy, and all training/run products are unchanged.

**Status: Correction-A input authentication is locally complete; the scientific work remains unresolved.** Execution receipts now authenticate the exact P1–P12/R1–R12 proposal roster; receipt-derived run directory, epoch, objective, proposal/configuration identity, campaign/domain/fidelity, evaluation scope and sealed-scope state are bound through to the validation pickle. The validation pickle is path/hash-bound through `AuthenticatedPeriodResults`; package manifest, checksum manifest, provenance, schema, layout, contract and every consumed basin file are qualified; array dimensions, coordinate identity, timestamps and the canonical lead shift fail closed. These are local interface results only. No RD1-C4 closure, audit policy, pass/fail threshold, numerical tolerance, automatic classifier, scientific result, commit, or push follows from them.

**Job 46168080 (Moriah, authorized rescore) FAILED — exit 1.** All 24 trial sources were built and every official objective reproduced exactly (P1-P12, R1-R12; evidence: `.scratch_local/rd1_c4_job46168080_recovery/rd1_c4_q98_repro_rescore_human.log`, `input_provenance_manifest.csv`). The run then terminated inside `_audit_admitted_observation_provenance` at basin `06911000`, trial `...bayesian__proposal002...` (P2), with max abs diff `7.58034e-06 m^3/s` against `rtol = 64 * float32 eps = 7.63e-06` and `atol = 1e-06 m^3/s`. The 24x400 rescore therefore does not exist; no scored product was produced.

**Targeted element-level diagnostic (job 46169186, basin 06911000 / P2).** Over 8,436 admitted elements the provisional reference envelope rejected 5 (fraction 5.93e-04). The artifact records `reported_max_abs_diff_element_is_itself_rejected = false` and `extreme_elements_all_same_element = false`: **the reported maximum absolute difference was not the failing element**, and the maximum-absolute, maximum-relative and maximum-float32-scale elements are three different elements. The uniform-scale test gives `k - 1 = 1.03e-08` (0.086 float32-eps units) with `residual_max_over_original_max = 1.071` — removing a single multiplicative offset does not reduce the discrepancy, so it is not explained by one uniform rescale, and it must not be described as a single rounding step. Evidence: `.scratch_local/rd1_c4_job46168080_recovery/targeted_06911000_p2/targeted_summary.json`, `targeted_elements.csv`, `targeted_completion_receipt.json`.

**The element that actually failed is a low-flow element, and the envelope failed it on `atol`, not on magnitude.** All five rejected elements carry the same package value `0.018972286954522133 m^3/s` (smallest and largest rejected package value are identical; earliest at index 7142, `2024-11-02T02:00:00`), with abs diff `1.2622488e-06` against a combined tolerance of `1.1447471e-06` (`atol = 1e-06` plus `rtol * |package| = 1.4475e-07`) -- an exceedance factor of `1.103`, and an ordered float32 distance of about 678 steps. The element carrying the `7.58034e-06` maximum absolute difference quoted in the failure message passed the same envelope comfortably, because at high flow `rtol * |package|` dominates. The stop was therefore produced by a fixed absolute floor applied at a value near 0.019 m^3/s, not by a large disagreement; that is a property of the provisional envelope's scale behaviour and is one more reason it must not be treated as a qualified criterion.

**Q98 consequence at that basin/trial: none.** Threshold `42.47526931762695` (package) versus `42.47526813291115` (reconstructed), abs diff `1.18e-06`; high-flow counts 176 and 176; high-flow mask symmetric difference 0 and mask SHA-256 equal on both sides; observed-peak index and timestamp equal (`2024-07-07T19:00:00`); peak tie-set size 4 on both sides; `any_frozen_q98_membership_or_peak_decision_changes = false`. The discrepancy that stopped the job changed no frozen Q98 decision **at this one basin and trial**.

**Evidence scope: one basin, one trial, one epoch.** Nothing above generalizes to the 24x400 population. The earlier "roughly a 30x safety margin" justification is withdrawn: it was derived from a single basin's maxima and was contradicted by job 46168080, whose failing element exceeded the same envelope.

**The tolerance is provisional and report-only.** `PROVENANCE_RTOL = 64 * np.finfo(np.float32).eps` (~7.63e-06) and `PROVENANCE_ATOL_M3S = 1e-06` are a reported comparison field. They are not a qualified audit criterion, not a scientific classifier, and not a closure threshold; the final RD1-C4 audit policy is the user's decision and remains unmade.

**Correction-A defects addressed locally.** (1) An arbitrary trial-list JSON can no longer assert a target: every entry opens and hashes its named execution receipt, and the authenticated receipts must form the exact P1–P12/R1–R12 proposal roster. (2) The formal consumer cannot read a package other than the package qualified against its fixed-support contract. (3) observation/simulation variables must have the exact authoritative one-dimensional temporal dimension and exact timestamps, and period results must be file-backed/authenticated rather than a plain mapping. (4) package authority metadata and checksum rows are strictly parsed and cross-checked against the producer schema. (5) every normal consumed-basin read re-hashes the NetCDF, so post-qualification mutation is detected without a special option. A vertical synthetic test exercises receipt → roster → authenticated target → authenticated pickle → fixed-support contract → qualified package → exact dimension/timestamp/lead alignment → D1 cell comparison.

**D1 is implemented locally and has NOT been run.** The 24x400 package-versus-pickle observation diagnostic (`src/baseline/rd1_c4_observation_diagnostic.py`, `..._reduce.py`, `..._cli.py`, `src/baseline/atomic_shard_store.py`, `src/baseline/source_precision.py`, `scripts/rd1_c4_d1/`) has been exercised only with small synthetic fixtures. No Slurm job was submitted, no benchmark was run, and no D1 shard, receipt or reduction exists for any real trial. The earlier one-basin evidence remains exactly one basin/trial/epoch and does not define a 24x400 audit policy, tolerance, or classifier.

**Correction-A local test evidence (2026-09-16).** The combined affected suite collected and passed **328 tests** in 105.67 s: trial authentication, package qualification, fixed-support contract, formal hydrological consumer, D1 diagnostic, reducer fixture, and launch guards. One environment warning recurred (`RuntimeWarning: numpy.ndarray size changed, may indicate binary incompatibility`). The dedicated vertical authenticated-source-to-D1 test passed separately. No full-suite run was performed and no full-suite success is claimed.

**Still open / not authorized.** Correction-B atomic publication, reducer publication/integrity gates, receipt-reuse integrity, durability/fsync, Windows rename races, ULP conventions/storage, and final Slurm hardening remain unresolved and were not repaired here. D1 has not run; C4 remains open; no benchmark is authorized. Nothing here authorizes a rescore, real D1 execution, a commit, a push, or an RD1-C4 closure.

## 2026-09-14 — RD1-C2 configuration-level analysis core CLOSED: implemented, independently reviewed, committed, and pushed at `e03e957109769ca7e34f034668da4ff5e463c268` (parent `34c49873be57c01d331bab0472dd2bbb19f2c606`); Codex final resolution review APPROVE after four earlier MAJOR interface defects were corrected pre-commit; focused RD1-C2 suite 67 passed, relevant v1/v2 regression suite 124 passed; machinery milestone only — no real 12+12 scientific review, no Bayesian-vs-random verdict, no winner/promotion, no search-space/range change, no seq_length > 120, no P13+/R13+, no SHARED-A5 consumption, no new training/NH-evaluation/W&B/controller/Slurm/Moriah contact, no sealed/temporal-test/spatial-holdout/California access; RD1-C3 (basin-analysis primitives) is next, separately planned/authorized

**[CLOSED — MACHINERY MILESTONE ONLY; DOCS CLOSURE FOR AN ALREADY-PUSHED IMPLEMENTATION COMMIT; NO REAL 12+12 SCIENTIFIC REVIEW; NO BAYESIAN-VS-RANDOM VERDICT; NO WINNER / PROMOTION / SELECTION; NO EXACT TOP-GROUP ORDERING CONCLUSION; NO SEARCH-SPACE / RANGE CHANGE; NO SEQ_LENGTH > 120; NO P13+ / R13+ / FURTHER SEARCH; NO FULL-DEVELOPMENT EVALUATION; NO SHARED-A5 CONSUMPTION; NO NEW TRAINING / NH-EVALUATION / W&B / CONTROLLER / SLURM / MORIAH / REMOTE-RETRIEVAL CONTACT; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS DOCS TASK]** RD1-C2 — the configuration-level analysis core for the frozen Stage-1 v2 12+12 scientific review (RD1-C1, `docs/stage1_v2_12plus12_review_design_v001.md`, untouched by this entry) — is implemented, independently reviewed, committed, and pushed to `origin/master` at commit `e03e957109769ca7e34f034668da4ff5e463c268` ("Implement RD1-C2 configuration analysis core"), parent `34c49873be57c01d331bab0472dd2bbb19f2c606`. The implementation commit contains exactly two files, `src/baseline/stage1_v2_12plus12_review_analysis.py` and `tests/test_stage1_v2_12plus12_review_analysis.py` (2,067 insertions, no other changed file). No design document, campaign config, execution script, or campaign evidence file changed in that commit. Carried by two commits: the implementation commit itself and this docs-only closure (`docs/decision_log.md` + the matching `docs/FLASHNH_CURRENT_STATE.md` entry).

**Independent review status.** The final independent Codex resolution review returned **APPROVE**. An earlier review pass had identified four MAJOR interface defects, all corrected before commit: (1) malformed exact-GPU-hour validation; (2) missing pooled P2-margin reporting; (3) incomplete proposal-aligned compute/yield consumer outputs; (4) incomplete proposal/configuration identity validation.

**Test evidence.** Final verified: RD1-C2 focused suite `tests/test_stage1_v2_12plus12_review_analysis.py` — **67 passed**; relevant v1/v2 regression suite (`test_sweep_v2_six_axis_review_analysis.py`, `test_sweep_v2_six_axis_config.py`, `test_sweep_v1_review_analysis.py`, `test_policy_v2_six_axis.py`) — **124 passed**. No claim of full-repository test-suite success is made.

**What C2 now authoritatively provides.** An explicit in-memory qualified-table consumer contract (`validate_review_table(...)`, `analyze_review_table(...)`), reusing the authoritative v2 six-axis legality/canonicalization already qualified in `sweep_v2_six_axis_campaign.py`. Frozen six-axis normalized geometry (learning rate log10, hidden size log2, embedding dropout linear, output dropout linear, batch size log2, seq_length linear/ordinal) feeding a six-axis RMS configuration distance, Bayesian novelty, and first-achieved Bayesian incumbent-distance semantics. Threshold-free top-k/top-3 summaries; frozen P2 near-incumbent yields at `0.01` and `0.005` with pooled P2-margin membership/counts; whole-sequence cumulative descriptors; duplicate-coordinate accounting without collapsing proposals; exact-GPU-hour validation/coverage; proposal-aligned cumulative exact compute; near-incumbent yield versus exact compute; champion-discovery and final-top-3 discovery compute; post-incumbent descriptors; and an explicit separation of random-arm descriptive ordering from Bayesian optimizer-learning semantics.

**Authority / interface boundary.** The upstream authorities remain `sweep_v2_six_axis_campaign.py` (legal six-axis domain and canonicalization) and a **future qualified evidence assembler** (arm identity, proposal order, proposal/configuration identities, the six hyperparameters, the official Common-120 objective, and optional already-qualified exact GPU-hours). RD1-C2's `validate_review_table(...)` and `analyze_review_table(...)` are the **consumer entry points** for that qualified in-memory table, not its producer; C2 then produces transparent configuration-level derived facts for later RD1 consumers.

**Semantics preserved.** The official Common-120 raw-space median per-basin NSE objective is unchanged; C2 does not qualify campaign validity; C2 does not infer exact GPU-hours from runtime; missing exact compute is not treated as zero; a malformed populated compute value fails the table contract; exact coordinate duplicates remain real proposals rather than being deduplicated away; exact objective ties retain the first-achieved incumbent; the random-control arm has no Bayesian novelty / incumbent-learning interpretation; the P2 `0.01` / `0.005` margins remain descriptive only, never equivalence bounds or promotion thresholds; equal weighting in the normalized six-axis distance is descriptive geometry, not evidence of equal scientific importance.

**Explicitly NOT authorized / NOT done by this closure.** RD1-C2 is a **machinery milestone only** — it does not mean the formal 12+12 scientific review has been performed, and no real P1–P12 / R1–R12 scientific analysis was performed by C2. Nothing here authorizes or records: a Bayesian-vs-random scientific verdict; a winner or promotion; exact top-group ordering; search-space narrowing or range changes; `seq_length > 120`; P13+ / R13+ or additional search; full-development evaluation; SHARED-A5 consumption; new training; NeuralHydrology inference/evaluation; W&B / controller / sweep activity; Moriah / h2o / Slurm activity; real `sacct` parsing; basin-level NSE analysis; P2/R2 basin comparisons; KGE; Q98; axis-confidence conclusions; rendering or a final review packet; sealed / temporal-test / spatial-holdout / California access. The implementation itself was pure, local, and synthetic-tested.

**Next.** The correct next implementation milestone is **RD1-C3 — basin-analysis primitives**, per the frozen sequence in `docs/stage1_v2_12plus12_review_design_v001.md`. This docs closure does not implement C3, does not pre-authorize later C4/C5/C6 work, and does not authorize any remote evidence retrieval or real campaign-evidence assembly. C3 is next for separate planning/authorization; the formal 12+12 scientific review remains downstream of the required RD1 implementation/data-consumer sequence.

## 2026-09-10 — Stage-1 v2 six-axis 12+12 campaign EXECUTION/EVIDENCE CLOSURE: the user-authorized Bayesian continuation P9–P12 (controller `wta85z3b`) and the frozen random-control Wave 3 R9–R12 ran at `5a09bce` and each adjudicated VALID from checksum-valid local compact evidence; the planned 12 Bayesian + 12 random-control HARD STOP is reached and verified; RD1-C1 frozen methodology (`docs/stage1_v2_12plus12_review_design_v001.md`, parent `1e32d577`) untouched; the evidence required for the RD1 scientific review is complete and preserved; docs-only; NO scientific 12+12 interpretation, NO Bayesian-vs-random comparison, NO winner / promotion / selection / axis-narrowing / sequence-extension / >120 seq_length, NO P13+ / R13+ / further proposals, NO objective / fidelity / search-space / seed-policy change, NO SHARED-A5 consumption, NO new compute / W&B / controller / Slurm / Moriah / training / NH-evaluation / remote-retrieval contact by this task, NO sealed / temporal-test / spatial-holdout / California access, NO commit or push by this task

**[CLOSED — EXECUTION/EVIDENCE CLOSURE ONLY; DOCS-ONLY; NO SCIENTIFIC 12+12 INTERPRETATION; NO BAYESIAN-VS-RANDOM COMPARISON; NO WINNER / PROMOTION / SELECTION; NO AXIS-NARROWING / SEQUENCE-EXTENSION / >120 SEQ_LENGTH; NO P13+ / R13+ / FURTHER PROPOSALS; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO SHARED-A5 CONSUMPTION; NO NEW COMPUTE / W&B / CONTROLLER / SLURM / MORIAH / TRAINING / NH-EVALUATION / REMOTE-RETRIEVAL CONTACT BY THIS TASK; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS TASK]** The user-authorized Bayesian continuation (Proposals 9–12, controller `wta85z3b`, one new draw per proposal) and the frozen random-control Wave 3 (IID manifest rows 8–11, R9–R12) ran at repo commit `5a09bcee034748d85ed13fea8d0b098326e8988c` and completed earlier. This entry records the **execution/evidence closure only**: the campaign has reached the planned 12+12 hard stop, and the evidence required for the separate RD1 scientific review is complete and preserved. It is docs-only, launches no compute, and contacts no execution system. It performs **no** Bayesian-vs-random scientific comparison — that is the RD1 review lane's exclusive responsibility. Compact adjudication/closure evidence (untracked, `.gitignore` `.scratch_local/`): `.scratch_local/v2_p9_p12_wave3_5a09bce/` — `ADJUDICATION_LOG.md`, `PRESERVATION_RD1.md`, per-trial compact bundles + `SHA256SUMS.txt`. Carried as one docs-only change (this log entry + the matching `docs/FLASHNH_CURRENT_STATE.md` entry); no tracked source/config/test/manifest/scientific-design change.

**RD1-C1 frozen methodology is untouched.** `docs/stage1_v2_12plus12_review_design_v001.md`, frozen in parent commit `1e32d577032fcdb33fd1d52ffd77f57fdd9cf8cf` (2026-09-09 entry below), remains the authoritative frozen 12+12 review contract and is not modified or weakened by this closure.

**Full valid 12+12 complete — exact counts.** Bayesian arm: **exactly 12 valid proposals, P1–P12**, no P13. Random-control arm: **exactly 12 valid runs, R1–R12**, no R13. P1–P8 / R1–R8 were adjudicated in the 2026-09-08 post-P8 checkpoint; P9–P12 and R9–R12 are each independently **VALID** here from checksum-valid local compact evidence (all bundle checksums re-verified: p9 27/27, p10 29/29, p11 29/29, p12 29/29, wave3 62/62; 176 files, 0 failures).
- **P9–P12:** `execution_status = VALID`, `provenance_stage = VALID`, `artifact_identity_status = PASS`, `objective_eligible = true`, `review_records.workflow_status = pass`, strict-load `all_checks_pass = true` at `expected_commit = 5a09bce`, `sealed_scope = false`, a distinct internal launch-manifest per proposal, Seed A `967139`, fidelity `mf12x50000`, fixed-support contract SHA-256 `cb4ebe86…`, screening basin-ids SHA-256 `d4395d93…`, 12/12 model + 12/12 optimizer + 12/12 per-epoch `validation_results.p`, fixed-support epoch trajectory 1..12, `retry_history = []`. W&B runs `ugt88sfz` (P9), `pq6bc8a2` (P10), `d2qftrg1` (P11), `g4ueybn4` (P12), all `finished` / `flashnh/valid = true`. Controller run-count progressed 8→9→10→11→12, one new run per proposal, each gated by the per-proposal read-only Part-D controller reconciliation; forbidden run-ids never queried.
- **R9–R12:** `execution_status = VALID`, `provenance_stage = VALID`, `search_arm = random_control`, `objective_eligible = true`, `workflow_status = pass`, `git_commit = 5a09bce…`, `sealed_scope` false, `wandb_sweep_id = None` / `wandb_run_id = None` (zero W&B contact), support-contract SHA-256 `cb4ebe86…`, 12/12 per-epoch `validation_results.p`, trajectory 1..12. Slurm jobs `46120427`–`46120430`.
- **Objective values (best eligible epoch; screening-400 median per-basin raw-space NSE on the frozen Common-120 support).** Bayesian: P9 `0.44306`, P10 `0.43314`, P11 `0.42579`, P12 `0.40324` (P1–P8 as recorded 2026-09-08). Random-control: R9 `0.44349`, R10 `0.41878`, R11 `0.42987`, R12 `0.41359` (R1–R8 as recorded 2026-09-08). Recorded for evidence-completeness only; **no ranking, winner, or Bayesian-vs-random conclusion is drawn here** — screening-400 is not authoritative for ordering (SHARED-A5), and any comparison is the RD1 review's task.

**Random-control manifest remained frozen.** `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json`, SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`, is git-tracked and unmodified (`git status` clean for `config/`); it carries exactly 12 rows (`random_control_count = 12`; manifest metadata records `prospective_pre_outcome_frozen: false` and `frozen_after_bayesian_observation: 1` — the frozen authoritative 12-row sequence was frozen after Bayesian observation 1, not prospectively before all Bayesian outcomes, and remained unchanged through R1–R12). Wave 3 consumed rows 8–11 in frozen manifest order; no row was reordered, replaced, or added, and there is no replacement search.

**Hard stop honored — no silent-extension path.** Verified from local evidence: no Bayesian proposal beyond P12 (P12's `wandb_run_final.json` shows `sweep_run_count = 12` and 12 distinct sweep run-ids post-completion; `bayes_run_registry_v3.json` holds 11 rows P1–P11 with no P12 append, by design as the last proposal); no random-control run beyond R12 (frozen manifest has 12 rows, no Wave 4 bundle exists). The tracked launcher `scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh` is a manual one-shot wrapper (`exec sbatch` of one known job per invocation); `scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch` ends in `wandb agent --count 1` (one controller proposal per job, then exit) behind a `max_agents = 1` validator gate; no cron / at / systemd / daemon invokes either. The completion pollers are bounded read-only `squeue`/`sacct` waiters that only write `POLLER_DONE.sentinel` and exit (they submit nothing); the P10/P11/P12 pollers and the re-armed Wave-3 collector transitioned on genuine `slurm_state = COMPLETED` and exited 0 (P9 and the first Wave-3 collector hit the documented premature-sentinel hazard, were archived `*.PREMATURE_*` and re-armed with no re-draw). The W&B bayes controller `wta85z3b` is pull-based: with no agent process alive and no queued Slurm job, it cannot itself issue a run. A fresh read-only controller query was judged unnecessary and not performed.

**Evidence complete and preserved for the RD1 scientific review.** All 24 configs (P1–P12, R1–R12) retain 12/12 per-epoch `validation_results.p` (400-basin screening), 12/12 model checkpoints, 12/12 optimizer checkpoints, and provenance JSONs (`PRESERVATION_RD1.md` §2; each retained bundle's `checkpoint_inventory.txt`). The best-epoch validation-result product is therefore retained for every config regardless of which epoch the review fixes as official best. The Moriah run directories remain the **sole** copy of the full per-epoch `validation_results.p` pickles; the RD1 preservation hold (`_RD1_PRESERVE_DO_NOT_DELETE.txt` markers at both protected roots) stays binding until the 12+12 scientific-review lane closes. This closure takes no remote action; the execution lane — not this task — verifies live remote retention.

**Exact GPU-hour source available for all 24 — no gap.** Authoritative Slurm accounting (`sacct`) retains every `omripo` record back to 2026-08-09; per-trial `ElapsedRaw` is available for all 24 configs (`PRESERVATION_RD1.md` §4 job-ID ↔ config map; per-row `sacct.txt` in each retained bundle). No gap blocks exact per-trial GPU-hour reconstruction. Indicative totals (1× NVIDIA L4 per trial): Bayesian P1–P12 ≈ 33.7 GPU-h, random-control R1–R12 ≈ 26.6 GPU-h, campaign ≈ 60.4 GPU-h. Wall-clock campaign elapsed time is not substituted for GPU-hours.

**Stability diagnostics — factual, not retroactive invalidity.** Authoritative best-minus-final magnitudes: **P7 ≈ 0.39477** (best epoch 8; epoch-12 ≈ 0.033), **P12 ≈ 0.32547** (best epoch 5; epoch-12 ≈ 0.078), **P4 ≈ 0.12008** (best epoch 5; epoch-12 ≈ 0.301). These three are the only large late-epoch declines among the 24 runs; the next-largest is P2 ≈ 0.040 and the largest random-control decline is R2 ≈ 0.032. **P12 is another severe late-training-deterioration case** and strengthens the existing high-learning-rate instability MONITOR concern: it occurred at approximately `learning_rate = 8.30e-4`, `batch_size = 128`, extending the earlier P4/P7 pattern (both in the `{learning_rate ≥ 8e-4 AND batch_size = 256}` corner) beyond `batch_size = 256`; P12's training loss also rose after epoch 7 (avg_loss e7 ≈ 6.9 → e8 8.35 → e12 9.18). This is an observed pattern across three cases, **not** a causal single-axis claim, and it does **not** establish `learning_rate ≥ 8e-4` as a proven universal failure threshold. P4, P7, and P12 each remain **VALID** under the frozen best-eligible-epoch objective: the official screening objective is the best eligible epoch within the complete frozen 12-epoch fidelity, and in each case that best epoch precedes the divergence (no evidence is asserted that the best-epoch objective itself was depressed by the instability). `best_minus_final` and the retained scalar epoch trajectories capture the late behaviour; its scientific meaning is left to the RD1 review. No early-stopping rule, fidelity, search-space bound, or scoring rule is changed. The earlier local `ADJUDICATION_LOG.md` draft's "~0.02–0.05 slips" figure for P4/P7 was a drafting error and has been corrected in that untracked record to the authoritative P4 ≈ 0.120 / P7 ≈ 0.395 values.

**No scientific decision made here.** No winner, no model/configuration promotion or selection, no causal hyperparameter inference, no search-space / range / `seq_length > 120` change, no narrowed ranges, no further Bayesian proposals (P13+), no additional random controls (R13+), no full-development evaluation, no SHARED-A5 consumption beyond standing conclusions. SHARED-A5 remains binding: screening-400 is the economical screening population, not authoritative for exact top-group ordering, absolute NSE, checkpoint selection, or promotion; the full-development evaluation / checkpoint-selection / promotion gate remains mandatory downstream and no 12+12 finding may bypass it. The `seq_length = 120` boundary-pressure tally is a factual diagnostic for the RD1 review (7/12 Bayesian proposals at the 120 ceiling; P9–P11 at 120, P12 at 108) and authorizes nothing.

**Intended next state: `READY FOR 12+12 SCIENTIFIC REVIEW`.** The next phase is implementation and use of the prospectively frozen RD1 machinery — the next local milestone is **RD1-C2** (configuration-level analysis core), per the frozen design document's sequence — followed by the formal ChatGPT + user 12+12 scientific review.

> _(Note added 2026-09-14: RD1-C2 is now CLOSED — implemented, independently reviewed (Codex APPROVE), committed, and pushed at `e03e957`. See the 2026-09-14 "RD1-C2 configuration-level analysis core CLOSED" entry above. RD1-C3 (basin-analysis primitives) is next, separately planned/authorized. This does not change any 12+12 execution/evidence finding recorded in this entry.)_

## 2026-09-09 — Prospective Stage-1 v2 12+12 scientific-review design FROZEN (RD1-C1): user-authorized durable docs contract `docs/stage1_v2_12plus12_review_design_v001.md`, frozen before any substantive Proposal 9–12 / random-control Wave-3 outcome was examined in the scientific-design lane; docs-only; no analysis code, no compute, no W&B / controller / Moriah / h2o / Slurm / training / NH-evaluation / remote-retrieval contact; NOT proposal authorization; no winner / promotion / selection; no objective / fidelity / search-space / seed-policy change; no >120 seq_length / range change / P13+ / R13+ / full-development evaluation / SHARED-A5 consumption; no sealed / temporal-test / spatial-holdout / California access

**[CLOSED — PROSPECTIVE DESIGN FREEZE ONLY (RD1-C1); DOCS-ONLY; NO ANALYSIS CODE; NO COMPUTE; NO REMOTE / W&B / CONTROLLER / SLURM / TRAINING / NH-EVALUATION CONTACT; NOT PROPOSAL AUTHORIZATION; NO WINNER / PROMOTION / SELECTION; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS TASK]** After the read-only RD1-A interface archaeology (which changed no file and inspected no substantive P9–P12 / R9–R12 outcome), the user has frozen the prospective 12+12 scientific-review methodology as a durable design contract. The authoritative detailed specification is the new document **`docs/stage1_v2_12plus12_review_design_v001.md`**; this log entry and the matching `docs/FLASHNH_CURRENT_STATE.md` entry record the freeze. Carried as one docs-only change (new design doc + these two entries); no tracked source/config/test change.

**Material decisions frozen.**
- **Configuration-level near-incumbent anchor:** P2, official pre-P9 objective `0.4388098707961096` (best epoch 9), arm-neutral. Descriptive margins: `0.01` primary / `0.005` sensitivity — descriptive review margins only, **not** statistical-equivalence bounds, **not** promotion thresholds; threshold-free top-k summaries also required.
- **Basin-wise paired anchors:** both P2 and R2 (R2 official pre-P9 objective `0.43276757946464195`, best epoch 6) retained as frozen references so hydrological results are not narrated relative to the Bayesian champion alone.
- **Best-epoch-only core hydrological review:** the 12+12 basin / KGE / Q98 comparison is frozen at each configuration's official best eligible epoch — 24 best-epoch validation-result products; the already-retained scalar fixed-support epoch trajectories are sufficient for the core stability analysis; all-12-epochs × 24-configs is **not** required for the core review.
- **Compute basis:** GPU-hours / configuration-equivalent compute is primary (not wall-clock). Exact per-trial GPU-hours **where authoritative Slurm/sacct evidence allows**; otherwise mark unavailable, report coverage, and keep exact accounting distinct from qualified campaign-level approximations.
- **Natural-support trajectory:** strictly **secondary** — appendix / secondary diagnostic only; never the HPO objective, an alternative ranking, or a second optimization target. Primary figures use Common-120 fixed support.
- **Six-axis normalized distance geometry:** learning_rate `log10`, hidden_size `log2`, embedding_dropout linear, output_dropout linear, batch_size `log2`, seq_length linear/ordinal over the frozen 48–120 grid; `d(x,y) = sqrt(mean_k((x_k − y_k)^2))` over the six normalized axes. Equal axis weighting is a **transparent descriptive geometry, not** evidence of equal scientific importance. Bayesian novelty = min distance to any earlier valid Bayesian config; incumbent distance = distance to the best-known Bayesian config immediately before proposal `i`. Frozen domain values remain authoritative in `src/baseline/sweep_v2_six_axis_campaign.py` / `sweep_v1_campaign.py`; the design doc does not redefine them.
- **Whole-sequence search-process analysis:** privilege the complete ordered sequence; early-half/late-half segmentation is not a primary method; legacy `proposal_drift_evidence` and the legacy early/late figures remain low-level historical diagnostics only; rank-correlation / trend statistics stay descriptive and are displayed with the underlying observations.
- **Basin-level NSE core set:** for every valid config at its best epoch, `basin_id -> Common-120 fixed-support raw-space NSE` over the frozen 400 basins, summarised by Q1, Q5, Q25, Q50, Q75, Q95, Q99, IQR, and finite/eligible counts (P10/P90 etc. may additionally be retained but do not substitute).
- **Basin paired-difference classification:** `delta = NSE_candidate − NSE_reference`; improved `delta > tol`, worse `delta < −tol`, tied `|delta| <= tol`, where `tol` is a **tiny documented machine-precision-scale value for floating-point equality only** — explicitly **not** a scientific NSE margin, and the `0.01` / `0.005` margins never apply at basin level. Report the full paired-difference distribution, not just counts. The old scratch-analysis `±0.01` basin "tie" convention is not imported.
- **Full-support KGE:** KGE-2009 and components (`kge`, `r`, `alpha = sigma_sim/sigma_obs`, `beta = mu_sim/mu_obs`) on the **same Common-120 support** at the best epoch, using the already-qualified `nh_raw_space_evaluation.raw_space_metrics` implementation — **secondary** diagnostic; cannot redefine trial validity, objective, ranking, or promotion.
- **Frozen Q98 high-flow methodology:** per basin, empirical Q98 = `np.quantile(observed_values, 0.98, method="linear")` over that basin's frozen Common-120 admitted 2024 observed discharge; fixed candidate-independent mask `observed >= Q98` (ties retained); **same observed-derived mask for every configuration**. Prespecified package: (A) Q98-threshold-normalized RMSE = `RMSE(high_flow) / observed_Q98_threshold`; (B) relative volume bias = `sum(sim − obs) / sum(obs)` over the subset; (C) observed-peak-time magnitude error = `[sim(t_obs_peak) − obs_peak] / obs_peak` at the timestamp of maximum **observed** discharge in the subset (no independent simulated-peak search); (D) high-flow NSE as a secondary caveated diagnostic; (E) high-flow sample count always reported. Guards: ≥50 high-flow timestamps and finite nonzero denominators for high-flow NSE / conditional-KGE-like metrics, else NaN/undefined; a secondary high-flow diagnostic failure **never** invalidates an otherwise valid HPO trial; diagnostic coverage always reported. High-flow KGE and event-based peak/timing/hydrograph diagnostics remain **exploratory**.
- **Legacy high-flow code:** `src/baseline/high_flow_event_metrics.py` predates this methodology and is **not scientifically authoritative for the new Q98 package** (RD1-A established: suppressed conditional NSE; NRMSE by observed high-flow mean not Q98 threshold; different sample-count gate; independent simulated-peak selection; event-window semantics). Low-level primitives may be reused later; the RD1 Q98 implementation must not silently inherit these semantics.
- **`seq_length = 120` interpretation:** frozen as **"boundary pressure observed / measurable; expansion is not authorized; sufficiently strong combined evidence may motivate a separate targeted >120 experiment"** — **not** `"natural / N/A"`. Does not change the search domain, authorize >120 trials, establish causality, or imply longer context is better. The lower boundary is described per evidence and existing semantics; no symmetry requirement is manufactured.
- **Axis / interaction evidence matrix:** exposes transparent lower-level evidence columns (coverage, direction, robustness, random-control support, Bayesian concentration, boundary pressure, interaction, failure/late-instability, basin-level robustness, KGE robustness, Q98 robustness) plus a **human** reviewer-confidence field and a candidate action. Weak evidence normally means **keep the present search space unchanged**, not speculative narrowing.
- **No automatic final scientific-confidence classifier:** the final `strong / suggestive / weak` axis label is a **human scientific-review judgment by ChatGPT + user**, documented with its supporting evidence — never a mechanical mapping of the matrix columns. `boundary_pressure_tier` and similar threshold-driven labels may be shown only as low-level diagnostic evidence. **Bayesian concentration alone can never establish strong axis evidence.**
- **Training stability:** the official score remains the best eligible Common-120 objective within the frozen 12-epoch `mf12x50000` fidelity; best epoch, best score, final-epoch score, best-minus-final, late gain, fixed-support trajectory, natural-support trajectory (secondary), runtime, and GPU-hours-where-recoverable are retained separately. A valid run with poor late stability remains a valid scientific observation; configurations are **not** retrospectively invalidated for inconvenient behaviour.
- **Existing validation products must be preserved pending review:** at minimum every valid configuration's official best-epoch `validation_results.p`, preferably all currently retained per-epoch validation-result products until RD1 closes, plus model checkpoints as fallback, the frozen Common-120 contract, the frozen screening-400 identity, the per-trial completion/provenance/checksum bundles, the Slurm/sacct GPU-hour evidence, and the tracked frozen random-control manifest. **Deletion of non-best-epoch validation products is not authorized.** The execution lane — not this task — must verify actual remote retention; this task contacts no remote system.
- **Data-contract distinction (from RD1-A):** the design document distinguishes (1) retrieving / re-reading an already-produced `validation_results.p`; (2) deterministic re-scoring of that retained output (pure arithmetic, **not** training); (3) new NeuralHydrology evaluation/inference from a checkpoint (only if a required validation result is missing). Deterministic metric extraction from an already-produced validation result is **not** described as new training.

**Prospective isolation.** No substantive P9–P12 / R9–R12 outcome was inspected or used as the basis of any decision above; `.scratch_local/v2_p9_p12_wave3_5a09bce/` was not opened or enumerated. The freeze rests only on pre-P9 committed evidence (P2, R2 identities and scores).

**Planned implementation sequence (not implemented here):** RD1-C2 configuration-level analysis core → RD1-C3 basin-analysis primitives → RD1-C4 fixed-support hydrological consumer + Q98 (highest-risk interface milestone; strong Codex-review candidate) → RD1-C5 transparent axis/interaction evidence derivations (no automated verdict) → RD1-C6 rendering + final review packet. The next local implementation milestone is RD1-C2, after review/acceptance of this docs patch. The real 12+12 scientific review occurs only after the execution lane declares the valid 12+12 campaign complete and the required evidence is available.

> _(Note added 2026-09-14: RD1-C2 is now CLOSED — implemented, independently reviewed (Codex APPROVE), committed, and pushed at `e03e957`. See the 2026-09-14 "RD1-C2 configuration-level analysis core CLOSED" entry above. RD1-C3 (basin-analysis primitives) is next, separately planned/authorized; RD1-C4/C5/C6 remain not implemented and not pre-authorized. This does not change the RD1-C1 frozen methodology recorded in this entry.)_

**Not authorized by this freeze.** `seq_length > 120` or any search-range change; narrowed ranges; continued Bayesian search (P13+); additional random controls (R13+); full-development evaluation or SHARED-A5 consumption beyond standing conclusions; model/hyperparameter promotion, selection, or winner declaration; new W&B / controller / sweep activity; any new training or NeuralHydrology inference; any new compute beyond deterministic re-scoring; sealed / temporal-test / spatial-holdout / California access. Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations; SHARED-A5 remains binding and no 12+12 finding may bypass that downstream gate.

## 2026-09-08 — Unattended Moriah W&B-agent launcher hardening CLOSED: the maintained tracked unattended submission path is `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>`; guarded Slurm-client / `SLURM_CONF` restore + a `wandb agent` credential-availability preflight (`$HOME/.netrc` fallback via stdlib `netrc`) added to the tracked sbatch; the strict `mode=production` manifest stays authoritative for the W&B sweep id / project / entity; independent Codex review APPROVE; NOT proposal authorization; no P9–P12, no random-control Wave 3, no W&B / controller / Slurm / network / training contact

**[CLOSED — OPERATIONAL LAUNCHER HARDENING ONLY; NO SCIENTIFIC SCOPE CHANGE; NOT PROPOSAL AUTHORIZATION; NO P9–P12; NO RANDOM-CONTROL WAVE 3; NO W&B / CONTROLLER / SLURM / NETWORK / TRAINING CONTACT; NO WINNER / PROMOTION / SELECTION; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** The classification-B launcher-hardening step flagged as the required next action in the 2026-09-08 post-P8 8-plus-8 campaign-health checkpoint entry below is now closed. It is a small tracked operational-reproducibility change to the existing unattended agent-launch path; it makes no scientific decision and launches no compute.

**Change — two commits on top of `56da32d71a9d5404803d7db93094cd53ee7781b2`.**
- Implementation (`Harden unattended Moriah W&B agent launch`) — six files: new `scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh` (a normal tracked `100644` shell file, invoked through `bash`, not a `chmod +x` entry point); new `tests/test_sweep_v2_six_axis_moriah_unattended_hardening.py`; and modifications to `scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch`, `scripts/create_sweep_v2_six_axis_wandb_bridge_production_sweep.py`, `tests/test_sweep_v2_six_axis_wandb_bridge_foundation.py`, and `docs/remote_operations.md`.
- This docs-only closure entry (`docs/FLASHNH_CURRENT_STATE.md` + this log).

**Maintained unattended submission path.** `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>` (the manifest path may also be supplied through `FLASHNH_SWEEP_V2_PRODUCTION_MANIFEST`). The wrapper forwards exactly one strict `mode=production` launch manifest to `sbatch --parsable --export="ALL,FLASHNH_SWEEP_V2_PRODUCTION_MANIFEST=<manifest>" scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch` and does nothing else — it sets no `WANDB_PROJECT` / `WANDB_ENTITY` and performs no controller reconciliation.

**Slurm behavior.** A usable inherited Slurm environment is left intact. Only when `sbatch` is not already resolvable does the wrapper guardedly prepend the documented Moriah Slurm client bin path; `SLURM_CONF` is guardedly restored only when it is absent and the documented config file exists. There is no `sbatch --version` / config-health probe — the real `sbatch --parsable` submission is the single authoritative consumer, so a broken client surfaces as a real submission failure rather than a spurious pre-check pass or a false green.

**Manifest / W&B identity (unchanged authority).** The strict `mode=production` manifest remains authoritative for the W&B sweep id, project, and optional entity. The production sbatch obtains them from the maintained pre-agent validator (`validate-launch --emit env` / `resolve_validated_production_launch`) and refuses a non-empty inherited `WANDB_PROJECT` / `WANDB_ENTITY` that contradicts the validated manifest before any W&B contact. The submission wrapper does not independently choose project or entity.

**Credential availability (observed-failure hardening).** Immediately before `wandb agent`, the tracked sbatch resolves the agent-login credential in this order: (1) a non-empty inherited `WANDB_API_KEY` in the job environment is used as-is; (2) otherwise the `api.wandb.ai` password is read from `$HOME/.netrc` via the Python standard-library `netrc` parser (the `wandb agent` CLI login path does not itself read `.netrc` — only `wandb.Api()` does — which was the documented cause of the P5 first-attempt "No API key configured" failure); (3) otherwise the job fails now, before any W&B contact. The value is never logged, never copied into the project tree, and not length- or charset-policed; W&B remains authoritative for whether it actually authenticates.

**Part-D / proposal authorization is NOT affected.** The tracked technical submission wrapper is not proposal authorization. Before every user-authorized Bayesian proposal the campaign workflow must still perform the separate read-only controller-state reconciliation (Part-D condition): the expected prior N−1 runs exist and are terminal/valid, controller and config identity are authoritative, prior objectives reconcile with the recorded observations, and there is no unexpected / pre-existing / nonterminal Nth proposal. Mutable run IDs and objective values remain per-proposal evidence, not durable launcher state. No generic tracked Part-D framework is implemented or claimed.

**Review / evidence status.** Independent Codex review, final verdict **APPROVE** (executable-capability test-gate blocker closed; focused Git-Bash suite `12 passed, 2 capability-skipped, 0 failed`; vertical fake-only integration closed and passing — tracked wrapper → fake `sbatch` → the real tracked `sbatch` invocation form → real strict `validate-launch` → fake `wandb`; Interface / Consumer Contract Gate closed; secret/auth and scientific/scope reviews PASS; no remaining blocking finding). No real Slurm, W&B, controller, network, or training activity was required or performed for this qualification. Final reviewed implementation-candidate SHA-256 `01eb87c1d73b719468008d196edf8127a289dc5761c1520a180438bae7085597`.

**Scientific status unchanged.** Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations; no winner, no promotion, no selection. The frozen six-axis search space, the Common-120 raw-space median per-basin NSE screening objective, the screening-400 population, Seed A `model_seed = 967139`, and the frozen `mf12x50000` contract (12 epochs × 50,000 updates, save every epoch, `performance_early_stopping_enabled = false`) are all unchanged. SHARED-A5 conclusions remain binding.

**Not authorized by this closure.** P9; Bayesian Proposals 9–12; random-control Wave 3; any W&B / controller contact or proposal draw; a new W&B sweep; any training or new scientific evaluation; any winner, promotion, or selection; sealed / temporal-test / spatial-holdout / California access. The next scientific/campaign step returns to the user / ChatGPT strategy layer for a separate decision.

## 2026-09-08 — V2 Stage-1 six-axis campaign: post-P8 8-plus-8 campaign-health checkpoint complete; user-authorized sequential Bayesian Proposals 5–8 + random-control Wave 2 ran at `c91a0ff` and each adjudicated VALID from checksum-valid local compact evidence; eight valid Bayesian + eight valid random-control v2 observations now exist; READY for a user decision on Proposals 9–12 + Wave 3 with one flagged item (P4/P7 high-lr/bs256 late divergence); launcher classification B; no winner, no promotion, no formal near-12 scientific review, no P9+, no Wave 3

**[CLOSED — CAMPAIGN-HEALTH CHECKPOINT ONLY; NO WINNER, NO PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE, NO FORMAL NEAR-12 SCIENTIFIC REVIEW, NO PROPOSAL 9–12, NO RANDOM-CONTROL WAVE 3, NO NEW W&B CONTACT / CONTROLLER DRAW / SWEEP MUTATION, NO NEW TRAINING, NO NEW FULL-DEVELOPMENT EVALUATION, NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE, NO EARLY STOPPING, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS, NO COMMIT OR PUSH BY THIS REVIEW]** A bounded sequential Bayesian Proposal 5–8 block (controller `wta85z3b`, one new draw per proposal) and random-control Wave 2 (frozen IID manifest rows 4–7, manifest SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`, zero W&B contact) were explicitly user-authorized and ran at repo commit `c91a0ff6f809272a746c8f4a85e1b7f4ffb05514`. Read-only retrieval of their compact completion evidence from Moriah into `.scratch_local/post_p8_8plus8_review_v001/` and checksum/provenance verification were separately user-authorized, as was resuming and completing the bounded 8-plus-8 health review without a further approval if all eight missing rows could be substantiated from checksum-valid local evidence. They could: 145/145 files OK across five internal `SHA256SUMS.txt` (0 failed); source-tarball, supplement-archive, and frozen-manifest SHA-256s recorded in `retrieval_manifest/`. This entry records the user-authorized health-checkpoint outcome; it is docs-only and launches no compute. No code, test, config, manifest, launcher, evidence bundle, W&B state, or remote run output was changed.

**Adjudication.** Each of P5–P8 and R5–R8 is independently **VALID** (`execution_status = VALID`, `provenance_stage = VALID`, `objective_eligible = true`, `review_records.workflow_status = pass`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`, `support_contract_sha256` identical across all 16; `sealed_scope = false`, `evaluation_scope = development_validation_2024_only` for all 16 — R1–R8 via the nested `preparation_record`). All 16 objectives are the best-epoch `flashnh/common120_raw_space_nse_v001` over the frozen 400-basin screening population, frozen `mf12x50000` fidelity, Seed A `967139`, no early stopping. **Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations now exist.** Objective values — Bayesian: P1 `0.36622`, P2 `0.43881`, P3 `0.37531`, P4 `0.42120`, P5 `0.43137`, P6 `0.41835`, P7 `0.42781`, P8 `0.41278`; random: R1 `0.36990`, R2 `0.43277`, R3 `0.37176`, R4 `0.42770`, R5 `0.35789`, R6 `0.41665`, R7 `0.36857`, R8 `0.31855`. (P7's value is the best-epoch score at epoch 8, from a valid pre-divergence checkpoint; see the instability note below.)

**Campaign-health findings (descriptive, n = 8 per arm, arms NOT paired, no inferential test, no causal claim).**
- **Distribution.** Bayesian mean `0.4115` / median `0.4198` / sd `0.0248` / `[0.3662, 0.4388]`; random mean `0.3830` / median `0.3708` / sd `0.0369` / `[0.3185, 0.4328]`. Bayesian distribution shifted up as a whole; top-1 a near-tie (P2 `0.4388` vs R2 `0.4328`). The Bayesian advantage is in the typical draw, not the champion.
- **Cumulative best.** Both arms reached their final incumbent at trial 2 and never improved (trials 3–8 added no incumbent in either arm).
- **GPU-hours.** Loosely comparable (same L4, one GPU/trial, same fidelity); both arms reached the incumbent by ~4.8–6.1 GPU-h. Brief qualified note only.
- **Bayesian P1–P4 vs P5–P8 concentration.** Mean `0.4004` → `0.4226`; sd `0.0304` → `0.0074`; range `0.0726` → `0.0186` — descriptively clear, tight upward concentration. Freq ≥ `0.40` (descriptive reference): 2/4 → 4/4. P5–P8 locations: `seq_length` 108–120 (all), `hidden_size` 64–128 (never 256), `batch_size` 128 (3/4).
- **Random R1–R4 vs R5–R8.** Mean `0.4005` → `0.3654` (lower, wider) — the random arm's second half did not show the same upward concentration; this argues against a simple shared later-trial trend, but does not establish a causal Bayesian advantage.
- **Six axes over all 16.** `learning_rate` sampled `1.30e-4`–`8.89e-4` (unsampled `[1e-4,1.30e-4]`, `[8.9e-4,1e-3]`); `seq_length` levels 72 & 84 never sampled by either arm; Bayesian pinned at `seq_length` upper bound 120 in 4/8 (top-boundary pressure); `batch_size` 512 abandoned after P1; all `hidden_size` levels used; all 16 `configuration_id` distinct; no controller collapse (run counts 4→5→6→7→8, method stays `bayes`, all 8 W&B runs `finished`).
- **Sequence-length association (prior 4+4 finding → 8+8).** STRENGTHENED — objective by `seq_length` bucket increases monotonically (sl48 `0.319` → sl60 `0.368` → sl96 `0.417` → sl108 `0.424` → sl120 `0.429`), holding within each arm. Still descriptive, confounded, **no causal claim**, n = 8 per arm.

**Late-epoch instability.** Only two of 16 runs show a clearly large late-epoch decline best→epoch-12, both Bayesian: **P4** (`≈ 0.1201`; e12 `0.301`; functional; best epoch 5) and **P7** (`≈ 0.3948`; e12 `0.033`; model effectively destroyed by e12; best epoch 8). These are the only two clearly large late-epoch declines among the 16 runs; the largest random-control `best − final` is R2 at ≈ `0.032`. Both show substantial late degradation, with P7 far more severe (P4 stays functional; P7 is effectively destroyed). P4 and P7 share exactly one search-space corner: `{learning_rate ≥ 8e-4 AND batch_size = 256}`. Training losses for both are finite throughout but diverge after the best epoch. Both had a sustained good plateau before divergence (so the best-epoch objective is not chasing a transient spike); both carry 12/12 model + 12/12 optimizer checkpoints with `strict_load` `all_checks_pass: true` and a pre-divergence best-epoch checkpoint. `best_minus_final` is recorded for all 16.

**Is there enough repeated evidence to REQUIRE escalation before Proposal 9? — NO, with mandatory user disclosure.** The P4/P7 pair crosses from noise to a pattern and must be an explicit, documented input to P9–P12 scoping (no autopilot roll to P9), but it does not require escalation now because it is (a) confined to a describable sub-region of one axis pair, (b) fully captured by the existing recorded `best_minus_final` diagnostic, and (c) downstream-gated by the already-mandatory SHARED-A5 full-development evaluation / checkpoint-selection / promotion gate: the screening-400 objective alone cannot authorize final promotion, so these runs cannot be promoted on the screening objective alone, and valid pre-divergence best checkpoints do not bypass later promotion review (this does not predict which checkpoint that gate will ultimately select). **P4 → MONITOR; P7 → MONITOR** (P7 individually closer to escalation but its objective is from a valid saved pre-divergence checkpoint and it is one trial). **Objective and frozen fidelity unchanged; no early stopping** — two late-deteriorating runs of 16 do not warrant a fidelity-policy change and the best-epoch objective handles them correctly.

**Evidence-path policy.** The completion-report prose table alone was insufficient for this checkpoint (as anticipated). Continue requiring per-proposal compact-artifact retention; ADD explicit retention of the per-epoch training-loss slice (decisive for P4/P7, not in `review_records`) and of any failed-launch evidence directory (P5's was retained and was useful).

**Launcher-helper classification: B — small tracked operational hardening is the chosen next step before another unattended P9–P12 block; this is an operational reproducibility issue, not a scientific campaign redesign.** Narrow inspection of the retained helper snapshot: NO embedded credential (only 40-hex string is the git SHA; `WANDB_API_KEY` resolved from `~/.netrc` at runtime, never logged). Two recurring gaps the tracked path lacks: (1) `SLURM_CONF`/`PATH` export for detached non-interactive children (the `profile.d` Slurm hook is interactive-only); (2) `~/.netrc` fallback for the `wandb agent` CLI login path (the documented cause of the P5 first-attempt failure, job `46114607` "No API key configured", no W&B run created; retry `46114616` succeeded). Not A (gaps real, recurred); not C (bridge + sbatch + `validate-launch` + forbidden-sweep-id refusals sound). Prepared, non-applied hardening sketch and the files/tests to add are in `.scratch_local/post_p8_8plus8_review_v001/` — a separate tracked change with its own review. It is not a scientific reason to redesign the HPO campaign, and is not skippable merely because the campaign-health verdict is READY: the user has approved a workflow in which it is completed and reviewed before another unattended P9–P12 block.

**Readiness verdict: READY for a user decision on Bayesian Proposals 9–12 + random-control Wave 3**, with one flagged item to weigh in scoping: the P4/P7 `{learning_rate ≥ 8e-4, batch_size = 256}` late-divergence pattern — options (a) constrain/watch the `learning_rate` upper region, (b) require per-proposal `best_minus_final` reporting, (c) apply the classification-B launcher hardening. None blocks a decision. **Next project step: (1) launcher hardening + focused review; (2) then a separate user decision/authorization for Proposals 9–12 + random-control Wave 3; (3) followed by the planned formal 12-plus-12 scientific review.**

**Not authorized / not done by this checkpoint.** No winner; no promotion; no formal near-12 scientific review; no Proposal 9–12; no random-control Wave 3; no new W&B contact / controller draw / sweep mutation; no new training; no new full-development evaluation; no change to search space, objective, fidelity, screening population, or seed/sampling policy; no early stopping; no sealed / temporal-test / spatial-holdout / California access; no commit or push by this review. Compact evidence, the authoritative machine-readable 16-row table, comparability validation, figure package, and full analysis: `.scratch_local/post_p8_8plus8_review_v001/` (untracked). Carried as one docs-only change (`docs/FLASHNH_CURRENT_STATE.md` + this log); no tracked source/config/test change.

> _(Note added 2026-09-08: the classification-B launcher-hardening "next project step (1)" identified in this entry is now COMPLETE and CLOSED — see the "Unattended Moriah W&B-agent launcher hardening CLOSED" entry at the top of this log. The maintained unattended submission path is `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>`. This does not authorize Bayesian Proposals 9–12 or random-control Wave 3, which remain a separate user decision, and changes none of this entry's campaign-health findings, the frozen fidelity/objective, or the SHARED-A5 conclusions.)_
>
> _(Note added 2026-09-10: "next project step" (2) is COMPLETE — the user subsequently authorized the Bayesian continuation P9–P12 and the frozen random-control Wave 3 R9–R12; both ran at `5a09bce`, each adjudicated VALID, and the campaign reached the planned 12+12 hard stop. Step (3), the formal 12-plus-12 scientific review, is not done: RD1-C1 froze its methodology (2026-09-09 entry) and execution/evidence closure is recorded in the "2026-09-10 — Stage-1 v2 six-axis 12+12 campaign EXECUTION/EVIDENCE CLOSURE" entry at the top of this log. The "eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8)" counts here are superseded by 12+12; the campaign-health findings, frozen fidelity/objective, and SHARED-A5 conclusions are unchanged.)_

## 2026-09-07 — V2 Bayesian Proposal 4 adjudicated VALID (Bayesian observation 4); explicitly user-authorized as a single sequential proposal after SHARED-A5 closed; full frozen `mf12x50000` fidelity; objective `0.42119978965037297` at epoch 5; close-human-review-through-Proposal-4 phase complete; four valid Bayesian + four valid random-control v2 observations now exist; no winner, no promotion, no Proposal 5, no random-control Wave 2

**[CLOSED — DOCUMENTATION-ONLY CLOSURE; NO WINNER, NO MODEL/CONFIG PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE, NO PROPOSAL 5–8, NO RANDOM-CONTROL WAVE 2, NO NEW W&B CONTACT / CONTROLLER DRAW / SWEEP MUTATION, NO NEW TRAINING, NO NEW FULL-DEVELOPMENT EVALUATION, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** Bayesian Proposal 4 from controller `wta85z3b` was explicitly user-authorized as a single sequential proposal after the SHARED-A5 screening-adequacy audit closed. It ran at exact commit `a0c5e7516944d5b2c26372408c5edc76b61ee0ae` and has been independently verified from its compact completion bundle (`.scratch_local/v2_proposal4_completion_a0c5e75_46113284_20260907T172619Z/`, local checksum verification 25/25 OK) and adjudicated **VALID (v2 Bayesian observation 4)** by read-only scientific + operational completion review. This entry records the result; it changes no scientific policy and launches no compute. No code, test, config, manifest, launcher, evidence bundle, W&B state, or remote run output was changed in this closure.

**Run / config identity.** Controller `omri-porat1-huji/flashnh-stage1/wta85z3b`; `search_arm=bayesian`, `proposal_order=4`, `execution_generation=1`, wave `six_axis_q12_48_120_v001_wave1`; `configuration_id=sweep_v2_cfg_5697a85648162f8ecbd8`; `trial_id=stage1_phase_b_sweep_v2_six_axis_common120_v001__bayesian__proposal004__sweep_v2_cfg_5697a85648162f8ecbd8__mf12x50000__seedA967139__attempt001`. W&B run `omri-porat1-huji/flashnh-stage1/ioo96j7p` (state `finished`, `flashnh/valid=true`; exactly one Proposal-4 run in sweep `wta85z3b`). Slurm job `46113284` (`catfish`/`catfish-02`, one NVIDIA L4, `COMPLETED` ExitCode `0:0`, elapsed `03:10:45`, `Restarts=0`, no requeue). Launch-manifest SHA-256 `7e82b0ffff998102fb65f27af7565043ba92d3733a2372e3e36c36a569a91a84`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening basin-ids SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (policy `stage1_provisional_operational_screening_subset_v001`, 400 basins). Seed A `model_seed=967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`.

**Six proposed axes (ONE Bayesian observation, not selected/promoted; optimizer input/telemetry only).** `learning_rate=0.00082420903810797349`, `hidden_size=256`, `embedding_dropout=0.28748777796959363`, `output_dropout=0.29998679047464538`, `batch_size=256`, `seq_length=108` (raw controller axes ≡ resolved overrides ≡ W&B run config ≡ applied NH config; `seq_length=108` on the `q_uniform(48,120,12)` grid).

**Coverage and outcome.** Full frozen fidelity completed: `target_epoch=12`, `max_updates_per_epoch=50000`, `save_weights_every=1`, `performance_early_stopping_enabled=false`; 12/12 model checkpoints + 12/12 optimizer states + 12/12 screening evaluations, all `evaluation_status=PASS`. Direct per-epoch evidence supplement from the large checkpoints: per-parameter optimizer `state['step']` = 50,000 × epoch every epoch (cumulative 50,000 → 600,000), and exactly the frozen 400 screening basins every epoch (per-epoch `validation_results.p` sorted-id SHA-256 `3d7203b134987de9ab9d2571b22808252a82e82edc2579169a575ada0b97d0ab` = frozen `validation_basins.txt`, byte-identical across all 12 epochs). `execution_provenance.json` `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`, `retry_history=[]`, `retry_of_trial_id=null`, `failure_category=null`; `review_records.json` `trial_summary.workflow_status=pass`; `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`. **Objective `flashnh/common120_raw_space_nse_v001` = `0.42119978965037297` at `best_epoch=5`** (maximize); epoch-12 fixed-support score `0.3011203273126656`; **best-minus-final `0.12007946233770739`**; `best_score_10 = best_score_12 = 0.42119978965037297`; `late_gain_10_to_12=0.0`; `late_best=false`; runtime 11,389.8 s. W&B `run.summary` objective == `execution_provenance.objective_score` == review-record `objective_score` exactly; one finite objective-history row. `publication_state="not_published"` / `valid_result_order=null` in `review_records.json` is the downstream human-review ledger state — the execution-spine state captured before the in-run W&B bridge logs the objective, and a review-slice ordinal assigned only when a formal Bayesian review table is consolidated — not a defect or a W&B publication failure. The in-run bridge did publish the objective and `flashnh/valid=true` to run `ioo96j7p`, which is how the controller consumes the observation. No retry; no sealed access; Proposal 5 not requested or launched.

**P4's best-to-final decline is a diagnostic observation, not a fidelity-policy change.** P4's best−final `0.12008` is ~3× the next-largest (P2 `0.04042`) and coincides with the set-highest `learning_rate` (`8.2e-4` across all eight v2 configs) and an epoch-6 training-loss spike. It is treated as ONE observation. Because the screening objective is the best-epoch score across the 12 epochs, the controller receives P4 as a good observation regardless of the late decline. **The frozen 12 × 50,000 fidelity is unchanged and no early stopping is introduced.** Best epochs across P1–P4 are (1, 9, 9, 5) — no repeated early-peak pattern across the four Bayesian observations.

**Controller now holds exactly four valid completed Bayesian observations** (observations, not selected/promoted configurations; no causal hyperparameter effect is inferred from four adaptive observations): P1 `0.36621751839318467` (epoch 1); P2 `0.4388098707961096` (epoch 9); P3 `0.37530856722966427` (epoch 9); P4 `0.42119978965037297` (epoch 5). Together with the four independently-VALID random-control Wave-1 observations (R1 `0.36989789510584137`, R2 `0.43276757946464195`, R3 `0.3717623575075273`, R4 `0.42770033214795594`), **four valid Bayesian + four valid random-control v2 observations now exist.** The close-human-review-through-Proposal-4 phase is complete. Descriptive local review evidence (untracked, `.gitignore` `.scratch_local/`): `.scratch_local/post_p4_transition_review_v001/` — same-panel P1–P4 objective trajectories, per-arm screening-objective comparison (P1–P4 vs R1–R4), 6-D search-space coverage of the eight configs, and the exact source-value table.

**SHARED-A5 remains binding.** Screening-400 remains the economical Stage-1 v2 HPO / candidate-screening population; it is NOT authoritative for exact within-top-group ordering, absolute expected full-development NSE, checkpoint selection, or promotion, and the later full-development evaluation / checkpoint-selection / promotion gate remains mandatory. P4 was not part of the SHARED-A5 seven-configuration audit and does not reopen it; no new full-development evaluation was performed.

**Not authorized / not done by this closure.** No winner; no model/configuration promotion; no Proposal 5, 6, 7, or 8; no random-control Wave 2; no new W&B contact / controller draw / sweep mutation; no new training; no new full-development evaluation; no change to search space, objective, fidelity, screening population, or seed/sampling policy; no early stopping; no sealed / temporal-test / spatial-holdout / California access; no commit or push by this milestone. The next user decision is whether to authorize a bounded Bayesian Proposal 5–8 block (sequential) plus random-control Wave 2 (frozen manifest rows 4–7, runnable in parallel), followed by a paused eight-plus-eight campaign-health review. This factual closure is carried by the docs-only change that adds this entry and the matching `docs/FLASHNH_CURRENT_STATE.md` entry; no tracked source/config/test change.

> _(Note added 2026-09-08: the "no Proposal 5, 6, 7, or 8; no random-control Wave 2" clause of this closure is now superseded — a bounded sequential Bayesian Proposal 5–8 block and random-control Wave 2 (frozen manifest rows 4–7) were subsequently and explicitly user-authorized, ran at repo commit `c91a0ff`, and each completed VALID. See the "V2 Stage-1 six-axis campaign: post-P8 8-plus-8 campaign-health checkpoint" entry at the top of this log. That authorization changes none of this entry's Proposal-4 adjudication or the SHARED-A5 conclusions; a winner, promotion, and the formal near-12 scientific review remain not done and separately gated.)_

## 2026-09-07 — `[SHARED-A5]`: development-population Common-120 screening-adequacy audit CLOSED; screening-400 retained as the economical Stage-1 HPO screening population, NOT authoritative for exact top-group ordering or final promotion; Tier-C escalation NOT triggered; no winner, no promotion

**[CLOSED — SCREENING-ADEQUACY AUDIT ONLY; NO WINNER, NO MODEL/CONFIG PROMOTION, NO PROPOSAL 4, NO RANDOM-CONTROL WAVE 2, NO NEW W&B CONTACT, NO NEW TRAINING, NO NEW SEARCH SPACE, NO FULL-DEVELOPMENT MULTI-EPOCH CHECKPOINT SELECTION, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** The SHARED-A3 seven-configuration population-transfer audit (screening-selected `best_epoch` fixed per configuration; only the evaluation population changes from screening-400 to the canonical 2,307-basin development population) has been executed for all seven configurations and the prospectively-frozen SHARED-A3 §7 rubric applied. This entry records the user-authorized scientific conclusion; it is docs-only and launches no compute.

**Execution.** P1 (`sweep_v2_cfg_26daf2a8f293007dd60b`) reused unchanged from the qualified canary (canonical row SHA-256 `3166aba529ef780c0a3ce35aaed26ac54286dd04a0eb3ae18db2fb57c0190097`). P2/P3/R1/R2/R3/R4 each completed one full-development NeuralHydrology evaluation plus one canonical scoring pass under Slurm (GPU jobs `46112127`/`46112145`/`46112155`/`46112157`/`46112159`/`46112161` on `catfish`; dependent CPU scoring `46112140`/`46112154`/`46112156`/`46112158`/`46112160`/`46112162` on `glacier`; generic preflight `46112006`, 6/6 PASS; all twelve `COMPLETED 0:0`). Every canonical row: exactly 2,307 basins, 0 missing / 0 extra / 0 excluded; `canonical_completeness` / `canonical_population_verified` / `provenance_verified` all true; shared `membership_ids_sha256 397ab432…`, shared `contract_checksum_sha256 1100c736…`, `population_role development_train`, identical across all seven. Source/staged checkpoint, config, scaler bytes unchanged pre vs post evaluation. No W&B; no epoch reselection; no training. The initial replacement-run GPU launch failure was a purely operational sbatch-header issue corrected with no scientific change; final rows come only from the valid replacement executions. Evidence: `reports/devpop_audit_common120_seven_config_v001/` and `.scratch_local/devpop_audit_remaining_six_v001/evidence/devpop_audit_six_bundle_20260907T123328Z/`; large result pickles left on Moriah.

**Frozen comparison (committed aggregator `aggregate_devpop_audit_seven_rows`, `allow_fixture_rows=False`; output SHA-256 `590000b2af62ed608d6999885b7c374e96fa54f26ddead6d2a4a69573d9a9f7a`).** Full-development ranking by median Common-120 raw-space NSE: 1 R2 `0.431472951033149`, 2 P2 `0.4274593325275011`, 3 R4 `0.4266591028699196`, 4 R3 `0.36679743945469`, 5 P1 `0.36470379840322187`, 6 P3 `0.36272353973025173`, 7 R1 `0.36257972359430857`. Screening top-3 `{P2, R2, R4}` = full-development top-3 `{R2, P2, R4}` — **top-3 group membership unchanged**; internal order changed (P2↔R2 at ranks 1–2). Spearman `0.7857142857142857`, Kendall τ `0.6190476190476191`, 4 pairwise rank reversals. All seven full-minus-screening deltas negative, absolute range ≈ `0.00104` (R4) to `0.01259` (P3); largest absolute drops are the Bayesian configs P2 (`-0.01135`) and P3 (`-0.01259`). `interpretation.tier = null`, `escalation_required = false`: the sole mechanically-crisp SHARED-A3 §7 rule (Tier C = top-3 membership change) is **not triggered**. No absolute NSE-delta threshold is defined or introduced.

**Decision (user-authorized 2026-09-07).** Screening-400 is **adequate as the economical working screening population for continued Stage-1 v2 HPO / candidate screening.** Basis: the same three configurations form the top group under both populations, that group stays clearly separated from the remaining four, and no result changes the substantive conclusion about which configurations occupy the strong-candidate group. The audit does **not** establish screening-400 as authoritative for exact within-top-group ranking, absolute expected full-development NSE, checkpoint selection, or final promotion (P2/R2 swap ranks 1–2; four pairwise reversals; per-configuration transfer shifts vary; all seven full-population medians below their screening medians). Therefore screening-400 continues as the economical screening population, its exact within-top-group ranking is treated cautiously, screening scores alone are not used for final promotion, and the already-required later **full-development evaluation / checkpoint-selection / promotion gate remains mandatory**. Screening and full-development evaluation are not claimed equivalent; no causal claim is made that Bayesian optimization causes poorer population transfer. Characterization: top-3 stable; some Tier-B-type internal movement, but not decision-changing for continued screening use — the durable formal conclusion is that Tier-C escalation is not triggered and screening-400 is sufficient for the next optimization-screening stage.

**Not authorized by this closure.** No winner; no model/configuration promotion; no Proposal 4; no random-control Wave 2; no new W&B contact; no new training; no new candidate/search space; no full-development multi-epoch checkpoint selection; no sealed / temporal-test / spatial-holdout / California access. Those remain later user decisions. The next phase is a return to optimization planning, determined separately by a fresh review conversation. Carried as one docs-only commit (`docs/FLASHNH_CURRENT_STATE.md` + this log); no tracked source/config/test change.

> _(Note added 2026-09-07, later the same day: the "no Proposal 4" clause of this closure is now superseded — Proposal 4 was subsequently and explicitly user-authorized as a single sequential Bayesian proposal and completed VALID as Bayesian observation 4. See the "V2 Bayesian Proposal 4 adjudicated VALID" entry at the top of this log. That authorization is separate from this audit closure and changes none of the SHARED-A5 screening-adequacy conclusions. Random-control Wave 2 remains unlaunched and separately gated.)_

## 2026-09-07 — `[SHARED-A5]` Phase A: remaining-six development-population Common-120 audit execution plumbing CLOSED (configuration-generic per-entry preflight + one-entry canonical scorer + seven-row SHARED-A3 comparison collector + execution-time scaler provenance); Codex found one seven-row-collector provenance-binding defect, repaired and re-reviewed PASS; the six P2/P3/R1–R4 evaluations are still not launched; no seven-row comparison, no screening-adequacy conclusion, no winner

**[CLOSED — EXECUTION PLUMBING ONLY; NO PRODUCTION RUN, NO SCIENTIFIC COMPARISON RESULT, NO WINNER / PROMOTION / PROPOSAL 4 / WAVE 2 / SEALED ACCESS]** SHARED-A5 Phase A adds the minimum tracked, configuration-generic execution plumbing needed to make the remaining six development-population evaluations (P2/P3 Bayesian, R1–R4 random-control) reproducible and fail-closed. It does not touch the frozen SHARED-A3 scientific design and launches no compute. The producer/consumer vertical is closed for the remaining-six execution path.

**Implemented and tested — commit `f6ad90bd33b6aa05b697fa35a18997e0c9e786c7` (parent `2222a8094360718fac00c75c4e4e61c9df143ed0`).**
- `src/baseline/devpop_audit_preflight.py` — manifest-driven, configuration-generic per-entry preflight; every architecture/identity/period/population fact is derived from the validated frozen selection-manifest entry and `FROZEN_FIXED_CONFIGURATION_V2`, never from P1 constants.
- `src/baseline/devpop_audit_scoring.py` — thin one-entry canonical scoring/orchestration path binding one frozen manifest entry to one canonical audit row via the unmodified SHARED-A2 evaluator; fails closed on any entry/epoch/checkpoint mismatch.
- `src/baseline/devpop_audit_seven_row_aggregation.py` — seven-row SHARED-A3 comparison consumer (deltas, ranks, Spearman/Kendall, pairwise reversals, top-3 stability). Only the mechanically-crisp SHARED-A3 §7 rule is encoded (a top-3 membership change triggers Tier C escalation); no tie rule and no NSE-delta threshold are invented. Screening score/epoch are joined from the frozen manifest.
- `src/baseline/devpop_audit_eval_run_producer.py` — execution-time scaler byte provenance (`audit_execution_time_scaler_provenance` plus an optional `expected_scaler_sha256` gate). No historical screening-time scaler identity exists; this path records execution-time provenance only and does not claim a historical one.
- Vertical producer/preflight → evaluator/scorer → seven-row collector test plus focused regression tests.

**Independent review.** Codex initially found one material provenance-binding defect in the seven-row collector: it validated each row's outer identity against the frozen manifest entry but never checked the row's embedded `checkpoint_identity` and verified evaluator provenance, so a valid row could be relabelled to another configuration's identity while retaining the original nested provenance. Repaired by binding the embedded `checkpoint_identity` and provenance receipt (trial/configuration identity, checkpoint epoch, checkpoint filename, checkpoint SHA-256, provenance schema, `provenance_verified`) to both the row's own authoritative identity and the corresponding frozen manifest entry; the exact P1→P2 relabel is now rejected, and the vertical test no longer passes by cloning one row and relabelling only its outer fields. Finding-specific Codex re-review returned **PASS**. Final focused Phase-A test result: 212 passed, 1 pre-existing warning.

**Explicitly not decided / not executed.** The six P2/P3/R1–R4 development-population evaluations have still not been launched. There is no seven-row real scientific comparison, no screening-vs-full ranking-stability result, no screening-adequacy conclusion, no winner, no promotion, no full-population checkpoint-selection study, no Proposal 4 or random-control Wave 2 authorization, and no sealed / temporal-test / spatial-holdout / California access. No objective, search-space, fidelity, sampling-policy, or interpretation-rule change. The immediate next separately authorized step is the remaining-six production execution. This closure is carried as two commits: the implementation/test commit `f6ad90b` above and the docs-only commit that adds this entry.

## 2026-09-06 — `[SHARED-A5]`: development-population Common-120 audit production execution opened; canonical 2,307-basin support artifact materialized + verified; P1 audit-path qualification canary COMPLETE (passed every gate); per-basin evaluator performance defect diagnosed, repaired, and committed (`34138c27`), then qualified byte-identical on real P1 data (Slurm `46103139`); seven-entry selection manifest materialized on Moriah; P1 canary + evaluator-hardening qualification CLOSED; remaining six configurations not run; no winner, no promotion

**[IN PROGRESS — ONE OF SEVEN CONFIGURATIONS SCORED AS AN AUDIT-PATH CANARY; NOT THE SCIENTIFIC COMPARISON RESULT; NO WINNER / PROMOTION / PROPOSAL 4 / WAVE 2 / SEALED ACCESS]** SHARED-A5 begins the real screening-400 vs full-2,307-basin development-population audit designed in the 2026-09-05 SHARED-A3 entry and made implementation-ready in the 2026-09-05 SHARED-A4 entry. The SHARED-A4 "explicitly not done" list is now historical (see the note appended to that entry below and to the SHARED-A4 current-state entry).

**Canonical Common-120 support artifact — materialized and verified.** `common120_devpop_audit_support_contract_v001.json`: file SHA-256 `6868a1b2cb11454b538deda225369993b7a70bf06876ee3311d895e9712dc339`, internal canonical checksum `1100c736693f2db3dd15f34cfdd89da6c06f59320b9afd0d3a78cfc2427ed46b`. Built once via `common120_support_builder.build_common120_support_for_development_population`; canonical development population membership-ids SHA-256 `397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f` (2,307 basins, `development_train`); lead 6, target `qobs_mm_per_h_lead06`, 2024 validation window, seq-length floor 120, zero zero-support basins. Checksum-pinned and shared unchanged across all seven configurations.

**Seven-entry checkpoint-selection manifest — populated, frozen, and materialized on Moriah.** `.scratch_local/devpop_audit_a5/devpop_audit_selection_manifest_v001.json`, materialized byte-identically for the production audit at `/sci/labs/efratmorin/omripo/Flash-NH/runs/devpop_audit_common120_v001/devpop_audit_selection_manifest_v001.json`: file SHA-256 `4ce75f1e7fb74becf765ab59e17ffdaea44f2dd5f71cf827468e87388b9ac1a0`, internal order-independent `manifest_sha256` `3b1a471164d6d85dd0071f45c069f9c5619ad89e3f4fafc269a8fb23ae19b9f9`. The committed `load_devpop_audit_selection_manifest` validator passes: exactly seven entries — P1/P2/P3 (Bayesian {1,2,3}) + R1/R2/R3/R4 (random-control {1,2,3,4}); no duplicate trial/config identities; per-entry frozen screening score, `screening_best_epoch`, `checkpoint_filename`, and `checkpoint_sha256` present and grammar-cross-checked. The Moriah copy carries the same file SHA-256 and is shared and immutable across all seven configurations.

**P1 audit-path qualification canary — COMPLETE.** Configuration `sweep_v2_cfg_26daf2a8f293007dd60b` (Bayesian Proposal 1); screening-selected `best_epoch=1`; checkpoint `model_epoch001.pt` SHA-256 `71c920e2e8afa155c24f2083c226bd488fe1413709eddc502b09ea834f63a763`.
- Two producer defects were found and repaired, both committed before this milestone's patch: (1) frozen PT dynamic inputs were omitted from the prepared audit run dir — `012ffd6`; (2) a reused pilot setting `validate_n_random_basins=1000` silently truncated the intended 2,307-basin evaluation — `4bce760`. The corrected P1 NeuralHydrology full-development evaluation is Slurm job `46099909` (`COMPLETED`); its result object contains exactly the canonical 2,307 basins (set equality, membership-SHA match, 0 missing / 0 extra).
- Canonical scoring is Slurm job `46101232`, which passed Gates 0–7 (identity preflight, canonical expected-population spec, result-object membership, result shape, provenance receipt, canonical contract validation, `evaluate_devpop_common120_audit_row(require_canonical=True)`, paired comparison). Row: `canonical_completeness=true`, `canonical_population_verified=true`, `provenance_verified=true`, `n_basins_evaluated=2307`, `n_basins_excluded=0`, full-development P1 median Common-120 raw-space NSE `0.36470379840322187`.
- Paired observation (one data point): screening-400 P1 median `0.36621751839318467`; full-2,307 P1 median `0.36470379840322187`; signed delta (full − screening) `-0.0015137199899628029`. This is a technical audit-path qualification plus a single paired point; it does not on its own establish whether the screening-400 population is globally adequate, and it does not modify the SHARED-A3 §7 prospectively-frozen interpretation rubric (top-3 membership change remains the escalation criterion).

**Evaluator performance defect — diagnosed from code, repaired, and committed as `34138c27` ("Harden devpop audit evaluator").** `deserialize_contract_support` unconditionally re-ran `validate_devpop_audit_contract`, whose checksum step re-serializes (`json.dumps`, sorted keys) and SHA-256s the entire ~contract-sized payload; the SHARED-A2 evaluator calls `deserialize_contract_support` once per basin, so for the canonical 2,307-basin contract the whole payload was re-serialized and hashed ~2,307 times — an O(N_basins × contract_size) pathology (Gate 6 evaluator wall time 7,763.6 s ≈ 2.16 h for P1). Repair (additive, semantics-preserving): a new **private, internal** fast accessor `_deserialize_contract_support_prevalidated(contract, basin_id)` in `src/baseline/devpop_common120_audit_contract.py` (underscore-prefixed, deliberately excluded from `__all__`, not a public unvalidated entry point) does only the O(1) membership check + shared date-array decode, and is used by `_basin_support_metrics` in `src/baseline/devpop_common120_audit_evaluator.py` because `evaluate_devpop_common120_audit_row` already fully validates the immutable contract once at its boundary. That evaluator now creates exactly one local plain-dict snapshot (`validated_contract = dict(contract)`), validates that object, and consumes that same validated snapshot for every subsequent contract read (identity checks, target/lead/period, the per-basin support accessor, the completeness gate, the returned identity/checksum fields) — it never validates one mapping and later consumes another. `deserialize_contract_support` keeps its public scientific meaning as the safe, validating accessor (validate, then delegate to the private helper). The full contract validator is now invoked a small constant number of times per audit row (boundary + completeness gate), independent of basin count. Nothing scientific/evaluator-semantic changes: schema, checksum, canonical population identity, Common-120 support identity, provenance verification, timestamp matching, completeness, finite-NSE, zero-exclusion, and sealed-scope protections are all still enforced before any successful canonical row. New focused regression tests (semantic-identity of the fast path, tampered-contract still fails before a row, misuse raises `DevpopAuditContractError`, and a validator-invocation-count check that does not scale with basin count, the private helper's absence from `__all__`, and a check that the evaluator consumes its validated local snapshot rather than re-reading a caller-supplied Mapping) plus adjacent regression tests pass.

**Real-data equivalence qualification — COMPLETE and PASSED.** CPU-only Slurm job `46103139` (`COMPLETED 0:0`, elapsed `00:11:53`; no GPU, no NeuralHydrology inference, P1 run directory untouched) re-scored real P1 through the optimized evaluator at `34138c27` and reproduced the pre-hardening result exactly: `nse_median == 0.36470379840322187`, contract internal checksum `1100c736…`, membership-ids SHA-256 `397ab432…`, checkpoint SHA-256 `71c920e2…`, P1 result SHA-256 `c88a9b8d…`, `canonical_completeness` / `canonical_population_verified` / `provenance_verified` all true, 2,307 evaluated, 0 excluded, zero non-finite sim at admitted support. Full canonical audit-row structural equality against the pre-hardening reference row (Slurm `46101232`): differing paths `[]`, all 2,307 per-basin rows deep-equal, aggregate / provenance / completeness deep-equal, 28/28 explicit equivalence checks passed; the new canonical row is byte-identical to the reference (SHA-256 `3166aba529ef780c0a3ce35aaed26ac54286dd04a0eb3ae18db2fb57c0190097`). Optimized/pre-hardening evaluator call time `649.370466709137 s` vs `7763.612004041672 s` (speedup `11.955597616543768`, ~12×) — engineering evidence for durable provenance, not a new scientific acceptance threshold. The evaluator optimization is qualified on real P1 data as scientifically equivalent; the P1 audit-path canary and the evaluator-hardening qualification are CLOSED. Compact evidence: Moriah `/sci/labs/efratmorin/omripo/Flash-NH/evidence/devpop_audit_p1_equivalence_46103139/`, local `.scratch_local/devpop_audit_a5/evidence_devpop_audit_p1_equivalence_46103139/`.

**Explicitly not decided / not executed.** The campaign is ready for the remaining six P2/P3/R1–R4 development-population evaluations, but those six have not been launched; no seven-row aggregation; no screening-vs-full ranking-stability result; no screening-adequacy conclusion; no winner; no configuration promotion; no full-population checkpoint-selection study; no Proposal 4 or random-control Wave 2 authorization; no sealed / temporal-test / spatial-holdout / California access; no change to objective, search space, fidelity, sampling policy, or interpretation rules. The evaluator-hardening patch (`src/baseline/devpop_common120_audit_contract.py`, `src/baseline/devpop_common120_audit_evaluator.py`, `tests/test_devpop_common120_audit_contract.py`, `tests/test_devpop_common120_audit_evaluator.py`) was committed as `34138c27` on `master`; the real-data equivalence qualification recorded above was run against that commit, and this factual closure is carried by the docs-only commit that adds this update.

## 2026-09-05 — `[SHARED-A4]`: LOCAL/SYNTHETIC development-population Common-120 audit orchestration implementation closed and independently reviewed PASS (seven-entry selection-manifest contract + audit evaluation-run producer + vertical producer→A2 path); no real checkpoints, no real artifact, no execution

**[CLOSED — LOCAL/SYNTHETIC IMPLEMENTATION READINESS ONLY; NOT THE SCIENTIFIC AUDIT; NO REMOTE/W&B/SLURM/NH/SEALED ACCESS]** This closes SHARED-A4 implementation readiness for the seven-configuration screening-400 vs full-2,307-basin development-population audit designed and frozen in the 2026-09-05 SHARED-A3 entry below. It does not open, run, or conclude the scientific audit itself; that remains SHARED-A5+ gated work requiring separate authorization.

**What was implemented (four new files, local/synthetic tests only).** `src/baseline/devpop_audit_selection_manifest.py`, `src/baseline/devpop_audit_eval_run_producer.py`, `tests/test_devpop_audit_selection_manifest.py`, `tests/test_devpop_audit_eval_run_producer.py`.
- One atomic seven-entry checkpoint-selection manifest contract: Bayesian proposals 1–3 + frozen random-control Wave-1 rows 0–3 (`proposal_order` 1–4); exact, fail-closed composition.
- Manifest identity is hash-pinned (`manifest_sha256`, order-independent over the seven entries); recorded `screening_best_epoch` is carried through, never recomputed.
- Fail-closed checkpoint identity: `checkpoint_filename` must equal the existing `weight_stem(screening_best_epoch) + ".pt"` convention (reused, not duplicated); filename, SHA-256, and source bytes are verified before any copy/rename.
- Audit-specific evaluation-run producer consumes the validated full seven-entry manifest plus an entry selector, proves selected-entry membership, preserves the exact `selection_manifest_sha256` into its persisted run manifest, prepares the full-development validation configuration using existing lower-level machinery (freshly re-derived development population), and verifies canonical population, target, lead 6, the 2024 validation period, screening configuration identity against the loaded fixed-support contract, checkpoint identity, and copied scaler/checkpoint provenance.
- One vertical local/synthetic path demonstrated: validated seven-entry manifest → selected member → audit evaluation-run producer → persisted manifest/checkpoint/config provenance → A2 provenance receipt → existing unmodified A2 evaluator → one canonical synthetic audit row.

**Independent review.** First Codex review found two material provenance defects — (1) the producer was not tied to the exact atomic seven-entry manifest (it accepted an arbitrary individually-valid standalone entry); (2) `screening_best_epoch` was not bound to the source checkpoint filename/epoch. Both were repaired at a minimal, additive level: the producer now takes the validated full seven-entry manifest plus an entry selector, proves the selected entry's membership, and carries the exact `selection_manifest_sha256` into its persisted run manifest; the selection-manifest entry validator now fail-closed requires `checkpoint_filename == weight_stem(screening_best_epoch) + ".pt"` before any copy/rename. Focused Codex re-review returned **PASS** — exact seven-entry manifest binding closed, epoch/checkpoint mismatch closed, vertical producer→A2 contract closed, no new material defect.

**Test evidence (not rerun for this documentation closure).** 22 SHARED-A4 tests passed; 206 relevant regression tests passed.

**Explicitly not decided / not executed — SHARED-A5+ gated, separate authorization required.** No recovery of the seven real training-run/checkpoint locations; no real checkpoint hashes computed or frozen; no real populated seven-entry selection manifest; no canonical real 2,307-basin Common-120 support artifact materialized; no Moriah/h2o/W&B/Slurm contact; no NeuralHydrology execution; no canary; none of the seven real development-population evaluations; no real audit-row aggregation; no scientific comparison result; no winner selection or configuration promotion; no sealed-scope access; no Proposal 4 or random-control Wave 2 authorization; no change to objective, search space, fidelity, sampling policy, or scientific interpretation rules.

> **HISTORICAL / SUPERSEDED by the 2026-09-06 SHARED-A5 entry above.** This "not executed" list was accurate on 2026-09-05. Since then the canonical 2,307-basin Common-120 support artifact has been materialized and verified, the seven-entry selection manifest has been populated and passes the committed validator, and the P1 audit-path qualification canary has run end to end on real NeuralHydrology output (Slurm 46099909 → scoring 46101232). Still not done: the remaining six evaluations, the seven-row aggregation, any screening-vs-full conclusion, any winner/promotion, Proposal 4 / Wave 2, and any sealed-scope access. The SHARED-A4 design/review/scope content in this entry otherwise stands.

**Scope of this closure.** SHARED-A4 closes as six files together: the four reviewed implementation/test files (`src/baseline/devpop_audit_selection_manifest.py`, `src/baseline/devpop_audit_eval_run_producer.py`, `tests/test_devpop_audit_selection_manifest.py`, `tests/test_devpop_audit_eval_run_producer.py`) plus the two documentation updates (`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md`). No other files.

## 2026-09-05 — `[SHARED-A3]`: development-population Common-120 audit scientific-entry and producer-contract design freeze closed (documentation only); SHARED-A4/A5 milestone boundary corrected

**[CLOSED — DOCUMENTATION-ONLY DESIGN FREEZE; NO PRODUCTION AUDIT, NO CHECKPOINT-HASH POPULATION, NO REMOTE/W&B/SEALED ACCESS]** This closure freezes the scientific question and the producer/consumer design for the seven-configuration screening-400 vs full-2,307-basin development-population audit, closing the gap the 2026-09-02/2026-09-03 entries below left explicitly open. Full detail lives in `docs/stage1_devpop_common120_audit_contract_v001.md` (new file); this entry records only the decision summary. No code, test, config, manifest, launcher, evidence bundle, W&B state, or remote run output was touched.

**Decisions recorded.**
- The audit isolates population transfer only: each of the seven valid v2 configurations' screening-selected `best_epoch` checkpoint is held fixed while only the evaluation population changes (screening-400 -> canonical 2,307). It does not select a winner, does not determine what full-population validation itself would select, and does not promote. The diagnostic `devpop_audit` objective scope stays separate from the `common120_raw_space_nse_v001` optimizer objective.
- Screening-selected `best_epoch` is explicitly **not** automatically authoritative for eventual promotion; a full-population, multi-epoch checkpoint-selection study is mandatory before any promotion decision and may be escalated earlier if this audit shows meaningful instability.
- A single seven-entry, hash-pinned checkpoint-selection manifest design is frozen (fields + authority per field); it is **not populated** with real checkpoint paths/hashes in this closure.
- `common120_support_builder.build_common120_support_for_development_population` is confirmed the sole canonical Common-120 support builder, built once and reused unchanged and checksum-pinned across all seven configurations; not materialized in this closure.
- The producer -> SHARED-A2-consumer vertical path is frozen. Neither `pilot_full_validation.build_pilot_full_validation_bundle` nor `nh_seed_evaluation.prepare_development_population_eval_run_dir` is frozen as the reused producer unchanged (wrong scope / non-authoritative marker semantics respectively); SHARED-A4 must build an additive producer atop lower-level shared primitives with explicit target/lead/period/population/checkpoint cross-checks.
- A thin seven-row aggregation contract is frozen (exact seven identities, shared contract checksum, shared population identity, per-row completeness and provenance, screening score/epoch joined from the manifest — never reconstructed from audit output).
- A pre-result interpretation rubric is frozen **prospectively**, before any full-population number exists: required reporting dimensions (median NSE both populations, signed/absolute delta, rank, Spearman, Kendall, pairwise reversals, top-3 stability, basin-level diagnostics) plus three escalation tiers (materially stable / investigate / materially misleading) keyed on **top-3 membership change**, not an ad hoc NSE-delta threshold decided after seeing results.
- Fail-closed failure/restart/overwrite principles are frozen (no partial row, no silent exclusion, no silent overwrite, verified-complete reuse permitted, mismatched identity requires a fresh output).
- **Milestone boundary corrected.** SHARED-A4 is now scoped as local/synthetic implementation only — no Moriah/h2o/W&B/Slurm contact, no real checkpoint hash/path population, no real Common-120 2,307-basin artifact, no real NH run. SHARED-A5 (new, separately gated) is the future milestone for real evidence recovery, real artifact materialization, and production execution, beginning only after SHARED-A4 is reviewed/closed and remote activity is explicitly authorized.

**Explicitly not decided / not executed.** No checkpoint paths or hashes populated; no Common-120 2,307-basin artifact materialized; no producer implemented; no real NH run; no Moriah/h2o/Slurm/W&B contact; no sealed-scope access; no winner, promotion, or causal hyperparameter conclusion; no change to search space, objective, fidelity, or sampling policy; Proposal 4 and random-control Wave 2 remain unlaunched and separately gated.

**Scope of this closure.** Adds `docs/stage1_devpop_common120_audit_contract_v001.md` and this documentation update (`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md`). No other files. Not committed or pushed by this task.

## 2026-09-03 — `[SHARED-A1]` + `[SHARED-A2]`: LOCAL reusable development-population Common-120 audit foundation closed (contract + one-configuration consumer seam + explicit checkpoint/result provenance receipt); production audit orchestration, checkpoint selection, the real 2,307-basin audit, and acceptance criteria remain future gated work

**[CLOSED — LOCAL FOUNDATION ONLY; NO PRODUCTION AUDIT, NO REMOTE/W&B/SEALED ACCESS]** The screening-400 vs full-population development-validation audit's implementation is no longer wholly undefined. This closure records the two local increments that establish its reusable foundation and commits the reviewed A2 patch plus this documentation. No remote compute, W&B, sealed-scope, or scientific next-step action occurred.

**Decision / status now closed.**
- The canonical development-population Common-120 audit contract and its strict fail-closed completeness boundary (`[SHARED-A1]`, already committed at HEAD `ffc798b`): explicit `ExpectedPopulationSpec`, diagnostic `common120_raw_space_nse_devpop_audit_v001` contract, frozen per-basin admitted-timestamp support, completeness gate that forbids any excluded basin.
- The local one-configuration audit consumer/evaluator seam (`[SHARED-A2]`, `src/baseline/devpop_common120_audit_evaluator.py` + focused test), turning explicit caller-supplied trial/checkpoint identity + an already-produced NH period-results artifact + the A1 contract into one audit row via the qualified raw-space path (`derive_basin_area_km2_from_netcdf`, `evaluate_basin_raw_space`, `aggregate_raw_space_metrics`) reused verbatim and the A1 completeness gate; exact Common-120 support alignment with no silent realignment or truncation.
- An explicit producer→consumer provenance-receipt contract binding trial id, configuration id, period, checkpoint epoch, checkpoint filename/SHA-256, and canonical period-results relative path/SHA-256; the consumer re-hashes and verifies the actual checkpoint and result-artifact bytes fail-closed before emitting a row.
- Synthetic vertical integration through the real qualified raw-space helpers (not monkeypatched), preserving fixture-vs-canonical label separation; canonical completeness recognised only through A1's gate, with no forgeable row-level canonical assertion.
- Interface / Consumer Contract Gate: CLOSED after independent review (two material interface defects found — result↔checkpoint/trial provenance gap; forgeable canonical-row assertion), one consolidated correction resolving both, and targeted re-review (no new material regressions). Focused A2 tests: 18 passed.

**Explicitly not decided / not executed.**
- No checkpoint-selection rule (which checkpoint(s) to audit).
- No production evaluation/inference runner or orchestration; no real producer provenance-receipt emission run.
- No actual seven-configuration 2,307-basin development-validation audit; no real evaluation result.
- No compute/remote plan; no Moriah synchronization, Slurm execution, h2o work, or W&B contact.
- No audit acceptance threshold or ranking-stability interpretation criterion.
- No sealed temporal-test / spatial-holdout / California access.
- No winner, promotion, or causal hyperparameter conclusion; no search-space, objective, fidelity, candidate-space, or sampling-policy change.
- Proposal 4 and random-control Wave 2 remain unlaunched and separately gated. The seven-configuration screening ranking remains provisional and descriptive.

**Scope of this closure.** Adds `src/baseline/devpop_common120_audit_evaluator.py` and `tests/test_devpop_common120_audit_evaluator.py` (the already-reviewed local A2 patch) plus this documentation update (`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md`). Committed as `Close development-population Common-120 audit seam` and pushed to `origin/master`. No other files.

## 2026-09-02 — V2 Proposal 3 adjudicated VALID (Bayesian observation 3); random-control Wave 1 (frozen rows 0–3) independently adjudicated VALID; seven valid v2 configurations now exist; screening-400 vs full-population audit is the next gate; Proposal 4 and random Wave 2 remain unlaunched and separately gated

**[CLOSED — DOCUMENTATION-ONLY CLOSURE; NO WINNER, NO PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE]** Two v2 Stage-1 validation-optimization executions that ran concurrently at exact commit `b4fe5eda96f15276354fa4de882c1291c93710a7` have completed and been independently adjudicated by read-only scientific + operational completion review. This entry records their results and supersedes the earlier dated "Proposal 3 is not launched" / "random Wave 1 remains unlaunched" statements below (which remain valid as historical, dated notes and are not rewritten). No code, test, config, manifest, launcher, evidence bundle, W&B state, or remote run output was changed in this closure.

**LANE B — Proposal 3 (VALID, v2 Bayesian observation 3).** Controller `omri-porat1-huji/flashnh-stage1/wta85z3b`; W&B run `voo2a4i1` (`finished`, `flashnh/valid=true`); Slurm job `46017631` (`catfish`/`catfish-02`, one NVIDIA L4, `COMPLETED 0:0`, runtime `02:52:51`). `search_arm=bayesian`, `proposal_order=3`, `execution_generation=1`, `configuration_id=sweep_v2_cfg_00be6b4182e764f24f15`, `trial_id=…__bayesian__proposal003__sweep_v2_cfg_00be6b4182e764f24f15__mf12x50000__seedA967139__attempt001`; Seed A `967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`. `execution_provenance.json` `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`, `retry_history=[]`, `retry_of_trial_id=null`; `review_records.json` `trial_summary.workflow_status=pass`, `failure_category=null`. Launch-manifest SHA-256 `7b96c3636a13b1c76a3c9c33ba49d2c2dd3648eccedb7017efeb2e239d8d95c8`; generated NH config SHA-256 `ef134d8b2dd9cd4b37e1caecabcd150554d45b78776ab410fafb94c4ba336d72`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (400 basins). Six proposed axes (one Bayesian observation, not selected/promoted): `learning_rate=0.00049221944330504037`, `hidden_size=256`, `embedding_dropout=0.32902259001994533`, `output_dropout=0.37382255853365531`, `batch_size=256`, `seq_length=60`. Coverage: 12 checkpoints + 12 optimizer states; a direct-count evidence supplement confirms exactly 50,000 actual optimizer updates every epoch (cumulative 600,000, from per-parameter `state['step']`) and exactly the frozen 400 screening basins every epoch (per-epoch `validation_results.p` sorted-id SHA-256 `3d7203b134987de9ab9d2571b22808252a82e82edc2579169a575ada0b97d0ab` = frozen `validation_basins.txt`, identical across all 12 epochs, no duplicate/missing/extra); screening PASS epochs 1–12; fixed- and natural-support evaluations complete and finite; `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`. Objective **`0.37530856722966427` at epoch 9**; epoch-12 **`0.36099580201812653`**; best-minus-final **`0.014312765211537737`**; `late_gain_10_to_12=0.0`; `late_best=false`; runtime 10,264.16 s; maximum fixed/natural-support epoch-wise divergence ≈ `0.005318` at epoch 4. W&B: one finite objective row; summary/history/provenance/review agree within float representation. `publication_state="not_published"` / `valid_result_order=null` is the downstream human-review ledger state, not a defect. No retry; no sealed access; Proposal 4 not requested or launched.

The controller now holds exactly three valid completed Bayesian observations (observations, not selected/promoted configurations; no causal hyperparameter effect is inferred from three adaptive observations): P1 `0.36621751839318467` (epoch 1); P2 `0.4388098707961096` (epoch 9); P3 `0.37530856722966427` (epoch 9).

**LANE R — random-control Wave 1 (frozen rows 0–3, all four independently VALID).** Frozen manifest `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json`, byte SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`, frozen **after Bayesian observation 1** (scientifically independent of Proposal 1; **not** a fully pre-outcome-frozen prospective control). Wave 1 = frozen rows 0–3. All four trials: ran from `b4fe5eda…`; `search_arm=random_control`; `execution_generation=1`; Seed A `967139`; fidelity `mf12x50000`; 12 epochs; exactly 50,000 actual optimizer updates per epoch; exactly the frozen 400 screening basins per epoch; 12/12 screening evaluations; no retry; `wandb_sweep_id=None` and zero W&B contact; `sealed_scope=false`; independently adjudicated VALID (no row's classification depended on another's). Deployed output root `/sci/labs/efratmorin/omripo/Flash-NH/data/stage1_phase_b_sweep_v2_six_axis_random_control_v001/wave1_20260901T154518Z`.

- Row 0: `proposal_order=1`, job `46018446`, `COMPLETED 0:0`, elapsed `02:25:28`, `configuration_id=sweep_v2_cfg_a476ab2b0f9fb7b42863`; `learning_rate=0.00038637832918302144`, `hidden_size=256`, `embedding_dropout=0.16324049036760591`, `output_dropout=0.32315075660579679`, `batch_size=256`, `seq_length=60`; best `0.36989789510584137` at epoch 10, epoch-12 `0.36001047867320574`, best-minus-final `0.009887416432635632`, max fixed/natural divergence ≈ 0.00633 (epoch 4).
- Row 1: `proposal_order=2`, job `46018447`, `COMPLETED 0:0`, elapsed `02:22:54`, `configuration_id=sweep_v2_cfg_5f9f8c5442fb1200d68e`; `learning_rate=0.00013016182151779704`, `hidden_size=64`, `embedding_dropout=0.19310104981894816`, `output_dropout=0.31371031433387786`, `batch_size=512`, `seq_length=108`; best `0.43276757946464195` at epoch 6, epoch-12 `0.4003737377555962`, best-minus-final `0.032393841709045745`, max divergence ≈ 0.00286 (epoch 11).
- Row 2: `proposal_order=3`, job `46018448`, `COMPLETED 0:0`, elapsed `02:16:35`, `configuration_id=sweep_v2_cfg_54476936ed984e3a4d64`; `learning_rate=0.00027138903592439174`, `hidden_size=64`, `embedding_dropout=0.27494538782218808`, `output_dropout=0.19665000313541278`, `batch_size=512`, `seq_length=60`; best `0.3717623575075273` at epoch 5, epoch-12 `0.35945905704764963`, best-minus-final `0.012303300459877653`, max divergence ≈ 0.01348 (epoch 3).
- Row 3: `proposal_order=4`, job `46018449`, `COMPLETED 0:0`, elapsed `02:14:49`, `configuration_id=sweep_v2_cfg_54d75cc3479d174bfa7e`; `learning_rate=0.00025723895769944868`, `hidden_size=128`, `embedding_dropout=0.21073170668108956`, `output_dropout=0.29293576343030359`, `batch_size=128`, `seq_length=108`; best `0.42770033214795594` at epoch 5, epoch-12 `0.4217216973619983`, best-minus-final `0.005978634785957615`, max divergence ≈ 0.00307 (epoch 5).

All four `late_gain_10_to_12=0.0`, `late_best=false`. Descriptive best-score ordering within Wave 1: row 1 > row 3 > row 2 > row 0 (descriptive only — not a selection, no winner, no manifest redraw, no single-axis causal effect).

**Bounded shared scientific conclusions (recorded).**
1. There are now seven valid, materially varied v2 configurations: three sequential Bayesian observations and four frozen IID random-control observations.
2. The seven best Common-120 objectives span approximately 0.3662 to 0.4388.
3. Provisional descriptive best-score order across all seven: Bayesian Proposal 2 `0.4388098707961096` > random row 1 `0.43276757946464195` > random row 3 `0.42770033214795594` > Bayesian Proposal 3 `0.37530856722966427` > random row 2 `0.3717623575075273` > random row 0 `0.36989789510584137` > Bayesian Proposal 1 `0.36621751839318467`.
4. This ranking is provisional and restricted to the 400-basin screening subset.
5. The four random draws are materially varied across multiple axes, including learning rate, hidden size, batch size, dropout, and sequence length.
6. These results do not justify a winner declaration, model promotion, a causal hyperparameter-effect claim, or any change to the search space, objective, fidelity, or sampling design.
7. The approved trigger for comparing screening-400 with the full development-validation population was approximately 3–5 materially different valid configurations.
8. The campaign now has seven valid configurations because Proposal 3 and Wave 1 executed concurrently. This is a bounded operational overshoot, not a policy failure.
9. The screening/full-population audit is now due and should occur before authorizing further Proposal-4 or Wave-2 execution.
10. Proposal 4 and random Wave 2 remain unlaunched and separately gated.

The audit's implementation, checkpoint-selection rule, compute plan, and acceptance threshold are deliberately not predefined in this closure; they require a new inspected planning milestone.

**Evidence (untracked per `docs/repo_policy.md`; local + Moriah).** Proposal 3: `.scratch_local/v2_proposal3_completion_b4fe5ed_46017631_20260901T201745Z/` (22-file bundle, `SHA256SUMS.txt` verified 22/22 OK) plus immutable sibling `supplement_direct_counts_20260901T204205Z/` (`SUPPLEMENT_SHA256SUMS.txt` verified OK; the original `SHA256SUMS.txt` was not modified). Wave 1: `.scratch_local/v2_random_control_wave1_completion_b4fe5ed_20260901T203307Z/` (`CHECKSUMS.txt` verified 12/12 byte-identical against the Moriah copies; per-row `execution_provenance.json` / `review_records.json` / `generation_manifest.json` and `cross_row_summary.md`).

**Not done / not authorized in this closure.** No winner, no model selection or promotion, no causal hyperparameter inference, no manifest redraw, no change to search domain / fidelity / objective / sampling design / promotion policy. No W&B contact or mutation, no Slurm submission, no Moriah synchronization, no training or evaluation, no sealed temporal-test / spatial-holdout / California access, no Common-120 regeneration. Proposal 4 and random Wave 2 remain unlaunched and separately gated. This closure edits only the two documentation files (`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md`); no commit or push is performed by the closure task.

## 2026-09-01 — V2 production Proposal 2 adjudicated VALID and recorded as Bayesian observation 2; a separate execution step from Proposal 1; proposed axes are one observation, not a selected/promoted configuration; no winner, no hyperparameter-effect inference; Proposal 3 and random Wave 1 remain separately gated

**[CLOSED — TWO VALID v2 PRODUCTION TRIALS]** The second real Bayesian proposal from the accepted v2 production controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) executed to completion at exact commit `0090e94606383209ec9cb58e5dec6295e9bc5179` (Slurm job `46013192`, `catfish`/`catfish-04`, one NVIDIA L4, 8 CPU / 128 GB, `COMPLETED 0:0`, `02:37:07`, MaxRSS.batch `83,463,732K` ≈ 79.6 GiB, TotalCPU `02:36:43`; W&B run `y4przhjs` `swept-sweep-2`, terminal state `finished`; controller run count exactly 2). A read-only scientific + operational completion review adjudicates it **VALID**.

**Decisions recorded.** (1) **Proposal 2 is VALID and counts as v2 Bayesian observation 2.** `execution_provenance.json` `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`; `review_records.json` `trial_summary.workflow_status=pass`, `failure_category=null`. (2) **The six proposed axes are one Bayesian observation — not selected, promoted, or winning hyperparameters:** `learning_rate=0.0007223610500908302`, `hidden_size=128`, `embedding_dropout=0.27237327958287133`, `output_dropout=0.3494365141157241`, `batch_size=128`, `seq_length=120` (raw controller axes ≡ normalized ≡ W&B run config; `seq_length` on the `q_uniform(48,120,12)` grid, upper endpoint). (3) Identities: `proposal_order=2`, `execution_generation=1`, `configuration_id=sweep_v2_cfg_dd9f7b847381f637439d`, `proposal_id=…__bayesian__proposal002`, `trial_id=…__proposal002__sweep_v2_cfg_dd9f7b847381f637439d__mf12x50000__seedA967139__attempt001`; Seed A `967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`. Launch-manifest canonical SHA-256 `f48d5ef57d9c0eb3188a77354f9c79c512b8068ba3ba306c6fe200751b064397`; generated NH config SHA-256 `775e1ee67eb4bd352716bb361cc99414cf7d8f408c45c0acd5e41f968c7ffd2d`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (400 basins). Only two v2 production agent jobs have ever existed (`46009495`, `46013192`) — no retry, no duplicate, no replacement. (4) **Execution coverage is complete under the frozen fidelity:** exactly 12 checkpoints and 12 optimizer states (epochs 1–12); exactly 50,000 optimizer updates per epoch (cumulative 600,000; tfevents last global step 600,000), all cap-compliant; screening PASS with 400/400 basins for epochs 1–12; fixed-support Common-120 and natural-support raw-space evaluations complete and finite for epochs 1–12; `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`. (5) **Objective `0.4388098707961096` at epoch 9** (`best_epoch=9`); **epoch-12 fixed-support score `0.3983907128864448`**; **best-minus-final `0.04041915790966483`**; `best_score_10 = best_score_12 = 0.4388098707961096`; `late_gain_10_to_12=0.0`; `late_best=false`. (6) **Fixed-support and natural-support 12-epoch trajectories are identical at every epoch (maximum divergence `0.0`).** This is expected: `seq_length=120` equals the frozen Common-120 120-hour common-support floor, so each screening basin's naturally-available window coincides with its frozen support window. It is not a defect and does not alter the objective, which is the fixed-support Common-120 median NSE. (7) **W&B publication equality:** the published metric `flashnh/common120_raw_space_nse_v001 = 0.4388098707961096` is exactly equal across `run.summary`, `run.history()`, `execution_provenance.objective_score`, and the review record — no float-repr difference; `flashnh/valid=true`; `flashnh/trial_id` matches; `scan_history` 1 row. (8) **Descriptive Proposal-1 comparison only:** P1 best `0.36621751839318467` at epoch 1 vs P2 best `0.4388098707961096` at epoch 9, difference ≈ `+0.0725923524` in favour of P2 (epoch-12 difference ≈ `+0.0512528762`); P2 is materially higher on the optimizer objective and improves over training whereas P1 never beats epoch 1. **With only two observations, no causal hyperparameter effect is inferred and no winner is declared.** (9) No sealed-scope access, no retry (`retry_history=[]`, `retry_of_trial_id=null`), no second run, no Proposal 3, and no change to search domain, fidelity, objective, or promotion policy.

**Evidence.** Compact untracked local bundle `.scratch_local/v2_proposal2_completion_0090e94_46013192_20260901T140200Z/` (37 files incl. consolidated `SHA256SUMS.txt`; `adjudication_summary.{json,md}`, `proposal1_vs_proposal2.md`, `trajectory_table.txt`, `BOUNDARY_AND_COUNTERS.txt`, `attempt_execution_provenance.json`, `attempt_review_records.json`, `attempt_generation_manifest.json`, `optimizer_update_counts.json`, checkpoint/optimizer/eval inventories, `wandb_readonly.json`, `slurm_sacct.txt`, NH `output.log`/`config.yml`, agent log head/tail/keylines). Local checksum verification 36/36 OK, 0 failures. Read-only Moriah collection scratch left under `$HOME/tmp/` (home, not repo). Untracked per `docs/repo_policy.md`. One accepted non-blocking limitation (identical to Proposal 1): `gpu_hours` / `operations.slurm_job_id` / `operations.slurm_state` are `null` in `review_records.json`; job identity is independently fixed by `sacct` and the agent `.err`/`.out` logs (~2.62 L4-GPU-h from Slurm elapsed).

**Roadmap unchanged (approved operating policy, restated).** Detailed human review through approximately Proposal 4; bounded sequential Bayesian operation thereafter; formal Bayesian scientific reviews near 12 and 24 valid Bayesian observations; 12 IID random-control trials in three waves of four; Common-120 (`flashnh/common120_raw_space_nse_v001`) remains the sole optimizer objective with secondary metrics diagnostic; screening-400 vs full-population development-validation comparison after approximately 3–5 materially different valid configurations. Bayesian optimization remains sequential — each valid result reaches `wta85z3b` before the next proposal is requested.

**Not done in this closure.** Proposal 2 is not a winner and its configuration is not promoted or selected. This documentation commit records only the two documentation files. **Proposal 3 is not launched** — the next sequential Bayesian proposal requires separate explicit user authorization (controller healthy, exactly 2 completed valid observations). The v2 six-axis IID random-control readiness milestone remains committed and pushed at `45b7a830a0c2d6122d8879d231d57a716297ffc9` ("Add v2 six-axis random-control readiness"); **random Wave 1 remains unlaunched and separately gated**. No W&B contact, no Slurm submission, no Moriah synchronization, no training or evaluation, no sealed-set access, no Common-120 regeneration, and no code/config/test/manifest/launcher change occurred in this closure.

## 2026-09-01 — v2 random-control authority audit, THEN authorized freeze of the v2 six-axis IID random-control manifest (frozen after Bayesian observation 1); campaign operating roadmap recorded as approved policy

**[AUDIT → AUTHORIZED SCIENTIFIC DECISION → OFFLINE READINESS IMPLEMENTED; NOT COMMITTED, NOT EXECUTED]** Part 1 was a read-only repository audit at exact commit `0090e94606383209ec9cb58e5dec6295e9bc5179` (branch `master`, in agreement with `origin/master`) establishing that no compatible six-axis random-control manifest existed. Part 2 (same day, after the audit conclusion and the stop at the scientific boundary were accepted) is the user-authorized creation and freeze of exactly one such manifest, plus the lean offline execution-readiness path for it. Nothing was committed or pushed; no W&B contact, no Slurm submission, no training.

**Audit findings (authoritative, as of the audit — Part 1).**

1. **The only random-control manifest in the repository is the historical Sweep-v1 one:** `config/stage1_phase_b_sweep_v1_original_domain_v001_random_control_manifest.json` (byte SHA-256 `180d94feefa2cfc9686a29609b91711c7586ddfe903ea9c4ef2fcaef002346e3`, pinned in `src/baseline/sweep_v1_campaign.py` `RANDOM_CONTROL_MANIFEST_SHA256`). It has 12 rows, `manifest_rng_seed=20260822`, `model_seed_a=967139`, `domain_version="original_domain_v001"`, generator `python_random_mt19937_iid_log_uniform_and_uniform_categorical_v001`, draw order LR(log10)→embedding_dropout→output_dropout→hidden_size→batch_size.
2. **It is FIVE-axis, not six-axis.** Swept axes: `learning_rate` (log-uniform 1e-4–1e-3), `hidden_size` `{64,128,256}`, `embedding_dropout` (uniform 0.0–0.4), `output_dropout` (uniform 0.0–0.4), `batch_size` `{128,256,512}`. `seq_length` is **fixed at 72** in `fixed_configuration` and is not an axis.
3. **It was frozen before any Bayesian outcome** — committed once on 2026-08-22 (`c03fdb3`), never modified, and never executed; Proposal 1 executed 2026-09-01. But it was frozen for the v1 five-axis domain, which predates the 2026-08-26 six-axis scientific design mandate.
4. **It is NOT compatible with the v2 six-axis domain.** The v2 domain (`src/baseline/sweep_v2_six_axis_campaign.py` `SEARCH_DOMAIN_V2`, `DOMAIN_VERSION_V2="six_axis_q12_48_120_v001"`) adds a sixth axis `seq_length` on `q_uniform(min=48, max=120, q=12)` → grid `(48, 60, 72, 84, 96, 108, 120)`. A five-axis manifest with fixed `seq_length=72` cannot be reinterpreted as a six-axis realization without inventing the seq_length draw.
5. **No v2 six-axis random-control manifest, generator, arm, or trial exists.** `SEARCH_ARMS_V2 = frozenset({"bayesian"})`; `sweep_v2_six_axis_production_adapter.prepare_bayesian_proposal_v2` is the only legal arm; `sweep_v2_six_axis_review_analysis` carries the `"random_control"` string only for forward-compatible display and states explicitly that "v2 never runs a `random_control` arm". There is no `prepare_phase_b_sweep_v2_*_random_control_manifest.py`, no v2 random-control sbatch/trial script, and no v2 random-control test.

**Compatibility conclusion.** The repository contains only the historical Sweep-v1 five-axis random-control contract. There is **no** authoritative compatible six-axis 12-row random-control manifest. A missing compatible manifest is a scientific decision boundary, not an ordinary technical defect — so no scientific rows were generated or frozen, and the lean v2 random-control readiness implementation was **not** performed (its precondition, "all scientific choices already authoritative", is not met).

**Reusable components identified by the audit (subsequently adapted in Part 2).** Generator/manifest pattern: `src/baseline/sweep_v1_campaign.py` (`generate_random_control_rows`, `render_manifest`, `validate_manifest_rows`, canonical-JSON + SHA-256 helpers) and `scripts/prepare_phase_b_sweep_v1_random_control_manifest.py` (offline, no wandb/NH import). v2 identity/normalization: `sweep_v2_six_axis_campaign` (`canonical_hyperparameters_v2`, `configuration_id_v2`, `proposal_id_v2`, `trial_id_v2`, `normalize_seq_length_axis`, `SEQ_LENGTH_DOMAIN_V2`, `FROZEN_FIXED_CONFIGURATION_V2`). Config generation / execution spine / provenance / Slurm accounting: `sweep_v2_six_axis_execution` (`write_proposal_intake_provenance_v2`, `select_executor_mode_v2`, `execute_prepared_trial_v2`, `_review_records_v2`, `enrich_operations_slurm_accounting_v2`). Retry/recovery provenance: `sweep_v2_six_axis_retry` (`derive_exact_retry_identity_v2`, `build_bounded_wandb_tags_v2`). Validity adjudication: reuses `sweep_v1_execution._derive_validity` via the v2 module. Objective/Common-120: `src/baseline/fixed_support_contract_v2.py`, `config/stage1_v2_common120_fixed_support_artifact_identity_v001.json`, contract id `common120_raw_space_nse_v001`. Objective recovery: `sweep_v2_six_axis_objective_recovery`. Legacy non-W&B launch template: `scripts/run_sweep_v1_random_control_trial.py` + `scripts/run_sweep_v1_random_control_moriah.sbatch` (a random arm needs no W&B agent / controller join). The v2 random arm must NOT import or contact controller `wta85z3b` or any W&B optimizer.

**Approved campaign operating roadmap (recorded as approved operating POLICY — does not authorize execution).**

1. The random-control arm is **12 independent ordinary IID trials** — no optimizer-feedback dependency among them.
2. Once its scientific manifest and implementation are ready, the random arm is intended to execute as **three waves of four concurrent independent jobs**. Four-way random-trial concurrency is allowed.
3. **Bayesian optimization remains sequential:** each valid result must reach controller `wta85z3b` before the next proposal is requested.
4. **Detailed human review** is appropriate for the initial Bayesian proposals, currently through approximately **Proposal 4**. Human approval is not required before every ordinary later Bayesian trial.
5. After initial operational stability, use **bounded sequential Bayesian execution** toward the agreed scientific review boundaries.
6. **Formal Bayesian scientific reviews near 12 and 24 valid Bayesian observations.** New proposal issuance pauses near those boundaries, allowing only bounded overshoot from work already in flight.
7. **Common-120 (`common120_raw_space_nse_v001`, W&B metric `flashnh/common120_raw_space_nse_v001`) remains the sole optimizer objective.** Secondary metrics stay diagnostic and must not silently become optimizer inputs during the active campaign.
8. After approximately **3–5 materially different valid configurations**, compare screening-400 conclusions with full-population development-validation conclusions before permanently relying on or freezing screening-400 for final selection.

These roadmap decisions do not authorize random execution, Proposal 3, another W&B agent, training, or active-run changes.

**The scientific decision (RESOLVED — user authorized, Part 2).** The user authorized exactly one 12-row ordinary IID random-control manifest drawn only from the exact frozen v2 six-axis priors, under a one-shot realization rule. It is labelled **frozen after Bayesian observation 1**: it is scientifically independent of Proposal 1 (Proposal 1's configuration, trajectory, and objective play no part in its generation) but is *not* a fully pre-outcome-frozen prospective control, because the first Bayesian observation was already recorded when it was authorized.

**Deterministic seed derivation (recorded).** Namespace `stage1_phase_b_sweep_v2_six_axis_random_control_v001` → SHA-256 over its exact UTF-8 bytes = `0979f5d60aa60db35d6f0b5c248bfdf73ac24b734b1b5fcb9753db8517299ea2` → first 8 lowercase hex chars `0979f5d6` → unsigned base-16 integer **`158987734`**. Verified distinct from model Seed A (`967139`) and from the v1 manifest seed (`20260822`); an unexpected equality is a hard stop with no fallback (`derive_manifest_rng_seed` raises `SweepV2RandomControlError`). Recorded in `src/baseline/sweep_v2_six_axis_random_control.py` and guarded at import.

**One-shot IID realization rule (recorded).** `generate_random_control_rows_v2()` draws the 12 rows exactly once from `random.Random(158987734)` (Python MT19937). Per-row draw order is pinned to v2's authoritative committed axis tuple `_AXES_V2`: `learning_rate` (10 ** U(log10 1e-4, log10 1e-3)), `hidden_size` (choice {64,128,256}), `embedding_dropout` (U(0,0.4)), `output_dropout` (U(0,0.4)), `batch_size` (choice {128,256,512}), `seq_length` (`int(round(U(48,120)/12)*12)` — the committed W&B `q_uniform(48,120,12)` wire semantics, **not** a categorical prior; endpoints 48/120 carry half the mass of an interior grid value). No filtering, stratification, balancing, space-filling, Sobol/LHS, duplicate rejection, or coverage optimization. Natural duplicates would be structurally legal (the realized 12 rows happen to be all-distinct: 12 distinct `configuration_id`s).

**Frozen manifest (recorded).** `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json`, canonical JSON (`json.dumps(..., sort_keys=True, separators=(",",":")) + "\n"`), byte SHA-256 **`59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`** (sidecar `.sha256`, pinned as `RANDOM_CONTROL_MANIFEST_SHA256_V2`). 12 rows, `proposal_order` 1..12, `search_arm="random_control"`, `campaign_id="stage1_phase_b_sweep_v2_six_axis_common120_v001"`, `domain_version="six_axis_q12_48_120_v001"`, `objective_id="common120_raw_space_nse_v001"`, `fidelity_id="mf12x50000"` (Seed A `967139`, 12 epochs, `max_updates_per_epoch=50000`, `save_weights_every=1`), `support_contract_sha256="cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef"`. Realized `seq_length` distribution `{48:1, 60:4, 84:1, 96:3, 108:2, 120:1}`; `hidden_size` `{64:5, 128:4, 256:3}`; `batch_size` `{128:5, 256:3, 512:4}`.

**Offline implementation (Part 2, not committed).** New: `src/baseline/sweep_v2_six_axis_random_control.py` (static contract/generator/validator — no launcher, NH, or W&B; never contacts `wta85z3b`); `scripts/prepare_phase_b_sweep_v2_six_axis_random_control_manifest.py` (offline write/verify/audit); `scripts/run_sweep_v2_six_axis_random_control_trial.py` + `scripts/run_sweep_v2_six_axis_random_control_moriah.sbatch` (one Slurm allocation = one committed row; W&B-free; runtime provenance pinned before execution via the shared `sweep_v1_runtime_contract.verify_commit_and_interpreter` — canonical Moriah workdir/interpreter, explicit full-40-hex expected commit, exact HEAD match, tracked-tree-clean refusal that preserves untracked artifacts; explicit retry lineage resolved through `sweep_v2_six_axis_retry.derive_exact_retry_identity_v2` — `execution_generation=1` is attempt001 with no predecessor, later generations retain `configuration_id`/`proposal_id` and carry `retry_of_trial_id` into execution provenance and review records; reuse the identical prepare→write→execute→interpret spine as the Bayesian bridge); `tests/test_sweep_v2_six_axis_random_control.py` (13 generator/identity tests) + `tests/test_sweep_v2_six_axis_random_control_consumer.py` (25 focused tests exercising the production consumer vertically through the synthetic execution seam, the adapter refusal cases, Bayesian-front-door isolation, retry-lineage resolution, and the static runner/launcher contract). Additive edits: `sweep_v2_six_axis_campaign.SEARCH_ARMS_V2` broadened to `{"bayesian","random_control"}` (the production Bayesian front door stays pinned via `expected_arm="bayesian"`; the W&B sweep config is untouched); `prepare_random_control_proposal_v2` added to `sweep_v2_six_axis_production_adapter.py`; `run_prepared_trial_in_production_v2` added to `sweep_v2_six_axis_execution.py`; stale "v2 has no random_control arm" comments corrected in `sweep_v2_six_axis_review_analysis.py` and its test. Intended execution shape: **three waves of four concurrent independent jobs** (row indices 0–3, 4–7, 8–11), each writing to `output_root/<trial_id>` so concurrent roots never collide. Infrastructure retries retain `configuration_id`/`proposal_id` and advance only the trial attempt suffix (`execution_generation`).

**Status separation (explicit).**
- *Approved operating policy:* the 8 roadmap points above.
- *Frozen scientific manifest:* DONE — seed `158987734`, manifest SHA-256 `59be6726…`, frozen after Bayesian observation 1.
- *Offline implementation readiness:* DONE — generator + validator + non-W&B runner + one-row sbatch, with the production consumer focused-tested vertically (frozen row → prepare → persisted provenance → synthetic no-training execution seam → interpreted result) and the Moriah launcher runtime-provenance contract focused-tested (38 focused tests across the two random-control test files); full offline `prepare` still requires the external ~130 MB fixed-support contract + package root + splits and therefore completes only at Moriah launch time.
- *Live execution authorization:* NOT granted for the random arm, nor for any Bayesian proposal beyond Proposal 2 — which has since run to completion and been independently adjudicated VALID as Bayesian observation 2 (not a winner or promotion). Proposal 3 remains not launched and separately gated.

**Explicit non-authorization.** This entry does not authorize: regeneration or redrawing of the frozen random rows; W&B sweep creation or mutation; W&B agent execution; Slurm submission; random or Bayesian training; Proposal 3 or any further Bayesian proposal; sealed temporal-test / spatial-holdout / California access; Common-120 regeneration or requalification; search-domain, fidelity, metric, or promotion-policy changes; commit or push. Proposal 2 (`proposal_order=2`, job `46013192`, W&B run `y4przhjs`) was left completely undisturbed; controller `wta85z3b` was not contacted. Focused tests: `tests/test_sweep_v2_six_axis_random_control.py` (13 passed) + `tests/test_sweep_v2_six_axis_random_control_consumer.py` (25 passed) plus regression on `test_sweep_v2_six_axis_review_analysis.py`, `test_sweep_v2_six_axis_execution.py`, `test_sweep_v2_six_axis_production_adapter.py`, `test_sweep_v2_six_axis_config.py`, `test_sweep_v2_six_axis_retry.py`, `test_sweep_v2_six_axis_objective_recovery.py`, `test_sweep_v2_six_axis_wandb_bridge_foundation.py`, `test_sweep_v2_six_axis_wandb_bridge_production_seam.py`, `test_sweep_v1_static_campaign_foundation.py`, `test_policy_v2_six_axis.py` (256 passed for that combined set), and on `test_sweep_v1_exact_retry_production_launcher.py`, `test_sweep_v1_runtime_contract.py`, `test_sweep_v1_retry.py` (68 passed) for the reused runtime-provenance / retry contract; `git diff --check` clean. The Codex REQUEST-CHANGES follow-up repair (2026-09-01, same commit base) then added the vertical producer/consumer + Moriah launcher runtime-provenance contract + explicit retry-lineage plumbing and their focused tests; the manifest bytes, SHA-256, seed, and 12 rows are unchanged.

## 2026-09-01 — V2 production Proposal 1 adjudicated VALID and recorded as Bayesian observation 1; proposed axes are one observation, not a selected/promoted configuration; frozen fidelity not reopened

**[CLOSED — ONE VALID v2 PRODUCTION TRIAL]** The first real Bayesian proposal from the accepted v2 production controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) executed to completion at exact commit `6eb301e8206f8c4b6d76a33be5ed888966ef5afd` (Slurm job `46009495`, `catfish`/`catfish-03`, one NVIDIA L4, `COMPLETED 0:0`, `03:32:42`; W&B run `txd8mer9` `revived-sweep-1`, terminal state `finished`; controller run count exactly 1). A read-only scientific + operational completion review adjudicates it **VALID**.

**Decisions recorded.** (1) **Proposal 1 is VALID and counts as v2 Bayesian observation 1.** `execution_provenance.json` `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`; `review_records.json` `trial_summary.workflow_status=pass`, `failure_category=null`. (2) **The six proposed axes are one Bayesian observation — not selected, promoted, or winning hyperparameters:** `learning_rate=0.00026727483167567154`, `hidden_size=256`, `embedding_dropout=0.1203941658997464`, `output_dropout=0.3947011313328828`, `batch_size=512`, `seq_length=60` (raw controller axes ≡ normalized ≡ W&B run config; `seq_length` on the `q_uniform(48,120,12)` grid). (3) Identities: `proposal_order=1`, `execution_generation=1`, `configuration_id=sweep_v2_cfg_26daf2a8f293007dd60b`, `proposal_id=…__bayesian__proposal001`, `trial_id=…__proposal001__sweep_v2_cfg_26daf2a8f293007dd60b__mf12x50000__seedA967139__attempt001`; Seed A `967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`. Launch-manifest canonical SHA-256 `09a324f670575f62618479b6a7270344064a9b3fe994780c283965b05838688a`; generated NH config SHA-256 `dc8711c17f473439284fab9bec0877dba42a865fafeaf765ab96597ac8e14607`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (400 basins). (4) **Execution coverage is complete:** exactly 12 checkpoints and 12 optimizer states (epochs 1–12); exactly 50,000 optimizer updates per epoch (cumulative 600,000), all cap-compliant; screening PASS with 400/400 basins for epochs 1–12; fixed-support Common-120 and natural-support raw-space evaluations complete and finite for epochs 1–12; `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`. (5) **Objective `0.36621751839318467` at epoch 1** (`best_epoch=1`); **epoch-12 fixed-support score `0.3471378366389816`**; **best-minus-final `0.01907968175420305`**; `late_gain_10_to_12=0.0`. The fixed- and natural-support 12-epoch trajectories were complete and closely aligned (identical epoch-1 peak; max epoch-wise divergence ≈ 0.0047). (6) **W&B publication equality:** the published metric-history value `flashnh/common120_raw_space_nse_v001 = 0.36621751839318467` exactly equals the Flash-NH authoritative objective; `flashnh/valid=true`; `flashnh/trial_id` matches; `scan_history` 1 row (`run.summary` float repr `0.3662175183931846` is display only). (7) **The epoch-1 peak / declining trajectory is a scientific observation about this one configuration and is NOT grounds to change the frozen Seed-A 12-epoch × 50,000-update fidelity after a single configuration.** The frozen fidelity remains as designed. (8) No sealed-scope access, no retry (`retry_history=[]`), no second run, and no Proposal 2 occurred within this trial.

**Evidence.** Compact untracked local bundle `.scratch_local/v2_proposal1_completion_6eb301e_46009495_20260901T072828Z/` (33 files incl. `SHA256SUMS.txt`; `adjudication_summary.{json,md}`, `attempt_execution_provenance.json`, `attempt_review_records.json`, `optimizer_update_counts.json`, checkpoint/optimizer/eval inventories, `trajectory_table.txt` + `proposal1_screening_nse_trajectory.png`, `phase3_wandb_readonly.json`, `BOUNDARY_AND_COUNTERS.txt`). Local checksum verification 32/32 OK, 0 failures; Moriah mirror re-verified ALL OK. Untracked per `docs/repo_policy.md`. One accepted non-blocking limitation: `gpu_hours` / `operations.slurm_job_id` / `operations.slurm_state` are `null` in `review_records.json` (post-run Slurm-accounting enrichment not attached); job identity is independently fixed by W&B `wandb-metadata.json` and `sacct`.

**Not done in this closure.** Proposal 1 is not a winner and its configuration is not promoted or selected. This documentation commit records only the two documentation files. Proposal 2 is executed as a separate step immediately following this commit (`proposal_order=2`, `execution_generation=1`, one new strict `mode=production` manifest, one `wandb agent --count 1`, one L4 allocation, unchanged frozen fidelity, detached after startup verification); its startup evidence is untracked and not committed.

## 2026-08-31 — V2 production W&B controller `wta85z3b` registered once and accepted; Proposal 1 remains a separate execution step

**[CLOSED — ONE REAL PRODUCTION CONTROLLER REGISTRATION]** Under explicit user authorization, exactly one real `wandb.sweep(...)` call registered the reusable v2 six-axis production controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) at exact commit `ddd39646599b610ebb850f6b7207ec7ef6356ba3`. CPU Slurm job `46009198` (`glacier`/`glacier-25`, 2 CPU / 8 GB, `COMPLETED 0:0`, `00:01:24`) ran the single `register-controller` invocation (exit 0; `Create sweep with ID: wta85z3b`; `status=success` receipt); no retry, no resubmission.

**Decisions recorded.** (1) `wta85z3b` is **accepted as the v2 production controller**. A live read-only `wandb.Api()` verification (no mutation) confirmed method `bayes`, metric `flashnh/common120_raw_space_nse_v001`/`maximize`, program `scripts/run_sweep_v2_six_axis_wandb_bridge.py`, static command `["${interpreter}", "${program}"]`, the authoritative committed v2 six-axis domain with no extra parameters, controller state `PENDING`, and run count exactly zero (16 identity/config + 7 per-parameter checks, all pass). (2) Registration is **not** proposal creation: no manifest, proposal, `proposal_order`/`execution_generation` reservation, `wandb agent`, W&B run, GPU, training, evaluation, or objective value exists or occurred. Proposal 1 is a distinct execution step. (3) No automatic registration retry is permissible — the external controller now exists and all future v2 production work must use this exact sweep and its committed static command. (4) The frozen v1 sweep `4x3btz2s` and disposable rehearsal sweep `oz5p4csb` were not contacted or queried and remain forbidden for every production path.

**Evidence.** Slurm job `46009198`. Compact untracked local bundle `.scratch_local/v2_production_controller_registration_ddd3964_20260831T131151Z/moriah_evidence/` (29 files; `SHA256SUMS.txt`; independently re-verified 29/29, 0 failures), untracked per `docs/repo_policy.md`. Key records: `controller_registration_receipt.json`, `phase3_registration_stdout.json` (+ exit code `0`), `phase4_readonly_verification.json` (`all_checks_pass: true`, `2026-08-31T13:17:06Z`, wandb 0.28.1), `phase5_boundary_statement.json` (`wandb_sweep_calls_attempted = 1`, all other counters `0`/`null`), `sacct.txt`.

**Not done in this registration/closure.** No production manifest, proposal, `proposal_order=1` reservation, `wandb agent`, W&B run, GPU allocation, training, inference, scientific evaluation, objective publication, Common-120 regeneration, sealed-set access, controller cancellation/retirement, or contact with `4x3btz2s`/`oz5p4csb`. This closure's commit records only the two documentation files.

## 2026-08-30 — V2 disposable CPU W&B one-agent rehearsal SUCCEEDED and CLOSED; proposal 900001 / run `8aj5ldxq` are operational-only; production planning and disposable-sweep retirement remain separate user gates

**[CLOSED — OPERATIONAL REHEARSAL, NO SCIENTIFIC RESULT]** Building on the registration entry below (same date), exactly one authorized `wandb agent --count 1` was run against the disposable controller `omri-porat1-huji/flashnh-stage1/oz5p4csb` (registered manifest semantic SHA-256 `329125a56e29c22e1ccfe12b58d88400ba1be8cb1d694bffd8af44e3ffae2797`, execution commit `1dc27478ff9b9e49edaecfd8da689b8d1ca324bd`, clean detached HEAD on Moriah, CPU-only launcher). It consumed exactly one disposable proposal (`proposal_order = execution_generation = 900001`), created exactly one W&B run (`8aj5ldxq`, `usual-sweep-1`, terminal state `finished`), passed the manifest-driven proposal-intake and preparation path (`prepare_only=true`, `prepare_status=PASS`, final provenance stage `executor_mode_selected`, executor mode `monolithic`, `objective_score=null`), and stopped before training (`flashnh/rehearsal_stopped_before_training=true`; run summary also carries `flashnh/trial_id`; zero history rows).

**Decisions recorded.** (1) The one-agent disposable rehearsal succeeded and is **closed**. Exact-commit pinning, the pre-agent read-only identity/configuration gate, `--count 1`, absolute no-retry after first agent contact, and stop-before-training all worked as intended. (2) The disposable proposed axes (`batch_size=256`, `embedding_dropout=0.24247769820599452`, `hidden_size=128`, `learning_rate=0.00028381477465092816`, `output_dropout=0.13121329813483537`, `seq_length=84`) and run `8aj5ldxq` are **operational evidence only** — they show a well-formed six-axis proposal crossed the controller/bridge interface, and cannot be treated as a scientific result, selected hyperparameters, a candidate, or an optimization observation, and are not reusable. (3) Passing this rehearsal proves the operational controller/manifest/bridge/stop path only; it does **not** authorize production. The next scientific/operational phase concerns a separately designed v2 production controller and execution path; no v2 production sweep has been created or registered, and the frozen v1 sweep `4x3btz2s` is not the next production target and must not be contacted. (4) Retirement of the disposable sweep `oz5p4csb` remains a separate user gate; it is not performed or authorized here.

**Evidence.** Pre-agent gate: Slurm job `45986888` (`glacier`/`glacier-04`, 2 CPU / 8 GB / no GPU, `COMPLETED 0:0`, `00:00:44`) — fresh read-only sweep state `PENDING`, run count 0, exact controller identity, qualified helper SHA-256 `0140bf60156652a2d67b6f7a2e9e350a4d9acdf662063abdf7e454b011a2b9f0`. Mutation-boundary rehearsal: Slurm job `45986910` (`glacier`/`glacier-37`, same resources, `COMPLETED 0:0`, `00:01:19`). Authoritative post-run read-only verification: Slurm job `45986928` (`glacier`/`glacier-33`, `COMPLETED 0:0`, `00:00:36`) — `POSTRUN_VERIFIED`, 24/24 checks pass, sweep run count exactly 1, run `8aj5ldxq` `finished`, W&B trial ID equals local intake (`…__proposal900001__…__attempt900001`), no placeholder metric (`qualification/rehearsal_placeholder_metric_v2`) or production objective (`flashnh/common120_raw_space_nse_v001`) value in summary or history. Strict rehearsal manifest byte SHA-256 unchanged at `78abc0483b314843d85d772d3be0338270fc0f55c1c9b7d5643a5cfa411f735c` throughout. Portable, checksum-verified local bundle `.scratch_local/v2_real_disposable_rehearsal_1dc2747_20260830T121257Z/` (authoritative manifest `PORTABLE_SHA256SUMS.txt`, 88 entries; portability note `EVIDENCE_PORTABILITY.md`); portable archive `.scratch_local/v2_real_disposable_rehearsal_1dc2747_20260830T121257Z_portable.tar` (SHA-256 `df2deffadc073d1f96df36a0becf133e1e7b5e0e4c470be8ec3bc8caab7d6460`, 378,880 bytes), fresh-extraction validation 88/88 OK / 0 missing / 0 mismatch / no unexpected files / safe single top-level directory. Untracked per `docs/repo_policy.md`.

**Non-blocking evidence-hygiene incidents.** (a) Verifier-only repair: the first post-run verifier (job `45986919`) established the major result but skipped the local/W&B trial-ID equality check because its local-discovery predicate expected the earlier `proposal_intake` stage after the single `execution_provenance.json` had already advanced in place to `executor_mode_selected`. Only the read-only verifier was repaired (`v2_real_rehearsal_postrun.sbatch` `4692989e…` → `c65f498c95211de2e86c41bf4c1c9899a3bace2683b3ed755a25c274884f38e1`) and rerun as job `45986928`; the `wandb agent` was not retried. (b) Portable-evidence repair: the original Moriah post-run evidence used a deeply nested trial path not portable to the local Windows transfer; the six authoritative output-root payloads were preserved byte-identically under `evidence_postrun_45986928/output_root_snapshot_flat/` (six hashes match both the original long-path entries and `output_root_SHA256SUMS.txt`), and a complete authoritative `PORTABLE_SHA256SUMS.txt` plus `EVIDENCE_PORTABILITY.md` were added beside the bundle. Original historical checksum manifests and all evidence payload bytes were unchanged by either repair.

**Not done / not authorized.** No second agent, proposal, or run; no training, model inference, or scientific evaluation; no sealed-scope access (`sealed_scope=false`, `evaluation_scope=development_validation_2024_only`); no production-objective or placeholder-metric value published; no frozen-v1 or production-sweep contact; no new sweep registration; no manifest mutation; Common-120 was loaded and validated through the intended read-only code path only, with no regeneration, copying, rewriting, requalification, training, or scientific evaluation (filesystem non-mutation is inferred from the inspected read-only code path, not independently syscall-audited during this rehearsal); no disposable-sweep retirement. This documentation closure made no commit, push, or code/test/config/manifest/evidence change.

## 2026-08-30 — V2 disposable rehearsal sweep registration performed once and closed; disposable sweep `oz5p4csb` is the durable rehearsal controller; CPU agent rehearsal remains a separate gate

**[CLOSED — ONE REAL DISPOSABLE REGISTRATION]** Registration was intentionally separated from agent execution. Exactly one real, disposable v2 W&B sweep registration was authorized and performed: a single `wandb.sweep(...)` call created the non-production disposable sweep `oz5p4csb` (`omri-porat1-huji/flashnh-stage1/oz5p4csb`) over the frozen v2 six-axis domain, with the optimizer metric fixed to the rehearsal placeholder `qualification/rehearsal_placeholder_metric_v2` rather than the production objective `flashnh/common120_raw_space_nse_v001`. The strict rehearsal manifest `.scratch_local/sweep_v2_six_axis_wandb_bridge_launch_manifests/rehearsal_v001.json` (semantic checksum `329125a56e29c22e1ccfe12b58d88400ba1be8cb1d694bffd8af44e3ffae2797`, loader-validated) together with sweep id `oz5p4csb` identify this disposable controller. `proposal_order=execution_generation=900001` reserve a non-scientific rehearsal namespace bound to this manifest — not Proposal 1, not a production execution generation, not countable toward the HPO budget.

**Decisions recorded.** (1) Post-registration verification used read-only W&B access only; the final preserved read-only record shows `oz5p4csb` `PENDING` with zero runs and an exact method/metric/program/command/parameter match against the manifest, with the frozen v1 production sweep `4x3btz2s` not targeted. (2) Registration success is **not** CPU-rehearsal success; real CPU agent execution against this sweep remains a separate user gate, contingent on first inspecting this registration evidence. (3) No automatic registration retry is permissible: the external sweep already exists, so any future v2 rehearsal work must use this exact sweep and manifest rather than registering another disposable sweep. (4) The initial in-job read-only verifier exited non-zero on a JSON-parsing defect (it parsed the entire receipt file, which carries two W&B stdout banner lines before its JSON object); a separate read-only job with corrected parsing then completed verification successfully. This was a non-blocking verification-harness defect after an already-successful registration, with no W&B mutation by either verifier; the orchestrator recorded `phase3_rc=1 phase2_rc=0` and did not retry.

**Evidence.** Slurm jobs `45983252` (registration + failed initial verify; `glacier`/`glacier-34`, `COMPLETED 0:0`, `00:00:46`, 2 CPU / 8 GB) and `45983254` (successful read-only re-verification; `glacier`/`glacier-34`, `COMPLETED 0:0`, `00:00:08`, 2 CPU / 8 GB). Local compact evidence, independently checksum-verified and untracked per `docs/repo_policy.md`: `.scratch_local/v2_real_disposable_registration_1dc2747_20260830T074704Z/` (22/22 files) and the follow-up bundle `.scratch_local/v2_real_disposable_registration_followup_1dc2747_20260830T082056Z/` (14/14 files, adding final authoritative `sacct` and the preserved raw first-verifier failure material). One accepted limitation: the pre-repair verifier body was not byte-snapshotted before it was edited in place; its SHA-256, the failing source line quoted in the preserved traceback, the triggering receipt, and the exit-code records are preserved. The follow-up collection used a transient helper script under `$HOME` on Moriah rather than a project-local location; it was removed after use and did not affect Git, credentials, evidence integrity, or user material — a non-blocking process deviation. Corrective rule: future Flash-NH temporary helpers must be created only in project-local `tmp/` or `.scratch_local/`.

**Not done / not authorized.** No `wandb agent`; no W&B run; no proposal consumed; no manifest `output_root` created; no training, evaluation, or objective publication; no production sweep or production training. Common-120 runtime non-access is inferred from the recorded descriptor-only registration, preflight, and read-only code paths; it was not syscall-audited. The documentation task that records this closure made no commit, push, or code/test/config/manifest/evidence change.

## 2026-08-29 — V2 Rehearsal Preparation A/B CLOSED; registration seam Linux/offline-qualified

**[CLOSED — IMPLEMENTATION + LINUX/OFFLINE QUALIFICATION ONLY]** The disposable CPU W&B rehearsal preparation milestone named by the 2026-08-28 Common-120 entry below was split into two increments for reviewability: **Preparation A** (`ba1f130274f82c6b76506f5b5c99d9155b4c4c1d`, offline v2 six-axis rehearsal sweep config serialization) and **Preparation B** (`aa0a2bd93c1163a348893a20b72acfc85a737456`, the registration seam). Both reuse the authoritative v2 rehearsal config builder, `build_wandb_bridge_rehearsal_sweep_config_v2` (`src/baseline/sweep_v2_six_axis_config.py`), and the strict manifest writer (`src/baseline/sweep_v2_six_axis_wandb_bridge_manifest.py`) rather than introducing parallel implementations — Preparation A exposes/serializes the authoritative builder through the maintained `scripts/build_sweep_v2_six_axis_wandb_bridge_rehearsal_sweep_config.py` serializer script, and Preparation B calls the authoritative builder directly as part of the registration seam; both take committed-descriptor authority for the Common-120 fixed-support and screening identities from the one authoritative record, `config/stage1_v2_common120_fixed_support_artifact_identity_v001.json`. The manifest's `fixed_support_contract_sha256` binding deliberately uses the descriptor's *internal canonical* contract checksum (`artifact["internal_canonical_contract_sha256"]`), not the external serialized-file checksum — the two remain distinct identities per the Common-120 entry.

Preparation B's registration seam (`register_v2_rehearsal_sweep`) prospectively assembles and fully validates a strict rehearsal manifest, and runs the runtime/Git/interpreter contract, before making any external call. The manifest itself publishes via a genuinely atomic no-clobber writer (`os.link`, never `os.replace`, same-directory temp file). On a post-registration partial failure — an unsafe returned sweep id, or a manifest-write failure after a real sweep was already created — the seam raises `RegistrationPartialFailure` carrying a `partial_failure` receipt that preserves the returned W&B sweep identity and explicitly instructs against automatic retry; it never retries registration itself.

**Linux/offline qualification (evidence and verdict).** A focused, fully offline qualification of Preparation B ran on Moriah at commit `aa0a2bd…` (Slurm job `45972985`, `v2_prepb_linux_qual`, `glacier` partition, host `glacier-31`, `COMPLETED`, exit `0:0`, elapsed `00:00:41`, canonical Moriah Python 3.11.15): the exact six-file focused pytest suite (123 passed, 0 skipped/failed/errors, 29.61s); a direct filesystem `os.link` probe on the same Moriah device proving both the no-clobber `FileExistsError` case (destination and source bytes unchanged) and the successful independent-link case (survives source-pathname removal); and a `--preflight-only` run with a poison `wandb.py` first on `PYTHONPATH` (raises `ImportError` immediately), exit 0, empty stderr, confirming `run_preflight()` never imports or contacts W&B. The preflight receipt confirmed `stop_before_training=true`, `max_agents=1`, the rehearsal placeholder metric, the real six-axis identity, the intended manifest absent both before and after, and `proposal_order=execution_generation=2147483647` used strictly as an in-memory `--preflight-only` sentinel, never a reservation. Independent evidence review returned verdict `APPROVE LINUX QUALIFICATION FOR DOCUMENTATION`.

Local evidence (project-relative, untracked per `docs/repo_policy.md`, independently checksum-verified): `.scratch_local/v2_rehearsal_preparation_b_linux_qual_aa0a2bd_20260829T111017Z/` (23/23 files) and a narrow follow-up bundle `.scratch_local/v2_rehearsal_preparation_b_linux_qual_followup_aa0a2bd_20260829T112702Z/` (9/9 files) adding raw `sacct` scheduler accounting for job `45972985` and current Git identity/reflog/ancestry evidence, collected after an independent reviewer flagged that the original bundle lacked a raw `sacct` record. Accepted, non-blocking evidence-scope limitations — the original bundle's earliest snapshot begins after Moriah's Git fast-forward to `aa0a2bd…` rather than before it; reflog/ancestry evidence collected in the follow-up is retrospective corroboration, not independent proof of the historical sync command; external `output_root` non-creation is inferred from the inspected `run_preflight()` code path rather than a direct before/after filesystem probe; Common-120 artifact non-access is inferred from the recorded command and descriptor-only preflight path rather than syscall auditing — are recorded in the follow-up bundle's `evidence_limitations.md` and do not contradict the qualification.

**Authorization boundary.** PREPARATION A — CLOSED. PREPARATION B — CLOSED. LINUX/OFFLINE QUALIFICATION — CLOSED. No real W&B sweep, run, manifest, proposal, or agent exists for v2; the poisoned import guard proved that no W&B import or contact occurred. REAL DISPOSABLE REGISTRATION — NOT PERFORMED / SEPARATELY GATED: the next milestone is one real, disposable v2 W&B sweep registration only, requiring separate explicit authorization. Real registration does not itself authorize agent execution. REAL CPU AGENT REHEARSAL — NOT PERFORMED / SEPARATELY GATED, a distinct later gate contingent on inspecting real registration evidence first. PRODUCTION SWEEP/TRAINING — NOT AUTHORIZED. No agent, Common-120 runtime access, training, evaluation, or objective publication occurred.

## 2026-08-28 — V2 Common-120 artifact identity recording CLOSED; authoritative external fixed-support contract independently qualified

**[CLOSED — ARTIFACT IDENTITY RECORDING ONLY]** The authoritative v2 fixed-support artifact is the external, untracked 130,593,808-byte file `data/fixed_support_contracts/stage1_v2_common120_fixed_support_contract_v001.json`. Its tracked, machine-readable identity record is `config/stage1_v2_common120_fixed_support_artifact_identity_v001.json`; no loader, registry, bridge behavior, or training behavior is introduced by this entry. The external serialized-file SHA-256 is `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`; the distinct internal canonical fixed-support-contract SHA-256 is `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`.

The record binds schema `flashnh_stage1_v2_fixed_support_contract` v2 / contract `common120_raw_space_nse_v001` / optimizer metric `flashnh/common120_raw_space_nse_v001` to all five package/split digests, the exact 400-basin screening digest, and the complete packaged MRMS+RTMA gap artifact digest. Membership is `history_valid_120(t)` plus validation/lead boundaries and finite `qobs_mm_per_h_lead06[b, t]`; the lead-06 target is already aligned to `t + 6h`, with no second shift. MRMS-only support is invalid. Independent qualification job `45968946` reconstructed every membership from raw package inputs: 0 basin mismatches, 0 timestamp mismatches, matched package/split/screening/gap bindings and both artifact checksums, and unchanged inode/size/mtime/checksum before versus after; verdict `QUALIFIED`.

Support accounting is 8,537 already-history-valid Common-120 issue times, 3,347,893 retained finite-qobs basin–issue-time memberships, range 6,983–8,537, median 8,489.5, mean 8,369.7325, and zero zero-support basins. Thus approximately 98.04% means `3347893 / (400 * 8537)`: mean retained finite-qobs membership within the already-history-valid Common-120 grid, **not** a 72h-to-120h sequence-length retention ratio. Regression (`45959191`: 503 passed, 0 failed, 0 errors), full 400-basin no-write dry run (`45959214`), and one controlled generation (`45959430`) are recorded in the descriptor alongside local evidence-bundle references.

No v2 disposable W&B sweep exists; no real v2 rehearsal, production sweep, production proposal request, proposal-order ledger, training, or objective publication has occurred. The next milestone is **V2 DISPOSABLE CPU W&B REHEARSAL PREPARATION**, separately gated. This documentation/metadata closure does not authorize W&B contact.

## 2026-08-26 — Sweep-v1 attempt005 (Proposal 1, generation 5) adjudicated VALID and closed as the countable trial; STARTED-stage provenance-clobbering root cause repaired; objective-recovery mechanism operationally qualified via a real, disposable, online exercise

**[CLOSED — TECHNICAL AUDIT + REPAIR, ONE SCIENTIFIC RESULT ACCEPTED]** Following attempt005's real Sweep-v1 production execution (Slurm job `45948021`, `trial_id` ending `__attempt005`, `execution_generation=5`, `retry_of_trial_id=attempt001`, W&B run `ardib08c` under production sweep `4x3btz2s`, `proposal_order=1`), this task performed a completion audit, root-caused and repaired a provenance-completeness defect discovered by that audit, and operationally qualified the objective-recovery mechanism the repair's design depends on. Canonical starting commit for this task: `929a4028ad8060ed0a5a7740febf9e2d71190f22`.

**Section A — completion audit; corrected log-scan method; independent full recomputation; no contradiction found.** The 58,325,800-byte `slurm_45948021.out` is tqdm-carriage-return-heavy (643,478 CR vs. 124 real newlines); a naive line-based `grep -c` over it silently scans almost none of the file. Corrected by CR→newline normalization into a 643,602-line file, verified against positive controls (`Epoch`=634,251, `Validation`=6,431) matching an independently obtained prior count. Re-scanned for `Traceback`/CUDA errors/OOM/NaN/`Inf`/exception/failed/killed/cancelled/timeout: 0 matches for every category on the full-coverage file, corroborated by the clean 23,302-byte NH bridge `output.log` (12 clean epoch/validation cycles). All 12 epochs' checkpoints and `validation_results.p` pickles were independently re-evaluated via the repository's own qualified `raw_space_metrics_for_run_period` helper (no parallel reimplementation): every epoch's recomputed median raw-space NSE matches the persisted value exactly, 400/400 basins requested and evaluated with 0 area-excluded and 0 non-finite simulations at every epoch, and the evaluated basin-id set is identical across all 12 epochs (a stronger empirical outcome than the frozen per-epoch population-accounting policy requires, not a claim that the policy itself mandates cross-epoch identity). `best_epoch=1`, `objective_score=0.391678449944578`, exactly reproducing the original determination. **Gate result: NO CONTRADICTION FOUND — VALID stands.** attempt005 is the sole countable Proposal-1 result (1/36 valid Bayesian trials); attempts 1–4 remain non-countable per their existing adjudications (attempt001 INVALID; attempt002/003 non-countable operational failures; attempt004 a non-scientific rehearsal).

**Section B/C — evidence preservation and closure supplement.** attempt005's original evidence (`config.yaml`, `execution_provenance.json`, `generation_manifest.json`, `review_records.json`, `pilot_orchestration_state.json`, both Slurm log streams, the NH bridge log, and the basin-list files) was never modified; its checksums were recorded from direct byte-verified `scp -O` transfers against the remote originals. A post-hoc, explicitly-labeled closure supplement (`attempt005_closure_provenance_supplement_v001`, project-local/untracked per repo policy) records the audit above; it is explicit that it is not original evidence and never backfills or edits any original record.

**Section D/E — provenance-completeness defect found and repaired (no scientific impact).** attempt005's terminal `execution_provenance.json` is missing top-level `retry_history` and `executor_mode` keys, despite the durable intake/preparation envelope having already accumulated them earlier in the trial's lifecycle. Root cause: `execute_prepared_trial` (`src/baseline/sweep_v1_execution.py`) wrote a brand-new provenance dict literal at both the STARTED execution stage and the terminal stage, instead of merging onto the pre-existing durable envelope — silently dropping any field the envelope already held that the literal didn't re-list. Confirmed **no scientific impact**: neither field is read by `_derive_validity`, `_population_accounted`, or any other correctness/eligibility check; every field that does matter for validity (`objective_score`, `preparation_record`, `result`, trial/campaign/configuration identity, checksums) was present and correct throughout. **Repair:** `enrich_layer_b_provenance` gained an `_LAYER_B_IDENTITY_KEYS` tuple and now merges onto any existing on-disk record (hard-failing on an identity-key conflict) instead of doing a bare trial_id-only check; `execute_prepared_trial` gained an `executor_mode` parameter and now routes both its STARTED-stage and terminal writes through this merge helper, including `retry_of_trial_id` in the STARTED merge only when non-`None` (so a default `None` can never clobber an already-recorded value); `run_prepared_trial_in_production` threads `executor_mode` through. This is a **prospective fix for future trials**; it does not and cannot retroactively add the two missing keys to attempt005's already-terminal, immutable `execution_provenance.json`, which remains untouched. New `tests/test_sweep_v1_provenance_lifecycle_repair.py` (20 tests) walks the real production lifecycle (intake → prepared → prepared_with_config → STARTED → terminal), reproduces attempt005's exact shape, and checks 14 automatable properties of the repair.

**Section F — objective-recovery mechanism operationally qualified via a real, disposable, online exercise (never touching attempt005 or production identities).** The recovery module (`src/baseline/sweep_v1_objective_recovery.py`) initially enforced only 3 of its 8 required rejection properties. At the user's explicit direction ("author the missing checks, then qualify"), the 5 missing checks were implemented: `assert_recovery_eligible` now rejects non-VALID records, incomplete records, records missing `generated_nh_config_sha256`, and non-finite `objective_score`; a new changed-objective idempotency guard refuses to silently republish a different payload for an already-published trial identity; `sweep_v1_retry.assert_matches_pinned_identity` (shared by the exact-retry bridge and the recovery module) now also checks `wandb_run_id`. A disposable qualification script and Moriah CPU-only `.sbatch` launcher (`glacier` partition, no GPU, no NeuralHydrology training, never `wandb.agent()`) were built to exercise the real `recover_and_publish_objective` path against one disposable W&B sweep/run created solely for this purpose, hard-refusing at the top of the script if either identity ever matched the production sweep (`4x3btz2s`) or run (`ardib08c`).

The first two qualification attempts on Moriah found and fixed two real bugs, precisely validating the standing "fake-backend ≠ qualified" concern: (1) job `45950131` hit `AttributeError: 'Run' object has no attribute 'sweepId'` — real `wandb.apis.public.Run` objects expose sweep association as `run.sweep` (a `Sweep` object with `.id`, or `None`), not `run.sweepId`; the local unit-test double had the identical bug baked in (`self.sweepId = sweep_id`), so it never caught this — only the real online qualification did. Fixed in production code and in the test double (now mirroring the verified real shape via a `_FakeSweep` object), committed `aaa630c`. (2) job `45950133` reported `overall_pass=false` despite every individual check genuinely passing, because the qualification harness's post-publish readback reused the same `wandb.Api()` instance as an earlier pre-publish check; `wandb.Api()` caches `Run` objects per instance by path, so the reused call silently returned stale pre-publish data rather than a fresh server round-trip (the actual write, made via `recover_and_publish_objective`'s own internal, separate `wandb.Api()`, was independently verified to have persisted correctly). This was a harness-only bug, not a production defect; fixed by constructing a fresh `wandb.Api()` for the readback, committed `7fe4a2b`.

**Qualification result: PASS (Moriah Slurm job `45950255`, `glacier-33`, commit `7fe4a2b`, 16s elapsed).** `qualification_evidence.json` records `overall_pass: true` and all 7 of Section F's numbered exercise requirements satisfied: (1) synthetic immutable VALID record, finite objective; (2) correct run/sweep identity matching against disposable ids `wandb_run_id=0q8tet2b`/`wandb_sweep_id=zff7w0x3`; (3) one successful publication, independently confirmed via a genuine post-publish summary readback; (4) idempotent repeated reconciliation, proven with `wandb` poisoned out of `sys.modules` (`status: "already_published"`, no wandb import needed); (5) all 8 negative cases correctly rejected with the expected error types/messages (`invalid_record`, `incomplete_record`, `non_finite_objective`, `mismatched_sweep`, `mismatched_wandb_run_id`, `changed_objective`, `missing_source_hashes`, `contradictory_identity`); (6) durable evidence (10 files) written to Moriah; (7) clean W&B finish (`run_state_after_finish: "finished"`). Production identities `ardib08c`/`4x3btz2s` appear only in the evidence's `never_used_production_*` fields, confirming they were never touched. Evidence was subsequently transferred to and independently verified locally (SHA-256, 10/10 files match byte-for-byte against the Moriah-computed checksums) — the recursive `scp -O -r` transfer initially failed/stalled on 3 of 10 files due to a local Windows `MAX_PATH` (260-character) limit under the deep scratchpad destination path, unrelated to Moriah, network, or SSH; resolved by transferring into a short local path.

**attempt005's original objective was never republished or changed by Section F.** The qualification exercised only the disposable sweep/run created for that purpose; `objective_score=0.391678449944578` (epoch 1) remains attempt005's accepted, unmodified, un-republished objective.

**Commits.** `f8fc878` ("Repair STARTED-stage provenance clobbering; harden objective recovery"; 7 files, 1282 insertions/57 deletions: `sweep_v1_execution.py`, `sweep_v1_objective_recovery.py`, `sweep_v1_retry.py`, `test_sweep_v1_objective_recovery.py`, new `test_sweep_v1_provenance_lifecycle_repair.py`, new `scripts/sweep_v1_objective_recovery_qualification.py` + `.sbatch` launcher; 98 targeted tests passing at commit time). `aaa630c` ("Fix wandb.Api() Run.sweepId AttributeError in objective recovery"; 2 files; 118 targeted tests passing). `7fe4a2b` ("Fix stale wandb.Api() cache in qualification harness readback"; 1 file, harness-only). All three pushed to `origin/master`; Moriah's canonical clone fast-forwarded to `7fe4a2b` before the passing qualification run.

**Not done in this entry.** attempt005 was not retrained; its original `execution_provenance.json`/checkpoints/screening outputs/config/generation manifest/review records were not modified (evidence checksums recorded and unchanged); attempt005's accepted objective was not changed or republished; proposal 2 was not launched; `wandb agent` was never invoked; no controller proposal was requested; no GPU job was submitted; attempt006 was not launched; the production sweep (`4x3btz2s`) and run (`ardib08c`) were never used by the qualification exercise. Full 17-item closure report and Section H (final commit/push/sync/verify) recorded separately in the session's final report.

## 2026-08-25 — Production exact-retry launcher migrated to the manifest-driven bridge entry point; legacy CLI bypass closed; attempt004 rehearsal durably reserved

**[CLOSED — TECHNICAL, NOT SCIENTIFIC]** A read-only production-retry launch review found two gaps before attempt005 (the next permissible exact retry of attempt001/proposal 1) could be prepared: (1) `scripts/run_sweep_v1_exact_retry_moriah.sbatch` still invoked `scripts/run_sweep_v1_exact_retry_bridge.py`'s legacy multi-flag `main()` CLI route, which never runs the commit/interpreter/HOME/`.netrc` runtime contract (`src.baseline.sweep_v1_runtime_contract.run_full_runtime_contract`) that the disposable rehearsal launcher already exercises; (2) the durable prior-attempts record only reserved generations 2–3, not generation 4 (the disposable, non-scientific startup rehearsal: Slurm job `45942761`, W&B sweep `bgx4yovw`, run `6ikc3xgh`, completed successfully through wandb association/executor selection, stopped before training, no objective).

**Repair, both gaps closed together, no scientific-design change.** (A) `scripts/run_sweep_v1_exact_retry_moriah.sbatch` rewritten to the same manifest-driven, single-positional-argument shape as the rehearsal launcher: strict `"$#" -ne 1` argument-count guard, `exec`s `main_from_manifest` via the canonical Python from a `src.baseline.sweep_v1_launch_manifest` JSON file, no `FLASHNH_RETRY_*` environment variables, no long flag list, no `--export=ALL`. Production and rehearsal now share the identical Python entry, manifest loader, runtime contract, identity resolution, W&B initialization helper, config preparation, and executor selector; they differ only in Slurm resource directives and in the manifest's own `mode` field. (B) `_execute_retry` (the shared core both `main()` and `main_from_manifest` call) gained a `runtime_contract_verified: bool = False` parameter and a hard-fail check, inserted immediately after `target_sweep_id` is resolved and before any durable-intake write or `wandb` import: if the resolved target is the real production sweep (`PRODUCTION_WANDB_SWEEP_ID`, `4x3btz2s`) and the runtime contract was not verified, `_execute_retry` raises `SystemExit` rather than proceeding. `main_from_manifest` passes `runtime_contract_verified=True` (it always runs the contract first); the legacy `main()` passes the default `False`. There is exactly one path that can reach production — the legacy CLI route remains usable only for non-production sweeps and hard-fails the instant it would resolve to production. (C) A new durable prior-attempts artifact, `.scratch_local/sweep_v1_incident_records/prior_attempts_after_attempt004.json` (project-local, untracked per repo policy), adds a generation-4 entry (`status=disposable_rehearsal_stopped_before_training`, `non_scientific=true`, `countable_toward_36=false`, `objective_score=null`) alongside the pre-existing, byte-unchanged generation-2/3 entries; no code change was needed in `assert_generation_not_previously_attempted`, which is already generic over any prior-attempts list.

**attempt004 is not a scientific result.** It is a disposable, zero-training startup rehearsal against a disposable, non-production W&B sweep/run; it is permanently reserved and non-countable toward the 36-valid-trial Bayesian budget, exactly like generations 2–3. **attempt005 remains the next permissible production retry**: `execution_generation=5`, `trial_id` ending `__attempt005`, `retry_of_trial_id=attempt001`, same frozen proposal 1 configuration/fidelity/hyperparameters/Seed A, complete operational history spanning attempts 2–4, proposal 2 untouched.

**Tests.** New/updated coverage across `tests/test_sweep_v1_exact_retry_production_launcher.py` (rewritten for the manifest-driven shape), `tests/test_sweep_v1_exact_retry_bridge.py` (new regression test proving the legacy CLI route cannot reach production without the runtime contract, plus a citation of two pre-existing tests proving the legacy route still works end-to-end for non-production sweeps), and `tests/test_sweep_v1_retry.py` (new attempt005-derivation section: generation 5 derivation, mechanical rejection of generations 2–4, retry-history/provenance/W&B-tag content for attempt005). Pre-existing coverage in `tests/test_sweep_v1_launch_manifest.py` and `tests/test_sweep_v1_exact_retry_bridge_manifest.py` already proves production/rehearsal mode-vs-sweep-id cross-validation and that the runtime contract runs before `wandb.init()`, so no duplicate tests were added there. Full local sweep_v1-scoped suite (excluding the pre-existing, unrelated `neuralhydrology`-import collection failures in six `test_nh_*.py`/`test_run_stage1_nh_entrypoint.py` files, and the separately pre-existing missing-`scipy` failures in `test_sweep_v1_review_analysis.py`/`test_sweep_v1_review_rendering.py`, neither touched by this change) passes clean.

**Not done in this entry.** No Slurm job submitted, no W&B sweep/run/proposal created, no training run, no GPU used, attempt005 not launched, attempts 1–4 and their existing evidence untouched, proposal 2 not consumed. An offline attempt005 pre-submission manifest (resolve-only validated, never submitted, no output directory created) was separately constructed under the established project-local untracked launch-manifest location; exact commit hash, manifest path/checksum, and push/Moriah-sync status recorded in the session's final report, not duplicated here.

## 2026-08-24 — Sweep-v1 trial-1 (attempt001) adjudicated INVALID; monolithic-training + post-hoc-screening repair implemented, committed, and non-authoritatively qualified against attempt001's own checkpoints

**[CLOSED — TECHNICAL REPAIR, NOT A SCIENTIFIC RESULT]** Following the first real Sweep-v1 Bayesian production launch (proposal_order=1, `configuration_id=sweep_v1_cfg_5731e180d1bf9d582afc`, `trial_id=...__attempt001`, Slurm job `45935704`, commit `d8098ee`), the trial terminated `execution_status=INVALID` with `failure_category=blocked_continuation_conflict`: the old bounded-chunk `execute_prepared_pilot_run` trains its first chunk, then a second `continue_run` call finds epoch 2 already sitting flat in the base run directory (because Sweep-v1's generated config bakes the full 12-epoch budget into one `start_run` call) and refuses to proceed. **Adjudication: attempt001 is INVALID — it does not count as a valid scientific trial, consumed no proposal budget, and carries no objective.**

**Repair.** New `pilot_orchestration.execute_prepared_pilot_run_monolithic` (`src/baseline/pilot_orchestration.py`): one continuous `start_run`/discovery call trains straight through `target_epoch`, requires all `1..target_epoch` checkpoints present (never nested under a continuation dir), then performs authoritative raw-space post-hoc screening for every not-yet-logged required epoch via the existing `ensure_validation_results`/`evaluate_screening_checkpoint` path, saving restart-safe `orchestration_state` after each epoch. Returns `blocked_incomplete_monolithic_training`/`blocked_incomplete_post_hoc_screening` rather than a false pass if any epoch is missing. Wired into `src/baseline/sweep_v1_execution.py`'s `run_prepared_trial_in_production` in place of the bounded-chunk executor. Separately, `review_records.json`'s `operations.slurm_job_id` (previously always `null` even though the allocation identity was available) is now populated from the live `SLURM_JOB_ID` forwarded through `execute_prepared_trial`; `scripts/run_sweep_v1_wandb_bridge.py` now sources and passes it. `slurm_state`/`gpu_hours` remain a separate post-hoc `enrich_operations_slurm_accounting` patch (unknowable until the job terminates), unchanged in design. No twelve-progressive-continuation workflow was introduced; the continuation-conflict safety gate itself is untouched (it still protects the legitimate bounded-chunk workflow); no frozen science/fidelity/search-domain/objective changed. **Tests:** new `tests/test_pilot_orchestration_monolithic.py` (12-item required suite) plus updated `tests/test_sweep_v1_execution.py`/`tests/test_sweep_v1_wandb_bridge_provenance.py`; 6 files changed, 762 insertions/37 deletions; full repo regression suite green. Committed `2d750db`, pushed to `origin/master`, Moriah's canonical clone (`/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh`) fast-forwarded to the same commit.

**Non-authoritative post-hoc qualification of attempt001's existing checkpoints.** attempt001's real trial directory (120M: 12 model + 12 optimizer-state checkpoints, epoch-1 validation results) was never modified. A driver script copied the entire directory to a distinctly-named, project-local, untracked path (`evidence/sweep_v1_attempt001_posthoc_qualification_NONAUTHORITATIVE_v001`), redirected only the copy's output-location fields in a deep copy of the real `preparation_record`, and invoked the exact real, now-repaired `run_prepared_trial_in_production` against the copy only (Slurm job `45938733`, catfish-02, ~34 min). Result: `execution_status=VALID`, `final_status=monolithic_training_and_screening_complete`, all 12 checkpoint/screening epochs present and PASS, `objective_score=0.391678449944578` (best_epoch=1; final_epoch_score(E12)=0.367228696815717; best_minus_final=0.024449753128860663; late_gain_10_to_12=0.0). Optimizer-state inspection confirms exactly 50,000 updates/epoch for all 12 epochs (cumulative step counters 50000→600000), at but never over the `max_updates_per_epoch` cap. Population accounting: 400/400 screening basins present in every epoch's validation results. This qualification is **not eligible for the 36-valid-trial Bayesian budget, was never published to W&B (the driver contains no W&B code), and does not relabel attempt001** — attempt001's real `execution_provenance.json`/`review_records.json` were verified byte-for-byte unchanged (still `execution_status=INVALID`, `failure_category=blocked_continuation_conflict`, empty trajectory, `objective_score=null`, `git_commit=d8098ee` i.e. pre-repair) after the qualification run; a transient mtime/permission-metadata artifact observed on the shared HPC filesystem during inspection was not accompanied by any content change and is attributed to the storage layer, not to any write path (no code in the qualification driver or the committed repair ever targets attempt001's real path).

**attempt002 retry contract (specified, not executed).** Same `proposal_id=stage1_phase_b_sweep_v1_original_domain_v001__bayesian__proposal001` / `configuration_id=sweep_v1_cfg_5731e180d1bf9d582afc` / hyperparameters / Seed-A `model_seed=967139`; fresh `execution_generation=2` → fresh `trial_id`/output directory (never reusing or nesting inside attempt001's paths); `retry_of_trial_id` set to attempt001's full `trial_id`; a fresh Slurm allocation. **No proposal 2 is consumed** — attempt002 is a manual exact-repeat of proposal 1's already-assigned point, launched outside the Bayesian controller's normal next-proposal flow (a `wandb agent` step would instead fetch a new point). For W&B: do not resume `wandb_run_id=7nxaim79` (attempt001's crashed run stays in W&B history untouched, contributing no objective); attempt002 gets its own new W&B run under the same `wandb_sweep_id=4x3btz2s`, configured with the identical swept-hyperparameter values so the dashboard groups it with proposal 1, and reports `objective_score` to W&B only if/when attempt002 is VALID. Flash-NH's own bookkeeping remains the sole scientific authority per §4: the existing `valid_result_order` field (already present in the schema, `null` on attempt001 since it has no valid result) is populated on attempt002's `proposal` record once VALID, decoupled from `proposal_order` (the immutable W&B assignment identity, unchanged at 1) — this is the existing mechanism, not a new one, for letting a later attempt's objective represent a proposal without rewriting the earlier attempt's row. **attempt002 was not launched in this task.**

**Not done in this entry.** No W&B objective published anywhere. No new sweep/run/proposal created. attempt002 not launched; proposal 2 not consumed. Exact commit hash, test results, and full 14-item report recorded in the session's final report, not duplicated here.

## 2026-08-24 — Sweep-v1 launch-command seam repaired: explicit `command` contract, environment-based operational-input resolution, no-overwrite safety (implementation + tests only, no launch)

A bounded launch-readiness inspection found the production W&B sweep config had no explicit `command`, so a real `wandb agent` would have used W&B's default (`${env} ${interpreter} ${program} ${args}`), appending the five swept hyperparameters as `--key=value` CLI flags to `scripts/run_sweep_v1_wandb_bridge.py` — flags its argparse does not accept, failing before `wandb.init()` and before proposal-intake provenance. Separately, the existing online-qualification evidence used `wandb.agent(function=...)` (in-process), which never constructs an OS-level `command`/argv at all, so that evidence never actually exercised the CLI-subprocess agent path the real production launcher depends on.

**Repair (one consolidated seam, not just the reported symptom).** `build_production_sweep_config` (`src/baseline/sweep_v1_execution.py`) now declares an explicit `"command": ["${interpreter}", "${program}"]` — no `${args}`, no `${env}`, no hardcoded paths, keeping the W&B config portable. Because W&B — not the sbatch launcher — now constructs the bridge's argv directly from that template, the launcher can no longer inject `--flag value` arguments the way the non-W&B random-control launcher does; instead `scripts/run_sweep_v1_wandb_agent_moriah.sbatch` requires and exports four `FLASHNH_SWEEP_V1_*` environment variables (`PACKAGE_ROOT`, `SCREENING_BASIN_IDS`, `OUTPUT_ROOT`, `PROPOSAL_ORDER`), inherited by `wandb agent` and its children via standard OS subprocess semantics, plus a shell-level positive-integer check on proposal order. `scripts/run_sweep_v1_wandb_bridge.py`'s four CLI flags became optional (kept for direct/manual/test invocation) and are resolved against their environment counterparts by two strict-precedence helpers (`_resolve_path_operational_input`, `_resolve_proposal_order`): agreement is accepted, exactly one supplied is accepted, a contradiction or the absence of both is a hard error — resolved before `PreparationPaths` construction and before `import wandb`, so a missing/malformed operational input never reaches proposal intake. A `FLASHNH_SWEEP_V1_BRIDGE_SELFTEST=resolve_only` hook resolves and prints the four values as JSON and returns before touching wandb, making a real OS-level subprocess test of the exact W&B-constructed argv possible without any network/training. `scripts/build_sweep_v1_production_sweep_config.py --output` now refuses to overwrite an existing file unless `--force` is passed.

**Not reopened.** `PreparedPilotExecutionResult`/`run_prepared_trial_in_production`/`_derive_validity`, the Layer-B provenance design, `write_prepared_proposal(..., allow_layer_b_provenance=True)`'s existing no-overwrite guard, the frozen 5-axis search domain, and the 12-epoch/50,000-update/Seed-A/raw-space scientific contract are all unchanged.

**Tests.** New `tests/test_sweep_v1_launch_command_contract.py` (20 tests): production config shape; real builder serialization and no-overwrite/`--force` behavior; CLI/environment resolver precedence and contradiction/absence/malformed-value hard failures; the real OS-level agent-to-bridge argv contract (argv derived from the real serialized sweep config, run as an actual subprocess with `resolve_only`, proving no swept-hyperparameter flags reach argv and all four operational inputs resolve exactly); and a static sbatch resource/env/concurrency/no-credential-exposure contract check. Full focused Sweep-v1 suite (`test_sweep_v1_execution.py`, `test_sweep_v1_output_dropout_batch_size_axes.py`, `test_sweep_v1_production_adapter.py`, `test_sweep_v1_static_campaign_foundation.py`, `test_sweep_v1_wandb_bridge_provenance.py`, plus the new file): 97 passed, 14 skipped (pre-existing torch-import guards; local `.venv` has no torch), 0 failed — the existing golden CLI-only bridge/provenance tests pass unchanged. `test_sweep_v1_review_analysis.py`/`test_sweep_v1_review_rendering.py` fail in this local `.venv` due to a pre-existing missing `scipy` dependency, unrelated to this repair (those files were not touched).

**Not done in this entry.** No W&B sweep/run/proposal created. No Slurm job submitted. No training run. No real Sweep-v1 production trial consumed — the first eventual launch remains exactly one fresh Bayesian sweep → one proposal → one Slurm allocation → one agent → `--count 1` → one scientific attempt. Pre-existing untracked Moriah `wandb/` directory not touched. Exact commit hash and push/Moriah-sync status recorded in the session's final report, not duplicated here.

## 2026-08-23 — Sweep-v1 local production integration CLOSED; independently approved for commit

**[CLOSED — TECHNICAL, NOT SCIENTIFIC]** Following the prepared-execution
consumer result contract closure immediately below, Sweep-v1's local
production integration layer (`src/baseline/sweep_v1_production_adapter.py`,
`src/baseline/sweep_v1_execution.py`, `src/baseline/sweep_v1_campaign.py`,
`src/baseline/nh_config_generation.py`, the production scripts and
`.sbatch` launchers) is now CLOSED. An independent review verified the
reviewed architecture is genuinely present — `PreparedPilotExecutionResult`
consumed directly; `actual_optimizer_updates_by_epoch` as authoritative
update evidence; VALID/INVALID interpretation and the committed
`derive_trajectory_diagnostics` objective staying in Flash-NH; full
12-epoch checkpoint/screening coverage; 50,000 as `max_updates_per_epoch`
cap semantics; mature requested/evaluated/area-excluded population
accounting; INVALID/PARTIAL trials never producing a finite Bayesian
objective; Bayesian and random-control trials sharing one executor/validity
path; a thin, non-authoritative W&B bridge; early durable proposal-intake
Layer-B provenance; exact-retry identity preservation; provenance-aware
config generation with protected generated targets categorically
non-allowlistable and exact-present-`trial_id` required for same-trial
provenance coexistence (replacing the earlier unsafe `force=True`
overwrite path); and the one-allocation/one-agent/`count=1` production
launch shape for both arms — and returned final verdict: **APPROVE
PRODUCTION INTEGRATION FOR COMMIT**. The final focused safety gate passed
220 tests, 0 skipped, with torch-capable golden VALID/INVALID bridge paths
executed and `git diff --check` clean.

Committed as `a3ae86b91569e27b6e183666675c06f0e7dc89d4` ("Complete Sweep-v1
production integration"): `src/baseline/sweep_v1_production_adapter.py`,
`src/baseline/sweep_v1_execution.py`, `src/baseline/sweep_v1_campaign.py`,
`src/baseline/nh_config_generation.py`, `tests/test_sweep_v1_execution.py`,
`tests/test_sweep_v1_wandb_bridge_provenance.py`,
`tests/test_nh_config_generation.py`,
`scripts/build_sweep_v1_production_sweep_config.py`,
`scripts/run_sweep_v1_wandb_agent_moriah.sbatch`,
`scripts/run_sweep_v1_wandb_bridge.py`,
`scripts/run_sweep_v1_random_control_trial.py`,
`scripts/run_sweep_v1_random_control_moriah.sbatch`.

No scientific policy changed. No real Sweep-v1 production trial has been
consumed. No live W&B, Slurm, GPU, or training occurred during this
closure. The next operational milestone is one serialized real Bayesian
proposal/trial, which remains a separate, not-yet-authorized step.

## 2026-08-23 — Prepared-execution consumer result contract CLOSED; Phase-B Sweep-v1 production integration unblocked

**[CLOSED — TECHNICAL, NOT SCIENTIFIC]** Following the workflow entry
immediately below (Interface / Consumer Contract Gate, `docs/agent_handoff_rules.md`
§5), the prepared executor's consumer-facing result/evidence contract is now
closed. Prepared-execution mechanics remain CLOSED as before, unchanged.
`execute_prepared_pilot_run` (`src/baseline/pilot_orchestration.py`) now
returns a typed `PreparedPilotExecutionResult` — the generic, campaign-agnostic
factual execution receipt a higher-level scientific workflow such as Sweep-v1
needs. It exposes: physical checkpoint inventory (`checkpoint_inventory`, via
the existing mature `discover_physical_checkpoints`); the complete,
epoch-ordered screening history (`screening_events`, each entry the mature
`evaluate_screening_checkpoint` return shape); and stopping/state facts
(`blocked`, `blocked_reason`, `stopped`, `stop_reason`, `early_stopping_state`).
Actual optimizer-update evidence stays out of the eager receipt (torch-dependent,
not every consumer needs it) and remains available through the existing
authoritative `actual_optimizer_updates_by_epoch` helper. The type carries no
campaign-specific concept — no `VALID`/`INVALID`, `best_score`/`best_epoch`,
or Bayesian objective.

As part of this closure, resumed `execute_prepared_pilot_run`/`run_pilot`
calls now correctly reconstruct the run's full screening history from durable
state (`logged_screening_epochs`) plus the physical checkpoint inventory,
fixing a prior bug where a resumed call's evidence bundle silently carried
only that invocation's newly-processed screening epochs rather than the
run's complete history — a correctness fix to `run_pilot`'s evidence-bundle
content, not a change to its training/continuation/stopping/evaluation
behavior.

An independent read-only review applied the Interface / Consumer Contract
Gate: verified each result field's single authority, the resume
screening-history reconstruction's correctness (including correct
`owning_run_dir` use for continuation-directory checkpoints), `run_pilot`
backward compatibility, and the repaired legacy test fixture's realism. A
vertical consumer-contract test proves a generic consumer can establish
checkpoint coverage, actual optimizer-update evidence, NH evaluation
coverage, screening coverage, screening-population accounting, and the
raw-space median NSE trajectory using only the receipt plus
`actual_optimizer_updates_by_epoch` — no filesystem crawling, no reopened
predictions, no re-derived hydrologic metrics. All focused and regression
tests passed. Commit `63c31a983b2a494e3078ad18a5e97c3cf3b876ee`
(`src/baseline/pilot_orchestration.py`,
`tests/test_prepared_execution_core.py`, `tests/test_pilot_orchestration.py`).

No scientific policy, candidate set, evaluation rule, or sealed-set scope
changed. Sweep-v1 production integration, paused pending this contract (see
`docs/FLASHNH_CURRENT_STATE.md`), may now resume against this closed
contract; this entry does not itself specify or redesign that integration.

## 2026-08-23 — Workflow: adopted Interface / Consumer Contract Gate for agent handoffs

**[DECIDED — WORKFLOW/PROCESS, NOT SCIENTIFIC]** The user approved a durable
workflow lesson from the Phase-B Sweep-v1 production-adapter integration
difficulty. W&B tracking/telemetry qualification and execution-provenance
evidence had each previously been closed within their own scope (see the W&B
offline launch-contract and real-artifact qualification entries below), but
Phase-B integration work exposed that the prepared executor's
consumer-facing result/evidence contract — the structured receipt Sweep-v1
needs to determine trial validity — was a separate, unresolved interface that
neither prior closure covered. Broad claims like "tracking is closed" or
"execution is qualified" had been silently read as covering this consumer
contract too, which they did not.

Future substantial reuse/integration work (cross-component production
integration, reuse of a mature subsystem by a new consumer, reusable-component
extraction, or evidence/tracking/result plumbing where scientific validity
depends on the interface) must apply the Interface / Consumer Contract Gate
now recorded in `docs/agent_handoff_rules.md` §5: identify producer,
consumer, required inputs/outputs, fact authority, failure semantics, and a
vertical synthetic/integration test; prefer scoped closure language over
broad claims; and route missing lower-layer facts to a repaired lower-layer
contract rather than an ad hoc higher-layer reconstruction. This entry adopts
the workflow rule only; it does not change any scientific policy, and it does
not itself define the Sweep-v1 execution result contract (that remains a
separate technical task).

## 2026-08-22 — Phase-B Sweep-v1 launch contract frozen

**[DECIDED]** The completed 5/5 epoch-budget calibration freezes Sweep-v1 at
12 epochs, 50,000 updates/epoch, Seed A, every-epoch raw-space screening, and
no performance stopping; objective is best eligible median per-basin
raw-space NSE through epoch 12. Epoch 10 directly sufficed for the tested
cohort; 12 is a conservative margin for untested joint configurations, while
14 found no further cohort best checkpoint. The original domain is 36 valid
Bayesian and 12 frozen IID-random trials over the five recorded axes; its
domain is immutable within a versioned wave, with human boundary reviews at
about 12 and 24 valid Bayesian trials. Online W&B qualification remains a
CPU-Slurm prerequisite before science launch. Detailed rules, visualization
requirements, authority split, and deferred items are canonical in
`docs/stage1_phase_b_sweep_v1_launch_contract.md`. This entry implements or
launches nothing.

## 2026-08-22 — Phase-B adopted screening-subset portability repair

The accepted Stage-1 provisional operational screening subset v001 did not change: it is the epoch-9, 400-basin realization produced by `scripts/generate_stage1_screening_subset.py` (seed `42`, `stage1_screening_subset_proportional_composite_stratum_selection_v1`), with SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372`. Historical Phase-A launchers depended on this repo-relative report artifact as ignored state in their historical Moriah worktree. Clean canonical-clone migration exposed that operational dependency; it does not reopen any Phase-A scientific conclusion. The exact historical artifact is now promoted outside Git to the stable Flash-NH project-data location and Phase-B requires its pinned checksum, 400 unique IDs, and development-population membership. Historical campaigns identify the common accepted path/population, but not every retained run has a subset-file checksum.

## 2026-08-21 — Phase-B Track-A epoch-budget calibration core contract frozen (not launched)

**[DECIDED — CALIBRATION DESIGN]** Purpose: determine the common Sweep-v1 epoch budget among `8/10/12/14`, not select a configuration. The frozen cohort is C1 anchor (`lr=3e-4`, H128, batch256), C2 low LR (`1e-4`, H128, batch256), C3 high LR (`1e-3`, H128, batch256), C4 late H64 (`3e-4`, H64, batch256), and C5 convergence stress (`3e-4`, H256, batch128; deliberately a joint H/batch corner). All use PT, seq72, `[128,32]` tanh embedding, embedding dropout 0.10, output dropout 0.25, Adam, Seed A 967139, lead6, and 50k updates/epoch.

Each candidate is one logical uninterrupted epoch-1--14 trajectory with `save_weights_every=1`, no performance-based early stopping, and every epoch 1--14 authoritative raw-space-screening eligible. Existing NH epoch-specific evaluation and Flash-NH raw-space evaluation may run after training; continuation is technical recovery only. The common Sweep-v1 epoch budget remains **[OPEN]**: no calibration training has run and no winner is implied. This does not reopen the five axes, `{128,256,512}` batch support, 50k cap, PT, seq72, or lead6.

**[PROVISIONAL ANALYSIS RULE]** For cutoffs `k={8,10,12,14}`, inspect best score/epoch through k, late regret versus 14, ranking, top-2 membership, Spearman agreement, and rising trajectories. Working checks: no late regret above 0.01 median NSE (also report 0.005 sensitivity), stable top-2, rho >= 0.9, and no clearly still-rising candidate; a threshold-sensitive result gets conservative review, not false precision.

## 2026-08-21 — Phase-B batch-size operational qualification closed

**[DECIDED FOR SWEEP V1]** Batch-size search values are frozen as
`{128,256,512}` after operational H256/L4 eight-update qualification. This
demonstrates practical execution viability only; no winner was selected and
higher-fidelity HPO must evaluate scientific performance. Technical provenance:
`docs/phase_b_batch_size_operational_qualification.md`.

## 2026-08-20 — Phase-B Task-A decisions and `output_dropout` / `batch_size` plumbing increment

**Scientific/design decisions.** Sweep v1 searches exactly `learning_rate`,
`hidden_size`, `embedding_dropout`, `output_dropout`, and `batch_size`. Adam
is fixed. `initial_forget_bias`, weight decay/regularization, learning-rate
schedules, and optimizer search are excluded from this first joint-search
scope, not declared permanently irrelevant. Sweep-v1 medium fidelity uses the
same `max_updates_per_epoch=50,000` across batch sizes: this holds optimizer
update opportunity constant, not sample exposure, and is a Sweep-v1 policy
rather than a universal project rule. Raw-space screening occurs every epoch.
There is no performance-based scientific early stopping; every candidate
receives the complete predefined budget and the objective is its best observed
eligible raw-space screening checkpoint within that budget.

**Provisional items.** `output_dropout` is continuous-uniform `0.0`--`0.4`,
a conservative working range around inherited `0.25`, not a previously
one-dimensional-characterized optimum. Preferred `batch_size` candidates are
`{128, 256, 512}`, pending technical/operational qualification. Planning
direction is approximately 30--40 Bayesian and 10--15 frozen random-control
trials; exact counts remain open.

**Open items.** Exact epoch budget, final batch-size qualification, exact
Bayesian/random counts, Bayesian concurrency, W&B/Slurm sweep-agent
architecture, Seed-B finalist count, higher-fidelity promotion, and Task-B
Evaluation Framework scientific choices remain open.

**Implementation status.** This implementation increment adds only low-level
`output_dropout` and `batch_size` override validation, configuration
threading, identity, provenance, and continuation protection. No HPO candidate
scheme, W&B sweep/controller, random-control generator, Slurm sweep agent, or
training run has been implemented or launched; no sealed data were accessed.

Project: Flash-NH — near-real-time and forecast-aware hydrological modeling pipeline.

## 2026-08-19 — Stage 1 — Evaluation Framework v1 + Phase-B Bayesian HPO Design: documentation-only transition handoff

**Scope.** Documentation-only transition task. Follows the Dynamic-Input-Family-A closure (`205ce64`) and the agent-governance adoption (`d83fde0`), both unchanged by this entry. Records scientific decisions made about the next phase — captured now so they survive across new ChatGPT/Claude sessions and multiple parallel workstreams, rather than living only in conversation. **Does not implement HPO, W&B sweeps, or an event separator; does not launch training; does not run new scientific evaluation; does not reopen Dynamic-Input-Family-A; does not access sealed data.**

**New canonical document.** `docs/stage1_phase_b_hpo_evaluation_plan.md` — the design/handoff document for this phase. Every substantive statement in it is tagged `[DECIDED]` / `[PROVISIONAL]` / `[OPEN]` / `[DEFERRED]` so implementation agents cannot mistake a working assumption for binding policy.

**Two parallel tracks (adopted).** Track A — Phase-B joint multidimensional HPO: W&B Bayesian search as the primary adaptive mechanism, plus a seeded random-search control drawn from the same space, frozen before Bayesian outcomes are inspected; initial search objective is median per-basin raw-space NSE on the frozen development-validation screening population. Track B — Evaluation Framework v1: exact-hour categorical/operational metrics (POD, conditional/anticipatory POD, FAR, CSI, TSS) plus a deterministic, candidate-independent, **observed-only, variable-duration** hydrologic event separator (explicitly *not* a universal fixed window — flashy basins differ too much in drainage area/response time) and event diagnostics (peak magnitude/timing error, volume, shape). **HPO does not wait for Track B to be complete; Track B does not replace the Sweep-v1 HPO objective.**

**Data roles (unchanged, restated precisely).** ~2,307 development-training basins, training period `2020-10-14`–`2023-12-31`. The frozen ~400-basin screening subset is a **subset of the development population** (not spatially unseen), evaluated over `2024-01-01`–`2024-12-31`; because Sweep v1 will query it repeatedly, it becomes part of tuning by construction and must never later be called an independent final test. NeuralHydrology's transformed-space loss remains a training diagnostic only — Flash-NH raw-space evaluation is authoritative, as throughout Phase A. Sealed 2025 temporal test, non-CA spatial holdout, and California remain untouched, per existing `docs/stage1_scientific_baseline_design.md` §8/§8b/§8c policy (unchanged by this entry).

**Bayesian-vs-random-control methodology (adopted).** Comparison focuses on best-so-far NSE vs. completed trials / cumulative GPU-hours, score distributions, search-space coverage, and whether Bayesian trials concentrate in productive regions — explicitly **not** primarily by wall-clock completion time, since random search is inherently more parallel. Exact trial counts and Bayesian concurrency remain open.

**Search-space framing (adopted, not frozen).** Strong candidate Sweep-v1 dimensions: learning rate, hidden size, embedding dropout, output dropout. Batch size is a candidate fifth dimension, not yet decided. Forget-gate bias, weight decay, LR-schedule parameters, and optimizer type all require explicit review before inclusion — optimizer must not be documented as permanently fixed (current provisional expectation: keep Adam unless inspection gives concrete reason to reopen). Fixed for Sweep v1 unless explicitly reopened: `PT` dynamic-input family, `seq_length=72`, `[128,32]` tanh static embedding, current lead/target, current static attribute matrix, model head/output activation, target/split/package semantics — all explicitly deferred structural decisions, not claims of optimality.

**Fidelity (explicitly OPEN, not resolved by this entry).** The Phase-A 25k-updates × 6-epoch regime showed repeated cadence sensitivity across LR-A, Embedding-Dropout-A, and Dynamic-Input-Family-A (best checkpoints often not at the final epoch; sparse cadences missed true best-observed checkpoints). A denser/higher-fidelity Phase-B protocol (examples under discussion only: ~50k updates/epoch, ~10–12 epochs, denser screening cadence) is a plausible direction but **not frozen** — `50k`×`12` must not be treated as adopted policy anywhere downstream.

**Benchmark/evaluation-hierarchy decisions (adopted).** No composite "Flash-NH score" at this stage — richer metrics serve as diagnostics/promotion evidence first. Stratification (basin area, flashiness, hydroclimate, geography, severity, lead) is real but deferred past the initial unstratified Sweep-v1 objective. Persistence (`Qhat(t+L)=Qobs(t)`) becomes an explicit near-term benchmark. National Water Model and a future forecast-forcing "perfect forcing" reference are deferred, not blockers.

**Seed strategy (adopted).** Seed A for the full Phase-B search; the search is not multiplied across seeds. Seed B reserved for a small number of promoted finalists, to separate apparent HPO gains from stochastic initialization noise. Exact finalist count open.

**W&B/Slurm architecture (constraint adopted, implementation open).** Moriah login nodes must not train; a safe design routes W&B controller → Slurm GPU allocation/sweep worker → Flash-NH proposal validation → NH training → Flash-NH raw-space evaluation → objective returned to W&B, without W&B ever bypassing Slurm allocation, clean-tree/commit guards, configuration legality, sealed-set protection, or provenance. Exact sweep-agent architecture and concurrency remain open, to be recommended (not implemented) by Task A.

**Documentation changes made by this entry.** New: `docs/stage1_phase_b_hpo_evaluation_plan.md`. Updated: `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry + header), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (narrow roadmap-consistency note only, no Phase-A history rewritten), `docs/stage1_wandb_user_guide.md` (narrow planned-Phase-B-sweep note, clearly labeled future/unimplemented). No `src/`, `scripts/`, `tests/`, W&B config, scientific YAML, or Slurm launcher touched.

**Next (named only, not started by this entry).** Task A — Phase-B Bayesian HPO Launch Design Review (read-only/design-first). Task B — Evaluation Framework v1 Scientific Design (read-only/design-first). Full task framing: `docs/stage1_phase_b_hpo_evaluation_plan.md` §16.

**Not done by this entry.** No HPO launched, no W&B sweep implemented, no event separator implemented, no training launched, no new scientific evaluation run, Dynamic-Input-Family-A not reopened, no sealed temporal-test/spatial-holdout/California data accessed, nothing beyond documentation committed.

## 2026-08-16 — Stage 1 — Dynamic-Input-Family-A CLOSED: `PT` (precipitation + temperature) adopted as the provisional Stage-1 working family; PTM/PTMW not promoted; no H256 rescue warranted (documentation-only closure)

**Scope.** Documentation-only closure task. The full base campaign (four real Moriah training runs, `P`/`PT`/`PTM`/`PTMW`, six epochs each, at the frozen `dynamic_input_family_seedA_25k_v001` contract), the true multi-candidate hydrograph-overlay review (frozen 8-basin panel), and a dedicated 400-basin/1,200-event high-flow and event-level audit are all already complete, performed earlier in this session. This entry records the final predictor-family decision, retains and commits the supporting reusable evaluation code, produces the closure figure pack and supervisor summary (both project-local, gitignored, not part of this commit), and updates canonical documentation. **It launches no new training, launches no H256 rescue run, does not start Phase B, and does not implement Stage-1 Evaluation Framework v1.**

**Campaign identity.** `dynamic_input_family_seedA_25k_v001` — four candidates (`P`/`PT`/`PTM`/`PTMW`), all other settings frozen at the design-freeze contract below (Seed A `967139`, `[128,32]` learned static embedding, `hidden_size=128`, `learning_rate=3e-4`, `output_dropout=0.25`, `seq_length=72`, lead 6h, target `qobs_mm_per_h_lead06`, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, the fixed development-training population, the fixed ~400-basin development-validation screening population, strict real offline-W&B contract throughout). Campaign implementation/training commit `a3bf51266859a8706b40cc9e862acab793ce15c7` ("Freeze Dynamic-Input-Family-A design and implement P/PT/PTM/PTMW dynamic-input override machinery") — the scientific campaign state against which the closure evidence and figure pack were generated. The Dynamic-Input-Family-A scientific closure and reusable evaluation tooling are recorded in a separate closure commit on top of this campaign commit.

**Whole-record result (essential finding only).** Raw-space median per-basin NSE (400-basin development-validation screening population), all 6 epochs, true per-basin paired comparisons: `PT` beats `P` in 63-71% of matched basins at every epoch (median NSE gain ≈0.03-0.06) — the one robust, repeated, basin-general improvement found anywhere in this campaign. `PT` also achieves the campaign's single strongest observed whole-record skill (epoch 3, median NSE ≈0.3726, 75,000 cumulative optimizer updates). `PTM` shows no reproducible incremental benefit over `PT` (near-zero median diff, basin-improvement fraction oscillating around the 0.5 coin-flip line across epochs). `PTMW` is a near-tie with `PT` on whole-record skill (median diff within ±0.02, fraction `PTMW`-better ≈0.43-0.57 with multiple sign flips across epochs).

**True hydrograph-overlay review.** The frozen 8-basin panel (Obs + `P` + `PT` + `PTM` + `PTMW`, shared axes, same frozen event window per basin) showed 3 of the 8 basins (`07261000`, `08072300`, `14301500`) with apparently meaningful `PTM`/`PTMW` improvement during specific high-flow events. This observation was explicitly treated as illustrative, not population-level evidence, and motivated the dedicated event audit below rather than being used directly as a selection criterion.

**High-flow/event audit (400/400 basins, 1,200 deterministically selected Q95 events, top-3/basin, 72h peak separation, 24h-before + 48h-after window, event-weighted and basin-balanced views).** Conditional analysis (flow ≥ basin Q95): `PT` vs `P` is clearly positive (58-64% of basins improve on RMSE/KGE/|PBIAS|); `PTMW` vs `PT` shows a small, checkpoint-robust edge (52-60% of basins) — real but modest. Event-level analysis: `PT` vs `P` remains positive on peak magnitude, event volume, and event shape (55-61%); `PTMW` vs `PT` is essentially a near-tie on peak magnitude and event volume (~50-51%) and only a small positive tendency on event shape — **the conditional `PTMW` edge does not translate into a broad event-level peak/volume advantage.** Peak timing is tie-dominated for both comparisons (~44-50% ties) and is not discriminative. Severity stratification (`[Q95,Q99)` vs `≥Q99`; the event-selection protocol itself skews toward severe events): **no detectable increase in `PTMW` benefit was observed across the severity strata represented by the selected event population** — this is explicitly not a claim that severity dependence has been ruled out generally, only that none was detected within this sample. Per-basin cross-check against the 8 frozen overlay basins confirmed the 3 flagged basins sit in the favorable tail of the 400-basin population, while 2 other frozen basins (`06894200`, `08061540`) show the opposite pattern (a conditional improvement that reverses into an event-level regression) — the overlays are interpretation/sanity evidence, not model-selection votes. Overlay representativeness caveat: the 8 frozen basins are not a representative sample of the 400-basin screening population and are never used as such.

**Final decision (adopted, provisional, binding for Stage 1 going forward).** `PT` — exactly `mrms_qpe_1h_mm`, `rtma_2t_K` — is **the provisional Stage-1 Dynamic-Input-Family-A working family**. It is explicitly **not** "the final optimal dynamic-input family," **not** "globally optimal," **not** "permanently superior to `PTMW`," and this closure is **not** "proof that humidity/wind do not matter." Rationale (8 points): (1) `PT` is the one robust, repeated, basin-general improvement over `P` found anywhere in the campaign; (2) `PT` achieves the campaign's strongest observed whole-record skill; (3) `PTM` shows no reproducible incremental benefit over `PT` at any epoch; (4) `PTMW` is near-tied with `PT` on general whole-record skill; (5) `PTMW`'s modest, reproducible conditional high-flow advantage does not translate into a broad event-level peak-magnitude or event-volume advantage; (6) the added moisture/wind complexity has not earned promotion over `PT` at this Stage-1 fidelity; (7) the evidence does not warrant an H256 capacity-rescue probe for any candidate; (8) `PTMW` remains documented as the nearest broader credible alternative, not dismissed as useless. `PT` epoch 3 (median NSE ≈0.3726) may be called **the best observed `PT` checkpoint in this specific Phase-A campaign** — this is explicitly not converted into a universal training-budget rule. **Dynamic-Input-Family-A closes the predictor-family decision, not the future training-duration decision.**

**Rescue policy — not exercised.** The design freeze's rescue policy (at most one standardized `hidden_size=256` capacity probe for a weak/ambiguous non-reference family) is not exercised: no candidate's result was weak or ambiguous enough to warrant it under the adopted decision above. No H256 rescue run has been launched by this entry or is authorized by it.

**Reusable evaluation capabilities retained (committed by this entry).** `render_multi_candidate_basin_panel()` (`src/baseline/hydrograph_rendering.py`) — a general-purpose true N-candidate overlay renderer (arbitrary candidate set, shared axes, observed-series consistency checks), not Dynamic-Input-specific; reviewed and judged reusable for future HPO-finalist/sequence/architecture/lead-time comparisons. `select_high_flow_events()` (`src/baseline/hydrograph_atlas_events.py`) — a deterministic, observed-only, candidate-independent high-flow event selector (explicit threshold/separation/window semantics), retained alongside the pre-existing `select_atlas_events()` (unchanged), which serves a distinct magnitude-stratum purpose and is not overwritten. `src/baseline/high_flow_event_metrics.py` (new) — `basin_high_flow_threshold()`, `high_flow_conditional_metrics()`, `event_metrics()`; small, general, documented; reuses `raw_space_metrics()` rather than reimplementing metric math. Matching test suites for all three (`tests/test_hydrograph_rendering.py`, `tests/test_hydrograph_atlas_events.py`, `tests/test_high_flow_event_metrics.py`) committed alongside. **No large new evaluation architecture was built for this closure** — these are the minimum reusable primitives the campaign already needed.

**Known cosmetic issues (documented, not fixed).** Ad-hoc/untracked analysis code produced during the event audit had a severity-breakdown CSV missing a couple of descriptive columns and inconsistent basin-ID zero-padding in one intermediate join. Both are cosmetic, confined to untracked scratch analysis code (never committed, never part of the reusable capability set above), and did not affect any reported metric. Documented here per this closure's own decision not to invest further engineering into campaign-specific scratch.

**Figure pack, evaluation evidence, and supervisor summary (project-local, gitignored, not part of this commit).** `.scratch_local/moriah_evidence/dynamic_input_family_a_closure/figures_v001/` — 8 figures (learning trajectories; paired NSE effects; fraction-of-basins-improved; high-flow conditional comparison; event-level comparison [central closure figure]; general-vs-event synthesis [explicitly not a composite score]; representative hydrograph montage drawn from the pre-existing frozen 8-basin panel; progression-diagram schematic) plus `FIGURE_INDEX.md` (question/takeaway/caveat per figure). `.scratch_local/moriah_evidence/dynamic_input_family_a_closure/SUPERVISOR_SUMMARY.md` — a plain-language, ~1-page summary (what we tested / main result / why this matters / what comes next) that does not implement or pre-empt the next milestone. `EVIDENCE_MANIFEST.md` (same directory) records source-file identity, SHA256 checksums, campaign commit, script identity, and generation timestamp for every figure input.

**Campaign-specific scratch retained untracked (not committed).** `dynfam_event_audit_runner.py`, `dynfam_event_audit.sbatch` — the event-audit driver scripts remain untracked, per this closure's decision to keep campaign-specific orchestration out of the reusable-capability commit.

**Next milestone (named only, not started, not designed by this entry).** Stage-1 Evaluation Framework v1 + Phase-B Fidelity Design. Unresolved questions carried forward unanswered: which metrics should be used routinely vs. only as diagnostics; which metrics or metric combinations should be authoritative for promoting a model configuration; how the high-flow-conditional and event-level audit methodology developed in this closure should be formalized into a standing evaluation protocol; how a higher-fidelity Phase-B training/validation protocol should be designed before the first broader hyperparameter search; whether/when an H256 (or other capacity) probe should be revisited for `PTMW` under a future higher-fidelity protocol; whether dewpoint or a both-moisture ablation should be revisited. **None of these questions are answered by this entry.**

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry + updated header), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.22), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-16 closing section).

**Not done by this entry.** No new training launched, no H256 rescue run, no Phase B started, no Stage-1 Evaluation Framework v1 implemented, no sealed temporal-test/spatial-holdout/California data accessed. Generated figures/reports/evidence remain project-local and gitignored; only the reusable `src/`/`tests/` capability set and canonical documentation are committed by this entry.

## 2026-08-16 — Stage 1 — Dynamic-Input-Family-A design frozen: four-family `P`/`PT`/`PTM`/`PTMW` dynamic-input hierarchy at the `seq_length=72` anchor, gap channels removed from model inputs, dewpoint deliberately omitted from the primary hierarchy, U/V wind kept paired (documentation-only design freeze)

**Scope.** Documentation-only design-freeze task, following the accepted read-only Dynamic-Input Family Design Survey earlier in this session (full A-J report, accepted without correction) and a full-scale (2,307-basin) re-confirmation of that survey's two evidentiary audits. No Moriah/h2o access, no Slurm submission, no NeuralHydrology training or inference, no full-population validation, no experiment launched by this entry. Confirmed before any edit: clean tracked tree at `HEAD` `dda254b` ("Close Sequence-Length-A and adopt 72-hour working context").

**Purpose (adopted).** Dynamic-Input-Family-A is the next milestone on the roadmap set by the Sequence-Length-A closure (2026-08-15 entry above; `docs/stage1_validation_optimization_foundation.md` Part L.20): characterize a small number of physically meaningful dynamic-input variable families at the newly adopted `seq_length=72` working anchor. This is explicitly **not** an automated feature-selection search, **not** joint Phase-B HPO, and **not** a final choice of Stage 1's production dynamic-input set — it is a bounded, physically motivated range characterization comparing four nested variable families under an otherwise-frozen contract.

**§1A — Gap-flag audit re-confirmed at full 2,307-basin scale (`gap_flag_channel_leakage_audit_20260815.json`).** Development-training: 57,453,283 admissible windows, 0 MRMS-gap-flag-positive, 0 RTMA-gap-flag-positive, 0 issue-time-flag-positive. Development-validation: 19,528,664 admissible windows, identically all-zero. Package reconciliation: 136 canonical MRMS gap timestamps + 2 canonical RTMA gap timestamps = 138 total, symmetric difference against the package's own gap-timestamp inventory is 0.

**Gap-channel decision (adopted, binding for this campaign).** `mrms_qpe_1h_mm_gap` and `rtma_gap` remain in the certified `stage1_scientific_package_v002` package unchanged — they are **package variables**, retained for QC/provenance and for any future policy that admits gap-affected windows. Under the current hard-exclusion admission policy, both are constant-zero for every admissible development-training and development-validation input window; carrying two always-zero channels into the model's `dynamic_inputs` vector adds no information and is model-input dead weight, not a package defect. They are therefore removed from the NH model's `dynamic_inputs` vector (the **model predictor variable** set) for every Dynamic-Input-Family-A candidate. **This is not a claim that gap flags are "useless in general"** — under a different, more permissive admission policy they would carry real information; it is a claim specific to the current hard-exclusion policy's admitted-window population. **The package itself is not changed, rebuilt, or version-bumped by this decision** — this is a modeling-input choice layered on top of an unchanged package.

**§1B — Physical-variable characterization re-confirmed at full 2,307-basin scale (`dynamic_input_family_audit_20260815.json`).** Six physical `v001-core` variables (`mrms_qpe_1h_mm`, `rtma_2t_K`, `rtma_2d_K`, `rtma_2sh_kgkg`, `rtma_10u_ms`, `rtma_10v_ms`) show no sentinel, clipping, scaling, or other pathology at full scale. Moisture redundancy: global Pearson correlation between dewpoint (`rtma_2d_K`) and specific humidity (`rtma_2sh_kgkg`) ≈0.9512 (combined, 85.26M points), Spearman ≈0.9947; seasonal range ≈0.925-0.963; temperature-regime range ≈0.906-0.967; basin-level median ≈0.964, p95 ≈0.977 (development_training population). Both are directly sourced RTMA fields (neither is derived from the other). Wind: `rtma_10u_ms`/`rtma_10v_ms` are physically plausible and non-degenerate at full scale, with no evidence either component alone is redundant or uninformative.

**Moisture decision (adopted, cautious wording — binding).** `rtma_2sh_kgkg` (specific humidity) is adopted as the **primary single moisture representation** for the `PTM`/`PTMW` families. Rationale: (1) strong empirical redundancy between dewpoint and specific humidity at full scale (Pearson ≈0.95, Spearman ≈0.99, both directly sourced, neither derived); (2) simplicity — avoiding two Kelvin-valued thermal/moisture channels (`rtma_2t_K` and `rtma_2d_K`) in the smallest multi-variable families; (3) specific humidity is a directly sourced moisture mass-fraction, a natural single representative. This is a **Phase-A structural simplification, not proof dewpoint has zero predictive value** — dewpoint is not evidence-rejected, only omitted from this hierarchy's primary path. **Explicit correction, must be honored exactly going forward:** this decision must **never** be justified by treating the historical dewpoint lookup-key bug (fixed prior to this session) as a scientific disadvantage of dewpoint — the bug was fixed and is not evidence that dewpoint is inherently inferior. A both-moisture ablation (`rtma_2t_K` + `rtma_2d_K` + `rtma_2sh_kgkg` together) remains a possible, explicitly deferred, later ablation — not part of Dynamic-Input-Family-A.

**Wind decision (adopted, binding).** `rtma_10u_ms`/`rtma_10v_ms` must always travel together — no U-only or V-only family is defined or permitted. Inclusion of the wind pair is a separate, explicit structural family step (`PTMW`), not an automatic addition once moisture is included.

**Main family matrix (frozen, exact — the four Dynamic-Input-Family-A candidates).**
- **`P`** — precipitation only: `mrms_qpe_1h_mm`. Lower-bound/reference family.
- **`PT`** — precipitation + temperature: `mrms_qpe_1h_mm`, `rtma_2t_K`.
- **`PTM`** — precipitation + temperature + moisture: `mrms_qpe_1h_mm`, `rtma_2t_K`, `rtma_2sh_kgkg`.
- **`PTMW`** — precipitation + temperature + moisture + winds: `mrms_qpe_1h_mm`, `rtma_2t_K`, `rtma_2sh_kgkg`, `rtma_10u_ms`, `rtma_10v_ms`.

This is intentionally **5 physical channels, not 6**: dewpoint (`rtma_2d_K`) is omitted from the primary hierarchy per the moisture decision above; both gap flags are package-only/QC channels for this experiment, never a model predictor. Deferred `v001-fullmet` variables (pressure, cloud cover, visibility, gust, ceiling) are explicitly out of scope and not implemented by this campaign.

**Common anchor (frozen, unchanged from the Sequence-Length-A-closed contract — every candidate varies only `dynamic_inputs`).** Seed A (967139); `[128,32]` learned static embedding (tanh activation, embedding dropout 0.10); `hidden_size=128`; `learning_rate=3e-4`; `output_dropout=0.25`; `seq_length=72`; lead 6h; target `qobs_mm_per_h_lead06`; `max_updates_per_epoch=25000`; six training epochs; one uninterrupted segment per candidate; the fixed development-training population; the fixed ~400-basin development-validation screening population; strict real offline-W&B contract throughout. `seq_length=72` remains the provisional (not proven-optimal) working anchor established by Sequence-Length-A. Campaign identity: `dynamic_input_family_seedA_25k_v001`.

**Evaluation design (adopted, unchanged methodology from prior Phase-A axes).** Raw-space median per-basin NSE (400-basin screening population) primary. Full epoch 1-6 trajectories required for all four candidates (official cadence epochs 3/6 via the standard screening path; retrospective epochs 1/2/4/5 via the already-qualified `pilot_diagnostic_eval.py`, reused unmodified). True per-basin paired comparison (matched basin, not aggregate-only deltas) required. Late-window (epochs 4-6) behavior required, not only the epoch-6 endpoint. Transformed-space training loss remains a diagnostic only, never the official scientific model-selection metric. The frozen 8-basin `phase_a_validation_hydrograph_panel_v001` sanity check applies, using the **same** frozen event/window/scale/axes as prior Phase-A closures — **no 72h display-window widening for this campaign**: Sequence-Length-A's antecedent-window widening was specific to an experiment that itself varied historical context; Dynamic-Input-Family-A varies input *variables*, not context length, so the display convention reverts to the standard (non-widened) window.

**Rescue policy (adopted, RULE only — not exercised by this design freeze).** If a non-reference family (`PT`/`PTM`/`PTMW`) is weak or ambiguous relative to `P` at the standard `hidden_size=128` anchor, **at most one** standardized `hidden_size=256` capacity probe may be run for that specific family, as a single additional diagnostic candidate — never a second search dimension, never applied preemptively, never pre-created or pre-trained. `P` is the reference family and is **never** "rescued" — a weak result for `P` is a direct scientific finding (precipitation alone is insufficient at this fidelity), not a candidate for capacity rescue. A rescue probe is not guaranteed to change any conclusion. No rescue candidate is part of the base four-candidate allowlist; it exists only as an optional, explicitly-named future addition if a genuine ambiguity is found after the base four are evaluated.

**Deferred items (adopted, explicitly out of scope for this campaign).** Dewpoint ablation and both-moisture ablation (moisture decision above); `v001-fullmet` variables (pressure, cloud cover, visibility, gust, ceiling); longer sequence-length testing beyond the `seq_length=72` anchor; Phase B joint HPO; any sealed temporal-test/spatial-holdout/California-data evaluation.

**Minimum implementation plan (already implemented by this same session, see the implementation entry that follows this one once written).** A generic per-run `dynamic_inputs` override on `PilotRunSpec` plus a new `validate_dynamic_inputs_override()` structural validator in `nh_config_generation.py`; resolution threading through `build_pilot_bundle_with_validation_scope()`/`build_pilot_bundle()` in `pilot_lead06_config.py` (the pre-existing `validate_dynamic_inputs()` "old 8-input equality gate" is left completely unchanged as an unconditional package-integrity check, independent of any override); matching `dynamic_inputs_override`/`resolved_dynamic_inputs` provenance fields in `pilot_tracking.build_pilot_run_identity()`; a new `enforce_pilot_dynamic_inputs_identity()` always-active, W&B-independent continuation-safety guard in `pilot_orchestration.py`, mirroring the existing cap/LR/hidden-size/embedding-dropout/seq-length identity guards exactly; a closure-splice launcher/sbatch pair mirroring the Sequence-Length-A closure template, with exactly four trainable run_ids (`P`/`PT`/`PTM`/`PTMW`) and no rescue candidate in the base allowlist.

**Not launched by this entry.** No dynamic-input-family candidate has been trained, no Slurm job submitted — this entry documents the frozen design. Implementation, preparation-only qualification, and readiness assessment are recorded separately as this session's work continues.

## 2026-08-15 — Stage 1 — Sequence-Length-A closed: `seq_length=72` adopted as provisional working anchor, `seq_length=48` nearest alternative, hydrograph sanity check clean, dynamic-input family characterization next (documentation-only closure)

**Scope.** Documentation-only closure task. Sequence-Length-A execution (four real Moriah training runs, `seq_length` ∈ `{12,24,48,72}`), quantitative raw-space/common-support/paired-basin evaluation, and a dedicated hydrograph sanity check with a widened antecedent-context display window are all already complete, performed earlier in this session. This entry records closure, retains and commits the supporting evaluation/rendering code, freezes a comparative-hydrograph documentation convention, and cleans up a temporary Moriah workaround. **It launches no new training, evaluates no additional sequence length, and does not start dynamic-input-family characterization or Phase B.**

**Campaign identity.** `seq_length_range_seedA_25k_v001` — four candidates (`seq12`/`seq24`/`seq48`/`seq72`, `seq_length` = 12/24/48/72), all other settings frozen at the Embedding-Dropout-A-closed contract: Seed A (967139), `[128,32]` learned static embedding (tanh activation, embedding dropout 0.10), `hidden_size=128`, `learning_rate=3e-4`, `output_dropout=0.25`, lead 6h, target `qobs_mm_per_h_lead06`, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, the fixed development-training population, the fixed ~400-basin development-validation screening population, strict offline W&B throughout. Campaign infrastructure committed `4646a55` ("Prepare Sequence-Length-A campaign infrastructure and Moriah launcher"); training jobs `45861222`-`45861225` (seq12/24/48/72). All four candidates completed six epochs / 25,000-update cap cleanly, with no resource failures and approximately comparable runtime across candidates.

**Quantitative result (essential finding only; full diagnostic detail lives in this session's evaluation evidence, not duplicated here).** Natural-support raw-space median NSE, a common-support-corrected evaluation, true per-basin paired comparisons, and late-window (last-epoch) behavior all show the **same ordering at every evaluated epoch: `seq72 > seq48 > seq24 > seq12`.** Transformed-space training loss shows a consistent, corroborating but diagnostic-only, non-authoritative ordering. A new secondary common-support fairness audit (`src/baseline/common_support_audit.py`, reviewed and retained by this entry) restricted the comparison to exactly the `(basin, timestamp)` positions admitted by every candidate simultaneously; the common-support correction **did not materially change** the ranking.

**Hydrograph sanity check.** The frozen `phase_a_validation_hydrograph_panel_v001` 8-basin panel (`01315000, 06894200, 07165565, 07261000, 08061540, 08072300, 12210900, 14301500`) was rendered for `seq24` (epoch 5), `seq48` (epoch 6), and `seq72` (epoch 5) — each candidate's own best observed checkpoint — with the *displayed* antecedent window widened from the panel's original frozen ~24h pre-event span to 72h, so the longest tested historical context is visible for every candidate simultaneously, via a new read-only, purely presentational `derive_display_window()` helper (`src/baseline/hydrograph_rendering.py`, reviewed and retained by this entry) that never re-selects or mutates the underlying frozen event/peak identity. MRMS QPE context shown where available. **Result: CONSISTENT with the quantitative ranking — no repeated `seq72`-specific pathology found.** A separate supplemental diagnostic rendered basin `06131200` alone (a severe outlier excluded from the main panel's aggregate story): all three candidates fail severely at this basin's May 2024 extreme event (NSE ranging −6.6 to −52.3, KGE −1.5 to −6.1 across the three candidates), but the failure is **shared across all three sequence lengths** — consistent with a near-zero-flow basin/model pathology and NSE-denominator sensitivity, not a `seq72`-specific defect. Evidence (untracked, checksum-verified `ALL_MATCH`): `tmp/sequence_length_a_hydrograph_sanity_v001/{frozen_panel,basin_06131200_diagnostic}/` (14 + 7 files), mirrored from the equivalent Moriah evidence.

**Decision (adopted, cautious — binding interpretation for the working anchor going forward).** `seq_length=72` becomes the **provisional Stage-1 working anchor** within the tested 12-72h range. `seq_length=48` remains the **nearest credible alternative**. **Performance had not clearly saturated by 72h** — 72h is explicitly **not** claimed to be the final optimum within a longer-lookback range; the upper-bound question (whether context longer than 72h would help further) remains **open**, deferred to later higher-fidelity/integrated work, not resolved or foreclosed by this closure. **No longer-lookback campaign (96/120/168h or otherwise) is authorized or launched by this entry.**

**Comparative-hydrograph convention (new, adopted for future small-candidate-set Phase-A/HPO comparisons).** For a small candidate set, prefer one panel per basin/event showing the same frozen event/time window, the same observed hydrograph, shared axes/scales per basin-event, and all candidates overlaid — not separate per-candidate figures. Rationale: direct visual comparison avoids mentally reconciling separate figures and exposes timing/magnitude/recession/false-peak/instability differences that aggregate metrics can mask. Requirements: event selection stays independent of candidate performance; the same frozen event identity (`EventWindow` — basin, peak time, peak value, `window_end`) is used for every candidate and is never re-selected; candidates are clearly identified; observed/forcing context is identical across candidates; no independent per-candidate autoscaling. For experiments that specifically vary historical context (as Sequence-Length-A did), the *displayed* antecedent window may widen to expose the longest relevant context — this widening is presentational only (via `derive_display_window()`), never a re-selection of the frozen event/peak identity. For large candidate sets, show a representative subset or another consistent layout rather than cluttering one panel. **This is a general comparison principle, not a mandate that every future panel use a 72h window** — the window widens only when the experiment itself varies antecedent context; unrelated future experiments are not required to adopt a 72h display window.

**Hydrograph provenance / marker convention (reaffirmed, applies to the Sequence-Length-A panels specifically).** The panels preserve the original frozen `phase_a_validation_hydrograph_panel_v001` event identities (basin IDs, peak times, `window_end`) exactly; only `window_start` was pulled back for display purposes. `-12h`/`-24h`/`-48h`/`-72h` markers are **nominal antecedent-context reference lines** relative to the event's physical target-valid `peak_time`, **not** the model's exact raw-input boundary — for lead=6h and sequence length `L`, the true raw input window for the sample at `peak_time` is `[peak_time − 6h − L + 1h, peak_time − 6h]`. No causal interpretation beyond this nominal framing should be drawn from the panels.

**Code retained (reviewed this closure, committed by this entry).** `src/baseline/hydrograph_rendering.py`'s `DisplayWindow`/`derive_display_window()` — read-only, additive, backward-compatible (no existing function signature changed, no default behavior changed), separate from event selection. `src/baseline/common_support_audit.py` — a narrow secondary fairness audit; reuses `nh_seed_evaluation`/`nh_raw_space_evaluation`'s metric math verbatim; adds exactly one new operation (per-basin admitted-mask intersection across candidates). Both judged in-scope, scientifically correct, and reusable — neither is campaign-specific scratch. 74 focused tests pass (`tests/test_hydrograph_rendering.py` + `tests/test_common_support_audit.py`).

**Moriah workaround cleaned up.** The hydrograph task's local `derive_display_window` diff had briefly been transferred ad hoc to Moriah (the two modified tracked files copied outside the normal commit flow) with the Moriah sbatch's tracked-file git-guard temporarily narrowed to tolerate exactly those two files. Both files are now committed and pushed normally through this entry; Moriah was re-synchronized to the committed `HEAD` via `git pull --ff-only`; the guard-narrowing lived only in an untracked sbatch script (never tracked production code) and has been reverted to its original strict form.

**Revised roadmap (unchanged from the 2026-08-13 entry's items, item 2 now closed).** (1) Reusable Phase-A/HPO campaign infrastructure consolidation — unaffected by this entry, still pending. (2) ~~Sequence-Length-A~~ — **closed by this entry.** (3) **Dynamic-input family characterization — next milestone.** First audit whether gap-flag channels carry nonzero information in scientifically admitted samples; define a small number of physically meaningful input families; compare at a common mature anchor (`seq_length=72`); use a small standardized adaptation/rescue probe before eliminating a family. (4) Phase B joint HPO, unchanged, still deferred.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry + updated header), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.20, including the comparative-hydrograph convention), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-15 closing section).

**Not done by this entry.** No Moriah/h2o access beyond the sync/verification described above, no new Slurm training submission, no evaluation of a fifth sequence length or any length beyond 72h, no dynamic-input-family characterization started, no Phase B started, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no final Stage 1 sequence-length selection beyond the provisional working anchor stated above.

## 2026-08-13 — Stage 1 — Embedding-Dropout-A closed: weak sensitivity over `0.00`–`0.40`, `drop10` retained as provisional anchor, hydrograph sanity check clean, revised Phase-A/Phase-B roadmap adopted (documentation-only closure)

**Scope.** Documentation-only closure task. Embedding-Dropout-A execution (five real Moriah training runs), quantitative analysis, reproducibility audit against the historical H=128/dropout=0.10 comparator, and the standing fixed 8-basin hydrograph sanity check are all already complete, performed earlier in this session and in the immediately preceding implementation entries (L.17/L.18 below). This entry records closure only — no training, evaluation, rendering, Moriah/h2o compute, or new analysis was performed by this task. Unchanged commit `25ec47de822265577cdd4416f1d24ffbc23bf17a` throughout (verified against local `HEAD` and `origin/master` before this update). Local evidence (untracked, gitignored, never staged): `tmp/embedding_dropout_a_closure_evidence_v001/` (quantitative packet) and `tmp/embdrop_sanity_panels_v001_evidence/drop00_drop10_drop20_v001/` (hydrograph panels, 48/48 files checksum-verified).

**Campaign identity.** `embedding_dropout_range_seedA_25k_v001` — five fresh candidates (`drop00`/`drop05`/`drop10`/`drop20`/`drop40`, `embedding_dropout` = 0.00/0.05/0.10/0.20/0.40), all other settings frozen at the LR-A/Hidden-size-A contract: `[128,32]` learned static embedding (tanh activation), Seed A (967139), `learning_rate=3e-4`, `hidden_size=128`, `output_dropout=0.25`, `seq_length=24`, lead 6h, target `qobs_mm_per_h_lead06`, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, the fixed development-training population and the fixed ~400-basin screening-validation population. All five completed under the strict real offline-W&B contract on Moriah — training jobs `drop10` 45789423, `drop00` 45790661, `drop05` 45790662, `drop20` 45790663, `drop40` 45790664; retrospective epoch-1/2/4/5 diagnostic-evaluation jobs 45790996-45791000 (partition `catfish`, all `COMPLETED 0:0`); optimizer/update verification and paired-comparison job 45791007 (partition `glacier`, `COMPLETED 0:0`). No temporal-test, spatial-holdout, or California data accessed.

**Adopted scientific interpretation (10 points, stated cautiously — no final selection is made by this entry).**
1. Embedding dropout is weakly sensitive across `0.00`-`0.40` at this Seed-A/25k-update-cap/six-epoch Phase-A fidelity.
2. No candidate robustly dominates across epoch-6 median raw-space NSE, epochs-4-6 sustained/late-window behavior, matched-basin paired NSE differences, or the hydrograph sanity review.
3. Ranking is cadence-sensitive: `drop00` leads the epoch-6 endpoint; `drop10` has the strongest late-window summary and the best single observed checkpoint; `drop20` is among the most stable late-window candidates. Differences are comparable in size to ordinary epoch-to-epoch variation.
4. Higher embedding dropout monotonically raises transformed-space training loss, but this does **not** translate into a monotonic raw-space validation-NSE relationship.
5. `drop40` shows no validation-performance cliff at this fidelity — it must **not** be described as clearly excessive or scientifically rejected.
6. The fresh `drop10` candidate and the historical nominally-equivalent H128/dropout=0.10 run (`emb128x32_seedA_h128_lr3em4_cap25k_cal`, L.15/L.16) demonstrated exact/deterministic reproduction — identical epoch-by-epoch validation and training-loss trajectories, identical optimizer-update counts, zero paired-basin NSE difference.
7. The fixed 8-basin hydrograph sanity check (drop00 epoch 6, drop10 epoch 5, drop20 epoch 6 — identical frozen basins/event windows/target-valid timing/shared plotting scales) found broad similarity across most basins, some basin/event-specific divergences implicating different candidates in different directions (07261000 drop20 false peak; 08072300 drop10 false peak; 14301500 drop10 damped peak), and **no repeated candidate-specific hydrological pathology**. The visual evidence does not contradict the aggregate quantitative near-tie.
8. `embedding_dropout=0.10` remains the provisional working anchor. **This is not because `0.10` was proven optimal** — it remains the anchor because it lies safely inside the broad viable tested region, its sustained late-window result is strong, it exactly reproduces the nominally equivalent historical run, and the evidence gathered does not justify changing the existing anchor.
9. Final embedding-dropout selection remains deferred to joint Phase-B HPO.
10. The tested `0.00`-`0.40` region remains broadly viable at this fidelity — this result must **not** be used to aggressively narrow the future search space.

**Future infrastructure requirement (recorded, not implemented).** Reviewing the hydrograph evidence produced for this closure exposed a portability/provenance weakness, not a defect requiring regeneration of any completed evidence: PNG plot titles carry basin/checkpoint/metric identity but not necessarily campaign/candidate/run identity; generic filenames (`compact_panel.png`, `<basin_id>.png`) become ambiguous once separated from their parent directory; `compact_event_metrics.csv` carries `candidate_id` but not every artifact in a bundle is individually self-identifying. The current campaign remains fully auditable via its enclosing evidence structure, manifest, and known directory layout — nothing here is broken. This requirement is folded into roadmap item 1 below (Reusable Phase-A/HPO Campaign Infrastructure Consolidation): future portable generated artifacts/bundles must remain self-identifying when separated from their parent directory. Recommended future convention (to design later, not implemented by this entry): concise candidate/campaign/checkpoint identity visible in plot titles; full run/campaign/git/package/split/checkpoint provenance recorded in a rendering/evidence manifest; portable archive names containing campaign + candidate/run + relevant checkpoint; no reliance on parent-directory context alone for scientific provenance.

**Revised optimization roadmap (adopted, supersedes older wording that permanently excluded sequence length from Stage-B-style calibration or implied output dropout must be characterized before sequence length — see the forward-pointing notes added at `docs/stage1_validation_optimization_foundation.md` Part L.1 and Part L.10, this document's 2026-08-05 entry, `docs/FLASHNH_CURRENT_STATE.md`'s 2026-08-05 entry, and `docs/stage1_lead06_pilot_v001.md`'s sequence-length-framing passage — all preserved as historical, not rewritten).**
1. **Reusable Phase-A/HPO Campaign Infrastructure Consolidation.** Consolidate the repeated LR-A/Hidden-size-A/Embedding-Dropout-A campaign machinery so future dimensions do not require cloning ~500-line launchers; include durable artifact/evidence identity requirements (see above); keep scientific campaign definitions explicit and auditable.
2. **Sequence-Length-A.** Characterize `seq_length={12,24,48,72}` at the best-supported current anchor. Sequence length is now treated as a bounded, structural/calibratable model parameter, not permanently fixed at 24h. Lead time stays a separate axis. Primary comparison uses each candidate's naturally admissible samples; a lightweight common basin/timestamp-support audit will be added if practical, to check fairness across sequence lengths.
3. **Dynamic-input family characterization.** First audit whether gap-flag channels carry any nonzero information in scientifically admitted samples; define a small number of physically meaningful input families; compare at a common mature anchor; use a small standardized adaptation/rescue probe before eliminating a family, rather than repeating full one-dimensional HPO independently for every input family.
4. **Phase B joint HPO.** Revisit LR × hidden size × embedding dropout × output dropout jointly, per L.12's funnel. Carry multiple sequence lengths or input families into Phase B only if earlier characterization leaves genuine near-ties. Not every possible dimension requires its own exhaustive Phase-A campaign.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry + updated header), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.19; forward-pointing correction notes added at L.1 and L.10, originals preserved), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-13 closing section; forward-pointing correction note added at the existing sequence-length-framing passage, original preserved).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no rendering, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no final Stage 1 embedding-dropout selection.

## 2026-08-11 — Stage 1 — Embedding-Dropout-A implementation and preparation-only validation complete, ready for Moriah launch review (implementation task, no launch)

**Scope.** Implementation and local/preparation-only validation of the "Minimum implementation plan" frozen by the Embedding-Dropout-A design-freeze entry immediately below. No Slurm job submitted, no real NeuralHydrology training run, no real checkpoint evaluation, no W&B Sweep, no continuation-behavior redesign, no scientific-design change, nothing committed automatically. Performed against the same unchanged commit lineage as the design freeze (`HEAD` `eea9f4c09bbfdb92b757ec4165b0bb61a7b466ba`), on branch `master`.

**Implemented, all items of the design freeze's minimum implementation plan.** (1) `PilotRunSpec.embedding_dropout: float | None = None` added to `src/baseline/pilot_lead06_config.py`, additive and default-preserving, following the `hidden_size`/`learning_rate` precedent exactly. (2) `load_pilot_policy()`: **implementation deviation from the design-freeze plan's wording, deliberate and reviewed.** Only the per-profile `statics_embedding.dropout` gate became override-aware: a run with an explicit `embedding_dropout` override reconciles that nested-profile check against the override value instead of the frozen `0.1` default; every non-overridden run keeps today's hard-equality check unchanged. The **top-level, policy-wide `embedding_dropout` gate was deliberately left strict and unchanged** — the committed `stage1_lead06_pilot_v001.yaml`'s policy-wide `embedding_dropout: 0.1` still must equal `0.1` exactly, with no override path. This is safe and requires no change because Embedding-Dropout-A's five new `PilotRunSpec`s are spliced into the already-loaded/validated base policy in memory by the closure launcher — the campaign never edits or reloads the committed policy file, so the top-level invariant is never exercised against a dropout-varying entry. Explicit candidate variation reaches the generated config only through `PilotRunSpec.embedding_dropout` → the per-profile gate above → `build_nh_config_mapping()`'s post-merge override (item 3). This preserves 100% of existing non-overridden top-level-gate behavior while enabling Embedding-Dropout-A. (3) `src/baseline/nh_config_generation.py`: `build_nh_config_mapping()` accepts an optional `embedding_dropout` override applied to the merged `statics_embedding.dropout` field after the named run-profile merge (always wins); `validate_embedding_dropout_override()` rejects non-numeric/bool/NaN/inf and enforces the `[0, 1)` bound; `GeneratedConfigBundle` gets a matching `embedding_dropout` field; `write_generated_config()`'s manifest records `embedding_dropout_override`/`resolved_embedding_dropout` — verified `0.00` is recorded as an explicit `0.0`, never confused with "no override" (`None`). No new named `_RUN_PROFILES` entry was needed; all five candidates reuse `pilot_lead06_emb128x32_seedA_v001` with `learning_rate=3e-4`/`hidden_size=128`/the candidate's `embedding_dropout` applied post-merge. (4) `src/baseline/pilot_tracking.py`: `build_pilot_run_identity()` gets matching `embedding_dropout_override`/`resolved_embedding_dropout` fields, mirroring `hidden_size_override`/`resolved_hidden_size`. (5) `src/baseline/pilot_orchestration.py`: new `enforce_pilot_embedding_dropout_identity()` continuation-safety guard (persist-on-first-call, compare-and-raise-on-mismatch, always-active, W&B-independent), following `enforce_pilot_hidden_size_identity()`'s template exactly; `run_pilot()` calls it alongside the existing cap/LR/hidden-size guards. (6) `scripts/run_stage1_embedding_dropout_range_seedA_closure.py` + `scripts/run_stage1_embedding_dropout_range_seedA_closure_moriah.sbatch`: closure-splice launcher pair mirroring the Hidden-size-A closure launcher, `EMBEDDING_DROPOUT_A_MAX_TARGET_EPOCH=6` fixed (no CLI/env override), `EMBEDDING_DROPOUT_A_RUN_SPECS` containing exactly the five new run_ids, `REFERENCE_RUN_ID="emb128x32_seedA_h128_lr3em4_cap25k_cal"` reachable only via `--status-only` and never a member of the trainable allowlist, collision guard against the real policy and all prior campaigns' run_ids (`_OTHER_CAMPAIGN_RESERVED_RUN_IDS`), default `--wandb-policy-path` pointing at the offline-enabled policy. (7) Tests across the eight planned categories: focused tests in `test_pilot_lead06_config.py`, `test_nh_config_generation.py` (33 new), `test_pilot_tracking.py` (7 new), `test_pilot_orchestration.py` (11 new identity-guard tests), plus three dedicated campaign test files — `test_run_stage1_embedding_dropout_range_seedA_closure_cli.py`, `test_embedding_dropout_range_seedA_closure_sbatch_launcher.py` (52), `test_embedding_dropout_range_seedA_closure_preparation.py`.

**Preparation-only validation (real, unmocked calls, two layers).** (a) The pytest preparation suite (`test_embedding_dropout_range_seedA_closure_preparation.py`) calls the real, unmodified `prepare_pilot_run_only()` for all five candidates against a synthetic package covering the actual full 2,557-basin development/spatial-holdout union (`tests._pilot_support.build_full_union_package`) and the real committed policy/split files; confirms pairwise config diffs are limited to `experiment_name`/basin-list paths/`run_dir`/`statics_embedding`, with `data_dir` and basin-list file contents identical across all five, and every `experiment_name`/`run_dir`/W&B run identity pairwise-unique. (b) A standalone, non-pytest audit script (`run_embedding_dropout_a_prep_audit.py`, ad hoc, not committed) additionally invoked the real `scripts/run_stage1_embedding_dropout_range_seedA_closure.py` CLI as a real subprocess with `--prepare-only` for each of the five run_ids, writing real `config.yaml`/`generation_manifest.json` files to disk. All five returned `status=PREPARED_ONLY`; spot-checked `drop00` and `drop40` configs directly: `statics_embedding.dropout` resolved to exactly `0.0` and `0.4` respectively (manifest `embedding_dropout_override`/`resolved_embedding_dropout` matching), with `hidden_size=128`, `learning_rate=0.0003`, `output_dropout=0.25`, `seed=967139`, `seq_length=24` identical across both — direct terminal evidence the frozen invariants hold and only `statics_embedding.dropout`/provenance vary.

**Explicitly confirmed unchanged from the design freeze.** No embedding-dropout candidate launched; no Slurm job submitted; no real NeuralHydrology training or checkpoint evaluation call made; no W&B Sweep/Bayesian/random-search infrastructure built; no early-stopping or continuation-behavior redesign; no scientific-design change (five dropout values, `[128,32]`, tanh activation, Seed A, `3e-4`, `hidden_size=128`, output dropout 0.25, cap 25k, six-epoch budget all unchanged); no sealed temporal-test/spatial-holdout/California access; no full-population validation; no hydrograph panel rendered; no reproducibility comparison against the historical H=128/dropout=0.10 run performed.

**Tests.** Focused suites: `test_nh_config_generation.py` (154 passed), `test_pilot_tracking.py` (42 passed), `test_pilot_orchestration.py` (102 passed, 5 skipped), `test_pilot_lead06_config.py` (52 passed). Dedicated campaign test files (130 passed) plus a wider related-suite run (455 passed across 17 files). Full local regression suite (`pytest tests/ -q`, excluding 6 pre-existing torch/neuralhydrology-dependent collection-error files unrelated to this task — `test_nh_dataset.py`, `test_nh_evaluation_check.py`, `test_nh_full_population_structural_preflight.py`, `test_nh_register.py`, `test_nh_structural_preflight.py`, `test_run_stage1_nh_entrypoint.py`): **2070 passed, 5 skipped, 1 failed** in 1141.92s. The single failure, `test_package_audit.py::test_fails_when_disk_coordinate_is_time_but_declared_schema_is_v002`, is a Windows `os.rename`/`WinError 5` file-locking race inside unrelated pre-existing package-builder atomic-promotion test infrastructure — no module touched by this task — classified as a pre-existing environment-dependent flake, not a regression.

**Git/artifact policy.** No generated config, generation manifest, preparation-result JSON, validation-result pickle, or comparison table produced by test runs is committed — all live under pytest's own `tmp_path`/`tmp_path_factory` directories or the untracked standalone-audit output directory (`C:\edA_prep_audit`, outside the repository), discarded/left untracked. Tracked changes are limited to the four modified source modules, two new scripts, five new/modified test files, and this documentation set; nothing was committed automatically.

**Final status: EMBEDDING-DROPOUT-A IMPLEMENTED — READY FOR MORIAH LAUNCH REVIEW.**

## 2026-08-11 — Stage 1 — Embedding-dropout range characterization (Phase-A) design frozen, ready for implementation (documentation-only design freeze)

**Scope.** Documentation-only design-freeze task, following the accepted read-only Embedding-Dropout Design Survey earlier in this same session. No Moriah/h2o access, no Slurm submission, no NeuralHydrology training or inference, no production Python/tests/config/policy-YAML change, no sealed temporal-test/spatial-holdout/California access, no full-population validation, no experiment launched, nothing committed automatically. Confirmed before any edit: local `HEAD` `e5c6679464160e89d597363d1e1ae24d58310893`, branch `master`, 0 commits ahead/behind `origin/master`, clean tracked tree (only the same pre-existing untracked scratch/report artifacts present, none created or touched by this task).

**Purpose (adopted).** Embedding-dropout range characterization ("Embedding-Dropout-A") is the next one-dimensional Phase-A *range characterization* on the roadmap recorded by the LR-A design freeze (2026-08-08), reaffirmed by the Hidden-size-A design freeze/closure (2026-08-09/2026-08-10): characterize the effect of the learned static embedding's `dropout` parameter at the LR-A/Hidden-size-A anchors (`learning_rate=3e-4`, `hidden_size=128`). This is explicitly **not** final embedding-dropout selection and **not** joint HPO — Phase B will later revisit embedding dropout jointly with other hyperparameters, including any interaction with learning rate or hidden size. It is explicitly **not** an optimized search grid — the five values are deliberately spaced range-characterization points, not a tuned candidate set.

**Frozen candidate set (adopted, five NEW trainable runs, all fresh — see fresh-run policy below).** Embedding dropout `0.00`, `0.05`, `0.10`, `0.20`, `0.40`; only `embedding_dropout` (the learned static embedding's `statics_embedding.dropout` field) varies. Endpoint/interior meaning, adopted for interpretation: `0.00` = no-regularization control (isolates whether embedding dropout helps at all); `0.05` = light regularization; `0.10` = the inherited historical default (origin: `_EMBEDDED_STATIC_CUDALSTM_PILOT_PROFILE`'s unremarkable first-guess FC-embedding choice, `src/baseline/nh_config_generation.py`, never itself evidence-selected — confirmed by the accepted design survey); `0.20` = moderate regularization; `0.40` = a deliberate high boundary intended to probe whether stronger embedding regularization becomes harmful at this Phase-A fidelity. This five-point set is a **range characterization, not an optimized search grid** — no interpolation or addition of further values is authorized by this entry.

**Frozen non-dropout settings (adopted, unchanged from LR-A/Hidden-size-A).** CudaLSTM, learned static embedding `[128,32]` (tanh activation — embedding *shape* and *activation* frozen; only `dropout` varies), Seed A (967139), `learning_rate=3e-4` (LR-A's provisional anchor, fixed for all five candidates, not re-tuned per dropout value), `hidden_size=128` (Hidden-size-A's provisional working anchor, fixed for all five candidates, not re-tuned per dropout value), output dropout 0.25 (unrelated regularization axis, untouched), `seq_length=24`, Adam, no scheduler, current NSE-style training loss, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin development-training population, the fixed 400-basin development-validation screening subset, `max_updates_per_epoch=25000`, six training epochs, checkpoint every epoch, one uninterrupted `start_run()` segment epoch 1→6 per candidate (`max_target_epoch=6`, no continuation beyond epoch 6). Run_ids: `emb128x32_seedA_drop00_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop05_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop10_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop20_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop40_h128_lr3em4_cap25k_cal` (dropout value encoded as an integer percentage, no decimal point — consistent with the existing `h{H}` integer-hidden-size token; new `drop{DD}` token prepended to Hidden-size-A's fixed `h128_lr3em4_cap25k_cal` suffix, following the same "prepend the new varying dimension, carry the previously-frozen suffix forward unchanged" convention Hidden-size-A itself used when prepending `h{H}` to LR-A's `lr{X}_cap25k_cal` suffix). Campaign name: `embedding_dropout_range_seedA_25k_v001`.

**Fresh-run policy — all five candidates, including `0.10`, are fresh campaign members (adopted, binding).** Unlike LR-A's reused `1e-3` reference, **no candidate in this campaign reuses a historical run** — not even the `0.10` point, despite `0.10` being the inherited historical default already trained (with `hidden_size=128`) inside every prior campaign that never varied embedding dropout. Reasons, mirroring Hidden-size-A's fresh-H=128 rationale: (1) uniform campaign identity/provenance/tracking — all five points must share one commit, one launcher, one campaign/W&B-run-identity scheme, and one tracking contract, so the five-way comparison is not contaminated by a mixed-provenance point; (2) every prior run with `embedding_dropout=0.10` predates this campaign's own closure-splice launcher and campaign identity, even where it used the reviewed offline-enabled W&B policy (e.g. the fresh Hidden-size-A H=128 run); (3) keeping the comparison set campaign-pure (five fresh runs, one varying factor) avoids conflating this dropout range characterization with a cross-campaign reused artifact. **Historical-comparator status (adopted).** The fresh Hidden-size-A H=128 run, `emb128x32_seedA_h128_lr3em4_cap25k_cal` (`hidden_size=128`, `learning_rate=3e-4`, `embedding_dropout=0.10`, trained fresh under the mandatory tracked-W&B contract — L.15/L.16), is the closest available nominally-equivalent historical run and is retained strictly as an **optional, descriptive, read-only reproducibility comparator** against this campaign's fresh `drop10` candidate — never a sixth campaign member, never a substitute for `drop10`, never pooled into the five-candidate comparison. Its own descriptive-only reproducibility question (fresh `drop10` vs. this historical H=128 run) is explicitly deferred until after the fresh `drop10` run completes, mirroring Hidden-size-A's own deferred reproducibility question against LR-A's historical `3e-4`/H=128 run.

**Fidelity reuse and dropout-specific caveat (adopted).** Reuses the existing 25k-update-cap/six-epoch/Seed-A Phase-A fidelity unchanged (no new fidelity mechanism introduced). **Caveat, to carry into the future evidence packet's interpretation section:** poor performance at this fidelity is evidence "at this Phase-A fidelity" only, not absolute rejection of a dropout value — dropout is a regularization mechanism that can affect *optimization speed* differently than learning rate or hidden size (e.g. higher dropout may slow early convergence while still being scientifically preferable at a longer horizon, or vice versa), so a capped, six-epoch trajectory is a weaker proxy for embedding dropout's eventual effect than it was for LR or hidden size. The full six-epoch trajectory for every candidate matters more here than in prior Phase-A axes, not less.

**Evaluation design (adopted).** Raw-space median NSE (per-basin, on the 400-basin development-validation screening subset) is the primary metric, unchanged from every prior Phase-A axis. The 400-basin screening set remains an operational, non-authoritative convenience population — the full development-validation population remains the later authority for any promoted/final configuration; nothing in this entry promotes, freezes, or finalizes a Stage 1 hyperparameter. Official on-cadence screening at epochs 3 and 6 (unchanged screening policy); additionally, retrospectively evaluate epochs 1, 2, 4, 5 for all five candidates via the already-built, LR-A/Hidden-size-A-qualified `pilot_diagnostic_eval.py` (`evaluation_role="retrospective_diagnostic"`, non-authoritative, never touches early-stopping state — reused unmodified). The final evidence packet must contain full epoch 1-6 trajectories for all five dropout values; interpretation must not rely on epochs 3/6 alone, per LR-A's own cadence finding and reinforced by this entry's dropout-specific optimization-speed caveat above. Evidence to plan for (non-exhaustive, mirroring the LR-A/Hidden-size-A standard, not a fixed checklist): median and p25-p75 per-basin raw-space NSE at every epoch; `frac(NSE>0)` and similar cheap distributional diagnostics; mean training loss vs. epoch and vs. cumulative optimizer updates; exact cumulative optimizer updates by checkpoint; best-observed raw-space median NSE checkpoint per candidate; epoch-6 raw-space median NSE; the late-window (epochs 4-6) direction and median-of-medians; and true per-basin paired candidate-minus-reference NSE at every epoch against a designated in-campaign reference (median, p25/p75, fraction candidate better/reference better/tied). **No composite "winner score" and no predefined single winner-selection statistic are authorized by this entry** — consistent with the standing "no single decision statistic" rule established by LR-A and carried through Hidden-size-A.

**Standing hydrograph-panel rule (reaffirmed, unchanged, not executed by this entry).** The frozen `phase_a_validation_hydrograph_panel_v001` 8-basin panel (`01315000, 06894200, 07165565, 07261000, 08061540, 08072300, 12210900, 14301500`) remains the standing Phase-A sanity-check artifact, to be rendered after this campaign closes for the provisionally strongest tested dropout value (with a matched reference comparison where useful) — a sanity/interpretability check only, never a second optimization objective, never regenerated or reselected. This design-freeze entry does **not** render the panel; that is a later, separate closure task. **Explicitly out of scope for this entry and this campaign:** Monte-Carlo dropout, stochastic repeated inference, or any inference-time-dropout experiment — this campaign characterizes `embedding_dropout` as a *training-time* regularization hyperparameter only; inference-time behavior of dropout layers (normally disabled in eval mode) is untouched and unexamined by this design.

**W&B contract (adopted).** Adopts the Hidden-size-A standard as the campaign default: the campaign launcher must default to the reviewed offline-enabled policy (`config/stage1_wandb_tracking_policy_offline_v001.yaml`, qualified 2026-08-09) and must hard-fail a real training launch if tracking initialization fails or resolves to backend `null`/no run id, unless an explicit human waiver flag is passed. This entry only *records* the contract for this campaign; it is not implemented or launched here.

**Minimum implementation plan (adopted, not implemented by this entry).** (1) `PilotRunSpec.embedding_dropout: float | None = None` — additive, default-preserving field in `src/baseline/pilot_lead06_config.py`, following the `hidden_size`/`learning_rate` precedent exactly. (2) `src/baseline/pilot_lead06_config.py`'s `load_pilot_policy()` — the two existing hard-equality gates (top-level `embedding_dropout` check and the per-profile `statics_embedding.dropout` check) become override-aware: a run with an explicit `embedding_dropout` override reconciles validation against the override value instead of the profile default `0.1`; every other, non-overridden run keeps today's hard-equality check unchanged; threaded through `build_pilot_bundle_with_validation_scope()`/`build_pilot_bundle()`. (3) `src/baseline/nh_config_generation.py` — `build_nh_config_mapping()` accepts an optional `embedding_dropout` override, applied to the merged `statics_embedding.dropout` field after the named run-profile merge (always wins, same pattern as `learning_rate`/`hidden_size`); a new `validate_embedding_dropout_override()` rejects non-numeric/bool/NaN/inf and enforces the same `[0, 1)` bound `validate_statics_embedding_spec()` already uses; `GeneratedConfigBundle` gets a matching `embedding_dropout` field; `write_generated_config()`'s manifest records `embedding_dropout_override`/`resolved_embedding_dropout`. No new named `_RUN_PROFILES` entry is needed — all five candidates reuse the existing `pilot_lead06_emb128x32_seedA_v001` profile, applying `learning_rate=3e-4`, `hidden_size=128`, and the candidate's `embedding_dropout` override post-merge. (4) `src/baseline/pilot_tracking.py` — `build_pilot_run_identity()` gets matching `embedding_dropout_override`/`resolved_embedding_dropout` fields, mirroring the existing `hidden_size_override`/`resolved_hidden_size` fields. (5) `src/baseline/pilot_orchestration.py` — a new `enforce_pilot_embedding_dropout_identity()` continuation-safety guard plus a matching state filename, following `enforce_pilot_hidden_size_identity()`'s template exactly (persist-on-first-call, compare-and-raise-on-mismatch, always-active, W&B-independent); `run_pilot()` calls the new guard alongside the existing cap/LR/hidden-size guards. (6) New closure-splice launcher `scripts/run_stage1_embedding_dropout_range_seedA_closure.py` + matching `..._moriah.sbatch`, following the Hidden-size-A closure launcher precedent exactly: fixed `max_target_epoch=6` (no CLI/env override), a closed five-run_id allowlist, `REFERENCE_RUN_ID="emb128x32_seedA_h128_lr3em4_cap25k_cal"` (the fresh Hidden-size-A H=128 run) reachable only via `--status-only` and never trainable through this launcher, collision guard against the real policy and all prior campaigns' run_ids, default `--wandb-policy-path` pointing at the offline-enabled policy, and an explicit opt-in waiver flag to bypass `require_tracking` only with an explicit human choice. (7) Tests, minimum eight categories: embedding-dropout validation (including the `[0, 1)` bound and the `0.00` boundary case); config generation (all five candidates resolve correctly, and `drop00` correctly resolves to `dropout: 0.0` rather than being skipped as falsy); identity/provenance (manifest + run identity); continuation safety (persist/match/mismatch for embedding dropout, mirroring the existing hidden-size-identity test block); campaign allowlist (exactly five trainable run_ids, historical H=128 comparator not trainable); single-segment contract (`max_target_epoch=6`, no continuation expected); preparation-only structural comparison (five candidates differ only in `embedding_dropout` against a real synthetic package, LR/hidden_size stay fixed); W&B contract (real launcher cannot silently resolve to backend `null`). Focused tests first, then the full regression suite. **No premature generalization of the cap/LR/hidden-size/dropout identity guards into a shared abstraction is authorized by this plan** — each guard stays isolated (following the existing per-axis template) unless a future implementation task's own inspection reveals a compelling concrete reason to unify them.

**Future multidimensional HPO roadmap (unchanged, reaffirmed).** Phase A: one-dimensional range characterizations (LR-A closed; Hidden-size-A closed; Embedding-Dropout-A this entry; output dropout remains a candidate future Phase-A axis, not committed). Phase B: joint multidimensional HPO over the same axes — including any LR×hidden-size×embedding-dropout interaction — per the funnel recorded in the 2026-08-08 LR-A design-freeze entry. No change to that roadmap is made by this entry beyond adding Embedding-Dropout-A as the next concrete Phase-A instance.

**Explicit non-goals of this entry (verbatim, all observed).** No embedding-dropout candidate launched; no Slurm job submitted; no NeuralHydrology training run; no temporal-test, spatial-holdout, or California access; no full-population validation; no change to `[128,32]`, tanh activation, Seed A, `3e-4`, `hidden_size=128`, output dropout 0.25, or the six-epoch/25k-cap contract; no scheduler introduced; no LR×hidden-size×dropout joint sweep; no W&B Sweep/Bayesian/random-search implementation; no early-stopping redesign; no Monte-Carlo dropout or inference-time-dropout experiment; no hydrograph panel rendered by this entry (deferred to a later closure task); no reproducibility comparison against the historical H=128/dropout=0.10 run performed (deferred); nothing staged or committed by this task.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.17), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-11 section).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no embedding-dropout candidate launched or run described as started, no hydrograph panel rendered, no reproducibility comparison against the historical H=128/dropout=0.10 run performed.

## 2026-08-10 — Stage 1 — Hidden-size range characterization (Phase-A) closed; validation-compatible fixed 8-basin hydrograph panel v001 frozen and accepted; standing Phase-A hydrograph rule adopted; evidence-manifest packaging bug fixed

**Scope.** Documentation and packaging-only closure task, recording results already produced by the L.15-designed hidden-size campaign (four real Moriah training runs, already executed) and a separately-executed, human-reviewed hydrograph sanity-check panel. No training, evaluation, Slurm job, config/HPO change, sealed-set access, or basin reselection performed by this task. The only code/config changes: (1) a one-line fix to an untracked evidence-assembly script's `find`/`sha256sum` manifest logic; (2) a metadata-only `status` field change (`"candidate"` → `"frozen"`) in the already-committed `scripts/generate_stage1_validation400_hydrograph_panel_selection.py`. Full technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.16; candidate-level detail unchanged from L.15/L.14 (`docs/stage1_lead06_pilot_v001.md`).

**Hidden-size Phase-A result (adopted).** Hidden size is not sharply sensitive over the tested `{64,128,256,512}` range at the current Seed-A/LR=3e-4/25k-cap/6-epoch Phase-A fidelity (epochs-4-6 median-of-medians NSE spans only ~0.255-0.278 across all four candidates, non-monotonic in hidden size). **H=128 remains the provisional working anchor** for subsequent one-dimensional Phase-A characterization — not a final winner, not an optimized value. **H=64 remains a live alternative** and should be carried into later joint Phase-B HPO (single best observed median NSE of the whole campaign, 0.2922 at epoch 6; no capacity-insufficiency signal; still-rising late trajectory). **H=256 remains a plausible upper useful capacity point.** **H=512 showed no demonstrated validation benefit at this fidelity** and is not part of the default Phase-B search space unless later joint evidence justifies revisiting it. **Preferred Phase-B hidden-size support: `{64, 128, 256}`.**

**H=128 reproducibility finding (adopted, limited interpretation).** The fresh-vs-historical H=128 audit demonstrated exact computational reproducibility (identical median NSE, byte-identical training loss and optimizer-update counts every epoch) under the nominally equivalent Seed-A configuration — but this is **not evidence of cross-seed statistical stability**; cross-seed variance remains untested and open.

**LR×hidden-size interaction.** Remains unresolved and belongs in Phase-B joint HPO; untested by this single-LR-fixed campaign.

**Validation-compatible fixed 8-basin hydrograph panel v001 — accepted (adopted).** `phase_a_validation_hydrograph_panel_v001` is accepted as a standing Phase-A review artifact after human visual review. Frozen basin IDs (do not reopen, regenerate, or replace): `01315000, 06894200, 07165565, 07261000, 08061540, 08072300, 12210900, 14301500`. Findings preserved: H=64 vs H=128 hydrographs reveal no systematic hydrological superiority of either configuration, consistent with the quantitative near-tie; LR=3e-4 shows a modest/non-dominant visual edge over LR=1e-3, consistent with LR-A; shared, not candidate-specific, model-family limitations are visible (systematic underprediction of some extreme peaks; poor representation of very flashy small-basin spikes; a shared double-peak artifact in at least one basin; shared severe-failure behavior at basin 01315000) and do not overturn the Phase-A numerical conclusions. The panel is a compact scientific sanity-check artifact, not an authoritative CONUS-representative sample and not a second optimization objective — it is geographically imbalanced (5/8 basins in `plains_missouri_south_central`, 7/8 on the `west` geo_side) and must not be described as geographically representative of CONUS. Panel status recorded as `"frozen"` in the selection driver's manifest output (was `"candidate"`); basin membership and event windows unchanged (byte-identical selection CSV before/after).

**Standing Phase-A hydrograph rule (adopted).** After each one-dimensional Phase-A characterization milestone: identify a provisionally strongest tested configuration only if the quantitative evidence supports one; render the same frozen `phase_a_validation_hydrograph_panel_v001` 8-basin panel for that configuration; include a matched reference comparison where useful; use the hydrographs as a scientific sanity/interpretability check, not an informal second optimization criterion; preserve the same basin IDs/windows across milestones.

**Evidence-manifest packaging bug (fixed, untracked script only).** Root cause: the evidence-assembly script's `find . -type f | ... | xargs sha256sum > MANIFEST_SHA256.txt` pipeline let the shell truncate/create `MANIFEST_SHA256.txt` (via `>` redirection) before `find` ran, so `find` picked up the manifest file's own momentarily-empty state and recorded a self-referential hash mismatch — cosmetic, not a real integrity failure (72/73 real content files always verified clean). Fix: exclude the manifest from its own `find` listing (`find . -type f -not -name "MANIFEST_SHA256.txt" | ...`) in `scratch_assemble_val400_evidence.sh`. Evidence packet regenerated with byte-identical scientific content; corrected manifest reports 72/72 OK; new archive SHA256 `d88990b30b9452080acf44f46b127c8ad042bdab6b73f604f3ae173cc126d104`, verified locally against `.scratch_local/moriah_evidence/phase_a_validation_hydrograph_panel_v001.tar.gz.sha256`.

**Screening-subset caveat (reaffirmed).** The 400-basin screening-validation subset used for both this campaign's fast iteration and the hydrograph panel's basin universe is a Phase-A convenience population, not scientifically authoritative. The full development-validation population remains the later authority for any promoted/final configuration.

**Not done.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no sealed temporal-test/spatial-holdout access, no final Stage 1 hyperparameter selection, no basin reselection, no embedding-dropout implementation or training.

**Next planned stage (recorded, not started).** Embedding-dropout design survey (next Phase-A one-dimensional characterization axis). Phase B later revisits LR×hidden-size×dropout interactions jointly.

## 2026-08-09 — Stage 1 — Hidden-size range characterization (Phase-A) design frozen, ready for implementation (documentation-only design freeze)

**Scope.** Documentation-only design-freeze task. No Moriah/h2o access, no Slurm submission, no NeuralHydrology training or inference, no production Python/tests/config/policy-YAML change, no sealed temporal-test/spatial-holdout/California access, no full-population validation, no experiment launched. Confirmed before any edit: local `HEAD` `785e631f0111fd352035b5b234aec4a774f4aa97`, branch `master`, 0 commits ahead/behind `origin/master`, clean tracked tree.

**Purpose (adopted).** Hidden-size-A is the next one-dimensional Phase-A *range characterization* on the roadmap recorded by the LR-A design freeze (2026-08-08 entry) and reaffirmed by the LR-A closure entry (item 12(ii), immediately below): characterize the effect of LSTM `hidden_size` at the provisional LR anchor `3e-4` adopted by LR-A. This is explicitly **not** final hidden-size selection and **not** joint HPO — Phase B will later revisit hidden size jointly with other hyperparameters, including any LR×hidden-size interaction.

**Frozen candidate set (adopted, four NEW trainable runs).** Hidden sizes `64`, `128`, `256`, `512`; only `hidden_size` varies. All other settings identical and frozen: CudaLSTM, learned static embedding `[128,32]` (tanh activation, dropout 0.1) — **not scaled with hidden size**, Seed A (967139), `seq_length=24`, output dropout 0.25, Adam, no scheduler, current NSE-style loss, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin development-training population, the fixed 400-basin development-validation screening subset, `max_updates_per_epoch=25000`, learning rate fixed at LR-A's provisional anchor `3e-4` for every candidate (not tuned per hidden size), six training epochs, checkpoint every epoch, one uninterrupted `start_run()` segment epoch 1→6 per candidate (`max_target_epoch=6`, no continuation beyond epoch 6). Run_ids: `emb128x32_seedA_h64_lr3em4_cap25k_cal`, `emb128x32_seedA_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_h256_lr3em4_cap25k_cal`, `emb128x32_seedA_h512_lr3em4_cap25k_cal`. Campaign name: `hidden_size_range_seedA_25k_v001`.

**Fresh H=128 candidate, not a reused reference (adopted, binding — corrects an earlier proposal).** Unlike LR-A's `1e-3` reference, the campaign's H=128 point is trained fresh as `emb128x32_seedA_h128_lr3em4_cap25k_cal`, a full member of this campaign, not a reuse of the historical `emb128x32_seedA_lr3em4_cap25k_cal` (LR-A's own `3e-4` candidate, which also has `hidden_size=128`). Three reasons: (1) uniform campaign identity/provenance — all four points share one commit, one launcher, one campaign/W&B-run-identity scheme, and (critically) one tracking contract, so the four-way comparison is not contaminated by a fifth point generated under different conditions; (2) the historical run predates this campaign's mandatory offline-tracked W&B launch contract (below) and was trained with tracking disabled (backend `null`, no real run id — the LR-A closure entry's item (9) finding), so it cannot supply the same tracked evidence as the four fresh runs; (3) keeping the comparison set campaign-pure (four fresh runs, one varying factor) avoids conflating a hidden-size sweep with a cross-campaign reused artifact. The historical `emb128x32_seedA_lr3em4_cap25k_cal` run is retained strictly as a **read-only, non-pooled, non-cherry-picked reproducibility comparator** — inspected for scientific-field equivalence only, never included in the four-candidate hidden-size comparison, never relabeled as a campaign member. Its own descriptive-only reproducibility question (fresh H=128 vs. historical H=128 under nominally identical settings) is explicitly **deferred until after the fresh H=128 run completes** and is not answered by this entry or its implementation.

**W&B launch contract (new, strict requirement, adopted).** This campaign's launcher must use the reviewed offline-enabled policy (`config/stage1_wandb_tracking_policy_offline_v001.yaml`, qualified by the 2026-08-09 entry above) by default. Unlike LR-A (which silently ran with tracking disabled), a real training launch under this campaign must **hard-fail** if tracking initialization fails or resolves to backend `null`/no run id, rather than silently continuing untracked — unless an explicit human waiver flag is passed. This closes LR-A closure item (9)'s operational gap for the campaign going forward; it does not retroactively change any prior run's tracking state.

**Evaluation design (adopted).** Official on-cadence screening at epochs 3 and 6 (unchanged screening policy). Additionally, retrospectively evaluate epochs 1, 2, 4, 5 for all four candidates via the already-built, LR-A-qualified `pilot_diagnostic_eval.py` (`evaluation_role="retrospective_diagnostic"`, non-authoritative, never touches early-stopping state — reused unmodified). The final evidence packet must contain full epoch 1-6 trajectories for all four hidden sizes; interpretation must **not** rely on epochs 3/6 alone, per LR-A's own cadence finding (item 8 of the LR-A closure entry: a 3/6-only cadence missed the true best-observed checkpoint for all five LR-A candidates).

**Scientific caveats (adopted, to carry into the evidence packet's interpretation section).** (1) The `3e-4` learning rate was characterized at `hidden_size=128` only (LR-A); it may interact with hidden size, and this campaign does not test that interaction — LR is deliberately held fixed across all four candidates, not re-tuned per hidden size, and any LR×hidden-size interaction is explicitly deferred to Phase B. (2) The fixed `[128,32]` static embedding is not scaled with hidden size, so its capacity *relative to* the recurrent pathway changes across the sweep (proportionally larger relative to H=64, smaller relative to H=512); this is a deliberate simplification for a clean one-dimensional sweep, not an oversight, and must be stated as a caveat when interpreting results, especially at the extremes.

**Minimum implementation plan (adopted, not implemented by this entry).** (1) `src/baseline/pilot_lead06_config.py` — add one optional field `hidden_size: int | None = None` to the frozen `PilotRunSpec` dataclass (additive, default-preserving), following the existing `learning_rate`/`max_updates_per_epoch` precedent exactly; threaded through `build_pilot_bundle_with_validation_scope()`/`build_pilot_bundle()` and the YAML-loading path in `load_pilot_policy()`. (2) `src/baseline/nh_config_generation.py` — `build_nh_config_mapping()` accepts an optional `hidden_size` override applied after the named run-profile merge (always wins, same pattern as `learning_rate`); a new `validate_hidden_size_override()` rejects bool/non-int/zero/negative, following `validate_max_updates_per_epoch()`'s positive-int-only idiom; `GeneratedConfigBundle` gets a matching `hidden_size` field; `generate_stage1_nh_config()` threads the override through; `write_generated_config()`'s manifest records `hidden_size_override`/`resolved_hidden_size`. No new named `_RUN_PROFILES` entry is needed — all four candidates reuse the existing `pilot_lead06_emb128x32_seedA_v001` profile (LR-A's own profile), applying both the `learning_rate=3e-4` and the `hidden_size` overrides post-merge. (3) `src/baseline/pilot_tracking.py` — `build_pilot_run_identity()` gets matching `hidden_size_override`/`resolved_hidden_size` fields (mirroring the existing `learning_rate_override`/`resolved_learning_rate` fields); `init_pilot_tracking_run()` gets a new optional `require_tracking: bool = False` parameter that, when true, raises rather than silently downgrading to backend `null` (default `False` preserves 100% of existing behavior for every other caller). (4) `src/baseline/pilot_orchestration.py` — a new `enforce_pilot_hidden_size_identity()` continuation-safety guard plus `HIDDEN_SIZE_IDENTITY_STATE_FILENAME`, following the existing `enforce_pilot_cap_identity()`/`enforce_pilot_learning_rate_identity()` template exactly (persist-on-first-call, compare-and-raise-on-mismatch); `run_pilot()` calls the new guard alongside the two existing ones and threads a new `require_tracking` parameter into `init_pilot_tracking_run()`. (5) New closure-splice launcher `scripts/run_stage1_hidden_size_range_seedA_closure.py` + matching `..._moriah.sbatch`, following the LR-A closure launcher precedent exactly: `HIDDEN_SIZE_MAX_TARGET_EPOCH=6` fixed (no CLI/env override), a closed four-run_id allowlist, `REFERENCE_RUN_ID="emb128x32_seedA_lr3em4_cap25k_cal"` (the historical LR-A run) reachable only via `--status-only` and never trainable through this launcher, collision guard against the real policy and prior campaigns' run_ids, default `--wandb-policy-path` pointing at the offline-enabled policy (unlike LR-A's `None` default), and an explicit opt-in waiver flag to bypass `require_tracking` only with an explicit human choice. (6) Tests, minimum eight categories: hidden-size validation; config generation (all four candidates resolve correctly); identity/provenance (manifest + run identity); continuation safety (persist/match/mismatch for hidden size, mirroring the existing LR-identity test block); campaign allowlist (exactly four trainable run_ids, historical comparator not trainable); single-segment contract (`max_target_epoch=6`, no continuation expected); preparation-only structural comparison (four candidates differ only in `hidden_size` against a real synthetic package, LR stays exactly `3e-4`); W&B contract (real launcher cannot silently resolve to backend `null`, qualification markers testable without launching training). Focused tests first, then the full regression suite.

**Future multidimensional HPO roadmap (unchanged, reaffirmed).** Phase A: one-dimensional range characterizations (LR-A closed; Hidden-size-A this entry; embedding dropout / output dropout remain candidate future Phase-A axes, not committed). Phase B: joint multidimensional HPO over the same axes, per the funnel recorded in the 2026-08-08 LR-A design-freeze entry. No change to that roadmap is made by this entry beyond adding Hidden-size-A as the next concrete Phase-A instance.

**Explicit non-goals of this entry (verbatim, all observed).** No hidden-size candidate launched; no Slurm job submitted; no NeuralHydrology training run; no temporal-test, spatial-holdout, or California access; no full-population validation; no change to `[128,32]`, Seed A, `3e-4`, or the six-epoch/25k-cap contract; no scheduler introduced; no LR×hidden-size joint sweep; no W&B Sweep/Bayesian/random-search implementation; no early-stopping redesign; no reproducibility comparison against the historical H=128 run performed (deferred); nothing staged or committed by this task.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.15), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-09 section).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no hidden-size candidate launched or run described as started, no reproducibility comparison against the historical H=128 run performed.

## 2026-08-09 — Stage 1 — W&B offline tracking launch-contract qualification implemented and qualified, closing item 12(i) of the LR-A closure entry below

**Scope.** Closes item (12)(i) of the LR-A closure entry immediately below: the committed W&B tracking policy stayed `enabled: false, mode: disabled` through all of LR-A because no offline-enabled policy override was ever supplied to a launcher, so every LR-A run used tracking backend `null` (item 9 of that entry). This was an operational tracking omission, not a scientific defect. This entry implements and qualifies the smallest generic, reusable fix, without touching LR-A's now-closed campaign machinery or any scientific config. Starting `HEAD`: `313c187433f4de240551db059398e56172902909`.

**(1) Reviewed offline-enabled policy override.** New `config/stage1_wandb_tracking_policy_offline_v001.yaml`: `enabled: true`, `mode: offline`, same `project`/`entity`/`tags`/`max_artifact_reference_bytes` conventions as the committed disabled default (`config/stage1_wandb_tracking_policy_v001.yaml`, left unchanged -- still what any launcher uses unless explicitly pointed elsewhere via `WANDB_POLICY_PATH`/`--wandb-policy-path`). No credentials, no machine-specific paths. `tests/test_wandb_tracking.py::test_load_tracking_policy_real_offline_config` proves it loads and resolves as an enabled offline policy matching the default's other conventions.

**(2) Generic launch-contract qualification path (deliberately not the LR-A launcher).** New `scripts/wandb_offline_launch_contract_qualification.py` + `scripts/wandb_offline_launch_contract_qualification_moriah.sbatch`, sharing no code with `scripts/run_stage1_lr_range_seedA_closure_moriah.sbatch` beyond the same commit-pin/dirty-tree/module-load boilerplate every Stage 1 Slurm job uses. This is a distinct qualification from the prior wrapper-level smoke (`scripts/wandb_real_offline_qualification_smoke.py`, `docs/stage1_wandb_user_guide.md` status item 2): that script proved the wrapper against a hand-built policy dict, never through a real launcher's own env/CLI policy-path selection. The new script: resolves the policy path via `--wandb-policy-path`/`WANDB_POLICY_PATH` (refuses to run if neither is given -- no silent fallback to the disabled default); loads it with the real `load_tracking_policy`; starts a real run via the generic, pilot-independent `init_tracking_run` (deliberately not `init_pilot_tracking_run`, which requires a full scientific `PilotPolicy` this qualification must never touch); tags the run identity unmistakably non-scientific (`qualification_kind: "wandb_offline_launch_contract"`, `launch_contract_qualification: true`); logs two tiny synthetic values; finishes cleanly; writes a checked evidence record. It never imports neuralhydrology or torch, never generates an NH config, never loads a basin/split/target package, never touches a sealed set -- nothing in its import graph is capable of any of that. `tests/test_wandb_offline_launch_contract_qualification.py` (7 tests, fake-wandb backend) and `tests/test_wandb_offline_launch_contract_qualification_sbatch_launcher.py` (23 tests, static/`bash -n`/extracted-fragment execution, mirroring `tests/test_lr_range_seedA_closure_sbatch_launcher.py`'s convention) cover both. One bug found and fixed during implementation: `TrackingRun.wandb_run_id` only echoes back a caller-*supplied* `run_id` (see `src/baseline/wandb_tracking.py`); since this script never supplies one, the real backend-generated id is read directly off the underlying `wandb` Run object instead.

**(3) Local qualification (real `wandb`, ephemeral venv).** Ran against the real, locally-installed `wandb` 0.28.1 (installed into a throwaway venv at `C:/wandb_qual_venv`, removed afterward -- the base local Python has no `wandb`). Result: `backend="wandb"`, `mode="offline"`, run id `em21le9y`, all 9 checks true (`policy_enabled_true`, `policy_mode_offline`, `backend_is_wandb`, `wandb_run_id_non_null`, `run_finished_cleanly`, `offline_run_files_created`, `no_online_dependency`, `qualification_identity_non_scientific`, `no_scientific_config_generated`). Real offline run files created under a throwaway local `WANDB_DIR`; no network call.

**(4) Commit and push.** All 6 new/changed files (the policy YAML, the qualification script, its tests, the sbatch, the sbatch's tests, the extended `tests/test_wandb_tracking.py`) committed as `fb2d6ae773993e8dd5a8cde65894fda14f5b4df7` on top of `313c187`, pushed to `origin/master`. Full local suite (excluding the pre-existing torch/`neuralhydrology`-dependent modules, which require a different environment): 1733 passed, 5 skipped, 1 unrelated pre-existing flaky Windows test (`test_package_builder.py::test_manifest_package_role_independent_of_basin_count`, a `WinError 5` file-rename race in code this entry never touched -- confirmed passing in isolated re-run).

**(5) Moriah qualification (real `wandb`, CPU-only `glacier` partition, ephemeral venv).** Moriah's clone pulled `bc8f253` -> `fb2d6ae` (fast-forward, picking up both `313c187` and this entry's commit). Slurm job `45775192` (partition `glacier`, no GRES, 2 CPU/4G/15min, `EXPECTED_COMMIT=fb2d6ae773993e8dd5a8cde65894fda14f5b4df7`) completed `COMPLETED 0:0` in 00:01:09. Commit pin verified (`HEAD` matched, tracked tree clean). Result: `backend="wandb"`, `mode="offline"`, run id `8hhayk8n`, all 9 checks true, real offline run files created under `/sci/labs/efratmorin/omripo/Flash-NH/evidence/wandb_offline_launch_contract_qualification_45775192/wandb_dir/`. The job's ephemeral venv (`wandb`+`pyyaml`, never installed into the shared `flashnh-moriah` conda env) was created and removed within the job.

**(6) Evidence transfer and checksum verification.** Compact evidence directory (720K, 6 files: `qualification_record.json`, `qualification_human.log`, and the real offline run's `.wandb`/`requirements.txt`/2 log files) transferred via `scp -O` to `.scratch_local/moriah_evidence/wandb_offline_launch_contract_qualification_45775192/` (untracked, gitignored per the existing `.scratch_local/` convention). SHA256 of all 6 files verified byte-identical between the Moriah-side `sha256sum` manifest and the local copy.

**(7) Future-launch contract (adopted, recorded, not enforced by code).** Every future real Flash-NH experiment launcher must explicitly provide the reviewed offline-enabled policy (`config/stage1_wandb_tracking_policy_offline_v001.yaml` or a later reviewed equivalent) via `WANDB_POLICY_PATH`/`--wandb-policy-path`, unless W&B tracking is explicitly waived and that waiver is documented in the launch's own record. Pre-launch qualification for any such launcher should verify: `enabled=true`, `mode=offline`, backend `wandb` (not `null`), and a non-null W&B run id -- exactly the checks this entry's qualification script already performs generically. This is a recorded expectation for future launchers to satisfy; no enforcement/gating code is added by this entry, and no existing launcher (including the now-closed LR-A launcher) is modified.

**Not done by this entry.** No hidden-size or other HPO screening started; no new training/evaluation run; LR-A's launcher/campaign machinery (`scripts/run_stage1_lr_range_seedA_closure*.py`/`.sbatch`) untouched; no scientific config generated or changed by the qualification script (structural, by import graph); no sealed temporal-test/spatial-holdout/California access; `pilot_tracking.py`'s pilot-specific composition layer untouched and unused by the new qualification path.

**Documentation changes made by this entry.** `docs/decision_log.md` (this entry), `docs/stage1_wandb_user_guide.md` (new status item 6), `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry).

## 2026-08-09 — Stage 1 — LR-A (bounded learning-rate range characterization) closed: range evidence recorded, `3e-4` adopted as provisional Phase-A working anchor, cadence and W&B findings documented (documentation-only closure)

**Scope.** Documentation-only closure task recording the completed, Moriah-executed LR-A campaign and its already-transferred, checksum-verified compact evidence packet. No training, evaluation, Slurm job, W&B sync, package generation, or new analysis was run by this task; no source code was modified by this task. Authoritative source state: design freeze commit `f300cb9` ("Freeze LR-A design: bounded learning-rate range characterization") and implementation commit `bc8f253bed9231fc4a98233ffb2b92b16af8f743` ("Implement Stage 1 LR-A range characterization"), both already merged to `master` prior to this entry.

**(1) Design and implementation complete.** The five-candidate LR-A design (frozen `f300cb9`) and its minimum implementation plan (`bc8f253`) are both complete and merged; no further code changes were required to execute the campaign.

**(2) Four new 25k runs complete; reused `1e-3` reference confirmed.** All four new candidates — `emb128x32_seedA_lr1em4_cap25k_cal` (1e-4), `emb128x32_seedA_lr3em4_cap25k_cal` (3e-4), `emb128x32_seedA_lr3em3_cap25k_cal` (3e-3), `emb128x32_seedA_lr1em2_cap25k_cal` (1e-2) — completed training on Moriah under the frozen contract: `[128,32]` learned static embedding, Seed A (967139), `hidden_size=128`, embedding dropout 0.1, output dropout 0.25, Adam, no scheduler, `seq_length=24`, target `qobs_mm_per_h_lead06`, lead 6h, canonical 2,307-basin training population, canonical 400-basin screening subset, `max_updates_per_epoch=25000`, six epochs, checkpoint every epoch. The `1e-3` candidate (`emb128x32_seedA_cap25k_cal`) is the reused historical reference adopted by the design freeze's reuse-equivalence audit — never retrained for this campaign; its package/scientific identity was re-confirmed against the same frozen commit lineage during evidence assembly.

**(3) 30/30 checkpoint-evaluation matrix complete.** All five candidates evaluated at all six epochs (5 × 6 = 30 cells), using the diagnostic-evaluation helper (`pilot_diagnostic_eval.py`) built by the implementation task. Epochs 3 and 6 carry `evaluation_role="official"` (on-cadence); epochs 1, 2, 4, 5 carry `evaluation_role="retrospective_diagnostic"` (off-cadence, non-authoritative). Early-stopping state was never touched by the retrospective evaluations (structural property of the helper, confirmed by the implementation task's own tests).

**(4) Optimizer-update evidence closed.** Exactly six epochs and 150,000 cumulative optimizer updates were verified for every candidate (25,000/epoch × 6), confirming the fixed-budget fairness rule was honored uniformly across all five candidates including the reused reference.

**(5) Scientific result — range characterization, not final LR selection (adopted interpretation).** Epoch-6 median raw-space NSE ordering across the 400-basin screening subset: `3e-4 (0.268) > 1e-4 (0.259) > 1e-3 (0.253) > 3e-3 (0.178) > 1e-2 (0.021)`. `3e-4` shows a positive median paired NSE difference against the `1e-3` reference at all six epochs and is better on approximately 55-68% of the exactly-matched 400 basins depending on epoch (all 24 paired-comparison rows in the evidence packet use exact 400/400 basin matching). `3e-3` and `1e-2` are worse than the `1e-3` reference at every epoch in matched-basin comparison (`1e-3` better on ~76-92% of basins vs. those two). Training-loss trajectories corroborate the optimization interpretation: `1e-4`, `3e-4`, and `1e-3` show normal decreasing loss; `3e-3` and especially `1e-2` show non-monotonic/elevated loss consistent with too-large step sizes. **Adopted conclusion:** the scientifically useful LR region for this model family, at this fidelity, is approximately `1e-4` to `1e-3`. `3e-4` is the strongest tested interior point and is adopted as the **provisional Phase-A working anchor** — not a final selected learning rate. `1e-4` is broadly competitive with `1e-3` but plateaus early (best_observed_epoch=2). `3e-3` is clearly too high for this model family under this fidelity; `1e-2` is decisively poor/unstable (both best_observed_epoch=1, i.e. best performance at the very first checkpoint, consistent with early divergence from too-large steps). There is no evidence from this campaign that the LR interval should be extended below `1e-4` or above `1e-2`. **This is not proof that `3e-4` is globally optimal**; Phase B will later revisit learning rate jointly with other hyperparameters rather than freezing `3e-4` permanently.

**(6)/(7) Carried-forward range and provisional anchor (adopted).** Carried-forward LR range for future Phase-A/Phase-B work: `1e-4`-`1e-3`. Provisional Phase-A working anchor: `3e-4`. Neither constitutes a final Stage 1 learning-rate selection.

**(8) Evaluation-cadence finding (adopted).** A 3/6-only evaluation cadence (the standard on-cadence screening schedule) would have missed the true best-observed checkpoint for all 5/5 candidates in this sweep (best_observed_epoch values: `lr1em4`=2, `lr3em4`=5, `ref1em3`=4, `lr3em3`=1, `lr1em2`=1 — none fall on 3 or 6). A denser 2/4/6 cadence would have recovered the true best-observed epoch for only 2/5 candidates (`lr1em4` and `ref1em3`). This does **not** imply every future HPO run must evaluate every epoch; it **does** imply a 3/6-only cadence is too sparse for short 25k-update screening trajectories whenever checkpoint localization or trajectory shape matters. Adopted recommendation for future broad HPO: use denser evaluation or a sustained-performance objective rather than relying on a single endpoint alone.

**(9) W&B operational finding — omission, not a scientific issue (adopted).** All four new LR-A runs used the committed default tracking policy (`enabled: false`, `mode: disabled`) with the launcher exporting `WANDB_MODE=offline`; no `WANDB_POLICY_PATH` offline-enabled override was supplied. The Python tracking layer therefore used backend `null` for all four runs — no real W&B run IDs were created. This did **not** affect scientific validity: all evaluation evidence was produced directly from checkpoint files and raw-space metric computation, independent of the tracking layer. This is recorded as an **operational tracking omission**, to be corrected by future policy (see item 12), not as a defect in the LR-A scientific evidence itself. No W&B change is implemented by this closure entry.

**Audit incidents (resolved, no contamination of final evidence).** (a) First diagnostic-evaluation attempt: the temporary diagnostic sbatch script did not `cd "$REPO"` before invoking Python, so the relative screening-subset basin-list path failed to resolve from Slurm's default working directory; all five jobs failed within ~9 seconds, before any GPU/NH inference began. The launcher was corrected (added `cd "$REPO"`) and resubmitted; all five diagnostic jobs then completed successfully (exit 0:0). (b) Evidence-builder bug: the evidence-assembly script initially read the per-epoch median NSE using key `"median"` instead of the actual key `"p50"` produced by `primary_metric_distribution`, yielding `None` medians and degenerate/crashing trajectory and cadence summaries. The script was corrected (`"median"` → `"p50"`), the full build+plot pipeline was re-run, and the resulting values were cross-checked against real per-epoch numbers already observed directly in job stdout logs. Both incidents are resolved workflow/audit issues internal to evidence assembly; the final scientific evidence packet reflects only the corrected pipeline.

**(10) Compact evidence packet (durable local copy, checksum-verified).** Durable local directory: `.scratch_local/moriah_evidence/lr_a_five_lr_evidence_v001/`; durable local archive: `.scratch_local/moriah_evidence/lr_a_five_lr_evidence_v001.tar.gz`; SHA256 `624c5df4e1823e00b00a303a1c577790c3a72005cc217fcee5dc3e65f186f61c` (verified against the Moriah-side archive and re-verified on the durable local copy). Manifest verification (`sha256sum -c MANIFEST_SHA256.txt` against the extracted directory): all 23 files OK. The packet is untracked and gitignored under the repository's existing `.scratch_local/` local-scratch convention (nested `.gitignore`); it is not staged or committed by this entry.

**(11) LR-A closed.** Stage 1 LR-A (bounded learning-rate range characterization) is closed as of this entry. No further LR-A runs are planned; any future learning-rate work belongs to Phase B (joint multidimensional HPO) or a later, separately-approved Phase-A range characterization.

**(12) Next planned stage (adopted, not started by this entry).** (i) A small W&B offline-tracking launch-contract fix/qualification — either an explicit reviewed offline-enabled W&B policy override, or an explicit documented waiver of W&B tracking, adopted before the next experiment launch. (ii) The next Phase-A one-dimensional range characterization, likely hidden size. (iii) Joint Phase B multidimensional HPO later, per the roadmap recorded in the 2026-08-08 design-freeze entry above. No final learning-rate freeze is made by this entry.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.14, "Parts and status" table updated), `docs/stage1_lead06_pilot_v001.md` (new closing section with final per-candidate status table).

**Not done by this entry.** No training, evaluation, Slurm job, W&B sync, package generation, or new analysis was run; no source code was modified; no generated evidence was staged or committed; `.scratch_local/` remains gitignored and untouched by git; no final Stage 1 learning-rate selection is made; the W&B tracking-contract fix is not implemented here.

## 2026-08-08 — Stage 1 — LR-A implementation and preparation-only validation complete, ready for Moriah launch review (implementation task, no launch)

**Scope.** Implementation and local/preparation-only validation of the "Minimum implementation plan" (Task D) frozen by the LR-A design-freeze entry immediately below. No Slurm job submitted, no real NeuralHydrology training run, no real large checkpoint evaluation, no W&B Sweep, no general Bayesian/random HPO, no continuation-behavior redesign, no scientific-design change, nothing committed automatically. Performed against the same unchanged commit lineage as the design freeze (`HEAD` at task start `9b3b56f7dd68e876c9d02c8a6e5993698b0a9437`), on branch `master`.

**Implemented, all items of the design freeze's minimum implementation plan.** (1) `PilotRunSpec.learning_rate: float | None = None` added to `src/baseline/pilot_lead06_config.py`, additive and default-preserving. (2) `src/baseline/nh_config_generation.py`: `build_nh_config_mapping()` accepts an optional `learning_rate` override, applied after the named run-profile merge so it always wins; `validate_learning_rate_override()` rejects non-numeric/bool/zero/negative/NaN/inf; `write_generated_config()`'s `generation_manifest.json` now explicitly records `learning_rate_override` and `resolved_learning_rate`. (3) `src/baseline/pilot_diagnostic_eval.py`: `evaluate_diagnostic_checkpoint()`/`evaluate_all_diagnostic_checkpoints()` evaluate any epoch (1-6) via the existing epoch-agnostic `ensure_validation_results()` + `raw_space_metrics_for_run_period()` primitives, tagging off-cadence epochs `evaluation_role="retrospective_diagnostic"` (`authoritative=False`, `stopping_eligible=False`) and on-cadence epochs (3, 6) `evaluation_role="official"` via delegation to `pilot_screening_eval.evaluate_screening_checkpoint()`. Confirmed by direct test (`"record_screening_event" not in vars(pilot_diagnostic_eval)`) that this module never touches early-stopping state. (4) `scripts/run_stage1_lr_range_seedA_closure.py` + `scripts/run_stage1_lr_range_seedA_closure_moriah.sbatch`: closure-splice launcher pair mirroring `run_stage1_cap50k_closure.py`, `LR_A_MAX_TARGET_EPOCH=6` fixed (no CLI/env override), `LR_A_RUN_SPECS` containing exactly the four new run_ids, `REFERENCE_RUN_ID="emb128x32_seedA_cap25k_cal"` reachable only via `--status-only` and never a member of the trainable allowlist, collision guard against the real six-run matrix and the reference. (5) `src/baseline/checkpoint_comparison.py`: `build_n_vs_one_comparison()` (N-vs-1-reference per-(candidate,epoch) table, reusing `pilot_diagnostic_eval`'s already-certified payloads with no new metric math), `derive_trajectory_summary()` (late-window epochs 4-6 direction, best-checkpoint identification — deliberately returns no `score`/`rank`/`winner`/`composite_score`/`is_best` key, preserving the design freeze's "no single decision statistic" rule), `cadence_sensitivity_view()` (all-epoch vs. sparser-cadence comparison). (6) Tests: `tests/test_checkpoint_comparison.py` (32 tests), `tests/test_pilot_diagnostic_eval.py` (11 tests), `tests/test_run_stage1_lr_range_seedA_closure_cli.py` (46 tests), `tests/test_lr_range_seedA_closure_sbatch_launcher.py` (44 tests), `tests/test_lr_range_seedA_closure_preparation.py` (15 tests, Section 14 below) — all passing; combined with the pre-existing `test_pilot_orchestration.py`/`test_pilot_lead06_config.py`/`test_nh_config_generation.py`/`test_pilot_screening_eval.py` suites, full regression green.

**Preparation-only validation (Task D item 6's config/manifest correctness check, done via real code, no mocking).** For each of the four new candidates, called the real, unmodified `prepare_pilot_run_only()` against a real synthetic package covering the actual full 2,557-basin development/spatial-holdout union (`tests._pilot_support.build_full_union_package`) and the real committed `stage1_lead06_pilot_v001.yaml`/baseline policy/split files. Confirmed for all four: `hidden_size=128`, `output_dropout=0.25`, Adam, no scheduler, `seq_length=24`, target `qobs_mm_per_h_lead06`, `epochs=6`, `max_updates_per_epoch=25000`, seed 967139, `statics_embedding={hiddens:[128,32], activation:"tanh", dropout:0.1}`, and each candidate's own frozen `learning_rate` — with explicit LR provenance in `generation_manifest.json`'s `learning_rate_override`/`resolved_learning_rate` fields. Pairwise config-mapping diffs across all four confirm the only ever-differing keys are `learning_rate` plus unavoidable identity/path metadata (`experiment_name`, the three basin-list file paths, `run_dir`); `data_dir` (shared package_root) is identical; basin-list file *contents* (not just paths) are byte-identical across all four; `experiment_name`/`run_dir`/W&B run identity are all pairwise-unique; `training_started`/`evaluation_started`/`wandb_backend_initialized` are `False` for every candidate. One additional, locally-synthesized, clearly-labeled `PilotRunSpec` (run_id `emb128x32_seedA_lr1em3_structural_comparison_only`, `learning_rate=1e-3`, never the literal `REFERENCE_RUN_ID` string) was generated through the identical real pathway solely to confirm the local code path injects `learning_rate` as the only scientific difference between siblings — this makes **no claim** of reproducing the real, historical, Moriah-trained `emb128x32_seedA_cap25k_cal` reference itself, which remains external and read-only (see the 2026-08-08 design-freeze entry's reuse-equivalence audit and its one flagged-not-blocking caveat about that reference's own generation manifest never having been independently re-read — still true, unresolved, and non-blocking after this task).

**Explicitly confirmed unchanged from the design freeze.** No LR candidate launched; no Slurm job submitted; no real NeuralHydrology training or checkpoint evaluation call made; no W&B Sweep/Bayesian/random-search infrastructure built; no early-stopping or continuation-behavior redesign; no scientific-design change (five LR values, `[128,32]`, Seed A, cap 25k, six-epoch budget all unchanged from the design freeze); no sealed temporal-test/spatial-holdout/California access; no full-population validation; no hydrograph package generated.

**Git/artifact policy.** No generated config, generation manifest, preparation-result JSON, validation-result pickle, checkpoint, log, W&B offline directory, or comparison table produced by this task's test runs is committed — all live under pytest's own `tmp_path`/`tmp_path_factory` directories, discarded after each test run. Tracked changes are limited to the source modules, the two new scripts, the new/updated test files, and this documentation set; nothing was committed automatically — see this task's own final report for the exact reviewed diff.

**Final status: LR-A IMPLEMENTED — READY FOR MORIAH LAUNCH REVIEW.**

## 2026-08-08 — Stage 1 — LR-A (bounded learning-rate range characterization) design frozen, ready for implementation (documentation-only design freeze)

**Scope.** Documentation-only design-freeze task. No Moriah/h2o access, no Slurm submission, no NeuralHydrology training or inference, no production Python/tests/config/policy-YAML change, no sealed temporal-test/spatial-holdout/California access, no full-population validation, no experiment launched. Confirmed before any edit: local `HEAD` `9b3b56f7dd68e876c9d02c8a6e5993698b0a9437`, branch `master`, 0 commits ahead/behind `origin/master`, clean tracked tree (only pre-existing untracked scratch/report artifacts present, none created or touched by this task).

**Purpose (adopted).** LR-A is a one-dimensional learning-rate *range characterization*, not a five-candidate tournament and not final Stage 1 learning-rate optimization. Two goals: (1) characterize the useful learning-rate region around the current `lr=0.001` baseline; (2) use full six-epoch trajectories across the range to help design checkpoint cadence and a robust trajectory-summary objective for the later multidimensional HPO phase (Phase B, below). LR-A is explicitly Phase A of a two-phase roadmap; see "Future multidimensional HPO roadmap" below.

**Frozen candidate range (adopted, five values).** `1e-4`, `3e-4`, `1e-3`, `3e-3`, `1e-2`. All other settings identical and frozen: CudaLSTM, learned static embedding `[128,32]` (per the 2026-08-06 entry's adopted working default), Seed A (967139), `seq_length=24`, `hidden_size=128`, embedding activation tanh, embedding dropout 0.1, output dropout 0.25, Adam, no scheduler, NSE-style loss, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin development-training population, the fixed 400-basin development-validation screening subset, `max_updates_per_epoch=25000`, six training epochs, checkpoint every epoch. Assuming the qualified capped-update mechanism (2026-08-04 entry) behaves as already verified, this yields exactly 150,000 cumulative optimizer updates per candidate. Intended execution: one uninterrupted `start_run()` segment epoch 1→6 per candidate via `max_target_epoch=6` (the existing `chunk_epoch_targets` mechanism yields a single target `[6]` for this budget — confirmed by code read, no source change needed for this property). **Fixed-budget fairness rule (adopted, binding).** No candidate may be continued past epoch 6 within LR-A merely because its trajectory looks promising; every candidate receives exactly the same fixed six-epoch budget. Any follow-on higher-fidelity or extended-budget run for a promising candidate is a separate, later, explicitly-approved phase, not part of LR-A itself.

**All-epoch (1-6) evaluation design and audit finding (adopted design; genuine minimal gap identified, not yet implemented).** Direct code audit of `src/baseline/pilot_screening_eval.py`, `src/baseline/pilot_orchestration.py`, and `src/baseline/nh_seed_evaluation.py` establishes: the "official" screening wrapper `pilot_screening_eval.evaluate_screening_checkpoint()` (via `classify_screening_epoch_role()`) structurally rejects any epoch that is not a multiple of `screening_validation_every_n_epochs` (3) — i.e. it raises `PilotScreeningEvalError` for epochs 1, 2, 4, 5 under the standard cadence. The two lower-level primitives it is built from, `pilot_orchestration.ensure_validation_results(nh_run_dir, epoch, evaluate_checkpoint_fn=...)` and `nh_seed_evaluation.raw_space_metrics_for_run_period(...)`, are both **epoch-agnostic** — neither has a cadence gate, confirmed by direct code read. The early-stopping-state mutator `record_screening_event()` is called only immediately after `evaluate_screening_checkpoint()`, itself only reached from inside the `chunk_epoch_targets()` boundary loop (epochs 3, 6, 9, ... only) — it is never reachable for epochs 1, 2, 4, 5 in the existing flow. Therefore: (a) evaluating all six LR-A checkpoints per candidate is possible today by calling `ensure_validation_results()` + `raw_space_metrics_for_run_period()` directly for epoch in 1..6, bypassing `pilot_screening_eval`'s wrapper for the four off-cadence epochs; (b) this reuses the same scalers, basin-membership validation, and raw-space evaluation code as every official metric in the repository — it is ordinary NH inference against saved checkpoints, not a second evaluation implementation; (c) it cannot mutate early-stopping/checkpoint-selection state, because `record_screening_event()` is never in its call path; (d) no continuation boundary is required — a single uninterrupted epoch-1→6 segment (`save_weights_every=1` by profile) already produces all six checkpoints, and the evaluation loop runs entirely after training completes, against the same `nh_run_dir`. **Genuine minimal gap:** no committed, reusable function performs step (a) today — the 2026-08-05/06 retrospective evaluations of epochs 1/2/4/5 were done via untracked, Moriah-local, ad hoc scripts, never added to the repository (confirmed by local search: no `tmp/operations/` directory, no dedicated retrospective-evaluation script under `scripts/` or `src/baseline/` exists locally). This is the single required implementation item for the next milestone (see "Minimum implementation plan" below); it is a small, additive helper, not a redesign of the evaluation system.

**No single decision statistic (adopted, binding).** LR-A does not define a winner by epoch-6 median NSE alone, best-checkpoint alone, six-epoch average alone, or any newly invented composite score. The evidence packet must report, per candidate, at minimum: median and p25-p75 per-basin raw-space NSE at every epoch 1-6; `frac(NSE>0)` at every epoch (plus other already-standard cheap distributional diagnostics, e.g. `frac(NSE>0.3)`, `frac(NSE<-1)`); mean training loss vs. epoch and vs. cumulative optimizer updates; exact cumulative optimizer updates by checkpoint; best observed raw-space median NSE checkpoint; epoch-6 raw-space median NSE; median and range/variability of raw-space median NSE over epochs 4-6; the late-trajectory (epochs 4-6) direction; and, for every non-reference candidate, true per-basin paired candidate-minus-reference NSE at every epoch (median, p25/p75, fraction candidate better, fraction reference better, tied fraction), reference = `lr=1e-3`. No automatic collapse of these diagnostics into one composite score is authorized by this entry.

**Interpretation questions frozen into the future review design (not answered by this entry).** (1) any LR clearly unstable/divergent/grossly under-training; (2) a clearly poor LR region; (3) an interior LR region with consistently stronger performance; (4) whether a promising region sits at a tested boundary, implying range extension; (5) which apparent advantages persist across several checkpoints vs. a single epoch; (6) whether any candidate is still materially improving by epoch 6; (7) whether epoch-6 ordering agrees with epochs-4-6 behavior, paired per-basin behavior, and the broader trajectory; (8) whether evaluating only epochs 3/6 would have changed the interpretation; (9) whether a 2/4/6 cadence would have materially changed it; (10) whether six capped epochs suffice for later broad HPO screening; (11) what LR interval should carry into Phase B; (12) whether future automated HPO should use an endpoint metric, a late-window summary, or another sustained-performance summary — deliberately not pre-answered; to be derived from LR-A evidence once it exists.

**`lr=1e-3` reuse-equivalence audit (Task B) — REUSE ELIGIBLE (adopted finding).** `emb128x32_seedA_cap25k_cal` (trained and closed in the 2026-08-05 embedding-shape neighborhood screening; that entry documents `[128,32]` as one of "three new capped-update candidates" trained from a fresh Seed-A initialization) matches, field for field, every scientific/training specification LR-A requires of its `1e-3` reference: `[128,32]` learned static embedding, Seed A (967139), fresh initialization, `hidden_size=128`, embedding activation tanh, embedding dropout 0.1, output dropout 0.25, Adam `lr=0.001`, NSE loss, `seq_length=24`, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin training population, the fixed 400-basin screening subset, `max_updates_per_epoch=25000`, six completed epochs with checkpoints 1-6 and no epoch 7, offline W&B (`tracking_generation=g1`), no sealed-population access. `git log --oneline 5aba586..9b3b56f` restricted to the eight config-generation/orchestration/evaluation source and config files relevant to candidate identity and evaluation returns **zero commits** — no functionally relevant drift between the commit that produced this candidate (`5aba586dc4856ecb05945b41d3ff29a34f096cb7`) and current `HEAD` (`9b3b56f7dd68e876c9d02c8a6e5993698b0a9437`). The candidate's membership in the embedding-shape experiment is incidental to its scientific identity, which is fully determined by its frozen hyperparameter/data/code-version tuple, not by which experiment commissioned it. **Reuse disposition:** `emb128x32_seedA_cap25k_cal` is adopted as the LR-A `1e-3` reference without retraining. It must appear in the LR-A comparison packet under its original `run_id` and original W&B/evidence identity, explicitly annotated as a reused reference predating the `lr_range` campaign — never relabeled or presented as trained under the new campaign. One low-risk, unverified-in-this-session item is flagged: the exact `package_root`/package-identity value recorded in that run's own generation manifest was not independently re-read this session (assumed consistent with `stage1_scientific_package_v002` by launcher-default convention); cheap to confirm before use, not a blocker.

**Candidate naming and identity (Task C, adopted).** Four new run_ids (the fifth, `1e-3`, is the reused reference above): `emb128x32_seedA_lr1em4_cap25k_cal`, `emb128x32_seedA_lr3em4_cap25k_cal`, `emb128x32_seedA_lr3em3_cap25k_cal`, `emb128x32_seedA_lr1em2_cap25k_cal` (mantissa+`e`+`m`-for-minus+exponent-digit encoding — no decimal points, no ambiguous `-` delimiter; verified to collide with none of the closed six-run matrix, the 2026-08-04/05/06 calibration-family run_ids, or each other). Shared campaign/policy name: `lr_range_seedA_25k_v001`, spliced onto the validated `stage1_lead06_pilot_v001` policy via a new closure-splice script following the `run_stage1_cap50k_closure.py` precedent (real validated `PilotPolicy` loaded via `load_pilot_policy()`, four hand-built `PilotRunSpec` entries added under the new policy name, hardcoded closed run_id allowlist, collision guard against the real six and all prior calibration-family run_ids). Generated-config, evidence-bundle, and Moriah run-directory conventions follow the existing per-`run_id` subdirectory pattern used by the 25k/50k calibration batches — no new directory scheme required. W&B run identity is a mechanical consequence of existing code: `derive_pilot_wandb_run_id("lr_range_seedA_25k_v001", run_id, "g1")` for the four new candidates; the reused `1e-3` reference keeps its original `derive_pilot_wandb_run_id("embedding_shape_neighborhood_seedA_25k_v001", "emb128x32_seedA_cap25k_cal", "g1")`-style identity unchanged.

**Minimum implementation plan (Task D, adopted, not implemented by this entry).** (1) `src/baseline/pilot_lead06_config.py` — add one optional field `learning_rate: Optional[float] = None` to the frozen `PilotRunSpec` dataclass (additive, default preserves all existing behavior); needed because none of the closed six-run matrix or prior calibration-family candidates ever varied learning rate, so no override path exists today. (2) `src/baseline/nh_config_generation.py` — after merging a named run profile's frozen dict, apply an optional `learning_rate` override from the `PilotRunSpec` if provided; smallest change, does not touch `_RUN_PROFILES` or any existing named profile. Rejected alternative: defining five near-duplicate named profiles differing only in `learning_rate` — larger, more repetitive, and against the explicit guidance to avoid disposable code where a trivial generalization is cleaner. (3) New small module/function (e.g. `evaluate_diagnostic_checkpoint()` in `pilot_screening_eval.py` or a sibling module) wrapping `ensure_validation_results()` + `raw_space_metrics_for_run_period()` directly for arbitrary epochs, tagged `authoritative=False`, `epoch_role="diagnostic_retrospective"`, structurally prevented from calling `record_screening_event()` — closes the genuine gap identified above. (4) New closure-splice launcher `scripts/run_stage1_lr_range_closure.py` (and matching `..._moriah.sbatch`, `CLOSURE_MAX_TARGET_EPOCH` fixed at 6, not 12) following the `run_stage1_cap50k_closure(_moriah.sbatch)` precedent exactly. (5) Paired-comparison tooling: the ad hoc, untracked `paired_basin_csv_join.py` (pure CSV join+describe, no pickle access) is a small, natural generalization target — extending it from one-reference-vs-one-challenger to one-reference-vs-four-challengers is a parametrization of the same join logic, not a new framework; recommended for promotion into the committed repository as part of the next milestone. (6) Tests required for all of the above: `PilotRunSpec`/config-generation override tests; diagnostic-evaluation-helper tests (epochs 1/2/4/5 acceptance, confirmation that early-stopping state file is never touched, confirmation of scaler/membership reuse); a run_id collision-guard test for the four new LR-A run_ids against the existing six-run matrix and all prior calibration-family run_ids; a generalized paired-comparison-tool correctness test on synthetic multi-candidate CSVs. None of items (1)-(6) are implemented by this documentation-only entry.

**Future multidimensional HPO roadmap recorded (Task E, adopted, documentation only).** Phase A: one-dimensional range characterization (this LR-A design is the first instance), axes learning rate / hidden size / embedding dropout / output dropout, grids not frozen beyond LR-A's own five values, non-binding on final Stage 1 hyperparameters. Phase B: joint multidimensional HPO over the same axes, funnel (1) bounded ranges taken from Phase A screens, (2) broad multidimensional Seed-A screening at capped fidelity, (3) inspection of interactions/promising regions, (4) promotion of integrated configs to higher fidelity, (5) optional narrower adaptive/Bayesian search, (6) Seed-B confirmation for strong finalists, (7) uncapped authoritative finalists with full development-validation evaluation. W&B Sweep / random / Bayesian search machinery is planned for later use as a search/controller/index layer only, once the Flash-NH training/evaluation contract is better characterized by Phase A evidence — it is explicitly **not** a scientific authority; Flash-NH retains authority for legal config bounds, sealed-set protection, training fidelity, raw-space metrics, evidence, candidate identity, and promotion/final selection. **No W&B Sweep, Bayesian, or random-search infrastructure is implemented by this entry.**

**Explicit non-goals of this entry (verbatim, all observed).** No LR candidate launched; no Slurm job submitted; no NeuralHydrology training run; no temporal-test, spatial-holdout, or California access; no full-population validation; no change to `[128,32]`; no hidden-size, dropout, or sequence-length tuning; no scheduler introduced; no W&B Sweep, Bayesian, or random-search implementation; no early-stopping redesign; no continuation-overhead fix; no generic HPO framework built; nothing staged or committed by this task.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.12), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-08 section).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no LR-A candidate launched or run described as started.

## 2026-08-06 — Stage 1 — 50k Seed-A embedding-shape comparison closed: `[128,32]` adopted as working default, further embedding-shape exploration paused, bounded learning-rate calibration approved next (documentation-only closure)

**Scope.** Documentation-only closure task, run after a real Moriah closure comparison batch earlier in the same session (unchanged commit `a4c5456331d97af61c71167a39bf5a6a0644d1ab` throughout, confirmed both locally and against `origin/master` before any edit here). No Moriah/h2o access, no Slurm submission, no training or evaluation, and no production Python/tests/YAML-policy/config/runtime-artifact change occurred in this task. Full evidence (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/cap50k_closure_comparison_audit_2026-08-06/`; Moriah evidence root `/sci/labs/efratmorin/omripo/Flash-NH/evidence/cap50k_closure_comparison_audit_2026-08-06/`; archive `cap50k_closure_comparison_audit_2026-08-06.tar.gz` (SHA256 `9ff1960bf7537da78ea62e5046805c28c0436bd1804395086e12c13c1a347207`, independently re-verified locally against `MANIFEST.csv` — 38/38 files, 0 mismatches, 0 missing, 0 extra).

**Closure qualification (adopted finding).** The 2026-08-05 (decision_log 2026-08-05 entry) "next approved structural phase" ran to completion exactly as designed. The existing Seed-A `[128,64]` trajectory (`emb128x64_seedA_cap_low_cal`, job 45762223, continued from its epoch-6 state) and a new Seed-A `[128,32]` trajectory (`emb128x32_seedA_cap_low_cal`, job 45762224, fresh Seed-A initialization) both reached the fixed epoch-12 closure bound cleanly: exit `0:0`, final status `PAUSED_AT_MAX_TARGET_EPOCH`, checkpoints and official screening saved through epoch 12, no overshoot, no sealed-data access, no W&B sync. Both share Seed A (967139), target `qobs_mm_per_h_lead06`, lead 6 h, `seq_length=24`, `hidden_size=128`, learned FC static embedding, tanh activation, embedding dropout 0.1, output dropout 0.25, Adam `lr=0.001`, NSE-style training loss, `max_updates_per_epoch=50000`, the fixed 2,307-basin training population, and the fixed 400-basin development-validation screening set — differing only in `statics_embedding.hiddens` (`[128,64]` vs. `[128,32]`).

**Official raw-space result (adopted finding, 400-basin screening population, median NSE).** Epoch 3: incumbent 0.2418, challenger 0.2480. Epoch 6: incumbent 0.2547, challenger 0.2541. Epoch 9: incumbent 0.2367, challenger 0.2569. Epoch 12: incumbent 0.2427, challenger 0.2464.

**True per-basin paired result (adopted finding, challenger minus incumbent, 400/400 matched basins, tie tolerance ±0.01).** Epoch 3: median +0.0136, Q25 -0.0293, Q75 +0.0650, challenger better 53.5%, incumbent better 35.0%, tied 11.5%. Epoch 6: median +0.0145, Q25 -0.0294, Q75 +0.0640, challenger better 53.25%, incumbent better 34.75%, tied 12.0%. Epoch 9: median +0.0160, Q25 -0.0330, Q75 +0.0636, challenger better 54.25%, incumbent better 33.25%, tied 12.5%. Epoch 12: median +0.0072, Q25 -0.0447, Q75 +0.0709, challenger better 48.5%, incumbent better 41.5%, tied 10.0%. Before computing this, the three pre-existing untracked helpers under `tmp/operations/` (`paired_basin_comparison.py`, `paired_basin_comparison_neighborhood.py`, `extract_per_basin_paired_nse.py`) were inspected and found unsuitable — all three recompute NSE via `raw_space_metrics_for_run_period` against `validation_results.p` pickles rather than performing pure arithmetic over the already-certified per-basin CSVs required here. A new minimal untracked helper, `paired_basin_csv_join.py` (join-and-describe only, no metric recomputation, no pickle access), was built instead and run under Slurm (job 45763464, exit `0:0`).

**Interpretation (adopted, cautious).** `[128,32]` is at least comparable to `[128,64]` and shows a small, directionally consistent paired advantage at epochs 3, 6, and 9; the advantage weakens by epoch 12 (median ΔNSE narrows to +0.0072, win-rate margin narrows to 48.5%/41.5% from roughly 53-54%/33-35% earlier). `[128,32]` is **not** described as decisively superior. The effect is modest relative to cross-basin heterogeneity — paired IQR spans roughly 0.10 at every epoch, an order of magnitude wider than the median shift. Rests on one seed only (Seed A); no independent seed replication at this fidelity. Transformed-space training-loss diagnostics point the same direction (challenger consistently lower across all 12 epochs) but remain a training diagnostic, never the official benchmark. This entry does **not** infer that static attributes are unimportant or should be removed — the comparison is between two learned-embedding widths, not between embedded and raw static pathways.

**Decision (adopted).** `[128,32]` becomes the working default embedding shape — not because it is decisively superior, but because it is at least as competitive as `[128,64]` on the official and paired evidence while being more economical (fewer static-embedding parameters). Further embedding-shape (width/depth) exploration is **paused**, not permanently closed, given the `[128,64]`/`[128,32]`/`[64,32]`/`[256,64]` evidence gathered across the 25k neighborhood screening and this 50k closure — low expected value relative to other open hyperparameters, reopenable on new evidence. No model-family switch is proposed.

**Early-stopping / closure interpretation (adopted finding).** Both trajectories share best official screening epoch 6 (incumbent 0.25474, challenger 0.25414); neither met an early-stopping condition (`stopped=false`, `stop_reason=null`) before epoch 12. Termination at epoch 12 was caused solely by the fixed `CLOSURE_MAX_TARGET_EPOCH=12` bound, not by early stopping. Both bundles' generic `continuation_status.next_intended_screening_epoch=15` fields describe what the unbounded policy would do next — never executed, not a planned continuation.

**Next approved scientific phase (adopted design, not launched).** Bounded learning-rate calibration around the current 0.001 baseline, `[128,32]` fixed, exact candidate values not yet frozen, same fixed 400-basin raw-space validation contract, staged promotion (coarse fidelity first). **Not launched by this entry.**

**Operational efficiency (adopted as a deferred engineering item, not a blocker).** Each nested NH continuation boundary (`continue_training_from_epochNNN/`) reloaded the full dataset, recalculated target standard deviations, and rebuilt lookup tables/dataloaders, adding roughly 20-40 minutes per boundary against a roughly 4-minute steady-state epoch — approximately 25-45% of total wall time across the two continuation boundaries here. Quantified from checkpoint-file mtimes (both bundles' `epoch_timing_table` is empty). Recorded as a future optimization target; **not fixed by this entry.**

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.11), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-06 section).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged to the repository (evidence archive and extracted evidence package both remain outside tracked content, under `.scratch_local/` and on Moriah only), no sealed temporal-test/spatial-holdout data accessed, no learning-rate experiment implemented or launched.

## 2026-08-05 — Stage 1 — embedding-shape neighborhood screening (25k) closed: `[128,64]`/`[128,32]` structural survivors, next 50k comparison approved, sequence length reframed as a separate model-family axis, revised hyperparameter order, learning-curve and hydrograph standards recorded (documentation-only closure)

**Scope.** Documentation-only closure task, run after a real Moriah embedding-shape neighborhood screening batch earlier in the same session (unchanged commit `5aba586dc4856ecb05945b41d3ff29a34f096cb7` throughout, confirmed both locally and against `origin/master` before any edit here). No Moriah/h2o access, no Slurm submission, no training or evaluation, and no production Python/tests/YAML-policy/config/runtime-artifact change occurred in this task. Full evidence (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/embedding_shape_neighborhood_seedA_25k_v001/`.

**Batch qualification (adopted finding).** Three new capped-update (`max_updates_per_epoch=25000`) candidates — `emb64x32_seedA_cap25k_cal` (`[64,32]`), `emb128x32_seedA_cap25k_cal` (`[128,32]`), `emb256x64_seedA_cap25k_cal` (`[256,64]`) — were trained under Seed A (967139) and compared against the pre-existing, untouched `emb128x64_seedA_cap25k_cal` reference (`[128,64]`), all sharing identical scientific configuration otherwise (`hidden_size=128`, embedding activation tanh, embedding dropout 0.1, output dropout 0.25, Adam `lr=0.001`, NSE loss, `seq_length=24`, target `qobs_mm_per_h_lead06`, fixed 2,307-basin development-training population, fixed 400-basin development-validation screening subset). All three new candidates completed successfully, delivered exactly 25,000 optimizer updates in every one of 6 epochs (directly verified from each `optimizer_state_epochNNN.pt` Adam step counter, job 45756766: cumulative 25,000/50,000/75,000/100,000/125,000/150,000, zero drift), created checkpoints 1-6 with no epoch 7, remained offline in W&B (`tracking_generation=g1`, no sync), and accessed no sealed population. All 8 jobs submitted by this task (`sacct_full.txt`) completed exit `0:0`.

**Performance interpretation (adopted finding, provisional, coarse-screening resolution only).** Official epoch-6 median NSE (400-basin screening subset): `[128,32]` 0.25347, `[64,32]` 0.25250, `[128,64]` reference 0.24750, `[256,64]` 0.24494 — all four within a 0.0086 band. True per-basin paired comparisons (candidate minus reference, `paired_basin/` evidence, job 45756761) show: (1) **no candidate demonstrates broad, consistent superiority over `[128,64]`**; (2) `[128,32]` has the mildest positive edge — positive median paired diff at 5 of 6 epochs, paired win rate (`frac_candidate_better`) never exceeding ≈0.53 in any epoch — a plausible challenger, not a demonstrated winner; (3) `[64,32]` stays broadly close to `[128,64]` — positive median paired diff at all 6 epochs, but a one-off epoch-5 spike (+0.029) not sustained at epoch 6 (+0.0065), no stable or broad advantage; (4) `[256,64]` is the weakest tested shape — negative median paired diff vs. the reference at 4 of 6 epochs (2, 3, 4, 6) and the lowest official median NSE at both official screening epochs (3 and 6) — **provisionally rejected at the 25k structural-screening tier.**

**Cap-resolution finding (adopted).** The 25k cap remains useful for detecting divergence and rejecting a clearly weaker structural region (it cleanly separates `[256,64]` as weakest) but is **not** sufficiently precise for fine ranking among near-identical shapes (`[64,32]`/`[128,32]`/`[128,64]`), whose paired win rates all sit within roughly ±0.13 of chance (0.50) at every epoch — consistent with, and extending, the 2026-08-04 entry's "coarse rejection/triage, not fine ranking" finding to this finer shape granularity.

**Structural survivors (adopted, not a final architecture selection).** `[128,64]` as incumbent; `[128,32]` as challenger. Neither is described as superior; this is not statistical significance and not a final HPO or architecture decision.

**Next approved structural phase (adopted design, not launched).** Existing Seed-A `[128,64]` trajectory (`emb128x64_seedA_cap_low_cal`) continued to 50k vs. a new Seed-A `[128,32]` trajectory at 50k, to close the embedding-structure question at a more informative fidelity and avoid further width/depth exploration unless new evidence later justifies it. Design: `max_updates_per_epoch=50000`; target up to epoch 12; official screening at epochs 3/6/9/12; existing early-stopping policy authoritative (stopping-eligible from epoch 6, minimum improvement 0.005, patience 3 eligible screening events); every epoch saved; retrospective checkpoint evaluation usable diagnostically; no cross-fidelity checkpoint reuse; the new `[128,32]` candidate starts from the original Seed-A initialization; the existing `[128,64]` candidate may continue only within its own unchanged candidate identity and fidelity. **These runs have not started; nothing in this entry launches them.**

**Sequence length reframed as a separate temporal-context model-family axis (adopted, binding).** Sequence length is fixed at 24 for the current model family and is **not** an ordinary hyperparameter in the current near-term tuning funnel. Alternative sequence lengths represent separate temporal-context model families, since they change the scientific information available to the model, antecedent-memory assumptions, input construction, compute/memory requirements, and interpretation across basin response times. A later sequence-length study may compare alternative temporal-context model families against a mature 24-hour model, but is not part of the current hyperparameter phase. `docs/stage1_validation_optimization_foundation.md` Part L.1's Stage-B dimension list (which previously listed sequence length alongside ordinary hyperparameters) is corrected accordingly by this entry. **Further revised (2026-08-13, see this document's 2026-08-13 entry and `docs/stage1_validation_optimization_foundation.md` Part L.19):** the Embedding-Dropout-A closure schedules a dedicated Sequence-Length-A characterization (`seq_length={12,24,48,72}`), reframing sequence length as a bounded, structural/calibratable model parameter — this passage is preserved as historical, not rewritten.

**Revised hyperparameter order (adopted, within the fixed `seq_length=24` model family).** (1) Close embedding structure at 50k: `[128,32]` vs. `[128,64]`. (2) Learning rate — likely a bounded contrast around 0.001, exact values not yet authorized. (3) LSTM hidden size — bounded capacity contrast, exact candidates not yet authorized. (4) Embedding dropout. (5) Output dropout. (6) Small integration/interaction checks among independently promising settings. (7) Seed-B confirmation for only the top integrated candidates. (8) Uncapped authoritative finalists. (9) A separate, later temporal-context model-family study for sequence length. This order is a hybrid of expected scientific/optimization impact, dependency/interaction structure, experimental clarity, and operational cost; it does not encode exact future candidate grids beyond what is stated here.

**Learning-curve standard (adopted, for future serious-triage/finalist packets).** Training-optimization diagnostics: mean training loss vs. epoch, and vs. cumulative optimizer updates. Validation/scientific diagnostics: median raw-space per-basin NSE vs. epoch, a p25-p75 (or equivalent) distributional band, `frac(NSE>0)`, and explicit official-vs-retrospective evaluation markers. Transformed-space validation loss may be included only if already available or cheaply/deterministically derivable from existing predictions/targets, and only as a training diagnostic, never as the official scientific model-selection metric. **Preserved, unchanged:** NH training/validation losses may be diagnostics in transformed target space; official Flash-NH benchmark metrics remain computed after full inverse conversion to raw m³/s; raw-space screening metrics remain authoritative for candidate selection. Raw-space median NSE must not be labeled "validation loss."

**Hydrograph-demonstration standard (adopted design update; not yet implemented).** For 50k-promoted candidates, the standard compact demonstration package should include: a fixed eight-basin compact hydrograph panel; basin area (km², from the authoritative basin-area field) in every panel title; basin-average hourly MRMS QPE precipitation (mm h⁻¹) as blue bars descending from the top on a secondary right-hand axis (zero at top, increasing downward); explicit valid-time alignment (precipitation at its physical valid time, observations at physical discharge time, lead-6 predictions at the target valid time they predict, no artificial six-hour rainfall shift, stated explicitly in rendering metadata/interpretation); matched comparison scales (identical time windows, identical discharge limits, identical precipitation limits where practical, identical plot conventions across compared candidates); a compact-panel metrics table; and a short hydrograph interpretation covering peak magnitude, peak timing, false peaks, recession, baseflow, basin-specific bias, and rainfall-runoff timing where visible. The full 24-basin atlas is reserved for ambiguous cases, integrated candidates, or authoritative finalists — not required for every 50k candidate. Demonstration cadence: 25k coarse screening uses strategic metrics/learning curves only, no routine hydrograph package; 50k serious triage uses the compact eight-basin panel plus rainfall/basin-area plus compact metrics plus short interpretation plus a strategic review packet; integrated/uncapped finalists use the compact panel plus the full 24-basin atlas plus a standardized 6-8 figure package plus a comprehensive scientific summary. This standard reuses the existing fixed basin/window definitions and existing hydrograph-rendering infrastructure (`docs/stage1_validation_optimization_foundation.md` Part L.3/L.3a) — no new visualization framework is introduced.

**W&B status (already-qualified capability only; nothing new qualified by this entry).** Offline W&B remains the operational mode; all four screening runs in this batch stayed offline throughout (`tracking_generation=g1`, no `wandb sync` run for any of them). The previously-qualified controlled post-run sync (`docs/stage1_wandb_user_guide.md` §17, 2026-08-05 qualification of two unrelated single-segment runs from `cap_parallel_batch_v001`) is unaffected by and unrelated to this batch. Private project: entity `omri-porat1-huji`, project `flashnh-stage1`. W&B remains the experiment-index/comparison interface; the Flash-NH repository and its evidence remain scientifically authoritative. Online training and multi-segment offline-run reconciliation remain unqualified; no automatic sync or `--sync-all` workflow is approved. Nothing in this entry requires syncing before scientific review.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/decision_log.md` (this entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.10 closing the neighborhood screening and recording the 50k design; Part L.1's Stage-B dimension list corrected to remove sequence length; new Part L.3d recording the hydrograph-demonstration standard), `docs/stage1_lead06_pilot_v001.md` (new 2026-08-05 section). `docs/stage1_wandb_user_guide.md` was reviewed and left unchanged — it already documents everything referenced above (offline-mode default, the qualified single-segment sync, and the unqualified capabilities) and this task qualifies no new W&B capability.

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged to the repository, no sealed temporal-test/spatial-holdout data accessed, no run described as started.

## 2026-08-04 — Stage 1 — capped-update calibration complete: mechanism qualified, provisional fidelity workflow adopted, static embedding reopened, strategic review packet standard added (documentation-only closure)

**Scope.** Documentation-only closure task, run after three real Moriah calibration exercises earlier in the same session (unchanged commit `ac98f6b3ad9b1687a26a7509f98a02df3c06381b` throughout, confirmed both locally and against `origin/master` before any edit here). No Moriah/h2o access, no Slurm submission, no training or evaluation, and no production Python/tests/YAML-policy/config/runtime-artifact change occurred in this task. Full evidence (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/cap_learning_diagnostics_v001/`, `.scratch_local/moriah_evidence/emb50k_architecture_diagnostic_v001/`, `.scratch_local/moriah_evidence/cap_parallel_batch_v001/`.

**Mechanism qualification (adopted finding).** The `max_updates_per_epoch` mechanism implemented in the 2026-08-03 entry below is now operationally qualified: across an uncapped reference (`raw_seedA`, 237,298 optimizer updates/epoch, measured for the first time — closes the L.5/L.8 measurement gap), two initial caps (`raw_seedA_cap_medium_cal` 100,000; `raw_seedA_cap_low_cal` 50,000), a matched raw-vs-embedded 50k pair, and a four-candidate parallel 25k/50k batch (raw and `[128,64]`-embedded pathways, Seed A 967139 and Seed B 1729), every epoch of every run enforced its configured cap exactly (verified from each run's own persisted `optimizer_state_epochNNN.pt` step counter). Run-identity isolation, per-epoch checkpointing, continuation-cap safeguards, screening, evidence-bundle generation, and offline W&B all behaved as designed.

**Performance interpretation (adopted finding).** Aggregate distributional metrics (median NSE, `frac(NSE>0)`, `frac(NSE<-1)`) stayed broadly coherent across all capped candidates and fidelities tested — no divergence or collapse. True per-basin paired differences (matched by `basin_id`, 400-basin screening subset, `comparison_evidence_v2.json`, job 45754688) are consistently wider than the aggregate effects under study: e.g. epoch-6 Seed-A cap-sensitivity (25k vs the protected 50k reference) shows a raw-pathway median paired diff of +0.0108 (56.5% favoring 50k) and an embedded-pathway median paired diff of -0.0092 (55% favoring 25k) — small and sign-inconsistent relative to each comparison's own ~0.10-wide paired p25-p75 band. **Adopted:** capped runs support coarse rejection/second-stage triage only, not fine ranking; capped performance is not evidence that fewer updates are scientifically superior; capped checkpoints must never be promoted to full-fidelity trajectories.

**Runtime interpretation (adopted finding).** Halving the per-epoch update cap (50k to 25k) roughly halved training-loop optimizer work but reduced total Slurm-elapsed time through epoch 6 by only ~12-18% in the two matched pairs measured (raw: 2625.16s vs 3213.3s; embedded `[128,64]`: 2657.5s vs 3020.2s) — validation/startup/checkpointing overhead is a large, largely fixed cost that does not shrink with the cap. **Adopted:** do not assume linear wall-time scaling with the update cap.

**Provisional fidelity workflow (adopted, explicitly not a final scientific method).** 25k = first-pass coarse rejection; 50k = second-stage triage for plausible candidates; uncapped = finalists only. Safeguards: each fidelity is a distinct run identity; a promoted candidate restarts from its original seed at full fidelity, never continuing from a capped checkpoint; capped results remain provisional; only full-fidelity finalists may support a final architecture decision.

**Retrospective per-epoch evaluation policy (adopted).** During the current diagnostic structural-calibration phase: official screening cadence (epochs 3/6/9/...) and existing early-stopping semantics are preserved unchanged; every epoch is still saved; retrospective, diagnostic-only evaluation of intermediate checkpoints (this session: epochs 1/2/4/5) may be used for close/promising/puzzling/new-family candidates, and must never feed back into authoritative early-stopping or checkpoint-selection state. For later routine broad campaigns, this every-epoch retrospective evaluation is **not** to be applied automatically to every 25k candidate — routine coarse rejection keeps the lighter official cadence only.

**Static embedding — remains unresolved (adopted framing change).** The matched 50k raw-vs-`[128,64]` comparison (Seed A, `emb50k_architecture_diagnostic_v001`) shows a modest, epoch-varying directional edge for the embedded pathway (per-basin win share favors embedded at all 6 epochs, narrowing to 44.25%/42.25% raw/embedded by epoch 6, median paired diff -0.0025) against a basin-level IQR roughly an order of magnitude wider than the aggregate gap. **Adopted:** raw and learned `[128,64]` embedding remain close; direction/magnitude vary with epoch, seed, and fidelity; this comparison is explicitly **not** resolved. Static embedding architecture is reframed as a bounded hyperparameter family — raw; `[64]`; `[128]`; `[128,64]` — rather than a settled binary choice.

**Next approved, not-yet-started structural batch.** One-layer `[64]` and one-layer `[128]` embeddings, Seed A, 25k cap, compared against the existing Seed-A raw/`[128,64]` references. Fixed: embedding activation tanh, embedding dropout 0.1, output dropout 0.25, `hidden_size` 128, learning rate 0.001, all data/split settings. Dropout/learning-rate/hidden-size/broad-HPO tuning is explicitly out of scope until this shape axis narrows. **These runs have not started; nothing in this documentation entry launches them.**

**Strategic review packet standard (new, adopted for future structural-comparison tasks only — not retroactive).** Every future structural-comparison task should assemble a local, untracked evidence packet with 7 components: (1) `PROVENANCE.json` (commit, candidate identities, config diffs, seeds, caps, Slurm jobs, evidence paths, exclusions/corrections); (2) a per-candidate/per-epoch metrics table (median NSE, p10/p25/p75/p90, `frac(NSE>0)`, `frac(NSE>0.3)`, `frac(NSE<-1)`, training loss, actual/cumulative updates, timing, official-vs-retrospective status); (3) true basin-matched paired-comparison stats (median paired diff, paired p25/p75, win fractions, tie fraction within ±0.01); (4) a runtime/updates table (cap, actual updates, training time, evaluation time, total elapsed); (5) a config-diff matrix (exact intended and unintended differences between candidates); (6) 6 compact plots (median NSE vs epoch; median NSE vs cumulative updates; IQR bands; `frac(NSE>0)`; training loss vs cumulative updates; paired median differences); (7) a `strategic_summary.md` (robust findings; ambiguous findings; rejection recommendations; promotion recommendations; next bounded batch). **The compact tables and summaries are authoritative for strategic review; plots are diagnostic aids only.** Large checkpoint files, validation pickles, W&B binaries, and full per-basin files are not required in the local packet unless a specific discrepancy needs them.

**Documentation changes made by this entry.** `docs/FLASHNH_CURRENT_STATE.md` (new top-of-file entry), `docs/stage1_validation_optimization_foundation.md` (new Part L.9, closing L.6/L.8's open calibration questions), `docs/stage1_lead06_pilot_v001.md` (new calibration section), `docs/stage1_wandb_user_guide.md` (§16 updated — capped runs have now been launched and stayed offline throughout; W&B remains telemetry, not scientific authority).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no numerical cap adopted for production use, no generated evidence committed to the repository, no sealed temporal-test/spatial-holdout data accessed.

## 2026-08-03 — Stage 1 — `max_updates_per_epoch` capped-update screening support (implementation + tests only)

**Scope.** Implements and locally qualifies the optional
`max_updates_per_epoch` mechanism whose direction was adopted in the
2026-08-02 roadmap entry below (Part L.5). Efficiency feature only: no
training/evaluation, no Moriah/h2o access, no Slurm submission, no numerical
cap adopted, no capped run ever launched. A separate, independent Moriah
operations session was concurrently advancing the existing uncapped
`raw_seedA` trajectory through epoch 9 during this work; that trajectory,
its evidence, and the Moriah clone were not touched.

**Contract.** `max_updates_per_epoch: int | None`. `None` (default) is
exactly today's uncapped behavior; any other value must be a positive
integer (`0`, negative integers, bools, floats, strings rejected before
config generation). The cap is frozen for a candidate's entire trajectory:
`enforce_pilot_cap_identity` rejects, before any training call, a
continuation/resume whose freshly-resolved cap disagrees with the cap
already persisted for that NH run directory (null↔int and int↔different-int
in both directions). Capped and uncapped runs — and different integer caps
— are always distinct identities; a capped checkpoint is never a valid
continuation source for an uncapped trajectory or vice versa. A promoted
finalist is expected to start a new full-fidelity trajectory from its
original seed, never continue from a capped checkpoint (provisional
recommendation, per Part L.6, unchanged by this entry).

**Verified NeuralHydrology 1.13 semantics** (read from the vendored source
directly, `neuralhydrology/utils/config.py` and
`neuralhydrology/training/basetrainer.py` — not assumed): the cap is a
deterministic index-based prefix-truncation of each epoch's DataLoader
iteration order, re-applied fresh every `_train_epoch` call (the counter
resets every epoch); the scheduler still steps once per epoch; both
`model_epochNNN.pt` and `optimizer_state_epochNNN.pt` are still written
unconditionally once per epoch regardless of the cap. That last point is
why real actual-optimizer-update evidence (`optimizer_state_epochNNN.pt`'s
own persisted Adam/AdamW `state[p]['step']` counter) is obtainable with
**no NeuralHydrology core-code modification** — evidence bundles record
this actual per-epoch update count and the configured cap as two distinct,
never-conflated fields.

**Files changed.** `src/baseline/nh_config_generation.py` (validation +
optional YAML key emission), `src/baseline/pilot_lead06_config.py`
(`PilotRunSpec.max_updates_per_epoch` field), `src/baseline/pilot_tracking.py`
(`_HYPERPARAMETER_CONFIG_KEYS`, always-present `run_identity` field),
`src/baseline/pilot_orchestration.py` (`enforce_pilot_cap_identity`,
`read_actual_optimizer_updates`, `actual_optimizer_updates_by_epoch`, wired
into `run_pilot`/`prepare_pilot_run_only`), `src/baseline/pilot_evidence_bundle.py`
(verbatim recording of both cap fields). Documentation:
`docs/stage1_validation_optimization_foundation.md` (new L.7),
`docs/stage1_lead06_pilot_v001.md` (new dated section),
`docs/stage1_wandb_user_guide.md` (new §16, §6 cross-reference fix).

**Structural independence confirmed by code inspection, not just testing.**
`MAX_TARGET_EPOCH`, early stopping (`src/baseline/pilot_early_stopping.py`),
screening cadence, checkpoint discovery, and the additive-continuation
overlay have zero references to `max_updates_per_epoch` in their
implementations — no coupling was introduced.

**Not done, intentionally.** No numerical cap chosen; no real uncapped
optimizer-updates-per-epoch count measured against Moriah; no capped run
launched; no sweep/HPO machinery; no change to `raw_seedA` or
`emb128x64_seedA` (`max_updates_per_epoch` remains `null` for both, exactly
as before). A compact, execution-deferred Moriah calibration plan was
prepared alongside this entry (see the corresponding session report) but
not run.

## 2026-08-02 — Stage 1 — W&B offline tracking qualification + Flash-NH W&B user guide (documentation + tests only)

**Scope.** Documentation-and-test-only pass qualifying ordinary W&B
tracking (`src/baseline/wandb_tracking.py`, `src/baseline/pilot_tracking.py`)
before any live use on the next real structural candidate (`raw_seedA`),
per the roadmap set in the entry below (Part L.4). No training, no
evaluation, no Moriah/h2o access, no Slurm submission, no online W&B, no
sweep, no `raw_seedA` launch, and no repository staging/commit occurred.

**Two known gaps confirmed and fixed.** (1) Failure isolation after
`wandb.init` — every backend call (metric logging, checkpoint-reference
logging, finish) is now wrapped in a guard (`_guard_backend_call`) that
catches any backend exception, warns once per distinct failing operation,
and records `degraded`/`degraded_operations` on the `TrackingRun`, so a
tracking failure can never stop training, evaluation, checkpoint
selection, or early stopping. (2) Stable W&B run identity across bounded
Slurm continuations — `derive_pilot_wandb_run_id`/
`resolve_pilot_wandb_run_id` compute a deterministic id from
`(pilot_policy_name, run_id)` alone (correct on the very first call, before
any NH run directory exists), passed to `wandb.init(id=..., resume=
"allow")`; a small persisted record in the NH run directory cross-checks
this on later continuations and raises a `TrackingError` on contradiction
rather than silently merging two candidates' run histories.

**Metadata contract extended.** `build_pilot_run_identity` now also
carries `max_updates_per_epoch: None` (honest null, not an implemented
feature), `baseline_policy_sha256`, `splits_dir`, and `wandb_run_id`; the
evidence bundle's `"wandb"` block now also carries `mode`, `wandb_run_id`,
`degraded`, and `degraded_operations`.

**Offline qualification.** Exercised entirely through pytest against an
in-process fake `wandb` module (`sys.modules` monkeypatching) — never the
real `wandb` package (confirmed not installed in this environment), never
network access, nothing written outside `tmp_path`. Covers 15 numbered
scenarios (policy parsing; real init; config/hyperparameter logging;
epoch/resource metrics; screening+early-stopping logging; checkpoint-
reference logging; clean finish; continuation/same-run-id reuse;
replay-guard idempotency under simulated tracking failure; simulated log
failure; simulated finish failure; disabled-mode never imports `wandb`;
absent-package handling at both the wrapper and pilot layers; credential-
key rejection; disallowed sealed-scope-metric-key rejection) via a new
`tests/test_wandb_offline_qualification.py`, plus deeper integration
coverage added to `tests/test_wandb_tracking.py`,
`tests/test_pilot_tracking.py`, and `tests/test_pilot_orchestration.py`.
Combined four-file suite: 102 passed, 0 failed.

**Documentation.** New `docs/stage1_wandb_user_guide.md` — a concise,
Flash-NH-specific guide to reading W&B tracking once enabled (project/run/
candidate concepts, where provenance appears, comparing candidates,
reading curves, what a sweep is, run-state semantics, what to check before
approving a campaign, what W&B does and does not control, offline vs.
online mode, Slurm-continuation behavior, recognizing degraded tracking,
and how a future backfilled run would be labeled). It does not claim any
live online tracking run or sweep has occurred, because none has.
`docs/stage1_validation_optimization_foundation.md` Part L.4 and
`docs/stage1_lead06_pilot_v001.md`'s W&B section were updated to record
this qualification status.

**Status after this entry.** W&B adoption sequencing stage (1) ordinary
qualification is complete, exercised entirely against a fake `wandb`
module (see "Offline qualification" above) — despite this entry's original
title, that is a fake-backend contract test, not a real-package offline-mode
test; stage (2) real-package offline-mode testing was **not yet done** as
of this entry and is corrected by the 2026-08-02 "real-package offline
qualification" entry below. Stage (3) controlled live tracking on one
structural candidate and stage (4) sweeps remain not started. The
wrapper's shipped default is unchanged — `enabled: false` / `mode:
disabled`. `raw_seedA` remains the next scientific candidate to launch;
this entry does not authorize or perform that launch.

## 2026-08-02 — Stage 1 — W&B real-package offline qualification (Path A) + `tracking_generation` identity fix (documentation + tests + local no-network smoke only)

**Scope.** Commit-readiness review of the entry above found its "offline
qualification" claim rested entirely on an in-process fake `wandb` module,
which proves the wrapper's contract but not real W&B offline I/O,
persistence, or continuation semantics. This entry corrects that: real
package **wandb 0.28.1** was installed in an isolated `.venv` (never the
scientific NeuralHydrology environment) and exercised offline, no API key,
no network, no NH training, then uninstalled again afterward. No
`raw_seedA` launch, no Moriah/h2o access, no Slurm submission, no online
W&B, no sweep, no repository staging/commit occurred.

**Real-package smoke.** `scripts/wandb_real_offline_qualification_smoke.py`
drives this repo's actual tracking code (never a reimplementation) as two
genuinely separate OS processes reusing one stable run id, standing in for
two bounded Slurm continuations. Confirmed: real `wandb.init(mode=
"offline", id=..., resume="allow")`; config/hyperparameter and scientific-
metric logging; a checkpoint-reference record (path/checksum/size only,
never checkpoint bytes); clean finish; degradation against a real backend
exception (`wandb.errors.UsageError` on logging to a finished run — caught,
recorded `degraded`, never propagated); no network attempt. Qualification
record: `reports/wandb_real_offline_qualification_v001/qualification_record.json`
(untracked, per repo convention).

**One assumption corrected by real evidence.** Offline `resume="allow"`
does **not** make a second invocation locally continue the first's run
directory — wandb prints `` `resume` will be ignored since W&B syncing is
set to `offline`. Starting a new run with run id <id>. `` and each
invocation gets its own fresh timestamped local directory. Reconciling
same-id invocations into one logical run is server-side, at `wandb sync`
time, matched by run id + project — never a local merge. No code change
was required (the wrapper only ever passed `id=`/`resume=` through
unmodified); `docs/stage1_wandb_user_guide.md` §12 and
`docs/stage1_validation_optimization_foundation.md` Part L.4 were both
corrected to state this rather than the previously-assumed local-resume
behavior.

**Non-blocking caveat found.** An artificially long run id in an early
smoke trial silently truncated wandb-core's binary transaction-log path
past Windows' 260-char `MAX_PATH`, with no error or warning anywhere. Real
production ids (e.g. `flashnh-stage1_lead06_pilot_v001-raw_seedA-g1`, ~46
chars) are far short of this threshold — documented as a caveat, not fixed
in code.

**`tracking_generation` identity fix.** The same review found a genuine,
if narrow, identity-collision gap: NH run directories are
timestamped/prefix-matched rather than one fixed path per `run_id`, so a
deliberate operator restart-from-scratch under the same `run_id` was
indistinguishable at call time from a genuine first attempt. Fixed with
the smallest durable resolution: an explicit, manually-set
`tracking_generation` parameter (default `"g1"`, left at default for every
ordinary continuation) threaded through
`derive_pilot_wandb_run_id`/`resolve_pilot_wandb_run_id`/
`build_pilot_run_identity`/`init_pilot_tracking_run`, included in the
persisted-record contradiction check. `src/baseline/pilot_tracking.py`;
4 new tests in `tests/test_pilot_tracking.py`.

**Tests.** `tests/test_wandb_tracking.py` + `tests/test_pilot_tracking.py`
+ `tests/test_pilot_evidence_bundle.py` + `tests/test_wandb_offline_qualification.py`:
140 passed. `tests/test_pilot_orchestration.py`: 46 passed. No production
code changed other than `src/baseline/pilot_tracking.py`'s
`tracking_generation` threading.

**Status after this entry.** Stage (2) real-package offline-mode testing
is now genuinely complete, within the scope stated above (single machine,
Windows, short local runs, no GPU/NH training, no real multi-node Slurm
continuation). Stage (3) online tracking and stage (4) sweeps remain not
started/not qualified. The wrapper's shipped default is unchanged —
`enabled: false` / `mode: disabled`. `raw_seedA` remains the next
scientific candidate to launch; this entry does not authorize or perform
that launch, and does not itself decide to enable tracking for it.

## 2026-08-02 — Stage 1 lead-6 pilot — `emb128x64_seedA` real 24-basin hydrograph-atlas evaluation + rendering (jobs 45729427, 45729449): visual review adopted

**Scope.** Real Moriah execution (not documentation-only), following directly
from the roadmap entry below. Built and evaluated a disposable,
evaluation-only derivative of the completed `emb128x64_seedA` run's frozen
epoch-6 checkpoint (same weights, same fitted scaler, same config) against
the fixed 24-basin hydrograph atlas for the validation period only (job
`45729427`, PASS — build + config-diff + evaluate + integrity checks all
exit 0), then rendered the full 24-basin atlas plus a deterministic 8-basin
compact panel from the derivative's own results pickle, reusing the existing
rendering tooling unchanged (job `45729449`, PASS). No training, no scaler
refit, no sealed-set access (temporal-test, spatial-holdout, California), no
`raw_seedA` launch, no W&B activity, and no repository commit occurred. The
original run directory, checkpoint (`model_epoch006.pt`), scaler
(`train_data_scaler.yml`), config (`config.yml`), and ~400-basin screening
validation results pickle are verified byte-identical before and after
(sha256, pre/post). This derivative is diagnostic/visualization-only and is
not authoritative for checkpoint, architecture, or hyperparameter selection;
it does not replace or resample the provisional ~400-basin screening result.
This entry also records two focused safety-hardening fixes applied to the
shared evaluation-only-derivative machinery while reviewing this operation
for commit-readiness (an out-run-dir/development-run-dir path-collision
guard, and a training-entrypoint guard against the `EVALUATION_ONLY_DO_NOT_TRAIN.txt`
marker) — see `docs/stage1_validation_optimization_foundation.md` Part L.3c
for full detail.

**Evidence.** 24 individual atlas panels, one deterministic 8-basin compact
panel, per-basin metrics (`per_basin_metrics.csv`), 96 event windows
(`event_window_table.csv`), rendering manifest/summary, all reusing the
existing, unmodified raw-space conversion and metric code
(`src/baseline/nh_raw_space_evaluation.py` / `nh_seed_evaluation.py`).
Event-window selection is observed-discharge-only (unchanged from the
existing rendering tooling). Full technical/operational detail and
checksums: `docs/stage1_validation_optimization_foundation.md` Part L.3c;
full evidence write-up (untracked): `reports/stage1_validation_optimization_foundation_v001/part_l_atlas24_eval_emb128x64_seedA_v001/`.

**Adopted scientific interpretation (visual diagnostic observation, not a
formal proof; not every individual timing relationship was manually
validated).** The 24-basin atlas and compact panel show genuine hydrologic
signal — many predicted events occur in approximately the correct temporal
neighborhood of the corresponding observed event, with no obvious universal
six-hour displacement and no evidence of a global raw-space conversion
failure. Performance nonetheless remains weak and hydrologically
inconsistent: large observed peaks are commonly attenuated; some basins show
false or exaggerated predicted peaks; recession and baseflow behavior are
often poor; bias varies strongly by basin. The 24-basin atlas's aggregate
median validation-period NSE (≈0.14) is a deliberately stratified diagnostic
sample, not a representative substitute for the provisional ~400-basin
screening metric, and **must not** be presented as one. This result
supports continuing structural optimization; it does **not** establish
model adequacy, architecture superiority, full development-validation
performance, or final Stage 1 readiness, and it does not change the
selected epoch-6 checkpoint or any other model-selection decision.

**Decisions carried forward, unchanged by this entry.** `raw_seedA` remains
the preferred next Stage A structural candidate (Part L.2). W&B offline-mode
qualification remains the immediate next operational preparation before
that launch, per the existing W&B adoption sequencing (Part L.4).

**Not done by this entry.** No training, no test-set/spatial-holdout access,
no W&B operation, no `raw_seedA` launch, and no repository staging or commit
occurred.

## 2026-08-02 — Stage 1 lead-6 pilot — post-`emb128x64_seedA` roadmap: Stage A/Stage B framing, hydrograph timing, W&B sequencing, multi-fidelity direction (documentation only)

**Scope.** Documentation-only roadmap patch, written after the local,
read-only Stage 1 inspection/planning pass over the completed
`emb128x64_seedA` candidate (commit
`74ca95dbea9425c7f76a7263c97f14c4898e3f94`). No code, tests, configs,
Slurm scripts, checkpoints, manifests, or state files changed. No
Moriah/h2o access, no training, no evaluation, no hydrograph generation, no
W&B contact, no capped-update implementation, and no config generation
occurred in this task. This entry records only workflow-direction and
documentation decisions; it introduces no new binding numerical values
anywhere in the repository.

**Completed facts restated (unchanged, not reopened).** `emb128x64_seedA`
is complete: epoch 6 median raw-space screening NSE `0.20454161610527344`
(best), epoch 9 `0.18124855313577198`, epoch 12 `0.1993193615763258`,
epoch 15 `0.17125263282608943`; stopped at epoch 15
(`patience_exhausted`); epoch 6 is the selected checkpoint for this one
candidate configuration only. Sealed temporal-test and spatial-holdout
populations were not accessed. The continuation-repair/adoption history
closed by the 2026-07-30 entries below is not reopened by this entry.

**Adopted workflow direction (binding; full framing and rationale in
`docs/stage1_validation_optimization_foundation.md` Part L).**
- Stage A (this six-run structural pilot: raw-vs-learned-embedding static
  pathway, approximate embedding shape, limited two-seed robustness) and
  Stage B (proper HPO, deferred) are distinct phases; every other
  hyperparameter stays frozen across all six Stage A runs, and Stage A must
  not be described as a hyperparameter sweep (Part L.1).
- Preferred next Stage A candidate: `raw_seedA` (clean same-seed contrast
  against `emb128x64_seedA`) — a preference, not a launch authorization
  (Part L.2).
- The remaining four runs (`emb128x64_seedB`, `emb64_seedA`,
  `emb128_seedA`, `raw_seedB`) are reviewed between candidates, not
  committed to automatic or parallel launch; parallel execution remains an
  available but non-preferred option (Part L.2).
- Hydrographs (compact ~6-8-basin panel + existing 24-basin atlas) move
  earlier as an early diagnostic, not a mandatory gate after every routine
  candidate; none generated yet, and the compact-panel code does not exist
  yet (Part L.3).
- W&B adoption order: tracking qualification → offline-mode test →
  controlled live tracking → sweeps only after Stage B is frozen.
  Repository code remains authoritative over basin membership, sealed-set
  protection, metrics, early stopping, checkpoint provenance, and package
  identity; W&B is never the scientific source of truth. Not yet qualified
  or enabled; a project-specific W&B learning guide is still a required,
  unwritten artifact (Part L.4).
- Preferred first multi-fidelity mechanism for Stage B: NeuralHydrology's
  `max_updates_per_epoch`, in preference to a reduced training-basin
  subset — a direction, not an implementation; no config in this
  repository sets it (Part L.5).

**Provisional numerical ranges (explicitly not binding; full caveat in
Part L.5).** Low fidelity ≈10-15% of one confirmed full uncapped epoch's
optimizer-update count, medium ≈25-50%, full uncapped (unchanged) — starting
points for later calibration, not approved integer update caps. The real
full-epoch update count is unresolved against the real Moriah
NeuralHydrology 1.13 environment; the only local inspection done was a
rough, non-authoritative one against a differently-versioned, vendored NH
1.12 copy.

**Open technical questions (explicitly unresolved, require calibration
before Stage B screening can run; full list in Part L.6).** Epoch- vs.
cumulative-update-based screening/patience for capped trials; the patience
unit; fair cross-fidelity budget comparison; promotion thresholds;
continuation-from-checkpoint vs. restart-from-seed for promoted finalists;
learning-rate scheduling implications; and reliable cumulative-update
provenance across a resumed run (NeuralHydrology's own resumed-logger
count is not adopted as authoritative for this purpose until its
capped-epoch behavior is verified against the real environment).

**Current provisional recommendation for the first capped-update campaign
(not an immutable scientific decision; full text in Part L.6).** Capped
fidelities for screening/ranking only; restart promoted finalists from
their original seed at full fidelity rather than continuing from a
lower-fidelity checkpoint. No implementation of this recommendation exists
yet.

**Documentation changes made by this entry.** A new roadmap addendum (Part
L) was added to `docs/stage1_validation_optimization_foundation.md`; a
current-status/next-step section was added to
`docs/stage1_lead06_pilot_v001.md`; the top-of-file status pointer in
`docs/FLASHNH_CURRENT_STATE.md` was updated and two stale "remains paused
after epoch 6" passages there (2026-07-30 and 2026-07-29 historical
entries) were marked superseded in place, pointing to the existing
2026-07-30 closure entry — their original text was not deleted or
rewritten. Two equivalent stale passages in this file (below, in the
2026-07-30 continuation-nesting entry and the 2026-07-29
evaluation-prerequisite entry) are marked superseded the same way in this
same edit. `docs/stage1_scientific_baseline_design.md` was not edited.

## 2026-07-30 — Stage 1 lead-6 pilot — `emb128x64_seedA` candidate complete: continuation adopted, epochs 12 and 15 screened (job 45722908)

**Scope.** Documentation-only closure of the continuation-repair/adoption
sequence recorded in the entries below. No code, tests, configs,
launchers, checkpoints, manifests, or state files changed in this task.

**Adoption.** The production `pilot_accepted_continuation.json` manifest
for `emb128x64_seedA` was authored with real SHA-256 hashes for the
epoch-12 and epoch-15 model+optimizer checkpoints (each filename-bound to
its own key epoch per the trust-binding correction — see the entry
below), and used successfully on Moriah in job `45722908` (partition
`catfish`, source commit `af8945d04451d7699ab54b13082eaf870f04f28e`,
elapsed `00:10:34`, Slurm state `COMPLETED`, exit code `0:0`). **No
training occurred.** The existing accepted checkpoints at epoch 12 and
epoch 15 were adopted and evaluated sequentially.

**Final screening history.** Epoch 3 (diagnostic only); epoch 6 (median
per-basin raw-space NSE `0.20454161610527344`, new best); epoch 9
(`0.18124855313577198`, no improvement); epoch 12 (`0.1993193615763258`,
no improvement under the minimum-improvement threshold); epoch 15
(`0.17125263282608943`, no improvement).

**Final early-stopping state.** Best epoch `6`; best metric
`0.20454161610527344`; `events_since_best_improvement = 3`; `stopped =
true`; stop reason `patience_exhausted`; stop epoch `15`.

**Final orchestration state.** `logged_screening_epochs = [3, 6, 9, 12,
15]`; highest physical checkpoint epoch 15; highest screened epoch 15; no
overshoot epochs remain unresolved; no further screening epoch is
intended for this run. No further training is authorized or required for
`emb128x64_seedA`.

**Epoch 6 is the selected checkpoint for this one candidate configuration
only.** It is not the final Stage 1 production model — that
determination requires comparing results across all six run
specifications in the wider optimization campaign.

**Sealed populations untouched.** Screening used only the
development/screening-subset population, exactly as in every prior
screening event for this pilot. No temporal-test or spatial-holdout data
was accessed.

**Closure.** This closes the continuation-repair/adoption sequence:
provenance review of the real epoch 7-15 checkpoints, the explicit
run-specific adoption manifest, the manifest's trust-binding correction,
and now real Moriah adoption and screening — all without ever retraining
past the original, uninterrupted epoch 6→15 continuation. The next phase
is the wider optimization campaign: the other five run specifications,
screened and stopped under this same frozen protocol.

## 2026-07-30 — Stage 1 lead-6 pilot — `emb128x64_seedA` epoch 6→15 continuation: provenance review and explicit adoption mechanism

**Scope.** Two-part decision. Part 1 (inspection-only, no code changes): whether
the real `emb128x64_seedA` checkpoints epoch 7-15 — produced by the additive-
epoch overshoot bug during job `45705457`'s continuation (see the two entries
below) — form one valid, uninterrupted, configuration-consistent continuation
from the trusted epoch-6 checkpoint. Part 2 (implementation): a narrow,
run-specific mechanism to explicitly adopt that trajectory, gated by strict
epoch-12-before-epoch-15 sequencing. Neither part reopened checkpoint-discovery,
continuation, or early-stopping design, or built a general checkpoint-
governance framework.

**Provenance verdict (Part 1).** Direct inspection of
`flashnh_emb128x64_seedA_continuation_evidence_2026-07-29.txt` (job 45705457's
full `output.log` tail, git/Slurm identity, and both persisted state files)
confirms a single, unbroken `Continue training from epoch 6` invocation
producing epochs 7 through 15 with no intervening crash, config change, or
process restart, at the frozen `stage1_lead06_pilot_v001` config (source
commit `eefd9aa`). Verdict: **conditionally safe to adopt**, subject to the
sequencing constraint below — this is a provenance judgment about one existing
physical artifact, not a re-endorsement of the additive-epoch bug itself
(already fixed; see the continuation-nesting entry below).

**Adoption mechanism (Part 2).** Implemented in
`src/baseline/pilot_orchestration.py`: a new, strictly opt-in, per-run JSON
manifest, `pilot_accepted_continuation.json`, read only from the base NH run
directory (never committed, never a general CLI override — see
`docs/stage1_lead06_pilot_v001.md` for the full contract). Each entry pins one
epoch's model **and** optimizer checkpoint by relative path and SHA-256; both
hashes are verified against the real files at the moment that epoch is
consulted, and any mismatch, wrong `run_id`, or out-of-directory path raises
loudly. The manifest may list both epoch 12 and epoch 15, but
`_advance_chunk_via_continuation` only ever consults the entry for the exact
`chunk_target_epoch` a given chunk call is already resolving — epoch 15's
entry is never looked at while epoch 12 is still due, and if early stopping
fires at epoch 12, epoch 15 stays physically present but is never consulted
again. This falls out of the existing per-chunk loop structure in
`run_pilot()` (which already breaks out once a chunk reports `stopped`)
without any new dedicated sequencing code. 10 new focused tests added to
`tests/test_pilot_orchestration.py`; only `pytest tests/test_pilot_orchestration.py -q`
was run (44 passed), per this task's scope.

**Real hashes not yet available (superseded).** No Moriah access was
permitted in this task, and no SHA-256 checksums for the real
epoch-12/epoch-15 checkpoints exist anywhere in the local repository or
evidence file (which records only file sizes/timestamps). The production
`pilot_accepted_continuation.json` for `emb128x64_seedA` therefore has
**not** been authored yet — this decision records the mechanism and the
provenance verdict, not a completed adoption. Authoring it requires one
lightweight Moriah-side step: compute
`sha256sum model_epoch012.pt optimizer_state_epoch012.pt model_epoch015.pt
optimizer_state_epoch015.pt` inside
`continue_training_from_epoch006/`, and write the manifest (schema in
`docs/stage1_lead06_pilot_v001.md`) into the base run directory before the
next screening run. **This was subsequently completed — see the closure
entry above (job `45722908`).**

**Generated, not committed.** The manifest lives alongside
`pilot_early_stopping_state.json`/`pilot_orchestration_state.json` — both of
which are documented, run-directory-local, machine-specific artifacts that
are never committed to git. The manifest follows the same convention (it
would otherwise need machine-specific absolute paths or a path meaningless
outside one specific run directory). The scientific decision itself (this
entry) is the committed, reviewable record; the manifest is the mechanical,
regenerable trigger.

**Status (superseded).** No Moriah adoption or screening run using this
mechanism has occurred yet. `emb128x64_seedA` remains paused after epoch 9
(the last trusted, screened checkpoint) exactly as before this task. **See
the closure entry above: job `45722908` completed the adoption and
screening, and `emb128x64_seedA` is now complete.**

## 2026-07-30 — Stage 1 lead-6 pilot — real Moriah verification (job 45718742): launcher classification fix confirmed, rerun-idempotency defect found and fixed

**Scope.** Local-only correction to `src/baseline/pilot_orchestration.py`
(commit `7c6b02a`'s companion fix), discovered by a real Moriah verification
job. No checkpoint-discovery, continuation, evaluation, early-stopping,
launcher-classification, or scientific-policy design was reopened.

**What happened.** Slurm job `45718742` (partition `catfish`, source commit
`7c6b02a599b885682a97081a3f166d97097bd4ec`, elapsed `00:03:17`, no stderr)
confirmed the previous launcher-status fix works: the launcher correctly
classified the final on-disk state as `BLOCKED_MANUAL_REVIEW_REQUIRED`
(`pilot_final_status: blocked_continuation_overshoot_conflict`,
`safe_to_continue_automatically: false`, overshoot epochs 10-15, exit code
1). **No training occurred and scientific state was not modified.** But
before reaching that clean overshoot block, the Python pilot process
crashed with `PilotEarlyStoppingError: epoch 6 is not after the last
recorded epoch 9 -- out of order`, raised from `run_pilot() ->
run_pilot_chunk() -> record_screening_event(epoch=6)`.

**Root cause.** `run_pilot()` always restarts its chunk walk from
`target=6` on every call (`chunk_epoch_targets`), relying on each chunk's
own idempotency checks (existing checkpoint -> no retrain; existing
validation pickle -> no re-evaluation) to make a rerun a no-op. The
screening loop inside `run_pilot_chunk()` had no equivalent check: it
re-fed every cadence epoch in the chunk's range through
`record_screening_event()` regardless of whether
`pilot_orchestration_state.json`'s `logged_screening_epochs` already
recorded it. `record_official_validation_event`'s own idempotent-replay
only covers replaying the exact LAST recorded history entry, not an
earlier one a later chunk's screening has since superseded -- so once the
persisted early-stopping history's last entry was epoch 9, replaying
epoch 6 (already screened and logged) raised "out of order" instead of
being recognized as already-done.

**Fix.** In `run_pilot_chunk()`'s screening loop, an epoch already present
in `logged_screening_epochs` is now skipped outright (no re-evaluation,
no re-record) rather than always re-processed. A light consistency check
(not broad reconciliation) still guards against silently skipping
genuinely inconsistent state: a stopping-eligible epoch marked logged
must actually be present in the reloaded early-stopping history, or a
`PilotOrchestrationError` is raised. No change to checkpoint discovery,
continuation, evaluation math, early-stopping policy, or launcher
classification.

**Verification.** New end-to-end test in `tests/test_pilot_orchestration.py`,
`test_run_pilot_end_to_end_rerun_of_fully_screened_earlier_chunks_is_idempotent`,
reproduces job 45718742's exact shape (checkpoints 1-6 flat, 7-15 in
`continue_training_from_epoch006/`, `pilot_orchestration_state.json`
already listing `logged_screening_epochs: [3, 6, 9]`, early-stopping
history already ending at epoch 9 with `stopped: false`). Confirmed:
first verified to fail with the exact real-job error before the fix, then
passes after it; no train/evaluate callback invoked; both persisted state
files byte-identical before and after; `run_pilot()` proceeds straight to
`final_status: blocked_continuation_overshoot_conflict` with
`highest_screened_epoch=9`, `next_intended_screening_epoch=12`,
`overshoot_epochs=[10, 11, 12, 13, 14, 15]`,
`safe_to_continue_automatically=False`. Ran only
`pytest tests/test_pilot_orchestration.py` -- 34 passed (was 33 before this
correction's 1 new test). Full repository suite not run (binding resource
constraint for this narrow correction).

**No further Moriah run should occur until this narrow local
rerun-idempotency fix is committed.** A resubmission before that would
repeat the same crash the next time this pilot is rerun after a chunk
sequence has already been screened past its earliest chunks.

## 2026-07-30 — Stage 1 lead-6 pilot — real Moriah recovery (job 45718473): scientific recovery correct, launcher status-propagation defect found and fixed

**Scope.** Local-only correction to the two files that surface
`run_pilot()`'s result — `scripts/run_stage1_lead06_pilot.py` (CLI exit
code) and `scripts/run_stage1_lead06_pilot_moriah.sbatch` (status-fallback
classification). No change to `src/baseline/pilot_orchestration.py`: direct
code reading plus a new end-to-end test confirmed `run_pilot()` already
propagates a blocked chunk's `final_status`/`blocked_reason` correctly
through its own return value. Not a scientific-baseline change.

**What happened on Moriah.** Recovery job `45718473` (partition `catfish`,
one L4 GPU, elapsed 00:08:12, Slurm `COMPLETED`, exit `0:0`) ran the
continuation-nesting/additive-epoch fix from the entry below against the
real `emb128x64_seedA` artifact. The scientific recovery was correct: no
training occurred; the existing
`continue_training_from_epoch006/model_epoch009.pt` checkpoint was reused;
epoch 9 was screened and logged exactly once (median per-basin raw-space
NSE `0.18124855313577198`); epoch 6 remains best
(`0.20454161610527344`); early-stopping history contains eligible epochs 6
and 9 with `events_since_best_improvement: 1`, `stopped: false`; overshoot
checkpoints 10-15 remain preserved and scientifically unused. However the
launcher reported an internally inconsistent result: `status: COMPLETED`,
`pilot_exit_code: 0`, `pilot_final_status: null`, `blocked_reason: null`,
alongside a correctly computed `safe_to_continue_automatically: false` and
`overshoot_epochs: [10, 11, 12, 13, 14, 15]`.

**Root cause.** The pilot CLI's primary stdout JSON
(`pilot_stdout.json.log`) was unavailable when the launcher read it after
the job finished, so the launcher's own documented fallback path (computing
status fields directly from on-disk state via `compute_pilot_status_fields`)
engaged. That fallback correctly recomputes `overshoot_epochs` and
`safe_to_continue_automatically` from disk — which is exactly why those two
fields were populated correctly in the reported result — but it never
derived `pilot_final_status`/`blocked_reason`, leaving both `None`. The
launcher's classification block only branched on `pilot_final_status`
(`if pilot_final_status == 'blocked_continuation_overshoot_conflict':
BLOCKED_MANUAL_REVIEW_REQUIRED elif pilot_status == 0: COMPLETED`), so a
run the fallback had already determined was unsafe to continue
automatically fell through to `COMPLETED` anyway. The blocked
`run_pilot_chunk()` result was never lost inside `run_pilot()` itself — it
was lost only in the launcher's fallback-status derivation, one step removed
from where the return dict is actually built and printed.

**Fix.** Two narrow, additive changes, no checkpoint/overshoot/training
logic touched:
1. `scripts/run_stage1_lead06_pilot_moriah.sbatch`: after the existing
   on-disk fallback populates `overshoot_epochs`/`safe_to_continue_automatically`,
   a new check derives `pilot_final_status = 'blocked_continuation_overshoot_conflict'`
   and a non-null `blocked_reason` whenever `safe_to_continue_automatically
   is False` with a non-empty `overshoot_epochs` — reusing the exact status
   string `pilot_orchestration.run_pilot()` already uses for this condition
   (the "already-established convention"), not inventing a new one. Verified
   by extracting the launcher's status-classification `python -c` block and
   executing it standalone (no Slurm) against both job 45718473's exact
   on-disk shape (now classifies `BLOCKED_MANUAL_REVIEW_REQUIRED`) and an
   ordinary completed/stopped run (still classifies `COMPLETED`,
   unaffected).
2. `scripts/run_stage1_lead06_pilot.py`: now exits `1` — the launcher's own
   existing "needs a human, do not resume automatically" convention (shared
   with `FAILED_NO_CHECKPOINT`) — when `result["final_status"] ==
   "blocked_continuation_overshoot_conflict"`, instead of always exiting 0
   regardless of `final_status`. Defense-in-depth only: the launcher's
   primary classification already reads `pilot_final_status` from the JSON
   before consulting the exit code, so this does not by itself change the
   primary (non-fallback) classification path, but makes the CLI's own exit
   code meaningful for any caller (direct invocation, other tooling) that
   relies on it.

**Verification.** New end-to-end test in `tests/test_pilot_orchestration.py`,
`test_run_pilot_end_to_end_propagates_blocked_continuation_overshoot_conflict`,
reproduces job 45718473's exact on-disk shape (checkpoints 1-6 flat, 7-15 in
`continue_training_from_epoch006/`) and calls `run_pilot()` end-to-end
(not `run_pilot_chunk()` directly, unlike the existing coverage below),
confirming `final_status`/`blocked_reason`/`overshoot_epochs`/
`safe_to_continue_automatically` are all correctly non-null/populated at
the top-level return — proving the Python-level propagation was already
correct before this fix. Two new tests in
`tests/test_pilot_sbatch_launcher.py` behaviorally exercise the launcher's
status-classification snippet (extracted and run standalone, never via
Slurm/sbatch) for the blocked-fallback case and the ordinary-completed
regression case. Ran only the two directly affected focused test files:
`pytest tests/test_pilot_orchestration.py tests/test_pilot_sbatch_launcher.py`
— 52 passed (was 49 before this correction's 3 new tests: 32+1=33 in
`test_pilot_orchestration.py`, 17+2=19 in `test_pilot_sbatch_launcher.py`,
i.e. 49 = 32 + 17 before, 52 = 33 + 19 after).
Full repository suite not run (binding resource constraint for this narrow
correction).

**No further Moriah job should run until this local status-propagation fix
is committed.** A resubmission before that would repeat the same misleading
`COMPLETED` report the next time a chunk is correctly blocked.

## 2026-07-30 — Stage 1 lead-6 pilot — second qualification-run correction (continuation-nesting/additive-epoch semantics)

**Scope.** Local-only correction to `pilot_orchestration.py`, discovered by
resuming the pilot's Moriah workflow-qualification run (`emb128x64_seedA`,
Slurm job 45705457) after the 2026-07-29 evaluation-prerequisite
correction below. Not a scientific-baseline change: no hyperparameter,
split, screening-membership, or early-stopping policy value changed.

**What happened on Moriah.** The resumed job, intended to continue training
from epoch 6 to the epoch 9 chunk boundary, instead produced
`base_run/continue_training_from_epoch006/model_epoch007.pt` through
`model_epoch015.pt` with no valid epoch-9 screening result.

**Root cause.** Two compounding gaps. First, NeuralHydrology's `continue_run`
sets `is_continue_training=True` unconditionally on every call, so
`BaseTrainer._create_folder_structure` always nests output into a new
`continue_training_from_epoch{start:03d}/` subdirectory (and raises if that
directory already exists) — this nesting is not optional or an artifact of
this pilot's own config. Second, and the actual bug: the original
chunk-continuation code wrote the overlay's `epochs:` key as an absolute
target epoch rather than additive relative to the checkpoint being resumed
from. Told `epochs: 9` while resuming from checkpoint 6, NH correctly (by
its own additive semantics) trained 9 *more* epochs past 6, i.e. through 15
— an entirely correct NH response to an incorrectly-computed instruction.

**Decision — separate current/additional/logical-target epoch into three
non-overloaded `TrainChunkRequest` fields, and never trust a checkpoint's
epoch number alone.** `current_epoch` (resumed-from checkpoint),
`additional_epochs` (this chunk's additive NH `epochs:` value), and
`logical_target_epoch` (`current_epoch + additional_epochs`, used only for
the pilot's own logical scheduling, never written to the overlay). A new
`discover_physical_checkpoints()` recursively inventories every checkpoint
across the base run directory and arbitrarily-nested continuation
directories, raising `PilotOrchestrationError`
("ambiguous physical checkpoint inventory") on any duplicate epoch claim
and ignoring malformed filenames/directory names rather than guessing.
`resolve_trusted_chunk_checkpoint()` trusts a checkpoint only when its
owning physical directory exactly matches the continuation directory NH
would create for this pilot's own exact `(previous_target_epoch, epoch)`
pair; `untrusted_overshoot_epochs()` flags every other checkpoint that
merely exists at the right epoch number under different, unverified
circumstances (e.g. the real epoch 10-15 overshoot). Rejected alternative:
trusting any checkpoint found at the expected epoch number regardless of
which physical directory produced it — rejected because that is exactly
the assumption that let the additive-epoch bug silently overshoot in the
first place; distrust-by-default was chosen instead.

**Decision — never guess when it isn't safe to proceed automatically.**
The shared `_advance_chunk_via_continuation()` helper: resumes from a
trusted checkpoint idempotently if one exists; else blocks (does not
retrain) with a "manual review... required" reason if untrusted checkpoints
already occupy the target epoch range; else blocks with an "already
exists" reason if NH's target continuation directory exists but is
empty/incomplete (since `continue_run` would otherwise crash inside real
NH trying to recreate it). `compute_pilot_status_fields()` now reports four
distinct, never-conflated fields — `highest_physical_checkpoint_epoch`,
`highest_screened_epoch`, `next_intended_screening_epoch`,
`overshoot_epochs`, plus `safe_to_continue_automatically` — consumed
identically by the Slurm launcher and the evidence bundle rather than each
re-deriving its own notion of "current epoch".

**Verification.** `tests/test_pilot_orchestration.py`'s fake training
callback was rewritten to reproduce NH's real nested continuation-directory
layout (it previously wrote all checkpoints flat, which is why this class
of bug was not caught by the prior correction's tests). An adversarial
self-review noted that `default_train_chunk` itself — the exact function
that writes the `pilot_epoch_overlay.yaml` NH reads, and therefore the
function directly responsible for both the additive-epoch and
continuation-nesting bugs — had zero direct test coverage, since every test
in this file injects a fake `train_chunk_fn` instead. Its overlay-dict
construction was extracted into a pure, NH/torch-free helper,
`_continuation_overlay(request) -> dict`, and given two direct unit tests
(explicit `continue_from_epoch` case; the `current_epoch=None`
degenerate-corner case with `continue_from_epoch` correctly omitted) — a
same-behavior refactor, not a logic change. Eight pilot test
files now carry 146 tests (was 125), all passing, including: additive- (not
absolute-) epoch computation verified across two successive chunk
transitions (6→9→12); checkpoint discovery across base+one and
doubly-nested continuation directories; a loud failure on a duplicate
physical epoch claim; malformed checkpoint names/directories ignored;
idempotent resume onto an already-trusted epoch-9 checkpoint; a blocked
status (with prior checkpoints/state left untouched, including across a
repeated call) for both the untrusted-overshoot-checkpoints case and the
empty-pre-existing-continuation-directory case; screening/tracking never
touching epochs 10-15 merely because they physically exist; an evaluator
failure leaving prior logical state completely unchanged; a checkpoint
reference logged at its resolved physical path; and — the direct
regression check — the exact real job-45705457 evidence shape (checkpoints
1-6 flat, 7-15 in one nested continuation directory, no valid epoch-9
result) reproduced end-to-end, confirming the corrected orchestration
trusts/screens exactly epoch 9 and a further chunk attempt blocks rather
than resuming from the wrong checkpoint. A Windows-only `short_tmp_path`
fixture was added to `tests/_pilot_support.py` because these now-
realistically-deep nested paths, combined with pytest's own long default
tmp-dir prefix, exceeded Windows' 260-character `MAX_PATH` in the local
test environment — a local-testing accommodation only; Linux (where real
Moriah/h2o runs happen) has no such limit. Full suite re-run: 1173 passed,
the same 6 pre-existing `neuralhydrology`/`torch` import-only collection
errors as before (expected in this local environment); 1 test
(`test_package_builder.py::test_evidence_promotion_failure_after_package_success_rolls_back_both`,
untouched by this work) failed only under full-suite load with a Windows
file-lock `PermissionError` during atomic promotion, confirmed to pass
cleanly in isolation — pre-existing flakiness, not a regression.

**Current status: epoch-9 recovery is safe; further training is not.**
`emb128x64_seedA` remains paused after epoch 6. **Status (superseded):** see
the 2026-07-30 closure entry above (job `45722908`) —
`emb128x64_seedA` is now complete, epoch 6→15 was adopted without
retraining, and early stopping fired at epoch 15.
`continue_training_from_epoch006/model_epoch009.pt` sits in exactly the
directory this pilot's own chunk sequence would produce, so it is trusted:
one controlled recovery invocation of the corrected orchestration reuses
that checkpoint, runs validation screening for epoch 9, and records the
event — with no retraining, and with no manual movement or deletion of any
checkpoint required first. What remains unsafe is continuing training past
epoch 9: epochs 10-15 already physically exist (the original bug's
accidental byproduct) and stay preserved, untouched, scientifically-unused
artifacts; `overshoot_epochs`/`safe_to_continue_automatically=False` block
any attempt at a further 9→12 chunk rather than retraining over or past
them, pending a later decision on how to handle that continuation. This
epoch-9 recovery has not been executed on Moriah — it is expected behavior
of the locally tested repair only; no resume has been submitted since this
correction. Full detail: `docs/stage1_lead06_pilot_v001.md`'s "Second
Moriah failure and continuation-nesting/epoch-semantics correction"
section.

**Residual risk flagged, not resolved (requires real Moriah/NH verification,
not actionable in this local session).** The module docstring's claim that
`continue_from_epoch` is a real, recognized NH `Config` property — one that
pins `continue_run`'s start epoch, overriding NH's own default of resuming
from the highest-numbered checkpoint physically present in `run_dir` — is
not independently corroborated anywhere in this decision log (checked by
grep across this file for `continue_from_epoch`, `_get_start_epoch_number`,
`_restore_training_state`, `resume_from_epoch`, `start_epoch_number`: no
matches), and `neuralhydrology` is not installed in this local environment,
so it cannot be checked against real NH source here. In the pilot's own
exercised code path this is very likely inert either way:
`_advance_chunk_via_continuation`'s pre-flight checks only ever allow a
`train_chunk_fn` call once `untrusted_overshoot_epochs` has confirmed no
checkpoint occupies `(resume_from_epoch, chunk_target_epoch]`, which by the
pilot's own linear chunk construction means `start_dir` should contain
checkpoints only up through `resume_from_epoch` — so NH's own
highest-checkpoint default should coincide with the explicit
`continue_from_epoch` value regardless of whether NH actually honors the
latter. The one not-fully-closed corner: `untrusted_overshoot_epochs` does
not check for a checkpoint epoch *above* `chunk_target_epoch` sitting flat
in `start_dir` itself (as opposed to inside a nested continuation
directory, which is the only layout ever observed in real evidence) — such
a stray file does not exist in the real job-45705457 evidence and would
require an unrelated anomaly (e.g. a prior `start_run` overrunning its
intended epoch count) to arise. Recommended resolution: confirm
`continue_from_epoch` against real NH 1.13 `Config`/`basetrainer.py` source
on h2o/Moriah before the next real qualification-run resume; no code change
is proposed here since the exercised path is safe regardless and the
corner case is speculative.

## 2026-07-29 — Stage 1 lead-6 pilot — qualification-run integration correction (explicit evaluation prerequisite)

**Scope.** Local-only correction to `pilot_orchestration.py`, discovered by
the pilot's first real Moriah workflow-qualification run (`emb128x64_seedA`,
Slurm job 45695059). Not a scientific-baseline change: no hyperparameter,
split, screening-membership, or early-stopping policy value changed.

**What happened on Moriah.** Training succeeded through epoch 6
(checkpoints + optimizer states 1-6 intact, peak RSS ~96.4GB). Orchestration
then raised `NHSeedEvaluationError: missing validation results pickle` at
`validation/model_epoch003/validation_results.p`. A separate evaluation-only
job (45698612) confirmed NH's `start_evaluation` can produce this pickle on
demand (epochs 3 and 6, 400 basins each, ~84.6MB each, 11:34 elapsed,
~1.96GB peak RSS on an L40S — a single data point, not a validated general
requirement).

**Decision — add an explicit evaluation-prerequisite step to orchestration,
rather than assuming NH's in-training `validate_every` cadence always
persists results.** `pilot_orchestration.py` gained
`ensure_validation_results(nh_run_dir, epoch, evaluate_checkpoint_fn=...)`,
called before every screening checkpoint's `evaluate_screening_checkpoint()`.
It checks the canonical result-pickle path
(`nh_seed_evaluation.period_results_path()`, extracted as the single helper
every caller must use — never independently reconstructed), reuses an
existing result unchanged, or explicitly invokes NH evaluation through a new
injectable `evaluate_checkpoint_fn` seam (production default
`default_evaluate_checkpoint`, mirroring `scripts/run_stage1_nh.py`'s own
`eval` subcommand rather than duplicating it), then fails loudly
(`PilotOrchestrationError`, no partial state persisted) if the pickle still
doesn't exist afterward. Rejected alternative: triggering evaluation inside
`pilot_screening_eval.py` itself — kept out of scope so that module remains
a pure metric reader, per its own docstring (corrected in this same change
to stop claiming evaluation is "never...independently triggered").

**Decision — resume must not retrain or re-evaluate what's already on
disk.** Verified directly against the real failure shape: a run with
checkpoints and saved result pickles through epoch 6 resumes training at
epoch 9 without retraining epochs 1-6 or re-invoking evaluation for epochs
whose pickle already exists.

**Verification.** `tests/test_pilot_orchestration.py`'s fake training
callback no longer also fabricates validation-result pickles (it now writes
checkpoint bytes only) so tests exercise the real missing-prerequisite path;
a new, separate fake evaluation callback was added. Eight pilot test files
now carried 124 tests (was 95; see the 2026-07-29 adversarial-review entry
below for a further correction bringing this to 125), all passing, including
six new scenarios:
missing-result triggers explicit evaluation; existing result is reused
without re-invoking the evaluator; resume from the exact real
qualification-run failure shape retrains/re-evaluates nothing already
present; a future screening checkpoint (epoch 9) triggers explicit
evaluation before screening; evaluator failure is safe (no false
screening/stopping event, checkpoints untouched); epoch-3 diagnostic-only
behavior and existing orchestration idempotency are both unaffected. Full
suite re-run: 1152 passed excluding 6 pre-existing
`neuralhydrology`/`torch` import-only collection errors (expected in this
local environment); 2 tests in `test_package_builder.py`/`test_package_audit.py`
(untouched by this work) failed only under full-suite load with a Windows
file-lock `PermissionError` during atomic promotion, confirmed to pass
cleanly in isolation both with and without this change (via `git stash`) —
pre-existing flakiness, not a regression.

**Current status: not complete.** `emb128x64_seedA` remains paused after
epoch 6. No resume has been submitted to Moriah. **Status (superseded):**
see the 2026-07-30 closure entry above (job `45722908`) —
`emb128x64_seedA` is now complete, epoch 6→15 was adopted without
retraining, and early stopping fired at epoch 15. Full detail:
`docs/stage1_lead06_pilot_v001.md`'s "Moriah workflow-qualification run and
orchestration correction" section.

## 2026-07-29 — Adversarial review of the evaluation-prerequisite correction

**Scope.** Review-only pass over the above correction, before commit. No
Moriah access, no scope broadening, no scientific-baseline change.

**Finding — repeated-call logging-handler leak (fixed).** NH's
`neuralhydrology.utils.logging_utils.setup_logging` unconditionally opens a
new `FileHandler`/`StreamHandler` on every call and attaches them via
`logging.basicConfig`, which is a documented no-op once the root logger
already has handlers. `default_evaluate_checkpoint` may be called once per
screening epoch within a single long-lived orchestration process (unlike
the single-shot `scripts/run_stage1_nh.py eval` CLI this pattern was copied
from), so every call after the first leaked an open, never-attached file
descriptor against the same `output.log`. No duplicate log output resulted
(the leaked handlers are never attached), but the descriptor leak itself
was real. Fix: a new `root_logger_has_file_handler()` guard in
`pilot_orchestration.py` checks the root logger for an already-attached
`FileHandler` on the same resolved path before calling `setup_logging`;
`default_evaluate_checkpoint` now skips the redundant call when one is
already present. One new stdlib-only test added
(`test_root_logger_has_file_handler_detects_only_a_matching_filehandler`),
bringing the pilot test-file total to 125 (was 124).

**Findings — no correction needed.** (1) Production evaluation callback:
directly confirmed against the vendored NH source (`tester.py`,
`evaluate.py`, `logging_utils.py`, `nh_run.py`, `config.py`) that dataset
registration happens before `get_tester()`/`get_dataset()` are ever reached,
the callback loads the frozen `run_dir/config.yml` and never calls
`Config.dump_config` (the only on-disk-config write path in NH, called only
from config-generation helpers and the training-time `Logger`, never from
the evaluation path), evaluates exactly the requested epoch and
`period="validation"`, and never touches the `test` period or a spatial
holdout (`Tester.evaluate()`'s only period-conditional branch is
validation-only basin subsampling; the period itself is fixed by
`EvaluationRequest.period`'s `"validation"` default, never overridden).
(2) Real resume mechanics: `continue_run`'s merge/`is_continue_training`
behavior and the epoch-overlay file confirm the intended epochs 7-9
continuation; this is code-inspection-confirmed and fake-trainer-test
approximated, but NH's real resume-epoch selection (reading its own latest
checkpoint) is not exercised by any local test and needs Moriah
verification. (3) Failure atomicity: `ensure_validation_results` checks
`.is_file()` (correctly excludes a bare directory); a zero-byte or corrupt
pickle is not specially detected there, but `load_period_results`'s
`pickle.load` call raises a standard, clear exception (`EOFError` for
zero-byte, `UnpicklingError`/similar for corrupt) before any screening or
early-stopping state is touched (`evaluate_screening_checkpoint` is called,
and can raise, strictly before `record_screening_event` in
`run_pilot_chunk`'s loop) — this already satisfies "reject clearly, not
treated as success" without a code change. (4) Canonical path helper:
`period_results_path()` matches NH's real `_get_weight_file`/`_save_results`
convention exactly; no circular import (`nh_seed_evaluation.py` does not
import from `pilot_orchestration.py`). (5) Tests: all six existing
evaluation-prerequisite/resume tests were re-traced against the actual test
file content; each checklist item is satisfied by an existing assertion.

**Verification.** `tests/test_pilot_orchestration.py` re-run in isolation:
16 passed. Full repository suite re-run after this review's change: 1155
passed, 0 failed, the same 6 pre-existing `neuralhydrology`/`torch`
import-only collection errors as before (expected in this local
environment). This is consistent with the prior correction's documented
1152-passed baseline (1152 + the 2 tests that were flaky under full-suite
load in that run, which did not fail this time + 1 new test added here =
1155) -- no regression attributable to this review's change; the Windows
file-lock flakiness noted in the prior entry simply did not reproduce on
this run, which is expected of a load-dependent race and is not evidence
it was fixed.

**Correction to a prior report.** The previous final report's git-status
description was imprecise: `git status --short` entries beginning with
` M` (space-then-M) denote **unstaged** modifications, not staged ones.
Nothing was staged or committed at any point in this work.

## 2026-07-27 — Stage 1 lead-6 optimization pilot — implementation decisions

**Scope.** Local implementation of the six-run lead-6 optimization pilot
agreed after the validation-and-optimization foundation phase. Full
documentation: `docs/stage1_lead06_pilot_v001.md`. **No Moriah connection,
no Slurm submission, no training, no full-population evaluation, no
temporal-test or spatial-holdout access occurred in this increment.**

**Decision 1 — pilot epoch sub-cap implemented as a layered override, not
an edit to the committed early-stopping policy.** The pilot needs a
36-epoch budget; `config/stage1_early_stopping_policy_v001.yaml` (unmodified,
still binding for future non-pilot runs) caps at 40.
`src/baseline/pilot_early_stopping.build_effective_policy()` loads the base
policy, validates none of its core fields (`metric_name`,
`higher_is_better`, `min_epoch_before_stop`, `min_delta`,
`patience_events`) have drifted from what the pilot expects, and layers
`max_epoch_budget = min(base, 36)` under a renamed `policy_name`. Rejected
alternative: forking a second early-stopping policy file, which would
duplicate mechanics already implemented and tested.

**Decision 2 — Seed A recovered read-only, not re-derived or reused
implicitly.** The historical full-population seed run never set `seed`
explicitly; NH auto-assigned and wrote it back to the frozen run's
`run_dir/config.yml`. That value (967139) was recovered by a single
lightweight `grep` on the Moriah login node against the already-frozen
config file — no compute, no Python import, no training triggered. Seed B
fixed at 1729 (confirmed `!= 967139`, so no collision-avoidance fallback
needed).

**Decision 3 — one shared, non-collected test-fixture helper module, a
narrow deviation from the repo's per-file test convention.** No
`tests/conftest.py` exists anywhere in this repo (confirmed by search); the
established convention is self-contained fixtures per test file. Eight new
pilot test files all needed the same full-union-package, perfect-NSE
validation-results, and screening-basin-file fixtures — duplicating that
setup eight times was judged worse than one small, clearly-scoped,
non-`test_`-prefixed helper (`tests/_pilot_support.py`, never collected by
pytest). Every test file still defines its own test logic locally; only
fixture *construction* is shared.

**Decision 4 — `run_pilot()`'s evidence bundle write is unconditionally
`force=True` internally, decoupled from the caller's `force` argument.**
Found and fixed during implementation: an earlier version of
`pilot_orchestration.run_pilot()` threaded a single `force` flag to both
"regenerate NH config on resume" and "overwrite the evidence bundle
directory," which meant a safe, idempotent resume call (`force=False`, the
correct default — nothing needs regenerating) would also fail to update
the evidence bundle, or an unsafe `force=True` resume would silently
redo config generation it shouldn't. The two concerns are now separate:
`force` (caller-supplied) gates only NH config regeneration; the internal
evidence-bundle write always uses `force=True`, since the bundle is a
derived, deterministic summary that must always reflect the latest known
state on every call. Verified end-to-end by
`tests/test_pilot_orchestration.py::test_run_pilot_resume_is_idempotent_and_does_not_retrain`
and directly by
`tests/test_pilot_evidence_bundle.py::test_write_pilot_evidence_bundle_force_allows_overwrite`.

**Decision 5 — no fundamental incompatibility found; no scope escalation.**
The task's instruction was to stop and report if a broad redesign were
required. No such incompatibility was found. The only issues encountered
were two ordinary test-authoring bugs in newly-written test code itself
(a dead, non-assertive test stub; a naive substring check that
false-flagged `--force` appearing inside an explanatory comment in the
sbatch script) — both fixed in place, neither indicating a defect in the
implementation modules under test.

**Verification.** Eight new focused test files, 95 tests, all passing.
Full pre-existing repository suite re-run: 1122 passed; 3 initial failures
in `tests/test_package_builder.py`/`tests/test_package_audit.py` (files not
touched by this work) traced to a Windows-specific `PermissionError` during
atomic package-directory promotion under load, confirmed to pass cleanly
in isolation — a pre-existing local-environment flake, not a regression; 6
pre-existing collection errors from `neuralhydrology`/`torch` imports,
expected in this local Windows environment (those tests require the
h2o/Moriah environment). Two item-10 checklist phrases ("silent
identity-fallback rejection", "unexpected-embedding rejection") were
confirmed already covered — the former by this pilot's own exact-shape
assertions per run_id (raw runs assert `embedding_hiddens is None`,
i.e. no `statics_embedding` key, matching the NH 1.13 identity-fallback
behavior the Part B static-pathway audit first identified), the latter by
`tests/test_nh_config_generation.py`'s existing structural-validation
tests for malformed `statics_embedding` specs — no new test was needed for
either.

**Not done in this entry.** No Moriah job submitted. No training. No full-
population evaluation. No temporal-test or spatial-holdout access. No
change to the certified Compact Scientific Package or canonical split
membership. No screening-subset regeneration. No hydrograph atlas. No
automated sweep. No EA-LSTM work. Nothing generated by this pilot
committed.

## 2026-07-24 Commit-readiness review of the full-population NH config-generation increment — two safeguard fixes

**Scope.** Focused adversarial-validation review (no package transfer, no Moriah/Slurm work, no
training, no sweep generation) of the full-population config-generation/structural-preflight
increment documented immediately below, checking the two-bundle design's holdout-safety, scaler
provenance, basin-membership equality, two-config consistency, and minimality properties.

**Findings and fixes.** Two real, minimal gaps were found and fixed, both in how the
`spatial_holdout` bundle is distinguished from a normal trainable experiment (NH 1.13's
`Config._check_cfg_keys` rejects any config.yaml key outside its own property list, so a
`population_role`-style marker cannot live inside `config.yaml` itself — confirmed by direct
`inspect.getsource` inspection of the installed NH 1.13 `Config` class):

1. `write_generated_config`'s default `experiment_name` was previously identical for the
   `development` and `spatial_holdout` bundles (both `stage1_compact_lead06_seq24_v001` unless a
   caller explicitly overrode it). Fixed: when `population_role == "spatial_holdout_test_only"` and
   no explicit `experiment_name` is given, a `_spatial_holdout_test_only_eval` suffix is appended.
   Confirmed non-breaking: no existing test asserted the old default value.
2. Added a sibling `TEST_ONLY_DO_NOT_TRAIN.txt` file, written by `write_generated_config` only for
   the `spatial_holdout` bundle, explaining the bundle is test-only evaluation machinery and that its
   train/validation basin lists are the development population present only to satisfy NH's config
   schema. `check_generated_config_structure`'s existing `require_identical_basin_sets=False`
   (holdout-role) branch now requires this file to exist (`test_only_marker_file_present`); the
   `development`-role path (`require_identical_basin_sets=True`, the default) is untouched.

**New tests.** 9 added (4 in `tests/test_nh_full_population_config_generation.py`, 5 in
`tests/test_nh_full_population_structural_preflight.py`; full-population totals now 14 + 15 = 29),
covering: a normalization-collision duplicate (short zero-padded STAID vs. its already-8-digit
form); a California basin substituted for a development basin while preserving the exact 2,557
total count; the distinguishable default `experiment_name`; the marker file present for the holdout
bundle and absent for the development bundle; the marker-file-missing preflight error; a development
basin leaking into the holdout bundle's own `test_basins.txt` (mirroring the existing
holdout-basin-into-train test); post-generation `dynamic_inputs` order-drift detection; and a
non-empty but structurally malformed external scaler.

**Verified without new code.** Non-eight-character STAID support: the real
`development_train.txt`/`spatial_holdout_nonca.txt` union already contains 5 fifteen-character
STAIDs, exercised end-to-end by the existing real-splits happy-path test. Static-column-count edge
cases (472/474/473-with-duplicate): `validate_static_attribute_contract` (unchanged, reused as-is)
checks for internal duplicates unconditionally before the count check and uses an exact `!=`
equality comparison, so both a wrong-count and a duplicate-within-473 input are already
structurally rejected; no full-population-specific test was added for this pre-existing,
unmodified compact-package function.

**Validation.** All 29 full-population tests, all 41 pre-existing compact-package tests, and the
directly-affected NH dataset tests pass (91 total). Full suite (`pytest tests/ -q`, 889 tests): 889
passed, 0 failed, on this run — the known Windows `os.rename`-based flake in
`tests/test_package_builder.py::test_repeated_builds_produce_equivalent_manifest` did not reproduce;
it was separately re-confirmed to pass in isolation, and nothing in this increment touches
`src/baseline/package_builder.py`. Repeated the synthetic 2,557-basin dry run and this time directly
read the generated `config.yaml` files, the `TEST_ONLY_DO_NOT_TRAIN.txt` marker, and the basin-list
`.txt` artifacts (not only prior JSON summaries): development train/validation/test are each exactly
the 2,307 development basins; spatial-holdout train/validation are exactly the 2,307 development
basins with 0 overlap against its 250-basin test set; the preflight CLI end-to-end
(`--skip-dataset-construction`, placeholder NetCDFs) reports **PASS — 56 OK, 0 errors, 0 warnings**,
including the new `test_only_marker_file_present` check.

**Not done / out of scope for this review.** No package transfer, Moriah dataset construction, Slurm
preflight, training, or sweep/config-matrix work — unchanged from the increment below. Nothing was
committed as part of this review.

---

## 2026-07-24 Full-population (development + spatial-holdout) NH config-generation + structural-preflight local implementation increment

**Scope.** Local-only implementation increment (no h2o/Moriah access, no data transfer, no NH
training run, no Slurm job, no package rebuild) extending the 2026-07-22 compact-package
config-generation/structural-preflight machinery (above/below) to the certified full non-California
package (`stage1_scientific_package_v002`, 2,307 development-training + 250 spatial-holdout basins,
Gate 4 PASS). Renders and validates exactly one scientific configuration — lead 6 h, sequence length
24 h, target `qobs_mm_per_h_lead06`, the 8 approved dynamic inputs in binding order, all 473 retained
static `model_input` attributes, train 2020-10-14→2023-12-31 / validation 2024 / test 2025 — as
**two strictly separated config bundles**, not one:

- **`development`** bundle: train == validation == temporal-test, the 2,307 `development_train`
  basins (only the date period differs across the three periods).
- **`spatial_holdout`** bundle: test-only; its own train/validation basin lists are the
  *development* population (2,307 basins), never a holdout basin, so the bundle cannot be misused
  to fit or validate on holdout basins; its test list is the 250 `spatial_holdout_nonca` basins.

This mirrors the binding basin-role separation: the 250 spatial-holdout basins may only ever be
evaluated, never used for training, normalization/scaler fitting, validation, early stopping, or
checkpoint/config selection; temporal testing (development basins, 2025) and spatial-holdout
testing (holdout basins, 2025) are distinct evaluation roles despite sharing the same calendar test
period.

**New/changed code.** `src/baseline/nh_config_generation.py`: two new pinned constants
(`EXPECTED_DEVELOPMENT_BASIN_COUNT = 2307`, `EXPECTED_SPATIAL_HOLDOUT_BASIN_COUNT = 250`, not
CLI-exposed); `FullPopulationBasinMembership` and `validate_full_population_basin_membership`
(requires the package's basin set to equal *exactly* the union of the canonical
`development_train`/`spatial_holdout_nonca` splits — no subset, no extra, no California, no
dev/holdout overlap, no duplicates, exact 2,307/250 counts); `GeneratedConfigBundle` extended with
`population_role`, `train_basin_ids`, `validation_basin_ids`, `test_basin_ids` (all default `None`,
preserving old single-population behavior byte-for-byte when unused);
`generate_stage1_full_population_nh_config_bundles` (builds both bundles from one shared
policy/common-kwargs render, so both bundles share one set of period dates);
`write_generated_config` extended to honor the new per-period basin-id overrides (falling back to
`bundle.basin_ids` when unset) and to record `population_role`/`train_basin_count`/
`validation_basin_count`/`test_basin_count` in `generation_manifest.json`. `src/baseline/
nh_structural_preflight.py`: `check_generated_config_structure` extended with
`expected_train_basin_count`/`expected_validation_basin_count`/`expected_test_basin_count`,
`require_identical_basin_sets` (default `True`, preserves old behavior), `require_test_disjoint_
from_train_validation`, and `expect_generated_basins_equal_package_manifest` (default `True`);
`check_flashnh_external_scaler_test_construction` (constructs only the `test`-period
`FlashNHDataset` against the spatial-holdout bundle, reusing an externally supplied scaler
unchanged, never fitting a new one, never touching `cfg.train_dir`); `run_full_population_
structural_preflight` (composes both bundles' structural checks plus, unless skipped, real
`FlashNHDataset` construction — development train/validation/test, then spatial-holdout test-only
reusing the development scaler). Two new thin CLIs: `scripts/generate_stage1_full_population_nh_
config.py` and `scripts/check_stage1_full_population_nh_config_preflight.py` (package-root passed
via required `--package-root`, never hard-coded; Moriah path only ever appears as a caller-supplied
argument value).

**Test coverage.** 20 new tests, all passing: 10 in `tests/test_nh_full_population_config_
generation.py` (basin-membership validation against the real committed canonical splits — exact
union acceptance, missing/extra/California/duplicate/overlap rejection — plus end-to-end dual-bundle
generation and written-file contract checks) and 10 in `tests/test_nh_full_population_structural_
preflight.py` (5 real-scale Layer-1 structural tests using the real 2,307/250 split-derived basin
lists with placeholder NetCDF files, since `_find_basin_netcdf` only checks file existence; 5
tests against a tiny synthetic 4-basin fixture exercising the external-scaler test-only construction
directly — real orchestrator Layer-1 checks are pinned to the real 2,307/250 counts and are not
compatible with a tiny synthetic fixture, so full-orchestrator end-to-end coverage uses
`run_dataset_construction=False` against the real-scale fixture instead). All 41 pre-existing
compact-package tests (`tests/test_nh_config_generation.py`, `tests/test_nh_structural_
preflight.py`) continue to pass unaffected. Full-suite regression run (`pytest tests/ -q`, 880
tests): 879 passed, 1 failed — `tests/test_package_builder.py::test_repeated_builds_produce_
equivalent_manifest`, the same pre-existing non-deterministic Windows `os.rename`-based flakiness
already logged in the 2026-07-22 entry below; it predates this increment, is unrelated to any file
touched here, and passed on an isolated rerun.

**Local dry run.** Built a synthetic 2,557-basin fake package matching the real
`development_train.txt` (2,307) + `spatial_holdout_nonca.txt` (250) union, ran both new CLIs
end-to-end: the generator produced a `development` bundle with train/validation/test all equal to
the 2,307 development basins and a `spatial_holdout` bundle with train/validation equal to the
2,307 development basins and test equal to the 250 holdout basins; the preflight script (with
`--skip-dataset-construction`, since no real package or NetCDF payloads were built) reported
**PASS — 55 OK checks, 0 errors, 0 warnings**. Temporary directories were removed after the dry run;
no output was committed.

**Unaffected / not reopened.** The certified Compact Scientific Package and the full
`stage1_scientific_package_v002` package were not modified, rebuilt, or transferred. No h2o or
Moriah connection was made. No training was run. No Slurm file was written. Only the single
lead06/seq24 configuration was rendered, as two role-separated bundles — not the full 16-config
matrix. The existing `scaler={}` safeguard at train-period `get_dataset()` call sites (2026-07-22
entry, below) was preserved and reused, not redesigned.

**Not done.** Package transfer to Moriah, the real Moriah Slurm structural-preflight run, real
full-population dataset loading, model training/evaluation, and generation of the remaining 15
lead × sequence-length configurations all remain not done.

---

## 2026-07-24 Gate 4 — Full non-California Scientific Package (v002) independently audited — PASS

**Result.** The Gate 4 independent auditor (`src/baseline/package_audit.py`,
`scripts/audit_stage1_compact_scientific_package.py`, `tests/test_package_audit.py`, commit
`98b7d42f23963e76e02ad3991d7298d3ada98ee3`) was rerun for real on h2o, in full mode, against the
authoritative full non-California Stage 1 Scientific Package at
`/data42/omrip/Flash-NH/tmp/stage1_scientific_package_v002` (2,307 development-training + 250
spatial-holdout basins, build commit `61d3819deb55240652276765c6a96d12ed3ce539`). **Status: PASS —
0 errors, 1 warning, 260,870 OK checks (260,871 total).** Audit output written to
`/data42/omrip/Flash-NH/tmp/stage1_scientific_package_v002_gate4_audit/full_rerun_20260724T110557Z`.
The transferred evidence archive was independently reviewed locally; its SHA-256
(`9cc9f8e63d6c9825c2bf765106a20a58ce0560a1d733bc815ec0846f02071ed0`) was verified against the
transfer, and every generated-output checksum inside it was independently recomputed and matched
byte-exact. The build commit and the auditor commit remain intentionally distinct identities.

**This rerun follows an earlier FAILED full audit (errors=9) of the same package**, root-caused to
two auditor-side false positives (not package defects) and fixed in this commit:
1. A 1-float32-ULP tolerance (`QC_CSV_STORAGE_ULP_TOLERANCE`) for the non-authoritative
   QC-CSV-versus-NetCDF finite-value comparison only, absorbing a confirmed xarray/netcdf4
   write-path rounding artifact. Does not relax any authoritative package-content check.
2. `imputed_value_mask_basin_order` split into a strict, ERROR-severity
   `imputed_value_mask_basin_membership` check and a separate, non-blocking WARNING-severity
   `imputed_value_mask_basin_order` check — because every downstream imputation-placement check
   re-indexes the mask by basin label, so row order alone cannot affect correctness.

**The single remaining warning** is exactly `imputed_value_mask_basin_order`: exact basin-index
membership against the accepted 2,557-basin selection (zero missing, zero extra) with a differing
row order. Non-blocking by construction — `imputed_value_mask_basin_membership` reports OK, and
audit `status` is derived solely from `error_count`.

**Not done in this closure.** The package was **not** rebuilt (`build_git_commit` unchanged at
`61d3819...`); no static artifact or other source input was modified — `imputed_value_mask.parquet`
(sha256 `a22c8bf9...816437df`) and `imputed_static_attributes.parquet`
(sha256 `5be00a3b...23c91823b8bd4b6e24`) match the values already recorded above. No Moriah
transfer, no NeuralHydrology configuration generation, and no training occurred. **This closes the
production package build-and-independent-audit phase for `stage1_scientific_package_v002`; it does
not establish scientific model skill.**

## 2026-07-24 Full non-California static-attribute preparation — real h2o run PASS

**Decision.** Ran `scripts/prepare_stage1_full_static_attributes.py` for real on h2o (not a
synthetic/dry-run) against the canonical `stage1_static_attributes_v002` matrix
(`/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002.parquet`,
sha256 `4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297`), orchestrating the
existing development-only median-imputation and development-only exact zero-variance
trainability-projection primitives (`src/baseline/static_preparation.py`, see the 2026-07-20 and
2026-07-23 entries below) end to end for the first time against the real basin population.

**Populations (binding, verified directly from the returned evidence — not from a prior summary).**
Fit population: 2,307 development-training basins
(`config/stage1_baseline_splits_v001/development_train.txt`, sha256
`397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f`). Applied to the full
2,557-basin non-California package population (2,307 development-training + 250 spatial holdout,
`config/stage1_baseline_splits_v001/spatial_holdout_nonca.txt`, sha256
`76d1c546e703b1b5aa8f4a3ead971327de0151dae4fcce0c90b1272da0f587b7`). Both manifests record
`fit_basin_scope: "development_training_only"`; the spatial holdout did not influence imputation
medians or zero-variance detection.

**Result.** 473 candidate `model_input` columns → **473 retained, 0 excluded**
(`zero_variance_manifest.json`: `candidate_column_count=473`, `retained_column_count=473`,
`excluded_column_count=0`, `excluded_columns=[]`). No column was entirely missing in the
2,307-basin fit population (`imputation_manifest.json`: `columns_all_nan_in_fit_population=[]`).
Zero remaining missing values after imputation across all 473 columns for all 2,557 applied basins
(`n_missing_after_apply=0` for every column, confirmed by grep over the full manifest). Because 0
columns were excluded, the retained static table is byte-identical to the imputed static table
(`retained_static_attributes.parquet` and `imputed_static_attributes.parquet` share sha256
`5be00a3b068351bffd40a3cf72991a3df888700034831123c91823b8bd4b6e24`). The full retained-column list
is in `retained_static_columns.txt` (473 lines) / `zero_variance_manifest.json`; not reproduced here.

**Modeling decision.** Use all 473 canonical static `model_input` columns for the first
full-population Stage 1 model — no run-specific static-column reduction applies. The 32-basin
compact-smoke 13-column zero-variance exclusion (2026-07-23 "Compact NeuralHydrology integration
smoke" Finding 1, below) remains compact-population-specific historical evidence only and was
confirmed **not** reused, inherited, or reopened by this run.

**Output (h2o-resident, generated evidence, not committed).**
`/data42/omrip/Flash-NH/tmp/stage1_full_static_attributes_v001/` — `imputed_static_attributes.parquet`,
`imputed_value_mask.parquet`, `imputation_manifest.json`, `retained_static_attributes.parquet`,
`zero_variance_manifest.json`, `retained_static_columns.txt`, `excluded_zero_variance_columns.txt`,
`run_summary.json`. A smaller evidence bundle (manifests, column lists, log, checksum files — not
the parquet tables) was transferred locally to
`tmp/stage1_full_static_attributes_v001_evidence/` (untracked, not committed).

**Checksums** (from `run_summary.json` / `evidence_checksums.txt` / `parquet_checksums.txt`; all
standard 64-hex-character SHA-256, cross-verified consistent across all three files):
```
input matrix (stage1_static_attributes_v002.parquet):
4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297

column manifest (stage1_static_attributes_v002_column_manifest.json):
02505eb4893e6848f7cbc4eabd2cdf40dd6aee64156d41744aebcbe4409f0e00

development_train.txt:
397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f

spatial_holdout_nonca.txt:
76d1c546e703b1b5aa8f4a3ead971327de0151dae4fcce0c90b1272da0f587b7

imputation_manifest.json:
6c814ebc76d9ac1e7f2986499f9e491a3e19382af89e1a54bed9b18df8d295be

zero_variance_manifest.json:
d05d5956486e7cea23b389116f2aa2a5220ecac39f02368bfadea722fbbb6d00

retained_static_columns.txt:
4da4379eb93aee629dc4b93d54b13198f6c17937886b28cfd34fb01721726bd9

excluded_zero_variance_columns.txt (empty file — 0 excluded columns):
01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b

imputed_static_attributes.parquet / retained_static_attributes.parquet (identical):
5be00a3b068351bffd40a3cf72991a3df888700034831123c91823b8bd4b6e24

imputed_value_mask.parquet:
a22c8bf92639d46d93343380cf1eac6ced43ed7defd56c1a25f9c6ea816437df
```

**Not done in this phase.** No NetCDF package was built; `src/baseline/package_builder.py` was not
invoked; no NeuralHydrology configs were generated; no training ran; the static-preparation
script/tests (`scripts/prepare_stage1_full_static_attributes.py`,
`tests/test_prepare_stage1_full_static_attributes.py`, committed 2026-07-24 as `61d3819`) were not
modified in this pass — this entry is a docs-only closure of the real-run evidence recorded above.

## 2026-07-23 Development-population zero-variance trainability projection — mechanism implementation

**Decision.** Implemented a reusable fit/apply mechanism, in the style of
the existing development-only median-imputation primitives
(`fit_development_median_imputation` / `apply_imputation`,
`src/baseline/static_preparation.py`, 2026-07-20 2K-G-I primitives
increment), that identifies static `model_input` columns with **exactly**
zero variance over the Stage 1 development-training population (2,307
basins) after development-only imputation: `ZeroVarianceFit`,
`fit_zero_variance_projection`, `apply_zero_variance_projection`,
`build_zero_variance_manifest`, `write_zero_variance_manifest`.

**This is a run-specific trainability projection, not a package-schema
change.** The canonical static matrix and the authoritative package
contract remain **473 `model_input` columns**, unmodified —
`package_netcdf.py`, package serialization, and canonical static-matrix
construction were not touched. A future config-generation step will consume
the frozen retained-column manifest produced here; the package itself will
still carry all 473 columns.

**Method (approved).** Exact post-imputation constancy: a candidate column
is excluded when every finite post-imputation value across the
development-training fit population is identical (`nunique(dropna=False) <=
1`). No epsilon/near-zero-variance threshold — that remains a separate,
out-of-scope, possible future modeling question. Post-imputation values that
are still non-finite cause a hard failure rather than a silent zero-variance
classification. The candidate-column list's supplied order is preserved
(not alphabetized); the retained list is the canonical order with excluded
columns removed. The fit is deterministic regardless of the input matrix's
row order (fit rows are re-selected and sorted by basin id via the existing
`select_basin_rows`/`join_eligible_with_matrix` path). At least one column
must be retained, or the fit fails loud.

**Fit/apply separation (binding).** The fit reads **only** the explicitly
supplied development-training basin IDs — never validation, temporal-test,
spatial-holdout, or California basins. The frozen retained/excluded column
list is then applied, unchanged, to any other population via
`apply_zero_variance_projection` (a plain column selection against the
frozen list — it never recomputes variance on the target population, so a
column that happens to be constant only within e.g. the spatial-holdout
subset is still retained if it varied in the development-training fit).

**Relationship to the compact-smoke 13-column exclusion.** The 32-basin
compact-smoke zero-variance exclusion list (`CANALS_MAINSTEM_PCT`,
`CDL_DURUM_WHEAT`, `CDL_ORANGES`, `CDL_RICE`, `HGBC`,
`PCT_6TH_ORDER_OR_MORE`, `glc_pc_u01`, `glc_pc_u18`, `pnv_pc_u02`,
`wet_pc_u02`, `wet_pc_u03`, `wet_pc_u07`, `wet_pc_u09` — see the 2026-07-23
"Compact NeuralHydrology integration smoke" Finding 1, above) remains
**compact-smoke-specific historical evidence only**. It is not copied,
imported, asserted, or otherwise treated as an expected result anywhere in
this implementation or its tests; one test explicitly proves a column
sharing a name from that list (`CANALS_MAINSTEM_PCT`) is retained when it
varies in a synthetic development-training population, i.e. that the result
is computed from data, not hard-coded.

**Not done by this patch.** The real zero-variance list has **not** been
computed over the actual 2,307-basin development-training population (no
h2o access in this patch); no package was built; no NeuralHydrology config
was generated; no model was trained or evaluated; the certified Compact
Scientific Package and its `package_netcdf.py`/auditor code were not
touched; near-zero-variance (as opposed to exact) filtering was not
implemented; nothing was committed.

**Tests.** 18 focused tests added to `tests/test_static_preparation.py`
covering: dev-train-only fitting with no holdout leakage in either
direction, row-order independence, candidate-column order preservation,
constant/varying classification, apply-without-recompute, row-order/basin-
identity preservation on apply, missing/duplicate basin and column
rejection, non-finite-value rejection, all-columns-excluded rejection, and
manifest field/determinism checks. Full suite: 52/52 passing
(`pytest -q tests/test_static_preparation.py`).

## 2026-07-23 Versioned package schema (`date`) for future scientific packages — implementation

**Decision.** Added an explicit, versioned NetCDF package-schema contract so
that future full scientific packages can use the temporal coordinate name
`date` (required by NeuralHydrology 1.13's own loading path, see Finding 2
below) **without** ever touching the certified compact v001 package, which
remains frozen with `time` on disk. Two registered schemas now exist in
`src/baseline/package_netcdf.py`: `stage1_compact_scientific_package_v001`
(version 1, coordinate `time`, default for backward compatibility at the
low-level serializer, unchanged behavior) and
`stage1_scientific_package_v002` (version 2, coordinate `date`, for future
production packages). Basin-population size is explicitly not part of
schema identity. The package-builder CLI
(`scripts/build_stage1_baseline_nh_package.py`) now requires an explicit
`--package-schema` argument restricted to the two registered names — there
is no default and no inference from basin count, path, or output name, so a
future production build cannot silently emit a legacy `time` package by
omission.

**Provenance correction.** The pre-existing `package_schema_name` field (in
both the package manifest and `run_provenance.json`) documented the
*builder-manifest* identity, not the NetCDF package schema — a misleading
name given the new distinction. It is **preserved unchanged, marked
deprecated**, not repurposed or deleted. Five new explicit fields were added
to both the manifest and run provenance: `builder_manifest_schema_name`,
`builder_manifest_schema_version`, `netcdf_package_schema_name`,
`netcdf_package_schema_version`, `netcdf_time_coordinate`.

**Auditor independence preserved.** `src/baseline/package_audit.py` was
extended to check the declared/actual NetCDF package schema and temporal
coordinate without importing `src.baseline.package_netcdf`'s schema
registry — it independently redeclares its own accepted schema identities
and expected coordinate names, then verifies them from disk (new checks:
`netcdf_temporal_coordinate_present`,
`netcdf_temporal_coordinate_matches_declared_schema`,
`netcdf_package_schema_identity_recognized`,
`package_all_basins_same_netcdf_schema`,
`netcdf_matches_run_provenance_schema`). See
`docs/stage1_compact_package_independent_audit.md`'s 2026-07-23 addendum.

**Genuine bug found and fixed during test-writing (not part of the original
design).** `run_audit()`'s aggregate same-schema check sorted a `set` of
schema-identity tuples with a bare `sorted(...)`; when a basin's temporal
coordinate cannot be determined (both `time` and `date` present, or
neither), `audit_basin_netcdf` returns a tuple with `None` in the
coordinate-name position, and Python cannot order `None` against `str` —
this crashed with `TypeError` instead of reporting the (already-flagged)
structural error cleanly. Fixed with a string-coercing sort key. This would
have crashed the auditor on any real malformed "both/neither temporal
dimension" package; found only because the new both/neither tests were
added.

**`FlashNHDataset` compatibility (renames the Finding-2 adapter below).**
`src/baseline/nh_dataset.py`'s adapter — previously named
`_adapt_time_to_date` (see Finding 2 in the entry immediately below) — is
renamed to `_adapt_temporal_index_to_date` and now implements the full
three-way contract: a `date`-named index passes through unchanged; a
`time`-named index is renamed in memory only (on-disk files/timestamp
values never touched); both-present or neither-present fails loudly
(`FlashNHDatasetError`), in both directions (a `date` index with a stray
`time` column now also fails loudly — previously only the reverse ambiguity
was guarded). A package becoming structurally `date`-compatible with stock
NeuralHydrology does **not** mean `GenericDataset` reproduces Flash-NH's own
sample-validity filtering — `FlashNHDataset` remains required regardless of
on-disk coordinate name.

**Scope.** This is a schema-support implementation addendum — code, tests,
and documentation together, not a docs-only change. No real package was
built; h2o and Moriah were not accessed; the certified compact v001 package
artifacts were not touched. Tests: `tests/test_package_netcdf.py`,
`tests/test_package_builder.py`, `tests/test_package_audit.py`,
`tests/test_nh_dataset.py`, `tests/test_nh_structural_preflight.py` — exact
pass/fail counts recorded in the implementation report, not duplicated
here. The work is local/repository-only.

**Files changed.** `src/baseline/package_netcdf.py`,
`src/baseline/package_builder.py`,
`scripts/build_stage1_baseline_nh_package.py`,
`src/baseline/package_audit.py`, `src/baseline/nh_dataset.py`,
`tests/test_package_netcdf.py`, `tests/test_package_builder.py`,
`tests/test_package_audit.py`, `tests/test_nh_dataset.py`,
`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md` (this entry),
`docs/stage1_compact_package_independent_audit.md`,
`docs/stage1_baseline_package_implementation_plan.md`,
`docs/stage1_neuralhydrology_preflight.md`,
`docs/stage1_scientific_baseline_design.md`.

---

## 2026-07-23 Compact NeuralHydrology integration smoke — CLOSED

**Decision.** The compact-package NH integration-validation effort opened by
the 2026-07-22 increment (below) is closed. Three Moriah Slurm jobs ran in
sequence against the certified 32-basin Compact Scientific Package and all
passed: CPU structural preflight (job `45624926`, `glacier` partition, 39 OK
/ 0 warnings / 0 errors; real `FlashNHDataset` construction for train,
validation, and test; finite training scaler reused unchanged by validation
and test; all admitted samples finite; admitted counts train 851,339 /
validation 274,347 / test 263,637), GPU training smoke (job `45625002`,
`catfish` partition, NVIDIA L4; target `qobs_mm_per_h_lead06`, sequence
length 24, 32 basins, 2 epochs, 460 static inputs; epoch 1 loss 0.40205,
epoch 2 loss 0.38727; run directory
`/sci/labs/efratmorin/omripo/Flash-NH/runs/stage1_nh_config_lead06_seq24_v001/runs/stage1_compact_lead06_seq24_v001_2307_135829`),
and explicit validation (2024) + test (2025) evaluation of the epoch-2
checkpoint (job `45625077`; evaluation audit 217 OK / 0 warnings / 0 errors;
metrics NSE, RMSE, KGE, Pearson-r, Beta-KGE; `validation_metrics.csv`,
`validation_results.p`, `test_metrics.csv`, `test_results.p` retained).
Metric values are not interpreted scientifically here — this was an
integration smoke, not a tuned or reportable baseline experiment. This gate
is passed and is **not** to be extended into ad hoc hyperparameter tuning;
the next work is planning the first scientifically meaningful Stage 1
baseline experiments.

**Finding 1 — compact-smoke-only zero-variance static exclusion.** Across
the 32-basin smoke population only, 13 of the 473 static `model_input`
attributes had zero standard deviation and could not be normalized by
NeuralHydrology: `CANALS_MAINSTEM_PCT`, `CDL_DURUM_WHEAT`, `CDL_ORANGES`,
`CDL_RICE`, `HGBC`, `PCT_6TH_ORDER_OR_MORE`, `glc_pc_u01`, `glc_pc_u18`,
`pnv_pc_u02`, `wet_pc_u02`, `wet_pc_u03`, `wet_pc_u07`, `wet_pc_u09`. The
GPU training smoke therefore used 460 of 473 static inputs. This is not a
package defect: the full 473-column Compact Scientific Package remains
authoritative and was not modified. **Binding rule:** this 13-column
exclusion list is compact-smoke-only and must **not** be carried forward
automatically into the full-population baseline; the full-population
baseline must independently identify zero-variance columns over its own
actual training population.

**Finding 2 — `time` vs. `date` temporal-coordinate adapter.** The
certified compact v001 NetCDFs use dimension/coordinate name `time`.
NeuralHydrology 1.13 internally requires the temporal index name `date` in
parts of its `GenericDataset` loading path. The smoke used an in-memory
`FlashNHDataset._load_basin_data` adapter (`_adapt_time_to_date` in
`src/baseline/nh_dataset.py` — **renamed `_adapt_temporal_index_to_date` by
the 2026-07-23 "Versioned package schema" entry above**, same behavior for
this `time` case, plus new explicit `date`/v002 pass-through and
both/neither fail-loud handling) that renames only the DataFrame index's
`.name` metadata from `time` to `date` after calling
`GenericDataset._load_basin_data` unchanged; timestamp values, row order,
dtypes, NaNs, and all on-disk files are untouched. **Binding rule:** v001
must not be modified in place; this adapter is an immediate compatibility
boundary, not a resolved format decision. Before the final production
package format is frozen, the on-disk temporal-coordinate convention must
be explicitly resolved, and any resulting change must be generated and
audited as a new package version rather than silently rewriting v001.

**Unaffected / not reopened.** The certified Compact Scientific Package
(Gate 4) was not modified, rebuilt, or regenerated. No scientific decision
from prior gates was reopened.

**Not done.** Final hyperparameters, final sequence length, the
full-population static-feature set, the production-package coordinate
convention, lead 1/3/12 h performance, and any spatial-holdout or
full-population scientific conclusion — none of these are established by
this closure.

---

## 2026-07-22 NH config-generation + structural-preflight local implementation increment

> **Superseded (2026-07-23):** "no NH training run" below describes
> accurately what this specific increment did. Real dataset construction,
> GPU training, and explicit validation/test evaluation have since run and
> passed — see the 2026-07-23 "Compact NeuralHydrology integration smoke —
> CLOSED" entry above.

**Scope.** Following Gate 4 certification (below), this is the first local
implementation increment for compact-package NH integration-validation.
Strictly local: no h2o/Moriah access, no data transfer, no NH training run,
no Slurm job, no W&B, no full 16-config matrix, no modification to the
certified Compact Scientific Package. Renders and validates exactly one
configuration: lead 6 h, sequence length 24 h, single target
`qobs_mm_per_h_lead06`; 8 approved dynamic inputs in the binding order
`mrms_qpe_1h_mm, rtma_2t_K, rtma_2d_K, rtma_2sh_kgkg, rtma_10u_ms,
rtma_10v_ms, mrms_qpe_1h_mm_gap, rtma_gap`; 473 static `model_input`
attributes in canonical order; the same 32 certified compact basins used
identically across train (2020-10-14→2023-12-31), validation (2024), and
test (2025) periods.

**New/changed code.** `src/baseline/nh_config_generation.py` (config
rendering; two-sided static-attribute contract; basin-list/date/dynamic-
input/target contracts; basin-list leakage safeguards across the three
periods) and `src/baseline/nh_structural_preflight.py` (two-layer
preflight: Layer 1 is file-only structural checks against a generated
config bundle and the package it was rendered against — ~18 named checks
including forbidden-key rejection, `nan_handling_method` absence, exact
seq/date/target/dynamic-input/static-count matches, basin-membership
identity across periods, output-location safety; Layer 2 is real
`FlashNHDataset` construction, train/validation/test, against synthetic
fixtures only — never the real package, which lives only on h2o and is
never transferred locally), plus thin CLIs
`scripts/generate_stage1_nh_config.py` and
`scripts/check_stage1_nh_config_preflight.py`. A read-only, synthetic-
fixture-tested dynamic-NaN inventory helper
(`inspect_dynamic_nan_inventory`) was added to `nh_structural_preflight.py`
for future real-package auditing; it has not been run against the real
package. A stale docstring in `src/baseline/nh_dataset.py` was corrected
during this increment.

**Test coverage.** 38 new tests passing: 25 in
`tests/test_nh_config_generation.py` (config-generation contracts) and 13
in `tests/test_nh_structural_preflight.py` (7 Layer-1 structural tests plus
the 6 required Layer-2 real-`FlashNHDataset` tests). The pre-existing
`tests/test_nh_dataset.py` suite continues to pass unaffected (with a
defensive fix applied there too, see below). One pre-existing, unrelated,
non-deterministic Windows `os.rename`-based flakiness in
`tests/test_package_builder.py` was observed and is out of scope — it
predates this increment and was not introduced by it.

**Notable discovery: NeuralHydrology 1.13 upstream mutable-default-argument
scaler bug (dev-tooling finding, not a scientific decision).**
`neuralhydrology.datasetzoo.basedataset.BaseDataset.__init__` declares
`scaler: Dict[...] = {}` as a mutable default argument. Python creates this
dict once, at function-definition time, and shares it across every call in
a process that omits `scaler=`. Consequence: if a single process
constructs more than one train-period dataset via
`get_dataset(cfg=cfg, is_train=True, period="train")` without passing
`scaler=` explicitly (e.g. two tests in one pytest session, or interactive
reuse), the second construction's `not scaler` check evaluates False
(because the shared dict was already populated by the first construction),
so `_setup_normalization` is skipped and the stale, unrelated scaler from
the first construction is silently reused. Because the subsequent
normalization step (`xr - center`) is an intersecting xarray operation, any
dynamic-input or target column present in the new dataset but absent from
the stale scaler is silently dropped rather than raising — this was first
observed as a spurious `"[...] not in index"` `KeyError` that only occurred
when `test_nh_dataset.py` ran before `test_nh_structural_preflight.py` in
the same pytest invocation. A real training job (one Slurm process
constructing exactly one train-period dataset) is unaffected. **Binding
local dev-tooling practice going forward:** every train-period
`get_dataset(..., is_train=True, ...)` call in this repository's code and
tests must pass `scaler={}` explicitly, never rely on the default. Applied
in `nh_structural_preflight.py::check_flashnh_dataset_construction` and
defensively at all 4 train-period call sites in `tests/test_nh_dataset.py`.
This does not affect, and is unrelated to, any of the 11 accepted mechanics
findings from the prior NH scaler/lookup-table evidence gate — it is a
distinct, purely process-lifetime artifact of NH's own `__init__` signature.

**Known documentation debt (not yet resolved).** The committed policy
config (`config/stage1_scientific_baseline_v001.yaml`) declares
`nh.dataset: generic`, documenting the underlying NH dataset family, while
`nh_config_generation.py::build_nh_config_mapping` hardcodes
`dataset: flashnh` into every generated config, selecting the registered
`FlashNHDataset` class actually used at construction time. Both values are
individually correct for their own purpose, but the discrepancy is not
currently annotated in either file. Reconciling or explicitly documenting
this is deferred to a future increment.

**Unaffected / not reopened.** No scientific decision was reopened; the 11
accepted mechanics findings from the prior evidence gate stand unchanged.
The certified Compact Scientific Package was not modified, rebuilt, or
transferred. No h2o or Moriah connection was made. No training was run. No
Slurm file was written. Only the single lead06/seq24 configuration was
rendered — the full 16-config matrix was not generated.

**Not done.** Real-package NaN inventory execution (the helper exists and
is synthetic-fixture-tested only), Moriah transfer, Smoke-run execution
against this configuration, and generation of the remaining 15 configs all
remain not done.

---

## 2026-07-22 Gate 4 — Compact Scientific Package independently certified (real h2o audit PASS)

**Result.** The Gate 4 independent auditor (`src/baseline/package_audit.py`,
commit `4b524b3851b16baa080d4237622fa7da30e05cea`) was executed for real on
h2o, in full mode, against the authoritative Compact Scientific Package at
`/data42/omrip/Flash-NH/tmp/stage1_compact_scientific_package_v001` (build
commit `89c4dd162f7043419b4b227de5c2bc1b3b230da6`). Execution timestamp
`2026-07-22T08:58:52Z`. **Status: PASS — 0 errors, 0 warnings, 3,114 OK
checks, full-audit exit code 0.** Audit output written to
`/data42/omrip/Flash-NH/tmp/stage1_compact_scientific_package_v001_gate4_audit`.
The build commit and the auditor commit are intentionally distinct
identities — the auditor never imports or shares code with the builder it
checks.

**What the real run independently verified.** Exact package layout and
authoritative file membership; exact 32-basin membership and order; all 32
NetCDF timelines, schemas, dimensions, dtypes, units, and metadata; all 8
dynamic variables against their original forcing parquets; raw `qobs_m3s`
against the original qobs NetCDFs; independent m³/s→mm/h conversion;
independent 1/3/6/12-hour lead-target reconstruction; exact NaN alignment
and target-tail NaNs; static attributes against the prepared 32×473 matrix;
all 168 imputed values against the imputation mask and manifest; exact
reconstruction of 138 gap timestamps; binary and finite gap flags; exact
32-file QC evidence membership and QC-to-NetCDF stored-value agreement
(see the 2026-07-22 correction round below); checksums for all 38
authoritative package artifacts, all 32 forcing source files, and all 32
qobs source files; and policy/basin-selection/static/imputation/area/
gap-inventory/package-manifest/build-commit/auditor-commit identities.

**Evidence handling.** The transferred audit evidence bundle was
independently reviewed (by ChatGPT) and found internally consistent. The
generated evidence files (audit JSON/CSV/log outputs) remain untracked and
are not committed to this repository.

**Package status: BUILT AND INDEPENDENTLY CERTIFIED.** NeuralHydrology
configuration generation is now unblocked.

**Scope of this closure.** Documentation-only. No training, no Moriah
transfer, and no NeuralHydrology configuration were performed as part of
this closure; no audit code, package-building code, scientific policy, or
generated artifact was changed.

## 2026-07-22 Gate 4 auditor correction round (local pass, pre-h2o)

**Context.** A review of the 2026-07-21 Gate 4 auditor implementation
accepted its core architecture and scientific independence, but required a
focused correction round before the real h2o audit run. No redesign, no
broadened scope — only listed corrections, in `src/baseline/package_audit.py`,
`scripts/audit_stage1_compact_scientific_package.py`,
`tests/test_package_audit.py`, and the docs below.

**Corrections made.** (1) `--mode full` now hard-requires
`--imputation-manifest`/`--imputed-value-mask`/`--qc-evidence-root`; a
canonical full audit can no longer PASS with any of these skipped (a
`dev_allow_missing_evidence` bypass exists for isolated dev/test use only,
never set by the CLI). (2)-(3) Every forcing/qobs source file and every
authoritative package artifact/metadata file is now checksum-bound from disk
bytes, independently recomputed — never copied from any manifest under
audit. (4) Package layout is now enumerated exactly: any missing or
unexpected file (including extra top-level entries) fails the audit. (5)
`+inf`/`-inf` are now rejected in forcing/qobs source arrays as well as
package arrays; matched infinities can no longer silently pass a numeric
comparison. (6) NetCDF dimension names/sizes, per-variable dimension tuples,
the dataset-level schema name/version, and gap-flag/raw-target/lead-target
role and metadata attributes are now independently checked against the real
Gate 2 serialization contract (inspected read-only, never imported). (7)
Imputation-evidence checks now verify exact mask basin/column order, strict
boolean values, no missing cells, that every imputed cell has a manifest
fitted value (a missing fitted value is now distinguished from a
numerically-wrong one), and per-column/per-basin/total count agreement
where the manifest records them — no hard-coded basin or count. (8) QC
evidence membership is now exact (no extra CSVs, manifest count/membership
agreement) and every manifest entry's checksum/size/row-count/non-authoritative
declaration is cross-checked against the file on disk. (10) A full audit now
hard-fails (raises) if the auditor's own git commit cannot be resolved or its
working tree is not clean — distinct from, and never required to equal, the
package build commit.

**Test suite.** `tests/test_package_audit.py` grew from 16 to 37 tests (all
corrections have dedicated regression coverage); `pytest -q
tests/test_package_audit.py` and `pytest -q tests/test_package_builder.py`
both pass (one intermittent Windows directory-lock `PermissionError` recurred
and was confirmed, again, to pass cleanly in isolation — the same
pre-existing environmental flake noted in the prior entry, not a logic
defect).

**Discovered during this round, resolved by a follow-up focused correction
(same day): QC CSV vs. NetCDF float precision mismatch.** The QC CSV is
written from the builder's pre-quantization float64 table, while the
on-disk NetCDF stores the same values quantized to `float32`
(`package_netcdf.py`). Comparing the two under the CSV-text round-trip
tolerance (`rtol=1e-9`/`atol=1e-12`, designed for a float64-to-float64
self-check) would have shown relative differences of order float32 machine
epsilon (~1.2e-7) on nearly every value, unrelated to data correctness. This
was fixed, not worked around: `qc_csv_matches_netcdf` now casts each QC
CSV's finite values through the variable's actual on-disk storage dtype
(read independently from the NetCDF, not hard-coded) and requires **exact**
agreement with the stored value (`rtol=atol=0.0`), with NaN masks compared
exactly and gap-flag/integer variables kept on exact binary comparison as
before — see `compare_qc_csv_against_netcdf_storage` in
`src/baseline/package_audit.py` and the "Comparison tolerances" section of
`docs/stage1_compact_package_independent_audit.md`, which now documents all
three distinct comparison classes (CSV float64 round trip, authoritative
source-to-NetCDF at `package_float32_rtol`, and this exact QC-CSV-to-NetCDF
projection) separately. `tests/test_package_audit.py` grew from 37 to 41
tests to cover this (quantization-tolerant pass, one-ULP-precise failure,
NaN-mismatch failure, gap-flag exactness); the pre-existing deliberately
corrupted QC CSV test still fails as expected. This was a narrow, local-only
follow-up: no h2o/Moriah access, no real audit run, nothing committed, no
other behavior changed.

**Scope of this round: local implementation only.** No h2o or Moriah
access occurred; the real package and real source artifacts were not
touched or audited; the built package was not modified; nothing was
committed.

## 2026-07-21 Compact Scientific Package built on h2o; independent audit implementation (local pass)

**Context.** The 32-basin Compact Scientific Package was built and promoted
on h2o at `/data42/omrip/Flash-NH/tmp/stage1_compact_scientific_package_v001`
(build commit `89c4dd162f7043419b4b227de5c2bc1b3b230da6`; non-authoritative
QC evidence at `..._v001_evidence`; run logs at `..._v001_run_logs`).
Builder-level self-validation and an independent ChatGPT inspection of the
compact review bundle are complete. This entry records that state and the
follow-on work started to independently certify it.

**Package built is not the same as package certified.** Because a builder's
own checks cannot certify the builder's own output, a separate, genuinely
independent auditor was specified and implemented this session:
`src/baseline/package_audit.py`, `scripts/audit_stage1_compact_scientific_package.py`,
`tests/test_package_audit.py` (16 synthetic tests, all passing), and
`docs/stage1_compact_package_independent_audit.md`. The auditor re-derives,
from raw sources and general-purpose libraries only, package layout and
checksums, basin membership/order, NetCDF dimensions/dtypes/units/timeline,
all 8 dynamic inputs and raw `qobs_m3s` against source, the m³/s→mm/h
conversion and the 1/3/6/12 h lead-target shift (both re-expressed
independently, not imported from `src.baseline.units`/`lead_targets`), NaN
propagation, static-attribute membership/order/values/imputation placement,
independent reconstruction of the 138 MRMS+RTMA gap timestamps from the
missing-hour inventory, gap-flag validity, and QC-CSV-to-NetCDF agreement
(CSV treated as non-authoritative throughout).

**Scope of this session: local implementation only.** No h2o or Moriah
access occurred; the real package and real source artifacts were not
touched or audited; no NH config was generated; no scientific policy or
package-builder behavior changed; nothing was committed. The implementation
was validated only against synthetic fixtures built with the real builder
and then deliberately corrupted.

**Status: package built, builder-level-validated, and externally
eyeballed — but not yet independently certified.** NeuralHydrology
configuration generation remains blocked until the new auditor is run on
h2o against the real package and reports PASS, and the resulting evidence
bundle is transferred and reviewed.

> **Superseded (2026-07-22):** the auditor has since been run for real on
> h2o and reports PASS — see the 2026-07-22 "Compact Scientific Package
> independently certified" entry above. NeuralHydrology configuration
> generation is now unblocked.

## 2026-07-08 Milestone 2K-G-F-B closure — canonical h2o build/audit PASS

**Context.** Closes the "canonical build not yet produced" gap left open by
the 2026-07-07 entry below. The user ran the §11.5 commands
(`docs/stage1_static_attribute_matrix_plan.md`) directly on h2o — this
session still has no network path to h2o, so all facts below are as reported
by the user.

**Source mirror verification.** `/data42/omrip/Flash-NH/data/static_attributes/source_attributes_v001/`
contains 30 files (29 source files + `source_attributes_v001_checksums.sha256`);
`sha256sum -c source_attributes_v001_checksums.sha256` returned OK for all
29 files.

**Canonical build.** Run with `scripts/build_stage1_static_attribute_matrix.py`
against the verified source mirror, `config/stage1_initial_training_basin_manifest.csv`,
output dir `/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v001`,
matrix name `stage1_static_attributes_v001`, default checksum-required path
(not bypassed).

**Canonical audit: PASS.** 0 errors, 0 warnings, 20 OK checks. Matrix shape
2,843 rows × 531 columns, 496 `model_input` columns. All Stage 1 basins
present, no extra basins, no duplicate `gauge_id`, no non-numeric or
ID/code-like `model_input` columns, `STATE`/`HUC02` excluded from
`model_input` and retained as `split_support`, `LAT_GAGE`/`LNG_GAGE` excluded
from `model_input` and retained as `diagnostic`. HydroATLAS coverage flag
matched the expected 5-basin gap exactly (`393109104464500`,
`394839104570300`, `401733105392404`, `402114105350101`, `402913084285400`),
and those basins' HydroATLAS `model_input` columns are NaN as designed.
Matrix checksum matched the provenance record.

**Canonical artifact.** `/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v001/stage1_static_attributes_v001.parquet`,
matrix sha256 `eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`.
Output file sizes: parquet 8.8 MB; `_column_manifest.json` 58 KB;
`_provenance.json` 20 KB; `_audit_summary.md` 1.7 KB. These are h2o-resident
generated data artifacts, not git-tracked source files, per
`docs/repo_policy.md`.

**Not done.** No NH package was regenerated from this matrix; no training was
run; no NH config/Slurm scripts were modified; no Moriah mirror of the source
attributes or derived matrix has been performed. This was a docs-only
closure patch — no code, config, or generated-output files changed.

## 2026-07-07 Milestone 2K-G-F-B — static attribute source mirror + derived matrix builder/auditor

**Context.** Implements the 2K-G-F plan (`docs/stage1_static_attribute_matrix_plan.md`)
in code. Per the user, the 29-file source mirror was already copied to h2o at
`/data42/omrip/Flash-NH/data/static_attributes/source_attributes_v001/` with
a 29-line `sha256sum`-generated checksum file (~53 MB total). This session
has no network path to h2o (`ssh flashnh-h2o` fails to resolve, reconfirmed),
so the mirror itself could not be independently verified here.

**Scripts added.** `scripts/build_stage1_static_attribute_matrix.py` and
`scripts/audit_stage1_static_attribute_matrix.py` (neither writes into the
repo's tracked tree; generated matrix/manifest/provenance/audit outputs stay
under the h2o target path or repo `tmp/`, per `docs/repo_policy.md`).

**Column-classification policy implemented in code**, refining 2K-G-F's §5/§8
to exact column names:
- Duplicate `DRAIN_SQKM` (from `Bound_QA.csv`) dropped; admin free-text
  (`STANAME`, `COUNTYNAME_SITE`, `WR_REPORT_REMARKS`, `ADR_CITATION`,
  `SCREENING_COMMENTS`, `NAWQA_SUID`) dropped; admin numeric-ID columns
  (`FIPS_SITE`, `REACHCODE`, `BOUND_SOURCE`) dropped — **newly identified
  this session**: these pass a naive `pd.to_numeric` coercion check but are
  administrative IDs, not physical quantities.
- Sparse binary flags (`HCDN_2009`, `HBN36`, `OLD_HCDN`, `NSIP_SENTINEL`,
  `ACTIVE09`) encoded 0/1.
- Categorical fields deferred out of `v001-core` (raw values retained
  separately, not one-hot-encoded): the explicit list from 2K-G-F's plan,
  plus **newly identified this session**: GAGES-II `Regions.csv`'s
  `_DOM`/`_SITE` dominant/site class-code columns (only its `_PCT` columns
  are genuine continuous fractions), and HydroATLAS's `*_cl_smj`/`*_id_smj`
  numeric-coded class/admin-division columns (10 `_cl_smj` + `gad_id_smj`) —
  both groups pass the naive numeric check but are categorical, confirmed by
  direct inspection of the full HydroATLAS/Regions.csv schemas.
- `STATE`/`HUC02` → `split_support` role (excluded from `model_input`,
  retained in the matrix); `LAT_GAGE`/`LNG_GAGE` → `diagnostic_latlon` role
  (same treatment) — matches the 2K-G-F decision.
- Per-year series: `FlowRec.csv`'s `wy1900`…`wy2009` dropped outright (native
  summary columns `FLOWYRS_*`/`FLOW_PCT_EST_VALUES` already exist in the same
  file, confirmed this session — no new derivation needed);
  `Climate_Ppt_Annual`/`Climate_Tmp_Annual`'s per-year columns have no native
  summary and are reduced to computed mean/std across the 1950–2009 series.
- Dynamic near-constant (`nunique<=1`) and high-missingness (>20%) filters
  applied after the above, on the Stage 1 subset.
- Any unclassified non-numeric column causes the build to fail loud — no
  silent inclusion or drop of unreviewed fields if the source schema drifts.

**HydroATLAS 5-basin gap — resolved.** Directly verified this session
(exact/zero-padded/leading-zero-stripped match tests against the local
HydroATLAS CSV) that the 5 non-standard 15-char STAIDs are genuinely absent
under any representation — a true data gap. Policy: builder computes the
observed gap at build time and requires it to equal exactly this known
5-basin set; if it matches, those basins are retained with NaN
HydroATLAS-sourced columns plus an explicit `hydroatlas_coverage_flag`
column (0 = gap, 1 = present); if the observed gap ever differs, the build
fails loud. This is the concrete mechanism implementing 2K-G-F's mandatory
gate (option b primary, option c safety net) — no silent partial merge is
possible.

**Local dry-run validates the logic (not the canonical build).** Run against
`C:\PhD\Python\neuralhydrology\US_data\attributes` into repo `tmp/`
(gitignored): build exit 0, 2,843 rows × 531 columns (496 `model_input`, 15
dynamically excluded as near-constant — all HydroATLAS land-cover/PNV/wetland
class fractions uniformly zero for this basin set); HydroATLAS gap gate
matched the expected 5-basin set exactly; audit exit 0, 0 errors, 0 warnings,
20 OK checks including a checksum round-trip. One auditor threshold was
recalibrated during this dry-run: HydroATLAS's `gdp_ud_usu` (upstream-summed
GDP, USD) legitimately reaches ≈$1.74 trillion for the largest basins — the
numeric-range sanity bound was raised from 1e12 to 1e13 to accommodate this
real basin-integrated economic aggregate rather than flag it as an error.

**Correction.** The source mirror has **26** distinct
`attributes_gageii_*.csv` files, not 27 as stated in 2K-G-F and by the user
when describing the h2o mirror — the total file count of 29 (26 + HydroATLAS
+ NLDAS-2 + workbook) is unaffected and matches the user's own h2o-side
`find | wc -l` result.

**Not done (by design).** The canonical h2o build/audit was not executed (no
network path from this session) — user-run commands are documented in
`docs/stage1_static_attribute_matrix_plan.md` §11.5. No NH package was
regenerated; no training was run; no NH config or Slurm script was modified;
no generated matrix/manifest/provenance/audit file was committed to git.

## 2026-07-06 Milestone 2K-G-F — static attribute matrix inventory + audit plan

**Context.** 2K-G-E (revised, 2026-07-06, above) reopened static attributes
and gated them on this milestone. The existing canonical artifact
(`gagesii_v001/all_basins_merged.parquet`, 48 columns, checksum
`06a9eeda9...`) is a valid, checksum-pinned provenance artifact but draws
from only 3 of 27 available GAGES-II source tables and has no topography,
geology, land cover/vegetation, or snow fraction — insufficient as the final
Stage 1 modeling matrix. This pass inventories the richer local source and
proposes (does not build) a merge/audit policy.

**Inventory.** Local source directory
`C:\PhD\Python\neuralhydrology\US_data\attributes`: 29 CSVs (27 GAGES-II +
HydroATLAS + NLDAS-2 climate) + 1 variable-description workbook, all keyed on
`STAID`, all 9,008 rows. Cross-checked against the real Stage 1 basin
manifest (`config/stage1_initial_training_basin_manifest.csv`, 2,843 basins:
2,216 `TRAIN_CORE` + 627 `TRAIN_SOFT_KEEP`):
- 100% GAGES-II coverage after zero-padding `STAID` to 8 chars, including all
  6 non-standard-length USGS IDs (five 15-char, one 9-char).
- HydroATLAS covers 99.8% (2,838/2,843) after zero-padding; the 5-basin gap
  is exactly the 15-char non-standard IDs (HydroATLAS's raw `STAID` export is
  not zero-padded, unlike the GAGES-II CSVs). **Clarified as a mandatory
  build/audit gate, not a loose caveat** (same-day follow-up review): the
  builder/auditor must explicitly detect these 5 basins and either
  resolve/match them, retain them under a documented missing/imputation
  policy, or fail the build with a named-basin message — a silent partial
  HydroATLAS merge is not allowed.
- NLDAS-2 climate covers 100% after zero-padding.
- **Confirmed the existing 48-column canonical parquet stores `STAID` as
  `int64`** (leading zeros stripped) — already handled by the builder's
  `_norm_staid()`, but any new merge/audit script must reimplement 8-char
  zero-padding itself; do not assume any file preserves it.

**Content audit (780 non-ID columns across all sources, restricted to the
2,843 Stage 1 basins):** 758 numeric-like / 22 non-numeric. Non-numeric split
into free-text/administrative (drop: `STANAME`, `COUNTYNAME_SITE`,
`WR_REPORT_REMARKS`, `ADR_CITATION`, `SCREENING_COMMENTS`, `NAWQA_SUID`),
sparse binary membership flags (encode 0/1, not drop: `HCDN_2009`, `HBN36`,
`OLD_HCDN`, `NSIP_SENTINEL`, `ACTIVE09`), and genuine categorical class codes
(`CLASS`, `AGGECOREGION`, `HUC02`, `STATE`, `HUC10_CHECK`,
`GEOL_REEDBUSH_DOM/SITE`, `GEOL_HUNT_DOM_CODE/DESC`, `GEOL_HUNT_SITE_CODE`,
`USDA_LRR_SITE`). Only 6 of 780 columns exceed 20% missing (all sparse
membership flags); 20 near-constant columns; one duplicate column
(`DRAIN_SQKM`, appears in both `BasinID.csv` and `Bound_QA.csv`). Snow
fraction is available **only** via HydroATLAS (`snw_pc_*`), not any GAGES-II
file. Per-year time-series columns (`Climate_Ppt_Annual`/`Climate_Tmp_Annual`,
~120 cols; `FlowRec`'s `wy1900`…`wy2009`, 110 cols) are flagged as needing
reduction to summary statistics, not inclusion as raw per-year columns.
**Decided (same-day follow-up review):** `STATE`/`HUC02` are useful for split
construction, diagnostics, and reporting (CA exclusion, spatial holdout) but
are excluded outright from `v001-core` model-input features — not merely
de-prioritized pending a decision. Lat/lon are held out of `v001-core` by
default and deferred to a dedicated ablation testing whether raw coordinates
help or hurt spatial generalization.

**Filtering philosophy for `v001-core` (same-day follow-up review):**
conservative by default — any variable suspected to be problematic,
non-physical, purely administrative, weakly useful, leakage-prone,
near-constant, high-missingness, or hard to interpret is excluded from the
first modeling matrix rather than kept on the chance it helps. A smaller,
defensible first matrix is preferred over a maximal one; richer/borderline
variables can be added later only as a deliberate, documented ablation. This
applies to the per-year time-series columns and near-constant columns noted
above, and to the HydroATLAS gap-gate policy above.

**h2o/Moriah mirror status.** Not checked from this session — no network
path from the Claude Code environment to h2o/Moriah (confirmed:
`ssh flashnh-h2o` fails to resolve). Explicit user-side check/transfer/verify
commands written to `docs/stage1_static_attribute_matrix_plan.md` §6 instead
of assumed.

**Proposed canonical paths** (not yet created):
`/data42/omrip/Flash-NH/data/static_attributes/source_attributes_v001/` (h2o
source mirror), `/sci/labs/efratmorin/omripo/Flash-NH/data/static_attributes/source_attributes_v001/`
(Moriah source mirror), `/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v001/stage1_static_attributes_v001.parquet`
(derived modeling matrix, once built).

**Explicitly not done this session:** no final static-attribute matrix built
or written anywhere; no h2o/Moriah transfer performed; no code, config,
package, Slurm script, or training changed. The per-column audit CSV produced
during inspection is a local scratch artifact (session scratchpad), not
committed or canonical.

**Files changed:** new `docs/stage1_static_attribute_matrix_plan.md`
(inventory, content audit, mirror-status/commands, proposed paths, merge/audit
policy, audit plan for the eventual matrix); `docs/FLASHNH_CURRENT_STATE.md`;
`docs/decision_log.md` (this entry).

## 2026-07-06 Milestone 2K-G-E (revised) — scientific baseline aligned to user-approved decisions; 2K-G-F/2K-G-G gates defined

**Context.** The first 2K-G-E proposal (2026-07-03, originally recorded in this
slot) was **never committed** — user review changed several key decisions before
commit, so this entry and `docs/stage1_scientific_baseline_design.md` were revised
in place rather than layering a second entry on an uncommitted draft. This entry
replaces the 2026-07-03 text previously here.

**What changed from the 2026-07-03 draft, and why:**
1. **Static attributes reopened, not signed off.** The draft's ~16-column
   candidate list is withdrawn. The 48-column GAGES-II screening merge stays a
   valid, checksum-verified provenance artifact, but the user expects a richer
   matrix (topography, geology, land use/land cover, vegetation, snow fraction,
   climate/static hydrologic attributes) from local source material at
   `C:\PhD\Python\neuralhydrology\US_data\attributes` (~28 files, including
   `attributes_gageii_Topo.csv`, `attributes_gageii_Bas_Morph.csv`,
   `attributes_hydroATLAS.csv`, `attributes_nldas2_climate.csv`, and a
   ~350-variable description workbook `Var description_gageii.xlsx`) not yet
   confirmed mirrored to h2o/Moriah. Gated on new **Milestone 2K-G-F**.
2. **Target normalization: log-transform rejected.** User explicitly rejected it
   as poorly aligned with the project's flash-flood/high-flow emphasis. Leading
   candidate is now area-normalized/specific discharge, pending feasibility.
   Evaluation must always be reported in raw `m^3/s`. Gated on new
   **Milestone 2K-G-G**, which must inspect NH 1.13's actual installed
   normalization code on Moriah, not public docs.
3. **`seq_length` narrowed and made binding for Stage 1: only 12/24/48/72 h.**
   The draft's 336 h (Kratzert et al. 2021-grounded) proposal is withdrawn —
   168/336 h are explicitly Stage 2 (long-term antecedent modeling) territory,
   not Stage 1. This is recorded as a binding decision specifically so future
   prompts/docs stop reintroducing 168/336 h for Stage 1.
4. **Lead time added as a new, separate design axis** (the draft did not address
   it): primary benchmark lead time 6 h, secondary 12 h, 1/3 h diagnostic-only.
   Input sequence length and prediction lead time are explicitly independent
   axes.
5. **Temporal split dates revised:** train `2020-10-14`→`2023-12-31`, validation
   `2024-01-01`→`2024-12-31`, test `2025-01-01`→`2025-12-31` (was train
   ≤2022-12-31 / val 2023 / test 2024–2025) — closer to a 60/20/20 chronological
   design given the available data range. Not yet encoded in
   `scripts/build_stage1_nh_package.py`'s split constants (code change, deferred).
6. **Spatial/geographic split added:** California excluded entirely from Stages
   1–3; ~10% non-CA CONUS spatial holdout, broadly distributed, strictly
   test-only (never in training/validation/tuning/normalization/early
   stopping/model selection); official spatial-holdout evaluation uses the 2025
   test period for comparability with the temporal test set.
7. **California transfer-learning split (Stage 4) added:** CA held out through
   Stages 1–3; Stage 4 fine-tunes on CA with an internal ~90/10 split
   (fine-tune-train/CA holdout); CA-specific normalization may be refit using
   only the CA fine-tuning training subset (not the CA holdout); transfer
   benefit is quantified by comparing the non-CA-trained model and the
   fine-tuned model, both evaluated on the CA holdout.
8. **Leakage-prevention rules made explicit:** all Stage 1–3 scalers (static,
   dynamic, target, any area-based target-scaling statistic) are fit only on
   development-training basins/period — never validation, temporal test,
   spatial holdout, or CA data; Stage 4 CA normalization updates use only the CA
   fine-tuning training subset.
9. **Loss and metrics separated**, where the draft treated them as one resolved
   item. Training loss stays open (depends on target-scaling outcome, §5/2K-G-G).
   Evaluation metrics are always computed in raw `m^3/s`; raw-space NSE is
   primary; KGE+components, PBIAS, peak magnitude error, and peak timing error
   are added; detailed event/high-flow metric design is deferred to its own
   near-term discussion.
10. **Hyperparameter table reframed** from "recommend now, adopt as-is" to an
    *initial seed config only* — the official Stage 1 benchmark requires a
    controlled W&B hyperparameter sweep (candidate dimensions: `seq_length`,
    hidden size, dropout, learning rate, batch size, possibly layer count),
    not yet run. Sweep/model-selection objective for now: validation raw-space
    NSE, with high-flow/event metrics logged as secondary diagnostics.
11. **W&B logging policy expanded** beyond config/provenance to include loss and
    validation curves, learning rate, epoch timing, run duration, GPU
    type/partition/GRES, and system/resource telemetry where available.
12. **Slurm policy reaffirmed as flexible/parameterized** (not a new decision,
    but restated as binding): no permanent hard-pin to one partition/GPU;
    resources actually used are recorded in the evidence bundle; allocation may
    increase later based on telemetry.
13. **Basin-set decision (2,752-basin floor, exclude `02299472`/`04073468`)
    reconfirmed unchanged** — this item from the original draft was approved
    as-is.
14. **Two new mini-milestones defined** (not executed in this patch):
    - **2K-G-F — Static Attribute Matrix Recovery + Audit**: inventory the
      local attribute source directory; check/document h2o/Moriah mirror
      status; use `Var description_gageii.xlsx` to interpret fields; recover
      richer CAMELSH/CARAVAN/HydroATLAS/static attributes; merge with useful
      existing GAGES-II fields; drop/encode non-numeric fields; audit
      missingness/ranges/units; checksum; propose a Stage 1 attribute policy
      for sign-off.
    - **2K-G-G — Target Scaling + Gap Policy + Lead-Time Feasibility Report**:
      inspect NH 1.13's actual installed code on Moriah (not public docs or
      assumptions) for target-normalization support, `nan_handling_method`
      behavior, masked-loss support, and window/sample-exclusion feasibility;
      quantify expected sample/window loss across `seq_length`∈{12,24,48,72}
      × lead time∈{1,3,6,12h}; record an explicit RTMA-interpolation decision.

**Explicitly not done this session (by design):** no code changed; no config
written; full 2,752-basin NH package not generated; no training run; no
Moriah or California data transfer; 2K-G-F and 2K-G-G not executed — only
scoped.

**Files changed:** `docs/stage1_scientific_baseline_design.md` (revised in
place — binding-decisions section, revised §1–§12, new §8b/§8c/§8d, new "New
mini-milestones" section, updated checklist and Status),
`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md` (this entry, replacing
the 2026-07-03 text in the same slot).

## 2026-07-03 Milestone 2K-G-D-A — static attribute artifact promoted out of `tmp`; h2o checksum verified

**Context.** Milestone 2K-G-D (same day, entry below) correctly identified the static
attribute file as an external, checksum-pinned generated artifact — not to be committed
to git — but left the canonical h2o copy resident under
`/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet` (a scratch-space path per
`docs/repo_policy.md`, not intended for long-lived canonical inputs) and left the h2o-copy
checksum **unverified** (no h2o/Moriah shell access from that session).

**Decision 1 — promote the canonical h2o copy to a stable project data path.**
`/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet` →
`/data42/omrip/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet`.
The `tmp/` path is now **historical/staged only** — retained on h2o as the
pre-promotion reference copy, not to be referenced by new work. The parquet itself
is **still not committed to git** (no change to that part of the 2K-G-D decision).

**Decision 2 — h2o checksum verification closed (user-run on h2o, reported this session).**
```
mkdir -p /data42/omrip/Flash-NH/data/static_attributes/gagesii_v001
cp /data42/omrip/Flash-NH/tmp/all_basins_merged.parquet \
   /data42/omrip/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet
sha256sum /data42/omrip/Flash-NH/tmp/all_basins_merged.parquet
sha256sum /data42/omrip/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet
```
Both paths returned `06a9eeda9e94261d0b1bb9f2c2f42cb6bf11b4c02745d7ed5867ef0e0c0ad0b1`
(`ls -lh`: `2.9M` both), matching the local repo-fixture checksum recorded at 2K-G-D.
This closes the "Evidence that must be pulled" item left open by 2K-G-D — the
tmp-vs-repo-fixture identity is now independently confirmed, not just assumed. No
further attribute-checksum verification is required before full 2,752-basin package
generation.

**Decision 3 — Moriah mirror path documented, not yet populated.**
`/sci/labs/efratmorin/omripo/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet`
is recorded as the intended Moriah-side mirror for when a Moriah build needs the
attribute file directly. Not yet copied or verified — non-blocking today because
Moriah packages so far have been transferred pre-built from h2o.

**Docs/code updated to the stable path (all four locations named `tmp/` before this
entry):** `docs/stage1_attribute_provenance.md` (canonical-path table, checksum
section, verification evidence, resolved-status note),
`reports/flashnh_basin_screening_v001/README.md` (tracked pointer),
`scripts/build_stage1_nh_package.py` (module docstring + `--attributes-csv` help
text — both now say "do NOT use the old tmp/ path"; `attributes_sha256` provenance
recording added at 2K-G-D is unchanged), `docs/FLASHNH_CURRENT_STATE.md` (current
milestone block + historical Smoke-0/1-era caveat annotated resolved, not rewritten).
Remaining historical mentions of the `tmp/` path elsewhere in
`FLASHNH_CURRENT_STATE.md` (Milestone 2K-G-B narrative) are left as period-accurate
history, with a resolved-status note added rather than being rewritten.

**Explicitly not done this session (by design):** parquet not committed to git; full
2,752-basin NH package not generated; no training run.

**Files changed:** `docs/stage1_attribute_provenance.md`,
`reports/flashnh_basin_screening_v001/README.md`,
`scripts/build_stage1_nh_package.py`, `docs/FLASHNH_CURRENT_STATE.md`,
`docs/decision_log.md` (this entry).

## 2026-07-03 Milestone 2K-G-D — attribute provenance closed + scientific baseline design gate opened

**Decision 1 — attribute source stays external/h2o-Moriah-resident, checksum-pinned;
not committed to git.**

Investigated both paths that had appeared inconsistently across docs since Milestone
2K-G-B/C: `reports/flashnh_basin_screening_v001/all_basins_merged.parquet` (repo-relative)
and `/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet` (h2o-staged). Findings:
- Local file exists (2.90 MiB / 3,037,889 bytes), gitignored (`reports/**`), never
  independently tracked in the current tree (was briefly tracked at commit `905f871`,
  then untracked by `f51b34a` "Tighten generated artifact tracking policy").
- 9,008 rows × 48 columns — the full GAGES-II reference-basin universe, not scoped to the
  2,752/2,843 Flash-NH candidates (builder subsets by `STAID` at load time).
- Required columns confirmed present: `DRAIN_SQKM`, `LAT_GAGE`, `LNG_GAGE`, `BFI_AVE`.
  `STAID` present (int64); `gauge_id` absent — expected, builder normalizes via
  `_norm_staid()` (zero-pad to 8 chars; round-trip confirmed lossless).
- sha256 (local copy): `06a9eeda9e94261d0b1bb9f2c2f42cb6bf11b4c02745d7ed5867ef0e0c0ad0b1`.
- Provenance: **generated**, not source, not manually curated — a deterministic,
  unfiltered merge of local GAGES-II CSVs (`US_data/attributes/attributes_gageii_*.csv`,
  also untracked) via `scripts/flashnh_basin_screening.py`. That script reads from a
  hardcoded absolute Windows path, so the merge is **not currently reproducible on
  h2o/Moriah** — the h2o copy depends on the 2026-06-30 manual staging.

Per `docs/repo_policy.md` → "Generated artifact policy" ("Git does not track generated
data products... regardless of size"), committing the parquet — even at ~3 MB — would
contradict the policy the repo already established by deliberately untracking this exact
class of file. **Resolution: option (b) from the 2026-06-30 entry below** — document as a
canonical, checksum-pinned external artifact. Full record: `docs/stage1_attribute_provenance.md`.

**Caveat — h2o-copy checksum not yet independently verified.** This session had no
h2o/Moriah shell access. The verification command
(`ssh flashnh-h2o "sha256sum /data42/omrip/Flash-NH/tmp/all_basins_merged.parquet"`)
is documented in `docs/stage1_attribute_provenance.md` and must be run, with the result
compared against the checksum above, before full 2,752-basin package generation.
**Superseded 2K-G-D-A (2026-07-03, entry above):** verification completed (PASS) and
the canonical copy promoted off `tmp/` to a stable path.

**Decision 2 — small tracked provenance pointer added under the existing README exception.**
`reports/flashnh_basin_screening_v001/README.md` added (small, curated, points to the
full provenance doc) under the pre-existing `!reports/**/README.md` gitignore exception.
While implementing this, found that exception was **non-functional**: `reports/**`
excludes the parent directories themselves, so git never evaluated the nested negation
patterns (`!reports/**/README.md`, `!reports/**/summary.md`, `!reports/**/manifest.json`)
against files inside them — a standard gitignore gotcha ("cannot re-include a file if a
parent directory is excluded"). Fixed by adding `!reports/**/` before the file-level
negations in `.gitignore` (Disk_volume_estimation). Verified with `git check-ignore -v`:
the three intended file classes (`README.md`, `summary.md`, `manifest.json`) are now
correctly un-ignored at any depth under `reports/`, while `*.parquet`, `*.csv`, `*.png`,
etc. remain ignored via their own separate patterns. This also repairs the `manifest.json`/
`summary.md` exceptions for *other* report directories (unrelated to this milestone) —
those files were not staged or committed here; only the new README was added.

**Decision 3 — builder now records the attribute file's own checksum in provenance.**
`scripts/build_stage1_nh_package.py` `_write_provenance()` now writes `attributes_sha256`
(computed from the actual `--attributes-csv` file used) into `run_provenance.json`, so
every future package build is self-verifying regardless of which of the two documented
paths supplied the file. Docstring and `--attributes-csv` help text updated to point at
`docs/stage1_attribute_provenance.md` instead of repeating an ambiguous default path.
Syntax-checked (`python -m py_compile`); not re-run end-to-end (requires h2o data, out of
scope for this session).

**Decision 4 — scientific-baseline design gate opened; `seq_length` framing corrected.**
New scaffold doc `docs/stage1_scientific_baseline_design.md` lists what must be decided
before the first scientific-baseline training run: dynamic input set (§1–2), static
attributes (§3), target cleaning/normalization (§4–5), forcing-gap policy for training vs.
Smoke 0/1 (§6, reusing the two candidates already identified in
`docs/stage1_neuralhydrology_preflight.md` §8.2), loss/metrics (§7), train/val/test
protocol (§8), `seq_length` + conventional hyperparameters (§9), W&B policy (§10), Slurm
partition/GRES parameterization (§11), and evidence bundle conventions (§12). Most items
are explicitly **OPEN** — this is a decision scaffold, not a final spec.

Prior entries (2026-07-02, below) framed "lookback-expansion tests (seq_length
72/168/336)" as the direct next milestone after attribute cleanup. **That framing is
superseded**: `seq_length` is one hyperparameter decided inside this design gate (§9),
not the milestone driver. `FLASHNH_CURRENT_STATE.md` updated accordingly.

**Explicitly not done this session (by design):**
- Full 2,752-basin NH package was **not** generated.
- No training was run.
- No large generated file was committed; local `reports/flashnh_basin_screening_v001/`
  contents (parquets, csvs, plots) remain untracked, as before.

**Files changed:** `docs/stage1_attribute_provenance.md` (new),
`docs/stage1_scientific_baseline_design.md` (new),
`reports/flashnh_basin_screening_v001/README.md` (new, tracked),
`.gitignore` (Disk_volume_estimation — negation-pattern fix),
`scripts/build_stage1_nh_package.py` (docstring + checksum recording),
`docs/FLASHNH_CURRENT_STATE.md`, `docs/decision_log.md` (this entry).

## 2026-07-02 Smoke 1 PASS — meteorology ingestion confirmed on Moriah

**Decision:** Accept Smoke 1 as a technical meteorology-ingestion PASS. This is NOT a
scientific baseline — seq_length, epochs, and basin count are chosen for verification only.

**Evidence (Slurm job 45370873):**
- Node: `catfish-04`; State: COMPLETED; ExitCode: 0:0; Elapsed: 00:01:41; MaxRSS: 1,380,944 KB
- Preflight before submission: PASS 72 OK / 0 FAIL
- Config accepted by NH 1.13: `dataset: generic`, `seq_length: 24`, `epochs: 3`, `loss: NSE`,
  8 dynamic inputs (`mrms_qpe_1h_mm`, `rtma_2t_K`, `rtma_2d_K`, `rtma_2sh_kgkg`,
  `rtma_10u_ms`, `rtma_10v_ms`, `mrms_qpe_1h_mm_gap`, `rtma_gap`)
- All 5 RTMA variables non-null for all 5 basins (confirmed in preflight)
- `rtma_2d_K` non-null confirms 2K-F-C-B dewpoint mapping fix carried through correctly
- Epoch 1: avg_loss 0.00422; Epoch 2: avg_loss 0.00360; Epoch 3: avg_loss 0.00335
  — all finite, monotonically decreasing; validation completed each epoch
- Run dir: `/sci/labs/efratmorin/omripo/Flash-NH/runs/flashnh_stage1_smoke1_0207_164941`
- Model weights: `model_epoch001/002/003.pt` (~83 KB each); optimizer states; TensorBoard events
- h2o audit (same package as Smoke 0): PASS, 0 errors, 5 expected qobs-NaN warnings

**seq_length: 24 rationale (confirmed working):**
Smoke 1 kept `seq_length: 24` (identical to Smoke 0) to isolate the dynamic-input expansion
(2 inputs → 8 inputs) from any lookback-window change. This makes failures easier to attribute.
The choice is validated: all 8 inputs load, normalize, and produce decreasing finite loss.
Lookback-expansion tests (`seq_length: 72`, `168`, `336 h`) are separate later milestones.

**Config comment discrepancy (minor):**
The config in the evidence bundle carries the stale comment
`# seq_length=72 (3 days): first step up from Smoke 0's 24 h.` — this comment was from a
build done before the comment patch (commit c3ce5df). The actual `seq_length: 24` value is
correct (confirmed by NH runtime log: `seq_length: 24` printed at training start). The
corrected builder now emits the accurate comment; any future package rebuild will be clean.

**Future Slurm improvement (deferred):**
Both sbatch templates (`run_stage1_smoke0/1_moriah.sbatch`) hard-pin `--partition=catfish
--gres=gpu:l4:1`. This prevents running on `salmon` (L40S) or `goldfish` (H200) without
editing the script. Record for future: add `PARTITION` and `GRES` variables at the top of
each sbatch so the GPU target can be changed without touching the rest of the script. Defer
until the reproducibility baseline (scientific baseline training) is established — changing
GPU hardware before that would add a confound.

**Remaining before scientific baseline:**
1. Attribute-source cleanup — `all_basins_merged.parquet` staged at h2o `tmp/`, not committed
2. Lookback-expansion smokes — seq_length 72/168/336 h (separate milestone, after attr cleanup)
3. Full 2,752-basin NH package — after attribute cleanup + lookback smoke PASS

## 2026-07-02 Smoke 1 operational corrections — preflight signature fix + seq_length policy

**Correction 1 — `load_attributes` keyword argument fix in preflight helper.**

During Smoke 1 preflight on Moriah, `scripts/check_stage1_nh_preflight.py` failed with:
```
load_attributes() got an unexpected keyword argument 'attribute_names'
```
Moriah NH 1.13's `neuralhydrology.datasetzoo.genericdataset.load_attributes` does not
accept `attribute_names=` as a positional keyword — the signature differs from what was
assumed when the script was written. Fix: use `inspect.signature(load_attributes)` to
detect whether `attribute_names` is a valid parameter. If present, pass it (forward-compat);
if absent (NH 1.13 Moriah), call `load_attributes(data_dir=pkg, basins=basins)` and verify
that all `cfg.static_attributes` appear as columns in the returned DataFrame.
Explicit column-presence check added regardless of which branch is taken.
Changed files: `scripts/check_stage1_nh_preflight.py` (source only).

**Correction 2 — Smoke 1 `seq_length` policy: keep 24 h, defer 72/168 h.**

Prior docs specified `seq_length: 72` for Smoke 1. Corrected policy: Smoke 1 keeps
`seq_length: 24` (identical to Smoke 0) so that only the dynamic-input variable set
changes between Smoke 0 and Smoke 1. This isolates the input-expansion change from
a lookback-window change, making failures easier to diagnose. Lookback-expansion
tests (`seq_length: 72`, `seq_length: 168`) are now separate named milestones after
Smoke 1 PASS, not part of Smoke 1 itself.
Changed files: `scripts/build_stage1_nh_package.py` (Smoke 1 config template),
`docs/stage1_neuralhydrology_preflight.md` (§7 seq_length note, §13 step 6),
`docs/FLASHNH_CURRENT_STATE.md` (2K-G-A milestone line).

**Note:** The Smoke 1 config currently on Moriah (generated from pre-patch builder) has
`seq_length: 72`. The package must be regenerated on h2o and re-transferred before
submitting Smoke 1 sbatch.

## 2026-07-02 Milestone 2K-G-C COMPLETE — Smoke 0 PASS on Moriah

**Decision:** Accept Smoke 0 as a technical plumbing PASS. Milestone 2K-G-C is closed.
This is NOT a scientific baseline — training parameters (2 epochs, `seq_length: 24`, 1
dynamic input) are chosen for plumbing verification only.

**Evidence (Slurm job 45370683):**
- Node: `catfish-05`; State: COMPLETED; ExitCode: 0:0; Wall time: 00:01:55
- PyTorch 2.7.0+cu128; CUDA available; NVIDIA L4 (23034 MiB)
- Package: `attributes/attributes.csv` found; 5 NC files found (h2o audit PASS, 0 errors)
- Config accepted by NH 1.13: `dataset: generic`, `head: regression`,
  `output_activation: linear`, `epochs: 2`, dates in `DD/MM/YYYY`
- Epoch 1 avg_loss 0.00577 (finite); validation PASS
- Epoch 2 avg_loss 0.00556 (finite); validation PASS
- Model weights saved: `model_epoch001.pt` + `model_epoch002.pt` (~77 KB each)
- Run dir: `/sci/labs/efratmorin/omripo/Flash-NH/runs/flashnh_stage1_smoke0_0207_153320`
- Slurm stdout ended with `=== done ===` (preflight + training + validation complete)

**h2o package audit facts (2026-07-02T11:44:43Z):**
- Package: `/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001`
- Result: PASS; Errors: 0; Warnings: 5 (qobs_m3s NaN counts per basin — expected)

**Technical plumbing PASS means:**
- NH GenericDataset loads the Flash-NH package format without error
- Forward pass, loss computation, and backward pass complete for all 5 basins
- Slurm/module/CUDA/env stack confirmed end-to-end on Moriah `catfish` partition
- Loss values are not scientifically meaningful (2 epochs, rain-only LSTM input)

**Remaining before scientific baseline training:**
1. **Smoke 1** — add 6 RTMA meteorology variables; `seq_length: 24`; confirm non-null RTMA
2. **Attribute-source cleanup** — `all_basins_merged.parquet` staged at h2o `tmp/`, not committed
3. **PyYAML on Moriah** — install in `flashnh-moriah` to enable preflight config checks
4. **Full 2,752-basin package** — after Smoke 1 PASS + attribute cleanup

## 2026-07-02 NH 1.13 compatibility patch — builder, auditor, preflight helper

**Decision:** Patch the Flash-NH Stage 1 NH pilot package generator to emit
NeuralHydrology 1.13 GenericDataset-compatible configs and package layout.
Manual Moriah-side edits were diagnostic only; the source is now the authoritative
emitter of correct configs. No generated outputs are committed.

**Root cause:** Manual Smoke 0 attempts on Moriah revealed that `build_stage1_nh_package.py`
generated several NH 1.13 incompatibilities:
- `dataset: GenericDataset` → NH 1.13 registry key is `dataset: generic`
- ISO date strings (`YYYY-MM-DD`) → NH 1.13 requires `DD/MM/YYYY` for all `_date` fields
- `num_epochs` → NH 1.13 uses `epochs`; `num_epochs` is a rejected key
- `shuffle: true`, `log_n_basins: 5` → rejected by NH 1.13
- Missing `head: regression`, `output_activation: linear` → required at train startup
- `attributes.csv` at package root → NH GenericDataset expects `data_dir/attributes/*.csv`
- Package-internal `slurm/` scripts used wrong partition (`gpu`), wrong invocation
  (`python -m neuralhydrology.training`); repo-level `scripts/run_stage1_smoke0_moriah.sbatch`
  is the correct Slurm entry point

**NH provenance note:** Local Python environment has no `neuralhydrology` installation.
Moriah NH 1.13 (installed via Slurm job `45365952`) is the sole authoritative runtime.
All compatibility targeting is based on Moriah NH 1.13 behavior confirmed interactively.

**Changes (source/scripts/docs only — no generated outputs):**
- `scripts/build_stage1_nh_package.py`: `_write_configs` now emits NH 1.13 compat configs;
  `_write_attributes` writes to canonical `attributes/attributes.csv` path; `_write_slurm`
  no longer called from `main()` (repo-level sbatch is the Slurm entry point)
- `scripts/audit_stage1_nh_package.py`: new `check_configs` section validates all NH compat
  keys; `check_structure`/`check_attributes` updated for `attributes/` canonical layout;
  `slurm/` checks removed
- `scripts/check_stage1_nh_preflight.py`: new lightweight diagnostic for Moriah post-transfer
  verification; NH-level checks (Config, load_attributes) guarded by import check; usable
  locally (structural/data only) and on Moriah (full NH checks)
- `scripts/run_stage1_smoke0_moriah.sbatch`: enhanced preflight block (`which nh-run`, date,
  SLURM_JOB_ID, Python/PyTorch versions, `attributes/attributes.csv` existence check)

**Next step:** Regenerate pilot package on h2o, re-audit, re-transfer, re-submit Smoke 0.

## 2026-07-01 Moriah env install PASS + pilot package transfer PASS

**Decision:** Accept Moriah env install (Slurm job `45365952`) and pilot package transfer
as PASS. Both are confirmed done. Smoke 0 is the next step (not done yet; 2K-G-C not yet
complete). Generated evidence (logs) remain on Moriah, not committed locally.

**Env install (job 45365952):**
- Script: `scripts/setup_flashnh_moriah_env.sbatch` (after manual module fixes, see below)
- Env prefix: `/sci/labs/efratmorin/omripo/Flash-NH/envs/flashnh-moriah`
- `nh-run` confirmed at `envs/flashnh-moriah/bin/nh-run`; `nh-run --help` lists valid modes
  (`train`, `continue_training`, `finetune`, `evaluate`)
- `neuralhydrology` imports OK; no `__version__` attribute (expected)
- Log ended with `=== done ===`. Matplotlib font cache message in stderr is harmless.

**Module fixes (binding for all future Moriah Slurm scripts):**
Initial sbatch run failed because `module` is not in PATH in non-interactive Slurm shells,
and `miniconda3` requires `spack/all` to be loaded first. Three corrections applied:
1. Source a module-system init file at job start if `module` is not already in scope.
2. `module load spack/all` before any other module.
3. Use exact module name `miniconda3/24.3.0-gcc-iqeknet` (not `miniconda3/24.3.0`).
Both `scripts/setup_flashnh_moriah_env.sbatch` and `scripts/run_stage1_smoke0_moriah.sbatch`
updated in this commit.

**Pilot package transfer (h2o → Moriah):**
- Source: `/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001/`
- Destination: `/sci/labs/efratmorin/omripo/Flash-NH/data/stage1_pilot_v001`
- Verified: 5 NC files under `time_series/`, `run_provenance.json` present,
  `configs/stage1_smoke0_nh.yml` present, `attributes.csv` present, size 19 MB.

## 2026-07-01 Milestone 2K-F-C: Corrected full-period curated forcing v001 PASS

**Decision:** Accept the corrected full-period curated forcing product v001 rebuild as PASS.
This closes the 2K-F-C-B schema correction loop and unblocks full 2,752-basin NH package
generation (pending Smoke 0 PASS and attribute-source cleanup — see separate gates).

**Build facts (from evidence bundle, locally at `tmp/stage1_curated_forcing_v001_corrected_fullperiod_evidence/`):**
- Product: `stage1_basin_hourly_forcings_v001`
- h2o location: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/stage1_basin_hourly_forcings_v001`
- Period: 2020-10-14T00:00:00Z – 2025-12-31T23:00:00Z
- Months processed: 63 / 63; basins built: 2,752 / 2,752; 0 failed
- Rows per basin: 45,720 (full period)
- Total MRMS gap-hours: 374,272 (= 136 × 2,752 — exact match)
- Total RTMA gap-hours: 5,504 (= 2 × 2,752 — exact match)
- Wall time: 51,932.6 s (14.43 h)
- Run start: 2026-06-30T10:08:53Z; run end: 2026-07-01T00:34:26Z
- Repo commit at run: `5f07d4b`

**Audit result (full-period mode): PASS**
- 2,752 / 2,752 basins checked; 45,720 rows per basin
- MRMS gap-hours/basin = 136 ✓; RTMA gap-hours/basin = 2 ✓
- Known RTMA gap timestamps: 2020-11-12T09Z and T10Z ✓

**Sample20 diagnostic: ALL PASS**
- 20 Parquets spot-checked; each 45,720 rows
- `mrms_qpe_1h_mm` non-null = 45,584 (= 45,720 − 136 MRMS gaps) ✓
- All RTMA variables non-null = 45,718 (= 45,720 − 2 RTMA gaps) ✓
- `rtma_2d_K` populated ✓ (confirms 2K-F-C-B dewpoint mapping fix)
- `rtma_weasd_kgm2` absent ✓ (confirms 2K-F-C-B schema removal)

**Generated evidence (not committed):**
- `tmp/stage1_curated_forcing_v001_corrected_fullperiod_evidence/` (local archive)
- Includes `build_summary.md`, `audit_summary.md`, `run_provenance.json`, `manifest.json`,
  `checksums.sha256`, `dataset_config.json`, `build.log`

**What this unblocks:** Full 2,752-basin NH package generation now has a valid corrected
forcing library input. Remaining gates before full NH package: (1) Smoke 0 PASS;
(2) attribute-source cleanup (staged `all_basins_merged.parquet` not committed).

## 2026-06-30 Milestone 2K-G-C-A: Moriah GPU/Conda/Slurm preflight facts recorded

**Decision:** Record real Moriah/HURCS facts gathered via interactive `ssh`/`srun`
reconnaissance, and prepare (but not run) two Slurm templates. This is **preflight
documentation and script preparation only** — no job was run on Moriah, the env is not
installed, the pilot package was not transferred, and Smoke 0 was not attempted. 2K-G-C
is not complete; only 2K-G-C-A.

**Facts recorded (see `docs/stage1_neuralhydrology_preflight.md` §10.6 for full detail):**
1. Login node `moriah-gw-01`; lab storage `/sci/labs/efratmorin/omripo/Flash-NH` with
   subdirs `repos, envs, data, runs, logs, slurm, evidence`. Do not rely on
   `/sci/home/omripo` inside Slurm jobs.
2. Slurm partitions confirmed via `sinfo`: `catfish` (L4, 7-day limit, chosen for
   Smoke 0), `salmon` (L40S), `goldfish` (H200), `dogfish` (A100, drained at check time),
   `glacier` (CPU default).
3. Working interactive allocation:
   `srun --partition=catfish --gres=gpu:l4:1 --cpus-per-task=4 --mem=16G --time=00:10:00 --pty bash`.
4. On allocated node `catfish-05`: L4 GPU, 23034 MiB; `nvidia-smi` requires
   `module load nvidia/580.95.05` (reports driver 580.95.05 / CUDA 13.0); toolkit
   `module load cuda/12.8.1` confirmed (`nvcc` → 12.8, V12.8.93).
5. Conda is module-gated; compute allocations auto-load `miniconda3/24.3.0-gcc-iqeknet`.
   Moriah env must be a **prefix env** (`conda create -p ...`) under the Flash-NH project
   root, not a named env and not under `/sci/home`.

**Scripts prepared (not run):**
- `scripts/setup_flashnh_moriah_env.sbatch` — env install on `catfish`. Leaves the
  PyTorch CUDA wheel choice as an explicit TODO rather than guessing a wheel tag, since
  the driver-reported CUDA (13.0) and loaded toolkit (12.8.1) differ and the actual
  compatible wheel was not verified.
- `scripts/run_stage1_smoke0_moriah.sbatch` — Smoke 0 on `catfish`. Chooses
  `nh-run train --config-file ...` (upstream NH console-script entry point) as the first
  invocation to try, with `python -m neuralhydrology.nh_run train` documented as the
  fallback. Explicitly does **not** use `python -m neuralhydrology.training` — the
  invocation baked into `scripts/build_stage1_nh_package.py`'s `_write_slurm` helper —
  which is flagged as likely incorrect and unverified. Reconciling that generator
  function is a follow-up, not done in this milestone.

**Transfer procedure documented (not executed):** `scp` from h2o
`/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001/` to Moriah
`/sci/labs/efratmorin/omripo/Flash-NH/data/stage1_pilot_v001/`, verified by NC file count
(expect 5), `run_provenance.json` presence, and package size (~25 MB). No checksum
manifest exists for this package, so file-count/manifest-presence is the practical check.

**Not done:** h2o jobs, Moriah jobs, env install, package transfer, Smoke 0, 2K-G-C
completion.

## 2026-06-30 Milestone 2K-G-B h2o validation: NH pilot package PASS

Audit result: PASS — 0 errors, 5 warnings, 217 OK checks.
Package: `/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001/`
Build time: 4.2 s; wall timestamp: 2026-06-30T12:38:35Z.

**Findings and decisions:**

**1. 5-basin corrected pilot is sufficient for package-builder validation.**
All 5 basins pass all structural, gap-count, and dewpoint-fix checks. The builder and
auditor are validated. Full 2,752-basin package generation is a separate, authorized step.

**2. Gap-fill report matches expected counts exactly.**
MRMS: 136 NaN → 0.0 mm per basin (all 5). RTMA: 2 NaN → linear interp per variable per
basin (all 10 RTMA variables, all 5 basins). No unexpected gaps introduced by reindex.

**3. qobs NaN preserved exactly; 5 warnings are expected.**
Warnings are informational: qobs NaN counts of 515, 6,751, 12,088, 3,035, 6 for the five
basins. These are the missing-discharge gaps from the target package v001. NH loss-masks
these at training time. No action needed.

**4. rtma_2d_K non-null == 45,720 confirmed per NC.**
The 2K-F-C-B dewpoint mapping fix (`d2m` → `2d` in the forcing builder) is confirmed to
have propagated correctly into the NH package. This check is retained in the auditor
permanently for any future package rebuild.

**5. Static attribute file not committed to git — cleanup gate established.**
`reports/flashnh_basin_screening_v001/all_basins_merged.parquet` is not tracked in git
(confirmed with `git ls-files` on h2o). Builder used a manually staged copy at
`/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet`. The pilot PASS is valid.
Resolution options before full-scale packaging:
  (a) Commit the parquet to the repo (adds ~1–2 MB to git history; clean path).
  (b) Document it as a canonical h2o-resident file at a fixed path, with explicit
      provenance note in `--attributes-csv` docs and run_provenance.json.
This is a cleanup gate, not a scientific blocker.

**6. Next milestone is 2K-G-C: Moriah transfer + NH environment preflight + Smoke 0.**
Package is ready. Transfer via `scp`. No scientific training; Smoke 0 is plumbing/ingestion
verification (seq_length=24, 2 epochs, 5 basins, rain-only). Smoke 0 PASS = NH environment
and package format confirmed compatible.

## 2026-06-30 Milestone 2K-G-B: NH package builder and auditor design decisions

Scripts implemented: `scripts/build_stage1_nh_package.py`, `scripts/audit_stage1_nh_package.py`.
Status: IMPLEMENTED (local syntax PASS); h2o run pending.

**1. Attribute source: `reports/flashnh_basin_screening_v001/all_basins_merged.parquet`.**
This file is committed to the repo and all 5 pilot basins confirmed present with required
columns (`DRAIN_SQKM`, `LAT_GAGE`, `LNG_GAGE`, `BFI_AVE`). `--attributes-csv` accepts
`.parquet` or `.csv`; STAID column (int64) normalized to 8-char zero-padded string.
All available columns (not just the 4 required) are written to `attributes.csv` — NH
reads only the columns listed in `static_attributes` config at runtime.

**2. All 14 NC variables: 11 forcing data + 2 gap flags + qobs_m3s.**
`rtma_sp_Pa` is included in the NC (not excluded) so it is available for Smoke 2 without
rebuilding the package. It is excluded from the `dynamic_inputs` list in `stage1_smoke1_nh.yml`.

**3. Gap flags stored as float32 (0.0/1.0), not bool.**
NH GenericDataset expects numeric input arrays. Bool xarray variables may cause issues with
NH normalization. Explicitly converting gap flags to float32 in the builder.

**4. Atomic NC writes (tmp + rename).**
Same pattern as target builder: write to `{STAID}.nc.tmp`, then rename. Avoids partial-write
files if the builder is interrupted.

**5. Auditor checks mrms_qpe_1h_mm_gap sum == 136 and rtma_gap sum == 2 per basin.**
These are the expected gap counts from the corrected v001 forcing library. A mismatch would
indicate a gap-fill bug or a wrong forcing source directory.

**6. Auditor checks rtma_2d_K non-null == 45720 explicitly.**
This check directly confirms that the 2K-F-C-B dewpoint mapping fix (`d2m` → `2d`) was
correctly carried through to the NH package NC files. If the old mapping bug recurs in a
future rebuild, this check will catch it.

## 2026-06-30 Milestone 2K-G-A corrections: Smoke design and gap-fill policy revision

Corrections to the 2K-G-A preflight design (commit `fa6754b`) before 2K-G-B implementation.
No code changes; docs-only patch.

**1. Smoke 0 `seq_length`: 336 h → 24 h; add `predict_last_n: 1`.**
Smoke 0 is a pure plumbing/ingestion test, not a scientific baseline. 14-day lookback is
unnecessary overhead for verifying that NH loads the package and produces finite loss.
24 h minimises runtime and memory before package-loading is proven. `seq_length: 336` is
reserved for later hyperparameter testing.

**2. Smoke 1 `seq_length`: 24 h (revised — see 2026-07-02 correction entry).**
First meteorology smoke keeps `seq_length: 24` to isolate input expansion from lookback
change. `seq_length: 72`/`168` are later dedicated lookback-expansion tests; 336 h is a
later hyperparameter candidate after those pass.

**3. MRMS gap-fill policy: Smoke 0/1 pilot policy only — not final scientific training policy.**
Precipitation is the primary forcing driver; silently treating archive gaps as true no-rain
must not carry into scientific baseline training. For final training, evaluate:
- window/sample exclusion (exclude training windows that intersect MRMS gap hours —
  do NOT remove rows from the NC file; the 45,720-h `date` coordinate stays aligned);
- or a deliberately tested NH `nan_handling_method`.
The 0.0 mm fill + gap flag strategy is accepted for Smoke 0/1 only.

**4. RTMA gap-fill: linear interpolation (2 hours) is accepted as pilot/package policy;
review before final scientific training.**

**5. 2K-G-B unblocked from full rebuild wait.**
The 5-basin NH pilot package builder can be implemented and tested now, using the
already-passing corrected 5-basin forcing pilot. Full-scale package generation (2,752
basins) waits for the full rebuild PASS, but the 5-basin builder and audit do not.

## 2026-06-30 Milestone 2K-G-A: NeuralHydrology Pilot Package Preflight Design

Design frozen in `docs/stage1_neuralhydrology_preflight.md` (Part I). Key decisions:

**1. Package format: GenericDataset single NC per basin.**
One NC per basin with all dynamic vars (forcings + gap flags) + `qobs_m3s` target on
a shared `date` coordinate. Matches Milestone 2G format proven with NH, avoids a
custom dataset class. Float32 values, `_FillValue=-9999.0`, no tz offset in coordinate.

**2. Gap-fill policy for NH package (binding for v001).**
- MRMS gaps (136 h / basin, 0.30%): fill with 0.0 mm (conservative no-rain assumption)
- RTMA gaps (2 h / basin, 0.004%): fill with linear interpolation (2 hours; both neighbors always available)
- Gap flags (`mrms_qpe_1h_mm_gap`, `rtma_gap`) retained as explicit dynamic inputs
- Do NOT rely on NH `nan_handling_method` as the primary strategy; pre-fill in the package builder
- Rationale: transparency — NaN in dynamic inputs is dangerous in LSTM by default; pre-fill is
  auditable in the package file; gap flags preserve the information signal

**3. Smoke levels.**
- Smoke 0 (rain-only technical): mrms_qpe_1h_mm + gap flag; 5 basins; 2 epochs; purpose is
  NH load/train verification only, not a scientific model
- Smoke 1 (minimal meteorology): + rtma_{2t,2d,2sh,10u,10v} + rtma_gap
- rtma_sp_Pa: include in NC file (for future use), exclude from Smoke 1 dynamic_inputs
  (large magnitude ~70k–101k Pa; defer normalization review to Smoke 2)

**4. Train/val/test split.**
Train: 2020-10-14 – 2022-12-31 | Val: 2023 | Test: 2024-2025
Rationale: 2024–2025 is the quasi-operational period; hold out entirely. Val is 2023
for generalization monitoring; contains varied seasonality.

**5. NH setup: clean upstream clone, no fork until specific limitation demonstrated.**
Old Flash-NH fork is abandoned. All custom logic lives in: NH YAML configs (in this repo),
package builder script, and future `src/flashnh/` custom classes. Fork only when a
config-layer workaround is exhausted.

**6. Moriah layout.**
`/sci/labs/efratmorin/omripo/Flash-NH/{repos,envs,data,runs,logs,slurm,evidence}`
Blocking unknown: GPU partition name, CUDA version — must check Moriah wiki and `sinfo`.

## 2026-06-30 Milestone 2K-F-C-B: Curated Forcing v001 Schema/Mapping Correction

Full-period build (2,752 basins × 45,720 h) structurally passed on h2o (2026-06-30,
commit `addfdd2`, 14.49 h wall). Post-build non-null check found two all-NaN variables,
triggering a schema correction before certification.

**Schema findings:**

| Variable | Non-null (5 sampled basins) | Decision |
|---|---|---|
| `rtma_2d_K` | 0 / 45,720 | **Retain** — mapping bug fixed (`d2m`→`2d`) |
| `rtma_weasd_kgm2` | 0 / 45,720 | **Remove** — `weasd` absent from all 63 source months |
| `rtma_2t_K` | 45,718 / 45,720 | Retain (normal) |
| `rtma_sp_Pa` | 45,718 / 45,720 | Retain (normal) |

**Decisions (all binding for v001):**

1. **Dewpoint retained, mapping corrected.** Source variable is `2d` (`dewpoint_temperature_2m`),
   not `d2m`. Confirmed present with `recommended_for_initial_model=True` in all 5 sampled months.
   Both builders updated: `"2d" → "rtma_2d_K"`.

2. **`rtma_weasd_kgm2` removed from v001 schema.** `weasd` is absent from all 63 monthly
   source chunks. RTMA precipitation (`ACPC01`) is not present in the RTMA CONUS source.
   Precipitation is supplied by MRMS QPE; no RTMA precip column is added. `rtma_weasd_kgm2`
   is now in `_FORBIDDEN_COLS` in the auditor — its presence in output is a FAIL.

3. **Full-period structural build is schema-superseded, not failed.** Gap counts (136 MRMS,
   2 RTMA per basin), row counts (45,720), and checksums were correct. The product correctly
   reflects the source data; the errors were a missing dewpoint (now fixed) and a spurious
   NaN column (now removed). A corrected 5-basin full-period pilot on h2o is required before
   the full 2,752-basin rebuild is authorized.

4. **Auditor non-null coverage checks added.** Full-period mode now verifies exact non-null
   counts: `mrms_qpe_1h_mm` → 45,584; each RTMA var → 45,718. Single-month mode: not-all-NaN
   guard for all data variables.

5. **`build.log` caveat.** An accidental second launch was stopped early after the first PASS.
   Post-interruption full-period audit PASS confirmed the product was not corrupted. `build.log`
   may contain aborted-rerun lines after the first complete PASS block.

**Corrected v001 schema:** 1 MRMS + 10 RTMA + 2 gap flags = 13 columns total (was 14).

**Evidence:** `tmp/stage1_curated_forcing_v001_schema_issue_evidence/` (not committed).

## 2026-05-06

- Confirmed GFS `.idx` byte-range extraction end-to-end; the acquisition path is validated and frozen except for plotting.
- Confirmed IFS 00/12 UTC MARS retrievals succeed, while 06/18 UTC remain unresolved and should stay open as an access/request issue.
- Confirmed IMERG NC4 download is valid; crop logic still needs repair and final nonzero selected-CONUS confirmation.
- Retained RTMA despite size/time cost because it is scientifically important for the Stage 1 pipeline.

## 2026-05-06 IFS Stream Investigation

- Tested `oper/fc` requests for 06 UTC and 18 UTC on 2023-01-01 with `area` subset and without `area`; all returned `MARS_EXPECTED_FIELDS` with 0 retrieved fields.
- Tested `oper/fc` with the current variable set at `step=0` and `step=0/to/24/by/1`; both area-subset and full-domain forms failed for 06 UTC and 18 UTC.
- Tested `scda` alternatives with a minimal `2T` request at `step=0`.
- `scda/type=fc` succeeded for both 06 UTC and 18 UTC.
- `scda/type=an` succeeded for both 06 UTC and 18 UTC.
- `scda/type=cf` failed with `MARS_EXPECTED_FIELDS` and 0 retrieved fields.
- The area subset `50/-126/24/-66` did not explain the oper failures.
- **Stream fix implemented**: 00/12 UTC use `oper/fc`, while 06/18 UTC use `scda/fc`.
- Provisional recommendation: use the deterministic `scda` path for historical 06/18 UTC retrievals; keep `oper` as the working path for 00/12 UTC and do not assume only 2 historical IFS cycles exist.

## 2026-05-06 IFS Resolution Comparison

- Tested 2023-01-01 historical retrievals at two grid resolutions:
  - **0.25/0.25**: current configuration
  - **0.1/0.1**: proposed higher resolution
- For cycles 00 UTC (oper/fc) and 06 UTC (scda/fc), tested both minimal requests (1 variable, 1 step) and full requests (7 variables, 25 steps).
- **Results**: Both resolutions retrieved successfully with 100% pass rate.
  - 0.25/0.25: ~17.9 MB total for both cycles (8.9 MB per cycle average)
  - 0.1/0.1: ~110.5 MB total for both cycles (55.3 MB per cycle average)
  - Ratio: 0.1/0.1 is ~6.2× larger
- **Timing**: Higher resolution added ~5–15 seconds per request but remained well within operational tolerance.
- **Recommendation**: Adopt **0.1/0.1 resolution** to align with IFS's scientific value (higher resolution than GFS).
  - Justification: Estimated annual burden ~80 GB (acceptable for 2-year window); retrieval time penalty negligible; area subset remains supported.
  - Contingency: Revert to 0.25/0.25 requires single config change if burden becomes untenable.
- **Decision**: Update `IfsMarsConfig.grid` to `0.1/0.1` and document stream logic in code comments.

## 2026-05-07 IFS 0.1-Degree Estimate Verification

- Verified estimate inputs without changing IFS retrieval logic:
  - 00/12 UTC: `oper/fc`
  - 06/18 UTC: `scda/fc`
  - `grid=0.1/0.1`, `area=50/-126/24/-66`, 7 variables, `step=0..24`, 4 cycles/day.
- Recomputed period: 2020-10-14T00:00:00 to 2025-12-31T23:59:59 (inclusive, 1,905 days; 7,620 cycles).
- Empirical sample bytes per cycle (full request, from resolution test): **54,920,250 bytes**.
- Bytes per day (4 cycles): **219,681,000 bytes** (~219.681 MB/day, ~209.505 MiB/day).
- Full-period raw download estimate: **418,492,305,000 bytes** (~418.492 GB, ~389.751 GiB).
- Full-period retained raw estimate: **418,492,305,000 bytes** (same as download estimate under current workflow assumptions).
- Derived basin-average estimate (9,000 basins; hourly; 7 vars; float32 parquet): **11,521,440,000 bytes** (~11.521 GB, ~10.730 GiB).
- Estimated acquisition time (using measured full-request mean cycle time: (54.40s + 42.36s)/2 = 48.38s):
  - ~193.52s/day (~3.23 min/day)
  - ~368,655.6s total (~102.40 h, ~4.27 days) if executed sequentially.
- Validation of prior wording: **"~80 GB/year" is approximately correct in decimal units**.
  - Recomputed value: **80.184 GB/year** (or **74.677 GiB/year** binary).

## 2026-05-07 IMERG Crop And Preview Plot Repair

- Repaired IMERG CONUS crop handling for dynamic coordinate layouts and dimension order, including `time,lat,lon`, `time,lon,lat`, `lat,lon`, and `lon,lat` forms.
- Added robust crop logging for IMERG:
  - original dims and coordinate names
  - original lon/lat bounds
  - cropped lon/lat bounds
  - cropped shape and min/max/mean/nan_pct
- Added hard failure when IMERG crop result is empty and when `selected_conus_bytes` is zero.
- Verified targeted IMERG validation on 2023-01-01 (`3B-DAY-L.MS.MRG.3IMERG.20230101-S000000-E235959.V07B.nc4`):
  - `selected_conus_bytes=624000` (nonzero)
  - crop bounds `lon=[-125.950, -66.050]`, `lat=[24.050, 49.950]`
  - crop shape `(260, 600)`
- Repaired preview plotting axes/orientation to use true lon/lat extent and north-up orientation logic.
- Added preview bounds validation logging (`preview_bounds_validation=PASS/FAIL`) and summary payloads.
- Verified preview bounds validation passed for:
  - IMERG: PASS
  - GFS: PASS
  - IFS: PASS
- Generated run artifacts under `reports/audit_2026_04_29/run_07_imerg_plot_repair/` with lightweight review bundle (no raw NC4/GRIB files).

## 2026-05-09 Final All-Source Acquisition Audit

- Executed unified 24-hour acquisition audit (2023-01-01) in dry-run mode to validate all 7 implemented datasources without large downloads.
- Orchestration script: [scripts/run_final_all_source_audit.py](../scripts/run_final_all_source_audit.py).
- Audit outputs under `reports/final_all_source_audit_2026_05/`:
  - **24-hour summaries**: `final_audit_summary.{json,csv,md,html}` + `datasource_matrix.{csv,md}`
  - **Decision-support plots**: `storage_breakdown_by_source.png`, `reduction_waterfall_by_source.png`, `download_time_vs_size.png`, `availability_timeline.png`, `crop_validation_overview.png`
  - **Previews & request specs**: organized by source in `previews/` and `request_specs/` directories
  - **Lightweight review bundle**: `review_bundle/` with representative artifacts, logs (truncated), manifests, and docs
- Validation status: All sources validated with current request logic; no architecture changes applied.
- 7-day stability audit attempted for subset (MRMS, RTMA, GFS, IFS, IMERG) but dry-run unable to cache full 7-day sample; logic implemented and ready for real-run.
- Final recommendation sections added to summary markdown with operational stack priorities:
  - **Stage 1**: MRMS + RTMA (high-priority, smallest acquisition burden)
  - **Stage 2**: ERA5-Land + GDAS + IMERG Late Daily (medium-priority, moderate burden)
  - **Stage 3**: GFS + IFS (low-priority, highest burden; IFS uses 0.1/0.1 grid with stream split logic)
- Caveats: External data provider availability, credential lifecycle, and throughput variance remain operational (not logic) issues.

## 2026-06-20 Stage 1 Forcing Throughput Optimization (Milestone 2K-D)

**D1 — Serial extraction optimization (commit `3ff4965`):**
- Pre-grouped the weight DataFrame into a `{STAID: (row_idx, col_idx, norm_w)}` dict at startup,
  eliminating 90,816 O(N) scans per RTMA-hour and shifting per-basin-hour lookup to O(1).
- Replaced 7 sequential `np.percentile` calls with one batched call (635,712 redundant sort passes
  eliminated per RTMA-hour).
- Measured result: `extraction_median_s` 91.976 s → 2.17 s/hr (**24.7× speedup**).
- Bottleneck fully shifted to S3 download. D2 process-workers judged unnecessary and **deferred**.

**Download-worker sensitivity benchmark (48h RTMA-only, 2,752 basins):**
- dw2 → dw16 scanned: individual download time increases (31 → 45 s/file) due to S3 bandwidth
  sharing, but wall-clock decreases via prefetch concurrency.
- dw16 = 570.5 s wall → 6.29 days projected (GREEN vs 14-day target, but not compelling alone).

**Outer-parallelism x2 (2 chunks × dw8, commit `cf8db74`):**
- Parent wall 736 s → 4.057 days projected — **YELLOW** (partial scaling; insufficient alone).
- Decision: do not proceed with x2.

**Outer-parallelism x3 (3 chunks × dw6, commit `a275296`):**
- Parent wall 826 s → 3.035 days projected — **USEFUL GREEN** (within acceptable range).
- All 3 chunks: `all_pass=True`, 48/48 hours, 1,453,056 rows each.
- Decision: **stop optimization here**.

**Final decisions (all binding):**
1. Full-period launch configuration: **3 concurrent chunk processes × 6 download workers each**
   (18 total S3 connections). Splits 63 months into 3 groups (~21 months each).
2. D2 process-workers: **deferred indefinitely.** Extraction is 2.17 s/hr; download dominates.
3. x4 outer-parallelism: **not recommended.** S3 contention risk; marginal gain; x3 is sufficient.
4. `run_stage1_forcing_fullperiod_h2o.sh` needs outer-parallel group support before Phase 2 launch.
5. All h2o paths remain under `/data42/omrip/Flash-NH/` (system `/tmp` prohibited).

## 2026-06-20 Stage 1 Forcing — 2K-E Pre-Launch Patch

**Goal:** Enable 3-way outer parallelism without a new launcher script.

**Changes applied (pre-launch patch, not yet run):**

- `GROUP_ID=A|B|C` env var added to `run_stage1_forcing_fullperiod_h2o.sh`; filters the 63-month
  `MONTH_LIST` to the group's sub-range before the loop. Empty `GROUP_ID` preserves original
  sequential all-63-month behaviour.
  - Group A: 2020-10 → 2022-06 (21 months)
  - Group B: 2022-07 → 2024-01 (19 months)
  - Group C: 2024-02 → 2025-12 (23 months)
- `DRY_RUN=1` mode prints the selected month list and extractor command template, then exits.
  Used to confirm group month counts before committing to a multi-day run.
- Per-group run logs: `manifests/group_{a,b,c}_run_log.txt` (independent; no write conflicts).
- Path safety guard: launcher fails immediately if `FORCING_ROOT` does not begin with
  `/data42/omrip/Flash-NH/`.
- `TMPDIR` redirected to `/data42/omrip/Flash-NH/tmp/tmpdir_flashnh`; never writes to system `/tmp`.
- `${FORCING_ROOT}/logs/` created at startup for screen `tee` targets.
- `report_stage1_forcing_progress_h2o.sh` Section 1 updated to scan all three group logs.

**Decision:** Do not launch extraction until this commit is on h2o and dry-run is confirmed PASS.

## 2026-06-24 Stage 1 Forcing — Full-Period Extraction Audit Acceptance

**Decision:** Accept the full-period MRMS+RTMA forcing extraction as **PASS_WITH_CAVEATS**.
No rerun required.

**Basis:**

- 63/63 monthly chunks `all_pass=True`; 0 failures across Groups A/B/C (PASS=21/19/23).
- 1,509,422,464 combined rows; 0 row-count formula mismatches (11 RTMA vars x n_basins x successful_hours).
- Schema: `rtma_10wdir_absent=True` and `rtma_orog_absent=True` confirmed for all 63 months.
- 138 missing hour-products across 20 months; all `not_in_s3` (permanent S3 archive absences).
  MRMS: 136 hours; RTMA: 2 hours (2020-11-12T09Z and T10Z - newly discovered in audit).
- 0 product-synchronized gaps; 0 unexpected warnings.
- MRMS 24h window impact: 949 / 45,697 possible windows (2.08%).
- Evidence: `tmp/stage1_forcing_fullperiod_evidence_20260624T060504Z.tar.gz` (local, not committed).
- Audit tables: `tmp/stage1_forcing_fullperiod_postrun_audit_20260624T060504Z/` (local, not committed).

**Caveats recorded:**

1. **Two-commit provenance:** 2020-10 used extractor commit `194a489` (Phase 1 run);
   62 other months used `7e43760` (D1-optimized full-period extractor). Both pass all 12
   validation checks - documentation caveat only, no functional inconsistency.
2. **MRMS not_in_s3 gaps:** 136 missing MRMS hours are permanent S3 absences. Gap policy:
   preserve as NaN in raw curated product; isolated 1h gaps may be interpolated in derived
   package layers only (per `docs/stage1_forcing_fullperiod_postrun_audit_plan.md section 6`).
3. **RTMA gap discovery:** 2 RTMA hours missing in 2020-11. Not anticipated prior to audit.
   Month remains `all_pass=True`; no corrective action warranted.

**This acceptance does not authorize** curated forcing product v001 assembly (requires
visual QC gate) or NeuralHydrology package assembly or model training.

**Full result:** `docs/stage1_forcing_fullperiod_audit.md`

## 2026-06-25/28 Stage 1 Forcing — Pilot Visual QC PASS

**Decision:** Accept the pilot visual QC evidence as **PASS** for the 6-case basin-timeseries
pilot and the 2-case spatial MRMS smoke. This is a technical/rendering PASS and a scientific
QC evidence improvement. It is **not a final full forcing certification**.

**Basin-timeseries pilot (6/6 OK, 2026-06-25):**

- Cases: VQC-001, VQC-004, VQC-007, VQC-009, VQC-012, VQC-020.
- Time-series rendering, MRMS gap labeling (gray bars), RTMA gap labeling (orange shading),
  qobs hydrograph alignment, VQC-001 period-boundary clip annotation — all pass.
- h2o output: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod_visual_qc_pilot_20260625T123337Z`
- Generated GIF/PNG/CSV/manifest outputs are not committed.

**Spatial MRMS smoke (VQC-009 + VQC-012, 2026-06-25/28):**

- Script: `scripts/generate_fullperiod_spatial_mrms_qc.py`
- Both cases: `basin=Y`, `gauge=Y` (basin polygon and gauge marker rendered).
- Cartopy unavailable on h2o — plain lon/lat axes with pcolormesh raster used. No basemap.
  This is sufficient for spatial placement QC; not a rendering blocker.
- MRMS lon normalization (0–360 → −180–180) applied in script; CAMELSH CRS auto-assigned
  EPSG:4326 (shapefile has no `.prj`; bounds confirmed geographic).

| Case | Observation | Interpretation |
|---|---|---|
| VQC-012 (08155541, small flashy TX) | Strong near-basin rainfall at max-hour | Consistent with sharp qobs response; no alignment failure |
| VQC-009 (09484000, SW monsoon AZ) | Patchy convective rainfall near/partly over Sabino Creek | Weak qobs response plausible (partial spatial overlap); not an extraction failure |

**h2o output directories:**
- VQC-012: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod_spatial_mrms_qc_smoke_20260625T142012Z`
- VQC-009: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod_spatial_mrms_qc_smoke_20260625T142332Z/VQC-009/`

**Scope of this acceptance:**
- Authorizes proceeding to curated forcing product v001 design.
- Does **not** authorize skipping the remaining 15 cases if reviewer finds the pilot evidence
  insufficient for full certification.
- Does **not** authorize NeuralHydrology package assembly or model training.
- Generated PNG/GIF/CSV/summary outputs remain under `tmp/` and must not be committed.

**Full evidence:** `docs/stage1_forcing_fullperiod_visual_qc_animation_plan.md`

## 2026-06-29 Stage 1 Forcing — Milestone 2K-F-A: Curated Product v001 Design

**Decision:** Freeze the curated forcing product v001 contract. No data is built in this
milestone. Builder and auditor implementation are deferred to Milestone 2K-F-B.

**Design decisions (all binding for v001):**

1. **Format: wide Parquet per basin.** One row per hour; one column per variable. The monthly
   extraction Parquets (long format) remain unchanged. The per-basin product is a separate
   derived format chosen for NH DataLoader compatibility.
2. **Schema: 12 data columns + 2 gap-flag columns.** 1 MRMS variable (`mrms_qpe_1h_mm`) +
   11 RTMA variables (9 dynamic + `vis` + `ceil`). Gap flags: `mrms_qpe_1h_mm_gap` (bool)
   and `rtma_gap` (bool). `10wdir` and `orog` excluded (absent from S3 in all 63 months).
3. **Gap policy: NaN preserved, no imputation, no row dropping.** Known gaps (136 MRMS hours,
   2 RTMA hours) are NaN in value columns and `True` in gap-flag columns. Every gap hour
   has a complete row in the hourly index.
4. **Smoke test month: 2020-11.** Chosen because it contains the 2 known RTMA gap hours
   (2020-11-12T09Z/T10Z) and 0 MRMS gaps — best stress test of RTMA gap handling.
5. **Product name and path confirmed:** `stage1_basin_hourly_forcings_v001` under
   `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/stage1_basin_hourly_forcings_v001/`
   (full build); smoke under `tmp/stage1_basin_hourly_forcings_v001_smoke_<TIMESTAMP>/`.

**All five open choices resolved (2026-06-29 follow-up patch).**

**Full design:** `docs/stage1_curated_forcing_product_v001_design.md`

## 2026-06-29 Stage 1 Forcing — Milestone 2K-F-A: Open Choices Resolved

**OC-1 — Script naming:** Builder: `scripts/build_stage1_curated_forcing_basin_parquets.py`;
auditor: `scripts/audit_stage1_curated_forcing_basin_parquets.py`. Legacy name
`build_stage1_forcing_basin_ncs.py` is retired. Rationale: product format is wide Parquet;
the future NH-package builder (separate milestone) will create NetCDFs.

**OC-2 — Full-build output location:** First build stays under
`/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/stage1_basin_hourly_forcings_v001/`.
Promotion to `/data42/hydrolab/Data/Flash-NH_data/` is a separate explicit gate after
full audit, checksums, and evidence-bundle review.

**OC-3 — RTMA gap flag granularity:** One shared `rtma_gap` boolean column for v001.
Known RTMA gaps are whole-product-hour absences (2020-11-12T09Z/T10Z), not variable-specific
decode failures. The auditor must check per-variable completeness and fail if variable-specific
missingness appears outside known product-hour gaps.

**OC-4 — `vis` and `ceil` inclusion:** Include all 11 extracted RTMA variables in the
curated product. Curated product preservation and first-model-input variable selection are
separate decisions; the first NH smoke config may use a narrower subset without changing v001.

**OC-5 — Remaining 15 VQC cases:** Not required before the 2K-F-B smoke test or the full
2,752-basin build. Gate for full build: 2K-F-B smoke PASS + no schema/gap/provenance failures.
Render 2–3 additional targeted VQC cases only if the smoke or design review reveals a concern.

## 2026-06-29 Stage 1 Forcing — Milestone 2K-F-B: Curated Forcing v001 Builder + Smoke PASS

**Decision:** Milestone 2K-F-B is COMPLETE. Builder, auditor, and h2o launcher implemented
and smoke-tested. Commit `6f4de498f1326e5e6fcd3de8157ba410ad28a6a9`.

**Smoke test result (h2o, 2026-06-29T13:27:57Z):**

| Metric | Value |
|---|---|
| Month | 2020-11 |
| Basins | 5 (`01440000`, `03021350`, `08155541`, `09484000`, `01019000`) |
| Hours per basin | 720 |
| MRMS gap-hours | 0 (correct — 2020-11 has no MRMS S3 gaps) |
| RTMA gap-hours | 10 total (2/basin at `2020-11-12T09:00:00Z` and `T10:00:00Z`) |
| Coverage fraction | 0.9972 (718 valid combined hours / 720) |
| Auditor | PASS — exit 0; all metadata, checksum, schema, and gap-flag checks passed |
| Wall time | 0.1 s |
| h2o output | `/data42/omrip/Flash-NH/tmp/stage1_curated_forcing_smoke_20260629T132757Z` |

**Gap verification:**
- `rtma_gap=True` at both known gap timestamps for all 5 basins — confirmed
- All 11 RTMA data columns NaN at gap hours — confirmed
- `mrms_qpe_1h_mm_gap=False` at RTMA-only gap hours (no false flagging) — confirmed
- SHA-256 verified for all 5 Parquets

**Prior failed explicit-basin run (same session):**
`02231000` was passed via `--staids` but is absent from the 2020-11 monthly source chunk.
Builder correctly halted with 0 basins built rather than silently skipping. Not a smoke
failure. Basin replaced by `01019000` for the passing 5-basin run.

**audit_summary.md gap:**
The auditor writes its verdict to stdout (captured in `smoke.log`). It does not write a
standalone `audit_summary.md`. For the full build (Milestone 2K-F-C), the auditor must
write `audit_summary.md` to the product directory before the build is closed.
This is a pre-build implementation requirement, not a blocker for closing 2K-F-B.

**Implementation decisions binding for 2K-F-C (full build):**
1. Metadata in JSON: `manifest.json`, `dataset_config.json`, `run_provenance.json` (not `.csv`/`.yaml`).
2. Per-basin files: flat `time_series/{STAID}.parquet` (not `{STAID}/{STAID}_hourly_forcings.parquet`).
3. Gap detection by row absence from source Parquet — consistent with `not_in_s3` semantics.
4. RTMA variable aliases: `sh2`/`2sh` → `rtma_2sh_kgkg`; `gust`/`i10fg` → `rtma_gust_ms`.
5. Path safety guard in launcher: `OUT_DIR` must begin with `/data42/omrip/Flash-NH/`.

**Authorization:** Full 2,752-basin build (Milestone 2K-F-C) requires explicit authorization.

## 2026-07-08 Stage 1 — Milestone 2K-G-G Phase A: Feasibility Report Scaffold

**Decision:** Add Phase A scaffolding only for Milestone 2K-G-G (Target Scaling + Gap
Policy + Lead-Time Feasibility Report). No Moriah code inspection was performed in this
session (no network path from this environment to Moriah); no target-scaling, gap-policy,
or lead-time implementation decision was made or finalized.

**Added:**
- `scripts/inspect_neuralhydrology_stage1_mechanics.py` — read-only inspection of the
  installed NeuralHydrology 1.13 package (Moriah). No training, no dataset package
  generation, no Slurm submission, no GPU use. Falls back gracefully (exit 0, clear
  message) when `neuralhydrology` is not importable, as confirmed by a local smoke run.
- `scripts/analyze_stage1_window_feasibility.py` — geometry-only window/sample-loss
  estimator for the `seq_length` (12/24/48/72 h) x lead-time (1/3/6/12 h) grid, with
  optional MRMS/RTMA/either-gap exclusion and target-availability layering if CSVs are
  supplied. Does not import or require NeuralHydrology. Local smoke run over the real
  Stage 1 full period (2020-10-14 to 2025-12-31) confirms `total_hours=45720`, matching
  the known full-period step count exactly.
- `docs/stage1_target_scaling_gap_leadtime_feasibility.md` — Phase A report scaffold:
  purpose, non-goals, inherited binding decisions, exact Moriah commands, expected
  evidence files, and Phase B questions. Explicitly marked
  **"status: Phase A scaffold created; Moriah evidence pending"** — no findings are
  recorded as final.

**Not done in this patch:** no NH 1.13 code inspected on Moriah; no target-scaling,
gap-policy, or lead-time decision made; no package builder, scientific NH config, or
Slurm template modified; no NH package generated; no training run.

## 2026-07-12 Stage 1 — Milestone 2K-G-G Phase A: inspection-environment wording patch

**Decision:** Wording-only clarification of
`docs/stage1_target_scaling_gap_leadtime_feasibility.md` (and the "Current milestone"
block of `docs/FLASHNH_CURRENT_STATE.md`): local inspection of a pinned
NeuralHydrology 1.13 installation is allowed and encouraged for code review, source
navigation, and preliminary interpretation. Final Phase B conclusions must still be
verified against the `flashnh-moriah` environment, because that is the runtime used
for Smoke 0/1 and future Stage 1 training; if local and Moriah installations differ,
Moriah is authoritative. This replaces earlier wording in the feasibility-report
scaffold that implied NH 1.13 code could only be inspected on Moriah.

No script was changed and no new evidence was produced by this patch — the Moriah
command block in the feasibility report is unchanged; `nh13_inspection_summary.json`
already records NH version/path so local vs. Moriah runs can be compared.

## 2026-07-12 Stage 1 — Milestone 2K-G-G Phase B: Moriah NH 1.13.0 inspection evidence

**Fact.** `scripts/inspect_neuralhydrology_stage1_mechanics.py` was run on Moriah, on
a compute node (`glacier-30`) rather than the login node, inside the `flashnh-moriah`
conda environment. Confirmed via package metadata (the package itself has no
`__version__` attribute — `pip show`/`importlib.metadata.version()` is authoritative):
- NeuralHydrology version: `1.13.0`
- Python: `3.11.15`
- Module path: `/sci/labs/efratmorin/omripo/Flash-NH/envs/flashnh-moriah/lib/python3.11/site-packages/neuralhydrology`
- Evidence directory (pulled to local `tmp/`, gitignored, not committed):
  `tmp/nh13_inspection_moriah_20260712T100047Z/`
- Git commit recorded at run time: `28883a6b4c50942a9da3223b3a863a1955444d4c`
  (matches the committed Phase A scaffold commit — confirms the run used the correct,
  already-committed inspection script).

This is the first explicit, recorded confirmation of the Moriah NH version; prior docs'
"NH 1.13" label was inferred from interactive troubleshooting behavior during Smoke 0/1,
not a recorded version string, since `scripts/setup_flashnh_moriah_env.sbatch` installs
NeuralHydrology unversioned (`pip install neuralhydrology ...`).

A separate local inspection (`tmp/nh13_inspection_local_20260712T085939Z/`, NH `1.11.0`,
from Milestone 2K-G-G-L) also exists but is version-mismatched relative to Moriah's
`1.13.0` and was treated as non-authoritative background only, per the
"Inspection environment policy" in `docs/stage1_target_scaling_gap_leadtime_feasibility.md`.

**Decision/outcome.** The Moriah 1.13.0 evidence (`nh13_inspection_summary.{md,json}`,
`source_hits.txt`) was analyzed and written up as Phase B findings in
`docs/stage1_target_scaling_gap_leadtime_feasibility.md` ("Findings — Phase B"). 7 of 9
NH-mechanics questions (Q1-Q9) are answered or substantially answered: scaler
fit/save location and train-only fitting (confirms NH's existing `is_train`/passed-
`scaler` contract already satisfies the §8d leakage-prevention rule with no custom code);
area-normalized/specific-discharge feasibility (not a `GenericDataset` config flag —
`_normalize_discharge` is `lamah.py`-subclass-specific; recommend precomputing at
package-build time instead); target-transform reversibility (NH's native unscale only
undoes the z-score, via inline `tester.py` arithmetic — no `inverse_transform` API
exists in the codebase; an extra Flash-NH-side area-multiply step would be needed to
get back to raw m^3/s if area-normalization is used); dynamic-input NaN handling
(`nan_handling_method` is real, with `masked_mean` and `attention` modes confirmed in
`modelzoo/inputlayer.py`); and lead-time implementation (no native `lead_time`/`horizon`
config exists; NH's native hindcast/forecast architecture requires forecast-known future
inputs Flash-NH's historical-only `v001-core` does not have; recommend package-build-time
target shifting instead). 2 items are marked `REQUIRES TARGETED SOURCE INSPECTION` with
specific follow-up commands: the exact `tester.py` inverse-scaling arithmetic (lines
~249-260 were not captured by the keyword search), and the target-NaN masking mechanism
in `training/loss.py` (not hit by any of the 15 searched keywords). Q10/Q11
(window/sample-loss numbers against a real gap inventory) remain `PENDING` — that Moriah
run was not executed this round. No target-scaling, gap-policy, or lead-time
implementation decision was made final; no package builder, scientific NH config, or
Slurm template was modified; no training was run.

## 2026-07-12 Stage 1 — Milestone 2K-G-G Phase B follow-up: real window-loss numbers,
## leakage refinement, gap-policy framework; 3 items still blocked on Moriah access

**Fact — Moriah access blocker.** This follow-up round attempted to close the 3
remaining `REQUIRES TARGETED SOURCE INSPECTION` items from the prior Phase B entry
(exact `tester.py` inverse-scaling arithmetic, `training/loss.py` target-NaN masking,
default `nan_handling_method` behavior) using the exact `sed`/`grep` commands already
recorded in `docs/stage1_target_scaling_gap_leadtime_feasibility.md`. All three remain
unresolved: this working session has no SSH/network path to Moriah
(`ssh -o ConnectTimeout=5 -o BatchMode=yes moriah "echo CONNECTIVITY_OK"` fails with
"Could not resolve hostname moriah"). These are lightweight source-file inspections
requiring no NeuralHydrology import or compute allocation — the next concrete step is
unchanged: the user runs the 3 listed commands on Moriah directly and shares output, or
a future session with Moriah SSH access runs them.

**Fact — Q10/Q11 closed without a new Moriah run.**
`scripts/analyze_stage1_window_feasibility.py` imports no NeuralHydrology, so it was run
locally against the real gap-inventory evidence already pulled from an earlier milestone
(`tmp/stage1_forcing_fullperiod_postrun_audit_20260624T060504Z/fullperiod_gap_inventory.csv`,
2026-06-24 full-period forcing postrun audit). No new Moriah round-trip was needed.

**Fact — real bug found and fixed in `scripts/analyze_stage1_window_feasibility.py`.**
The real gap-inventory CSV's timestamps are ISO-8601 with a `Z` suffix (tz-aware after
`pandas.to_datetime`), while the script's internal hourly period index is tz-naive;
comparing tz-aware gap-hour timestamps against the tz-naive index via `.isin()` silently
matched zero rows (no error). The first real-gap run
(`tmp/stage1_window_feasibility_real_gaps_20260712T103728Z/`, superseded, stale, not
cited as evidence) consequently reported 0% MRMS/RTMA gap-loss at every one of the 16
`seq_length` x `lead_time` combinations — implausible, since the known 136 MRMS + 2 RTMA
archive-gap hours are scattered across the full 2020-2025 period. Root-caused via a
scratch debug script isolating the internal boolean gap masks (all-`False` despite
correct gap-hour counts in the loader's own metadata). Neither prior Phase A synthetic
smoke-test CSV had a `Z` suffix, so this bug was invisible to earlier regression tests.
Fixed by adding a `_to_naive_utc()` helper
(`pd.to_datetime(series, utc=True).dt.tz_localize(None)`) applied at all 3
timestamp-parsing call sites. Verified via `python -m py_compile` (clean) and full
regression re-runs of both pre-existing synthetic fixtures (byte-identical output to
before the fix — no regression). The real-gap run was then redone with the fix applied
(`tmp/stage1_window_feasibility_real_gaps_20260712T104021Z/`), console-confirmed correct
gap detection (`mrms: 136, rtma: 2`, matching known archive-gap counts).

**Decision/outcome — Q10/Q11 answered.** Corrected either-gap window-loss fraction
ranges from ~1.3% at `seq_length=12` to ~5.6% at `seq_length=72` across the full
12/24/48/72 h x 1/3/6/12 h lead-time design space; MRMS-gap loss dominates RTMA-gap loss
by roughly two orders of magnitude at every combination (e.g. 5.44% vs. 0.16% at
`seq_length=72, lead_time=12`), tracking the known 136-vs-2 archive-gap-hour asymmetry.
No combination shows a surprisingly large loss fraction (all remain under 6%), but loss
is clearly non-negligible and grows monotonically with `seq_length` — full table recorded
in `docs/stage1_target_scaling_gap_leadtime_feasibility.md` under "Window/sample
feasibility."

**Decision/outcome — Q4 leakage finding refined (not reversed).** The original Q4
answer ("NH enforces train-dataset-only scaling, satisfying §8d with no custom code") is
now explicitly scoped: this is true for the mechanism NH's `is_train`/passed-`scaler`
contract actually protects — **temporal** leakage (fitting a scaler using
validation/test-period timesteps). It is **not** true that NH protects **spatial**
leakage (California/spatial-holdout basins) — NH has no concept of basin role; if
Flash-NH's training-basin list accidentally includes a spatial-holdout or California
basin, NH computes the scaler over it without complaint. Spatial-leakage prevention
remains entirely a Flash-NH basin-list-construction responsibility, upstream of and
unverified by this evidence.

**Decision/outcome — gap-policy decision framework added, not decided.** Compared
Policy A (leave gap hours as true NaN + explicit `nan_handling_method`: uses existing NH
machinery, no window dropped, but requires deliberate config and does not achieve clean
per-sample exclusion) against Policy B (hard-exclude gap-intersecting windows via
custom package-builder/sampler logic: scientifically cleaner for MRMS, but not native in
NH per the Q8 evidence, and costs `seq_length`-dependent sample loss per the numbers
above). Flagged that RTMA (2 gap hours) may warrant a separate, simpler policy from MRMS
(136 gap hours) given the ~100x loss asymmetry. Neither the Policy A/B choice nor the
RTMA-vs-MRMS-split question was decided in this round, per explicit instruction.

**Not done.** No final target-scaling, gap-policy, or lead-time implementation decision
was made. No package builder, scientific NH config, or Slurm template was modified. No
training was run; no NH package was generated. Nothing under `tmp/` was committed,
including both `window_feasibility_real_gaps_*` run directories produced this round (the
first stale/superseded, the second corrected/authoritative).

## 2026-07-12 Stage 1 — Milestone 2K-G-G Phase B follow-up part 2: Moriah SSH access
## restored, all 3 remaining NH-mechanics items closed

**Fact — Moriah SSH access restored.** The user fixed Moriah SSH connectivity from
local Windows/VS Code. Confirmed via `ssh moriah "hostname"` -> `moriah-gw-01`. Note:
default modern `scp`/SFTP-subsystem transfer is still unavailable on Moriah (legacy
`scp -O` required for any future file pull); plain SSH command execution works normally
and was sufficient for this round, since only inline `sed`/`grep` output over an SSH
session was needed (no file transfer).

**Commands run** (all against
`/sci/labs/efratmorin/omripo/Flash-NH/envs/flashnh-moriah/lib/python3.11/site-packages/neuralhydrology`
on the Moriah login node — lightweight source-file reads only, no compute allocation, as
instructed):
1. `ssh moriah "sed -n '240,270p' .../evaluation/tester.py"`
2. `ssh moriah "grep -n 'isnan\|nanmean\|nan_to_num\|mask\|ground_truth\[.y.\]\|prediction\[.y_hat.\]' .../training/loss.py"`
   plus `grep -n '^class' .../training/loss.py` and targeted `sed` reads of the matched
   class bodies.
3. `ssh moriah "sed -n '60,110p' .../modelzoo/inputlayer.py"`,
   `ssh moriah "sed -n '210,305p' .../modelzoo/inputlayer.py"`,
   `ssh moriah "grep -n 'nan_handling_method\|masked_mean\|attention' .../modelzoo/inputlayer.py"`,
   and `ssh moriah "grep -n 'nan_handling_method' .../utils/config.py"` plus a targeted
   `sed` read of the matched config property.

Raw output saved to `tmp/nh13_targeted_inspection_moriah_20260712T120839Z/` (3 files:
`tester_240_270.txt`, `loss_py_nan_grep.txt`, `inputlayer_nan_handling.txt`; gitignored,
not committed).

**Decision/outcome — Q2 (tester.py inverse-scaling arithmetic) confirmed.**
`tester.py:247-259`: both predictions and observations are unscaled with
`raw = scaled * feature_scale + feature_center`, the direct algebraic inverse of the
forward z-score at `basedataset.py:758`. No separate formula for predictions vs.
observations. No public `inverse_transform` API exists anywhere in the installed 1.13.0
source (confirmed zero hits in the earlier Phase B pass, now confirmed by direct
inspection of the only call site) — this is inline arithmetic private to `Tester`. The
existing caveat that this reversal only undoes the z-score (not an area-normalization
step, if Flash-NH adopts specific discharge) is unchanged and now rests on confirmed
rather than inferred arithmetic.

**Decision/outcome — Q5 (training/loss.py target-NaN masking) confirmed.**
`training/loss.py` defines `BaseLoss` and 6 concrete subclasses — `MaskedMSELoss`,
`MaskedRMSELoss`, `MaskedNSELoss`, `MaskedGMMLoss`, `MaskedCMALLoss`, `MaskedUMALLoss` —
every one of which masks target NaNs per-element inside its own `_get_loss` via
`~torch.isnan(ground_truth['y'])`-style boolean masking before the loss reduction
(exact element-wise masking, not `torch.nanmean`). This confirms `BaseDataset
._validate_samples`'s earlier-observed lack of a target-NaN sample-exclusion criterion is
intentional NH design (include the sample, mask the NaN element at loss time), not an
evidence gap. A target NaN cannot silently contaminate training through any NH-provided
loss class.

**Decision/outcome — Q6/Q7 (default `nan_handling_method` behavior) confirmed, and the
default is dangerous.** `Config.nan_handling_method` (`utils/config.py:610-613`) returns
`None` when the config key is absent. When `None`, both the `__init__` sizing branch and
the `forward()` dispatch branch in `modelzoo/inputlayer.py` fall through every
`if`/`elif` to a final unconditional `else` that performs **no NaN handling at all** —
raw (possibly NaN) dynamic-input tensors are concatenated and passed directly into an
unprotected `nn.Linear`-based embedding layer, with no masking, zeroing, or flagging.
This confirms the unset default is not a safe silent fallback: a NaN dynamic input would
propagate through the embedding and corrupt downstream activations/gradients. A third
mode, `input_replacing` (not found in the first Phase B pass), was also confirmed,
alongside the two already-known modes `masked_mean` and `attention` — 3 total real
modes, all requiring explicit configuration. Because of this finding, the gap-policy
decision framework's Policy A (leave gap hours as NaN + `nan_handling_method`) was
revised in `docs/stage1_target_scaling_gap_leadtime_feasibility.md` to state explicit
`nan_handling_method` configuration is mandatory, not merely recommended, for that policy
to be safe.

**Outcome — zero remaining `REQUIRES TARGETED SOURCE INSPECTION` items.** All Phase B
NH-mechanics questions (Q1-Q9) and window-feasibility questions (Q10-Q11) for Milestone
2K-G-G are now answered from authoritative Moriah NH 1.13.0 evidence.

**Not done.** No final target-scaling, gap-policy, or lead-time implementation decision
was made — §5/§6/§9b of `docs/stage1_scientific_baseline_design.md` remain open; this
round closed evidence gaps only. No package builder, scientific NH config, or Slurm
template was modified. No training was run; no NH package was generated. Nothing under
`tmp/` was committed, including the new `nh13_targeted_inspection_moriah_20260712T120839Z/`

## 2026-07-12 Stage 1 — Milestone 2K-G-H: Scientific Baseline Policy Sign-off

**Context.** The 2K-G-G Phase B evidence-gathering above (window-feasibility numbers,
timezone-bug fix, leakage refinement, gap-policy framework, and the three targeted NH
1.13.0 mechanics inspections) was committed at `0d0e6aa`. This entry records a
docs-only follow-up patch that converts that evidence into binding Stage 1 decisions —
no new evidence gathered, no code/config/Slurm/training files touched, no NH package
generated, no training run.

**Decision/outcome — seven policy items approved, recorded in
`docs/stage1_scientific_baseline_design.md`'s new "Binding decisions — Milestone
2K-G-H sign-off" section, with the corresponding numbered sections (§3, §5, §5a, §6,
§8b, §9b) rewritten from `STILL OPEN`/`GATED`/`REOPENED` to `APPROVED`:**

1. **Target scaling (§5).** Area-normalized discharge, internal unit mm/h equivalent
   runoff depth, computed by the Flash-NH package builder at package-build time (before
   NH sees the data); package target column named e.g. `qobs_mm_per_h_leadXX`, not raw
   `qobs_m3s`. NH's native scaler inversion (`tester.py:247-259`) only returns to mm/h;
   official evaluation requires an additional Flash-NH-side mm/h→`m^3/s` conversion
   using basin area. Binding evaluation policy: NH loss/validation curves are training
   diagnostics in transformed space unless separately proven otherwise; official
   benchmark metrics are always Flash-NH-computed in raw `m^3/s` after full inverse
   conversion.
2. **Target inversion/audit requirements (§5a, new section).** Three future
   implementation checklist items: deterministic `m^3/s -> mm/h -> m^3/s` round-trip
   unit tests using basin area; a package-audit requirement that `qobs_mm_per_h_leadXX`
   at `t` equals original `qobs_m3s` at `t+XXh` converted to mm/h on random
   basin/time samples; an evaluation-audit requirement that raw-space metric scripts
   verify units, basin area, target lead alignment, NaN masking, and the conversion
   back to `m^3/s`.
3. **Lead-time implementation (§9b).** Package-build-time target shifting confirmed as
   the only viable mechanism (no native NH `lead_time` config; native hindcast/forecast
   architecture requires forecast-known future inputs Flash-NH's purely-historical
   inputs don't have — Q9 evidence). All four lead times (1/3/6/12 h) are included in
   the first package/config/sweep design, not just 6 h/12 h — 1 h/3 h remain
   diagnostics, not the primary benchmark, but are built now because their incremental
   package/config cost is small relative to reproducing the work later. Primary
   benchmark lead 6 h, secondary 12 h, unchanged from 2026-07-06. `seq_length` and lead
   time remain separate design axes.
4. **Forcing-gap policy (§6).** Scientific baseline hard-excludes training windows
   intersecting MRMS archive-gap hours (Policy B from the feasibility doc's decision
   framework), accepted because corrected 2K-G-G real-gap window loss is modest
   (~1.3% at `seq_length=12` to ~5.6% at `seq_length=72`) and hard exclusion is
   scientifically cleaner than silent fill. RTMA (2 archive-gap hours vs. MRMS's 136)
   is worded separately: excluding RTMA-gap-intersecting windows too is acceptable if
   the implementation naturally supports a combined "either-gap" mask, but MRMS drives
   the policy either way. Silent dynamic-input NaNs are not allowed.
   `nan_handling_method` (Policy A) remains a fallback/ablation path only, not the
   baseline; if used in any ablation it must be explicitly configured (`masked_mean`,
   `attention`, or `input_replacing`) — unset/default `None` remains forbidden for
   NaN-valued dynamic inputs in any run, per the Q6 evidence already on record. Smoke
   0/1's technical fill policy remains historical/technical only, not the scientific
   baseline.
5. **Static attributes (§3).** Canonical `stage1_static_attributes_v001` (2,843 basins
   × 531 columns, 496 `model_input`; h2o canonical build/audit PASS 2026-07-08, sha256
   `eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`) accepted as the
   Stage 1 v001-core static attribute matrix, replacing the earlier 48-column GAGES-II
   screening merge as the modeling matrix (that merge remains a valid provenance
   artifact, just no longer the matrix training uses). Numeric static attributes pass
   through the model's standard static-attribute pathway/embedding layer, assuming NH
   config support. No raw categorical embeddings in this first baseline —
   categorical/admin/geographic leakage-prone fields remain excluded/deferred per the
   2K-G-F/2K-G-F-B conservative column-classification policy. `STATE`/`HUC02` remain
   split-support/diagnostics only, not model inputs. `LAT_GAGE`/`LNG_GAGE` remain
   diagnostic only, deferred to a later lat/lon ablation.
6. **Spatial split and leakage (§8b).** Reproducible seeded stratified non-CA spatial
   holdout (mechanism unchanged from the 2026-07-06 ~10% rule); California remains
   excluded entirely from Stages 1–3, reserved for Stage 4 (§8c, unchanged). Spatial
   leakage prevention is a Flash-NH basin-list responsibility, not something NH enforces
   (Q4 evidence: NH's `is_train`/scaler contract protects temporal leakage automatically
   but has zero concept of basin role). Future implementation must produce explicit
   basin-list artifacts for development training, validation, temporal test, non-CA
   spatial holdout, and California Stage 4 fine-tune/holdout. Stratification must
   consider at minimum HUC02/geography, basin area, and hydroclimatic attributes such as
   aridity/climate, if available from `stage1_static_attributes_v001`.
7. **Next implementation milestone defined, not executed.** `2K-G-I — Baseline Package
   Builder + Split Config Implementation`, added as a new mini-milestone in
   `docs/stage1_scientific_baseline_design.md` with an 8-item scope checklist (target
   conversion, lead-time shifting, raw-`m^3/s` reconstruction/audit, hard MRMS-gap
   exclusion mechanism, basin-list artifact generation, `stage1_static_attributes_v001`
   adoption, baseline NH YAML/config generation, package audit updates). Checklist only
   — no code written, no milestone started, in this patch.

**Also updated (cross-references, not new decisions):**
`docs/stage1_target_scaling_gap_leadtime_feasibility.md`'s "Target-scaling decision" and
"Gap-policy decision framework" sections, and its "Status"/"Not done" sections, now point
to the binding sign-off in `docs/stage1_scientific_baseline_design.md` instead of stating
`PENDING`/"not a decision" — the evidence content in that document is unchanged, only the
decision-status framing was updated. `docs/FLASHNH_CURRENT_STATE.md`'s "Current milestone"
section was updated with a 2K-G-H summary above the existing 2K-G-G entry (kept for
history, not removed).

**Self-check during this patch.** Grepped the changed docs for any code comment or script
docstring directly contradicting the new binding policy (specifically: stale claims that
target scaling/gap policy/lead time remain undecided) — none found; the only
policy-status language lived in the four docs updated here, no `.py`/`.yaml`/`.sbatch`
file contains a stale "still open" claim.

**Not done.** No new evidence was gathered — this patch converts already-committed 2K-G-G
evidence into policy, it does not re-derive it. No package builder, NH config, or Slurm
template was modified — implementation is scoped to the new, not-yet-started 2K-G-I
milestone. No training was run; no NH package was generated; nothing under `tmp/` was
touched or committed by this patch.

## 2026-07-13 Stage 1 — Milestone 2K-G-I I-A2: spatial split generator, method finalized

**Context.** Implements the split-generator sub-milestone scoped in the 2026-07-12 entry
above (§8b basin-list artifacts). Two points needed a concrete decision before code could
be written: how to handle the 5 non-CA basins with no `ari_ix_uav` value, and how to
simplify the multi-level sparse-stratum fallback ladder drafted in
`docs/stage1_baseline_package_implementation_plan.md` §7 into something a small,
testable function set could implement without an intermediate HUC02 × area layer or a
global largest-remainder top-up pass.

**Decisions (signed off by the user, same day):**
1. **Missing-hydroclimate-stratifier basins — Option B.** All 5 basins missing
   `ari_ix_uav` stay in the 2,752-basin universe and are assigned directly to their
   population's training role (`development_train` for non-CA; the same rule applies to
   California generically, though no CA basin is missing aridity in v001) —
   `assignment_reason = missing_hydroatlas_stratifier`. They are excluded from
   stratification/sampling entirely, never enter a holdout role, and there is no
   `aridity_missing` stratum and no imputation.
2. **Sparse-stratum fallback simplified to one level.** Non-CA: stratum = HUC02 × area
   tercile × aridity tercile; strata with ≥ 10 basins are sampled directly; strata below
   that pool once into a single HUC02-level sparse pool (sampled if the pool reaches 10,
   otherwise sent to `development_train` in full). A sufficient stratum is never
   downgraded because a sibling stratum in the same HUC02 is sparse. California: the same
   shape, statewide (no HUC02 grouping key, HUC02 diagnostic only), one sparse pool.
3. **No exact global holdout count.** The 8–12% overall band
   (`nonca_holdout_fraction ± holdout_tolerance`) remains binding; the exact resulting
   basin count (e.g. 255 vs 256 non-CA, 19 vs 20 CA) is explicitly not material and is not
   pinned as a policy constant — no largest-remainder optimization is used.
4. Seed 42, tercile binning, and minimum composite stratum size 10 are unchanged from the
   2026-07-12 sign-off.

**Encoding.** `config/stage1_scientific_baseline_v001.yaml::spatial_split` gained
`missing_hydroclimate_policy`, `fallback_policy`, `california_fallback_policy`,
`exact_holdout_count_binding: false`, and `largest_remainder_optimization_used: false`;
`src/baseline/policy.py`'s validator pins the new fields; `tests/test_policy.py` gained
matching mutation tests. `docs/stage1_baseline_package_implementation_plan.md` §7 and
`docs/stage1_scientific_baseline_design.md` §8b were updated to describe the simplified
ladder and Option B instead of the earlier multi-level/largest-remainder draft text.

**Implementation.** `src/baseline/splits.py` (small, testable functions — no class
hierarchy) + `scripts/generate_stage1_baseline_splits.py` (candidate-generation CLI,
fail-fast on checksum/count/join/field/role violations) + `tests/test_splits.py`
(synthetic-fixture unit and integration tests). A candidate split was generated under
`tmp/` for machine/human review; nothing was promoted into
`config/stage1_baseline_splits_v001/` — promotion is gated on the I-A3 independent
auditor and I-A4 human QC, not yet started.

**Not done.** No independent auditor, no maps/QC figures, no promotion, no commit of this
patch's own changes (left for user review). `reports/` was not touched.

## 2026-07-16 Stage 1 — Milestone 2K-G-I I-A3/I-A4: split auditor + visual QC, both PASS

**I-A3 (independent auditor).** `src/baseline/split_audit.py` +
`scripts/audit_stage1_baseline_splits.py` + `tests/test_split_audit.py` (32 tests)
reimplement population reconstruction, tercile fitting, stratum/pool routing,
counts/fractions/HUC02 summaries, and manifest/checksum reconciliation independently of
`build_split_assignment` — it reuses only `normalize_staid`. Run against the real I-A2
candidate (`tmp/stage1_baseline_splits_v001_candidate`) and its repeat directory:
**PASS, 0 errors, 0 warnings, 146 OK checks**, byte-identical repeat confirmed. Committed
separately (I-A3 commit).

**I-A4 (human visual QC).** `scripts/generate_stage1_baseline_split_qc.py` renders four
plots from the same candidate (non-CA CONUS overview, California overview,
non-CA drainage-area ECDF, non-CA aridity ECDF) plus a `visual_qc_summary.md`. Human
review verdict: **PASS.** The non-California spatial holdout is broadly distributed
across the major CONUS basin clusters; the California holdout has reasonable
north/central/south representation for a 19-basin sample; development and holdout
drainage-area ECDFs broadly overlap; development and holdout aridity ECDFs are nearly
coincident; the five missing-aridity basins were omitted only from the aridity plot, not
imputed, and all remain in development training. No visible difference was judged severe
enough to invalidate the split. Generated plots remain under
`tmp/stage1_baseline_splits_v001_qc/` (gitignored, not committed).

**Decision.** With I-A3 and I-A4 both PASS, the split candidate is accepted for
canonical promotion. I-A5 (byte-copy promotion to `config/stage1_baseline_splits_v001/`)
is the next and final split sub-milestone; no further auditor hardening, visual QC,
statistical tests, or balance optimization is planned for this split design.

**Not done.** No split regeneration, no seed/policy change, no promotion yet, no NH
package build, no training, no h2o/Moriah commands, no push. `reports/` was not touched.

## 2026-07-16 Stage 1 — Milestone 2K-G-I I-A5: canonical split promotion, COMPLETE

**Action.** Byte-copied (via `shutil.copy2`, no regeneration/reordering/manual edits)
the accepted I-A2 candidate's 10 artifacts from `tmp/stage1_baseline_splits_v001_candidate/`
to the canonical path **`config/stage1_baseline_splits_v001/`**. Source basis: I-A3
independent audit PASS (0 errors) and I-A4 human visual QC PASS (see prior entry).

**Verification.** Pre-promotion: candidate re-audited PASS (0 errors) and reconfirmed
byte-identical to its repeat directory. Post-promotion: exact 10-file inventory matched;
every candidate/canonical file pair SHA-256-identical; the committed I-A3 auditor
(`scripts/audit_stage1_baseline_splits.py`) re-run with `--candidate-dir
config/stage1_baseline_splits_v001` and the unchanged repeat directory as repeat
evidence returned **PASS, 0 errors**, with unchanged role counts
(`development_train`/`validation`/`temporal_test` 2307, `spatial_holdout_nonca` 250,
`california_all` 195, `california_finetune_train` 176, `california_holdout` 19) and
unchanged holdout fractions (non-CA 0.09777, CA 0.09744); the five nonstandard
15-digit missing-aridity STAIDs were confirmed present unchanged in the canonical copy.

**Decision.** The Stage 1 baseline split design is now frozen for the first Stage 1
baseline. Do not reopen it absent a concrete scientific or correctness problem. Next
work is the baseline NH package-builder implementation.

**Not done.** No split regeneration, no seed/policy change, no NH package build, no
training, no h2o/Moriah commands, no push. `reports/` was not touched; only
`config/stage1_baseline_splits_v001/` and this documentation were changed.
evidence directory.

## 2026-07-20 Compact Scientific Package selection — ACCEPTED

**Context.** The fully enriched h2o run of
`scripts/generate_stage1_compact_package_selection.py` (selector commits
`71467b5`, `65af017`; see `docs/stage1_compact_package_selection.md`'s "Exact
h2o command" for the invocation) was executed by the user against the
canonical enrichment inputs: `config/stage1_baseline_splits_v001/split_assignment.csv`
(`development_train`, 2,307 basins), the canonical `stage1_static_attributes_v001`
matrix + column-role manifest, and the canonical full-period qobs/target-status
table. This closes the "two selection runs, not one" gap that document left
open (only the local split-based candidate, with enrichment columns
`not_evaluated`, had been run as of 2026-07-19).

**Acceptance checks (all PASS, as reported by the user from the h2o run).**
Count = 32. Development-pool membership PASS (all 32 confirmed
`development_train`). California exclusion PASS (`STATE != "CA"` for all 32).
Spatial-holdout leakage PASS (no overlap with `spatial_holdout_nonca`,
`validation`, `temporal_test`, or California roles). qobs enrichment and
static missingness evaluated (not `not_evaluated`) for all 32 selected
basins. Input and output artifact checksums PASS.

**Accepted characteristics.** 13 distinct HUC02s; 7 distinct macro-regions
(of the 8 defined in `config/stage1_compact_package_selection_v001.yaml`);
east/west macro-region-side split 19/13 (the hard `require_east_west_spread`
check therefore PASS by a wide margin). Area classes (canonical terciles)
high/low/middle = 12/10/10. Hydro classes (canonical aridity terciles)
high/low/middle/missing = 10/11/10/1. qobs completeness bins high/mid/low =
15/16/1. Static missingness bins none/high = 31/1 (only one basin has any
missing `model_input` static attribute).

**Designated diagnostic basins.**
- `393109104464500` — the selection's one compound edge case: satisfies all
  three reserved categories simultaneously (`unusual_identifier`, 15-char
  STAID; `hydro_stratifier_gap`, missing the aridity stratifier;
  `static_missing_value_case`), with 169 missing `model_input` static
  attributes. This is the one `static_missing_bin = high` basin above, and
  is the designated real-data stress case for the new static-imputation
  primitives (`src/baseline/static_preparation.py`, see the entry below).
- `05568800` — lowest qobs completeness in the selection, coverage fraction
  ≈0.8746 (the selection's one `qobs_completeness_bin = low` basin).

**Artifact status — two-tier, by design.** The generated evidence bundle
(canonical h2o path:
`/data42/omrip/Flash-NH/tmp/stage1_compact_package_selection_v001_evidence`,
containing `compact_basin_selection.csv`, `compact_basin_ids.txt`,
`selection_summary.md/.json`, `selection_manifest.json`, `run_command.txt`)
correctly still reports `selection_manifest.json`'s `"status"` field as
`"candidate"` — this is the tool's own generated-artifact status, and per
project policy generated evidence is never hand-edited to change it.
**Project-level acceptance is recorded here and in
`docs/FLASHNH_CURRENT_STATE.md` instead** — those two documents are now the
authoritative record that this specific 32-basin selection (identified by
its artifact checksums) is the accepted Compact Scientific Package, distinct
from the generated artifact's own `candidate` self-description. The full
32-basin ID list is intentionally not pasted into this or any other
document — see `compact_basin_ids.txt` in the evidence bundle above.

**Not done.** No NH package built for the 32 basins, no `FlashNHDataset`
changes, no training, no commit/push of this acceptance beyond
documentation. `tmp/` evidence remains untracked.

## 2026-07-20 Scientific target-transformation + static-preparation primitives (Milestone 2K-G-I primitives increment)

**Context.** With the Compact Scientific Package accepted (previous entry),
the next step toward a package builder is a set of independently testable
scientific primitives: discharge-unit transforms, lead-target construction,
development-only static-attribute imputation, and a forcing-gap-timestamp
loading interface. This patch implements only those primitives — explicitly
**not** the package builder itself, not `FlashNHDataset`, not training, not
the full 2,752-basin package, and does not use Moriah.

**Reuse-first inspection (done before writing any code).** Read
`docs/stage1_scientific_baseline_design.md` in full,
`docs/stage1_baseline_package_implementation_plan.md`'s static-attribute
NaN-policy section (§15/§16 area), `config/stage1_scientific_baseline_v001.yaml`,
`src/baseline/nh_dataset.py`, `src/baseline/splits.py`,
`src/baseline/compact_selection.py`, and the existing test suites, before
deciding what (if anything) was missing.

- **`src/baseline/units.py` and `src/baseline/lead_targets.py` already fully
  satisfy the discharge-transform and lead-shift requirements** — exact
  `q_m3s <-> mm/h` conversion with strict area validation, NaN preservation,
  and `build_lead_target`/`build_lead_targets` for leads 1/3/6/12 h with
  convert-then-shift semantics, hourly-index validation, and terminal-boundary
  NaN — all already tested in `tests/test_units.py`/`tests/test_lead_targets.py`,
  including the negative-discharge arithmetic-conversion case
  (`test_negative_discharge_converts_arithmetically`, consistent with
  `docs/stage1_target_policy.md`'s cleaning-happens-upstream policy). **No new
  code was added for this part** — this entry exists to record that the
  reuse check was done, not to introduce a change.
- **`src/baseline/validity_mask.py` already implements the binding
  history/boundary validity split** (§6/§9a-9b) and needed no changes.

**New: `src/baseline/static_preparation.py`.** Implements development-train-only
median imputation for `model_input` static-attribute columns, per the
already-signed-off policy (`config/stage1_scientific_baseline_v001.yaml::static_attributes.imputation`,
signed off 2026-07-13 per `docs/stage1_baseline_package_implementation_plan.md`
§15): `strategy: median`, `fit_basin_scope: development_training_only`,
frozen fitted values applied unchanged to validation/temporal-test/spatial-holdout/
compact-selection basins, hard failure if any `model_input` column is all-NaN
over the development-training population, no missingness-indicator columns
added as model inputs. Reuses `splits.load_matrix_for_splits`,
`splits.join_eligible_with_matrix`, and `staid.normalize_staid` rather than
reimplementing matrix loading or basin-ID validation. Writes a machine-readable
imputation manifest (input/manifest checksums, fit population + count,
per-column method/fitted-value, before/after missing counts, columns with no
valid fit values, algorithm/version id) and preserves an imputed-value audit
mask. Tests cover the compound edge-case basin `393109104464500` (169 missing
`model_input` columns) via a synthetic fixture shaped to match its real
missingness profile.

**New: `src/baseline/gap_mask_io.py`.** `src/baseline/nh_dataset.py` already
expects `<data_dir>/masks/gap_timestamps.json` (a flat JSON list of ISO
timestamps), but — confirmed via `docs/stage1_compact_package_selection.md`'s
own note and a repo-wide grep — no script has ever produced that file; only
test fixtures (`tests/_nh_synthetic.py`) write a synthetic one. The real gap
inventory already exists as an uncommitted h2o audit artifact from Milestone
2K-E (`fullperiod_missing_hour_products.csv`, columns
`chunk_label,product,valid_time_utc,reason`; product values
`mrms_qpe_1h_pass1`/`rtma_conus_aws_2p5km`, per
`scripts/generate_fullperiod_audit_tables.py`). This module converts that
inventory into the canonical `gap_timestamps.json` format, validating against
an explicit hourly timeline by reusing
`validity_mask.bad_hour_mask_from_timestamps` — it does **not** decide the
gap policy (already signed off, §6: MRMS drives the policy; RTMA may be
folded into the same exclusion mask) and does not compute gap hours from raw
archive data itself, only reformats/validates an already-produced inventory.
`gap_mask_io.py` is the tested conversion primitive (17/17 tests passing);
the future compact-package builder is expected to call it directly to
produce `<data_dir>/masks/gap_timestamps.json` for each built NH package.
There is intentionally no standalone gap-conversion CLI in this increment —
conversion is a small step inside package construction, not a separate
operator-facing tool, so it is deferred to the builder itself rather than
adding orchestration ahead of a concrete caller.

**Not done.** No NH package built, no `FlashNHDataset`/`nh_register.py`/
`run_stage1_nh.py` changes, no training, no Moriah use, no full 2,752-basin
package, nothing committed or pushed pending review.

## 2026-07-20 Stage 1 — Milestone: static-attribute semantic correction (sentinel decoding + role reclassification), IMPLEMENTED, PENDING H2O REBUILD

**Context.** Before the Compact Scientific Package builder begins consuming
`stage1_static_attributes_v001` (canonical, `docs/decision_log.md` 2K-G-H
entry; 2,843 × 531, 496 `model_input`, sha256
`eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`), a
read-only semantic audit was run over all 496 `model_input` columns (script
preserved at
`C:\Users\omrip\AppData\Local\Temp\claude\...\scratchpad\audit_496.py`,
against the byte-identical local checksum-pinned parquet copy under
`tmp/stage1_baseline_split_inputs_v001/...`, not against a fresh h2o pull).
The audit checked sentinel-literal frequency (`-9999`/`-999`/`-99`/`999`/
`9999`), name-pattern screens (id/geo/leakage/percent/count-like), exact
duplicate-value columns, and `|corr|>=0.999` pairs, cross-referenced against
the GAGES-II variable-description workbook. Findings were bounded to a
specific list of columns; no defect implicated the split assignment, the
32-basin Compact Scientific Package selection, the target/lead-time/
validity-mask code, or the ~485 remaining `model_input` columns.

**Binding decisions (not to be reopened absent a new concrete problem):**
1. Eight infrastructure-distance sentinel columns (`RAW_DIS_NEAREST_DAM`,
   `RAW_AVG_DIS_ALLDAMS`, `RAW_DIS_NEAREST_MAJ_DAM`,
   `RAW_AVG_DIS_ALL_MAJ_DAMS`, `RAW_DIS_NEAREST_CANAL`,
   `RAW_AVG_DIS_ALLCANALS`, `RAW_DIS_NEAREST_MAJ_NPDES`,
   `RAW_AVG_DIS_ALL_MAJ_NPDES`): decode exact `-999`/`-999.0` to NaN before
   missingness calc; no blanket sentinel replacement elsewhere; let the
   existing `>20%` missingness rule exclude all eight; retain provenance; no
   new presence/distance derived features this increment.
2. Direct coordinates (`LAT_GAGE`, `LNG_GAGE`, `LAT_CENT`, `LONG_CENT`):
   retain as diagnostic metadata only (`diagnostic_latlon`), excluded from
   `model_input`; no other geography exclusions added.
3. Gauge-record/network metadata (`FLOWYRS_1900_2009`, `FLOWYRS_1950_2009`,
   `FLOWYRS_1990_2009`, `FLOW_PCT_EST_VALUES`, `BASIN_BOUNDARY_CONFIDENCE`,
   `ACTIVE09`, `HBN36`, `HCDN_2009`, `OLD_HCDN`, `NSIP_SENTINEL`,
   `PCT_DIFF_NWIS`, `NWIS_DRAIN_SQKM`): moved to a new
   `diagnostic_record_network_qa` role, not `model_input`.
   `NWIS_DRAIN_SQKM`/`PCT_DIFF_NWIS` exact `-9999` sentinels still decoded
   for provenance/validation despite the role change. Retained, not deleted.
4. `PERHOR`: decode exact `-9999` to NaN, retain as `model_input`, allow
   later development-only imputation, replacement count recorded.
5. `STRAHLER_MAX`: decode exact `-99` to NaN, retain as `model_input`, allow
   later imputation, replacement count recorded, no derived
   artificial-channel flag this increment.
6. `lka_pc_use`: excluded from first-baseline `model_input`, retained under
   a new `deferred_ambiguous` role, may be reconsidered once HydroATLAS
   catalog semantics are resolved.
7. Retained unchanged, no exclusion: `dor_pc_pva`, `dis_m3_pyr`,
   `run_mm_syr` — a possible future ablation is noted, not acted on.
8. Expected corrected count ≈473 `model_input` columns — explicitly
   provisional, not an acceptance criterion; the h2o rebuild is authoritative.

**Action.** `scripts/build_stage1_static_attribute_matrix.py`: added
`_SENTINEL_VALUES_BY_COLUMN` (per-column exact-match sentinel map covering
the 12 columns above) and `_decode_column_sentinels()`, invoked once per
mapped column immediately before role classification and the missingness
calculation in `_load_and_classify()`; non-numeric values in a mapped column
fail the build loud; per-column replacement counts (including legitimate
zero) are written to `provenance.json` under a new `sentinel_decoding` block
together with the sentinel map and algorithm id
(`stage1_static_sentinel_decode_v1`). Two new roles added to
`_classify_columns()`: `diagnostic_record_network_qa` (12 columns, checked
before the pre-existing binary-flag branch since 5 of the 12 overlap it) and
`deferred_ambiguous` (`lka_pc_use`); `diagnostic_latlon` extended from 2 to 4
columns. The 90%-reliably-numeric gate in the `candidate_model_input`
dispatch branch is bypassed specifically for sentinel-mapped columns (their
numeric-ness is already fail-loud-validated by the decode step, and their
post-decode missingness is expected, not schema drift) — this was required
for the 8 `RAW_*` columns to reach the intended `>20%` high-missingness
exclusion filter in `build()` rather than being rejected earlier by the
coarse gate. Critically, **the 8 `RAW_*` columns are excluded by the
pre-existing missingness mechanism, not by name** — verified directly in
provenance output. `scripts/audit_stage1_static_attribute_matrix.py`:
independently mirrors the same sentinel map and role sets (not imported)
and adds hard-fail checks for coordinates/record-network-QA/`lka_pc_use`/
`RAW_*` leaking into `model_input`, any literal mapped sentinel surviving in
`model_input`, and manifest/matrix column-role consistency, plus positive
checks that `PERHOR`/`STRAHLER_MAX`/`dor_pc_pva`/`dis_m3_pyr`/`run_mm_syr`
remain `model_input`. `src/baseline/static_preparation.py` required **no
changes** — its role-based column selection is plain string equality against
the manifest, so new role names work automatically; confirmed by inspection,
not modified, per the hard constraint against touching that file this
increment. `tests/test_static_attribute_matrix.py` (new, 19 tests): sentinel
decoding, role classification, an end-to-end synthetic-fixture build proving
the exclusion mechanism, and auditor PASS/hard-fail regressions.

**Verification.** `py_compile` clean on both changed scripts. Full local
suite: `python -m pytest tests/ -q --ignore=tests/test_nh_dataset.py
--ignore=tests/test_nh_register.py` → 448 passed (includes the 19 new
tests). A local, checksum-unverified dry-run against the same 29-file source
mirror used for the original v001 canonical build
(`C:\PhD\Python\neuralhydrology\US_data\attributes`, output to
`tmp/stage1_static_attribute_matrix_v002_dryrun/`, gitignored, not
committed) produced: 2,843 rows × 523 columns, **473 `model_input`**
columns; all 8 `RAW_*` columns present in `high_missing_excluded_model_input`
(not in any hand-authored exclusion list); 15,018 total sentinel values
replaced across the 12 mapped columns; independent-auditor result PASS, 0
errors, 0 warnings, 32 OK checks, including all new hard-fail and positive
checks; matrix sha256
`6ff9084008a2e7af8aab0ba46716650c06bb1fa7c92de815c620c0c850c734dd`
(local-mirror dry-run only — **not** a canonical checksum, since this source
mirror has not been re-verified against the h2o mirror this session).

**Decision.** The corrected classification (sentinel decoding + two new
roles + extended `diagnostic_latlon`) is accepted as the design for the
Stage 1 v002 static-attribute matrix. `stage1_static_attributes_v001` and
its checksum remain the historical record of the 2026-07-08 canonical build
and are not overwritten or deleted, but are **superseded for modeling
purposes** — the Compact Scientific Package builder and any future training
must consume the corrected matrix once it is canonically rebuilt. The
existing compact-selector output (32 basins, `71467b5`/`65af017`) and the
canonical split assignment (`config/stage1_baseline_splits_v001/`) are
**unaffected and remain valid** — selection/splitting operate on basin sets,
independent of which static-attribute columns are classified `model_input`.
The compact static-imputation artifact
(`stage1_compact_static_imputation_v001`, built from v001) is likewise
superseded pending the corrected canonical rebuild.

**Corrected canonical rebuild — exact h2o commands (not yet run).**

```bash
# 1. Rebuild the corrected canonical matrix under a new version path
python scripts/build_stage1_static_attribute_matrix.py \
  --source-dir /data42/omrip/Flash-NH/data/static_attributes/gageii_hydroatlas_source_v001 \
  --manifest   config/stage1_initial_training_basin_manifest.csv \
  --out-dir    /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002 \
  --matrix-name stage1_static_attributes_v002 \
  --force

# 2. Run the independent auditor against the new build
python scripts/audit_stage1_static_attribute_matrix.py \
  --matrix-dir /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002 \
  --matrix-name stage1_static_attributes_v002 \
  --manifest   config/stage1_initial_training_basin_manifest.csv

# 3. Create a compact evidence bundle (matrix + manifest + provenance + audit
#    summary) for local inspection, mirroring the v001 evidence convention
mkdir -p /data42/omrip/Flash-NH/tmp/stage1_static_attributes_v002_evidence
cp /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002.parquet \
   /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002_column_manifest.json \
   /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002_provenance.json \
   /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/audit_summary.md \
   /data42/omrip/Flash-NH/tmp/stage1_static_attributes_v002_evidence/
sha256sum /data42/omrip/Flash-NH/tmp/stage1_static_attributes_v002_evidence/stage1_static_attributes_v002.parquet

# 4. Pull the evidence bundle locally for inspection (run from local machine)
scp -r h2o:/data42/omrip/Flash-NH/tmp/stage1_static_attributes_v002_evidence \
  tmp/stage1_static_attributes_v002_evidence

# 5. Only after the v002 canonical matrix is reviewed and accepted: rerun the
#    compact static-imputation step against it (same 32 compact basins,
#    same split assignment, new source matrix, new out-dir — do not
#    overwrite the v001 imputation artifact)
python scripts/prepare_stage1_compact_static_attributes.py \
  --attributes-parquet /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002.parquet \
  --column-manifest    /data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/stage1_static_attributes_v002_column_manifest.json \
  --split-assignment   config/stage1_baseline_splits_v001/split_assignment.csv \
  --target-basins       /data42/omrip/Flash-NH/tmp/stage1_compact_package_selection_v001_evidence/compact_basin_ids.txt \
  --out-dir             /data42/omrip/Flash-NH/tmp/stage1_compact_static_imputation_v002/ \
  --force

# 6. Pull the replacement compact-imputation evidence locally
scp -r h2o:/data42/omrip/Flash-NH/tmp/stage1_compact_static_imputation_v002 \
  tmp/stage1_compact_static_imputation_v002
```

**Not done.** No h2o or Moriah connection made this increment; no canonical
artifact generated (only a local `tmp/`-scoped dry-run against an
unverified source mirror); compact selector not rerun; canonical split
artifacts not modified; `src/baseline/compact_selection.py`,
`src/baseline/static_preparation.py`, target-conversion/lead-target/
validity-mask code not modified; no NH package built; no training run;
nothing committed or pushed pending review.

**Status update (2026-07-20, later same day): this "Not done" list is
superseded — the h2o commands above were run and their results accepted.
See the acceptance entry immediately below.**

## 2026-07-20 Stage 1 — Milestone: static-attribute matrix v002 + compact static-imputation v002 ACCEPTED

**Context.** The corrected canonical static-attribute matrix and replacement
compact static-imputation artifact, designed and implemented in the entry
immediately above, were built on h2o using the exact commands recorded
there, pulled locally, and reviewed. Both are **accepted**.

**Canonical matrix `stage1_static_attributes_v002`.** Source-checksum
verification: 29/29 files PASS. Canonical path:
`/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/`
(`stage1_static_attributes_v002.parquet`,
`stage1_static_attributes_v002_column_manifest.json`,
`stage1_static_attributes_v002_provenance.json`,
`stage1_static_attributes_v002_audit_summary.md`). Matrix shape: 2,843 rows
× 523 total columns. Column-role breakdown: **473 `model_input`**
(authoritative — the local dry-run's 473 estimate from the prior entry is
confirmed exactly, no longer provisional), 2 split-support, 4 diagnostic
lat/lon, 12 diagnostic record/network/QA, 1 deferred-ambiguous
(`lka_pc_use`), 29 categorical-deferred, 2 flag. Sentinel algorithm
`stage1_static_sentinel_decode_v1`, 15,018 total sentinel values decoded.
The 8 infrastructure-distance `RAW_*` columns excluded through the existing
`>20%` missingness mechanism (not by name); `PERHOR`/`STRAHLER_MAX` retained
`model_input` with sentinels decoded; `dor_pc_pva`/`dis_m3_pyr`/`run_mm_syr`
retained unchanged; direct-coordinate, record/network/QA, and `lka_pc_use`
exclusions all verified; HydroATLAS 5-basin gap unchanged and explicitly
handled. Independent audit
(`scripts/audit_stage1_static_attribute_matrix.py`): **PASS, 0 errors, 0
warnings, 32 OK checks.**

```
matrix (stage1_static_attributes_v002.parquet):
4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297

column manifest (stage1_static_attributes_v002_column_manifest.json):
02505eb4893e6848f7cbc4eabd2cdf40dd6aee64156d41744aebcbe4409f0e00

provenance (stage1_static_attributes_v002_provenance.json):
983b9f9ff187c4dfc2e8a6d7453929b31b006ff099d7682b3c1c7b348c55f022

audit summary (stage1_static_attributes_v002_audit_summary.md):
247cae508338cc51d18bc22dfd7d0124b459c5e4c12ebd07e848f66a88211f4a
```

**Compact static-imputation `stage1_compact_static_imputation_v002`.** Built
via `scripts/prepare_stage1_compact_static_attributes.py` (algorithm
`stage1_static_median_imputation_v1`, unchanged primitive) against the
accepted v002 matrix, per command 5 in the prior entry. Canonical generated
output path: `/data42/omrip/Flash-NH/tmp/stage1_compact_static_imputation_v002`.
Input matrix checksum matches the v002 canonical checksum above exactly.
Output shape 32 basins × 473 `model_input` columns; fit scope
development-training-only, fit population 2,307 basins, applied to the 32
accepted compact basins; all fit columns had valid medians; **168 total
values imputed, all on exactly one basin (`393109104464500`** — the same
designated compound-edge-case diagnostic basin from the accepted 32-basin
selection, `docs/FLASHNH_CURRENT_STATE.md`); zero remaining NaNs.

```
imputed_static_attributes.parquet:
3d476c41dda2c95481a76f7a97e288929e317b8ed0798cb4ddaa00bf4615b92e

imputed_value_mask.parquet:
61bbceb2f1643ef9184524f8c9e3c90a666396c9b44272b879c9803fcfa46796
```

**Decision.** `stage1_static_attributes_v002` is accepted as the canonical
Stage 1 baseline static-attribute matrix, superseding
`stage1_static_attributes_v001` for modeling.
`stage1_compact_static_imputation_v002` is accepted as the replacement
compact static-imputation artifact, superseding
`stage1_compact_static_imputation_v001` for modeling. Both v001 artifacts
and their checksums (matrix `eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`;
imputation checksums in the 2K-G-I / target-primitives entries above) remain
preserved as historical provenance — **not deleted, not invalidated** — and
are not overwritten.

**Unaffected / not reopened by this acceptance.** The compact selector
(`scripts/generate_stage1_compact_package_selection.py`) and canonical split
artifacts (`config/stage1_baseline_splits_v001/`) were **not rerun**; the
accepted 32-basin Compact Scientific Package selection remains valid as-is
(selection is basin-set logic, independent of static-attribute column
content); the static-imputation primitive
(`src/baseline/static_preparation.py`) is unchanged code.

**Not done.** No NH package has yet been built; no training has run. This
docs-only closure updates `docs/FLASHNH_CURRENT_STATE.md`,
`docs/decision_log.md` (this entry),
`docs/stage1_static_attribute_matrix_plan.md`, and
`docs/stage1_scientific_baseline_design.md` only — no Python, tests,
configs, split artifacts, package builders, or Slurm files were touched; no
h2o/Moriah connection was made in the course of writing this entry; Compact
Scientific Package construction has not started. **Next milestone: Compact
Scientific Package builder planning and implementation.**

---

## 2026-07-20 — Stage 1 — Executable policy reconciled to static matrix v002

**Problem.** The 2026-07-20 acceptance of `stage1_static_attributes_v002`
(entry above) updated narrative documentation, but the *executable*
scientific-baseline policy — `config/stage1_scientific_baseline_v001.yaml`
and its loader/validator `src/baseline/policy.py` — still hard-pinned the
superseded v001 identity/shape/checksum
(`stage1_static_attributes_v001`, 531 total columns, 496 `model_input`,
sha256 `eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`).
Any future policy-consuming builder would have failed loudly against the
now-canonical v002 artifact.

**Fix.** Reconciled the `static_attributes` block in
`config/stage1_scientific_baseline_v001.yaml` and the matching pinned
constants/`_expect(...)` calls in `src/baseline/policy.py` to the accepted
v002 values: `matrix_name: stage1_static_attributes_v002`, `expected_columns:
523`, `expected_model_input_columns: 473`,
`sha256: 4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297`,
`role_source: stage1_static_attributes_v002_column_manifest.json`. This is a
binding-value change, so `policy_version` was bumped `1 -> 2` (both in the
YAML and the loader's `_expect(data, "policy_version", 2)` check), per the
existing per-file policy-version convention already used in
`config/stage1_compact_package_selection_v001.yaml`. `tests/test_policy.py`
was updated to assert the v002 values and `policy_version == 2`, and to
mutation-test rejection of the old v001 matrix name, wrong column/model-input
counts, and the old policy version. The policy filename
(`stage1_scientific_baseline_v001.yaml`) is unchanged — it is the Stage 1
scientific-baseline policy artifact's name, not tied to the static matrix's
internal version. `scripts/prepare_stage1_compact_static_attributes.py`'s
usage-example docstring was updated from v001 to v002 paths (trivial,
operator-facing text only; the script's logic already takes all paths as CLI
arguments and was already re-run against v002 per the entry above).

**Unaffected / not reopened.** No scientific decision was reopened by this
patch — only the static-matrix identity/shape/checksum fields that already
changed with the v002 acceptance were propagated into the executable policy.
`src/baseline/split_audit.py`'s `V001_STATIC_MATRIX_SHA256` constant is
intentionally untouched: it independently verifies the matrix checksum that
actually built the already-frozen `config/stage1_baseline_splits_v001/`
artifacts (which were built from v001 and were not rerun), so it must keep
pointing at v001. `docs/stage1_baseline_package_implementation_plan.md` and
the mid-document 2K-G-H-era summary in `docs/FLASHNH_CURRENT_STATE.md` still
contain stale v001/531/496 prose; both are deferred to a later
documentation-reconciliation patch, not rewritten here.

**Not done.** No package builder, auditor, config-generator, mask, or
NeuralHydrology work was implemented. No h2o or Moriah connection was made.
No package was built and no training occurred. This is a policy/loader/test
reconciliation only.

---

## 2026-07-20 — Stage 1 — Compact Scientific Package implementation-contract docs reconciled to v002/32-basin state

**Problem.** The entry above reconciled the *executable* scientific-baseline
policy to `stage1_static_attributes_v002`, but explicitly deferred two
*documentation* artifacts: `docs/stage1_baseline_package_implementation_plan.md`
(the active Compact Scientific Package implementation plan) still prescribed
active/forward-looking work against the superseded `stage1_static_attributes_v001`
(531 total / 496 `model_input` columns) and a still-undecided "~12–15-basin"
illustrative compact subset; and the mid-document 2K-G-H-era summary in
`docs/FLASHNH_CURRENT_STATE.md` still presented the same v001/531/496 figures
without a superseded marker, alongside the correct v002 acceptance record at
the top of the same file.

**Fix (docs-only; no code/config/test/generated-artifact change).** Updated
active and forward-looking sections of
`docs/stage1_baseline_package_implementation_plan.md`: §1 binding-requirements
item 6 and the §3 gap-table static-attributes row now name
`stage1_static_attributes_v002` (523 total / 473 `model_input`, sha256
`4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297`); §15
"Static attribute integration" now names the v002 column-manifest filename
and 473-column count, and records that `attributes/attributes.csv` for the
accepted Compact Scientific Package is exactly the accepted 32×473 prepared
matrix; §21 sign-off item 2 records the updated 473-column audit scope while
preserving the original 2026-07-13 sign-off's decision text; §16 was rewritten
to replace the "~12–15 basin, chosen deliberately" illustrative proposal with
the actual accepted deterministic 32-basin Compact Scientific Package
selection (all `development_train`, no California/spatial-holdout basins;
see `docs/stage1_compact_package_selection.md` and the acceptance record in
`docs/FLASHNH_CURRENT_STATE.md`), and now states the frozen provisional
package architecture explicitly: one physical 32-basin package; every basin
NetCDF carries the eight accepted `v001-core` dynamic inputs plus the
diagnostic/provenance `qobs_m3s` series plus all four shifted mm/h lead
targets (`qobs_mm_per_h_lead01/03/06/12`); `attributes/attributes.csv` equals
the accepted 32×473 prepared static matrix; each lead-specific NH config
selects exactly one transformed target; raw `qobs_m3s` is never configured as
an NH training target. Rollout is documented as (1) one lead06/seq24
integration config first, then (2) the full 16 lead×seq config expansion
after that config's Moriah smoke passes — the plan no longer implies only
four configs exist or will ever exist. §12 gained a runtime-vs-audit-artifact
clarification, grounded in direct 2026-07-20 inspection of
`src/baseline/nh_dataset.py`, `src/baseline/gap_mask_io.py`, and
`src/baseline/validity_mask.py` (none modified): the currently *implemented*
runtime filter (`FlashNHDataset`) consumes a single flat
`masks/gap_timestamps.json` and computes `history_valid` live per instance,
materially simpler than the still-proposed 16-artifact `.npz` +
`masks_manifest.json` audit-artifact design in the same section; whether
precomputed sequence/lead validity masks or valid-timestamp arrays are still
needed as independent audit/off-by-one-verification evidence — and whether
such artifacts would live inside the transferable package, only in the
compact package's evidence/audit bundle, or both — remains an open decision
for the not-yet-started package builder/auditor increment. The approved rule
`sample_valid = history_valid_seq & target_boundary_valid_lead & split_valid`
is restated unchanged; a forcing gap at the future target timestamp is still
not by itself a basis for exclusion; basin-specific qobs NaNs remain a
separate target/loss-masking concern. §5 (basin-universe reconciliation) and
§9 (the illustrative I-0-era YAML policy-schema outline) each received a
short framing note marking their v001/531/496 content as valid, preserved
historical/illustrative record — distinct from, and not rewritten to match,
the current v002 state — since they describe the real, completed,
frozen split-generation process and the schema sketch that predates the
actual implemented `config/stage1_scientific_baseline_v001.yaml`
(`policy_version: 2`), respectively.

Also added a superseded/historical marker to the mid-document "Static
attributes (§3)" bullet in the 2026-07-12 2K-G-H sign-off summary of
`docs/FLASHNH_CURRENT_STATE.md`, pointing to the correct top-of-document
2026-07-20 v002 acceptance record without duplicating it and without altering
the historical decision text itself.

**Unaffected / not reopened.** No scientific decision was reopened. The
frozen split artifacts (`config/stage1_baseline_splits_v001/`) and the
accepted 32-basin Compact Scientific Package selection were **not**
regenerated or redesigned. No source code, YAML/config file, test, mask
artifact, or generated package was created or modified. No h2o or Moriah
connection was made. No training was run. Historical v001 provenance
(the real 2K-G-F-B build event, the real split-generation process that
genuinely used v001 fields, the real 2026-07-13 sign-off text) was preserved
as-is, not rewritten to falsely appear to have used v002.

**Not done.** Package-builder code, auditor code, the config generator, mask
artifacts (runtime or audit-form), NeuralHydrology integration code, and
Slurm files remain not implemented — this patch only reconciled planning
documentation with the already-accepted v002/32-basin state.

## 2026-07-25 Stage 1 — Milestone: initial full-population seed training profile

Following the full-population Moriah launch-readiness gate PASS (job
45634112, 2,307 development / 250 spatial-holdout basins, lead06/seq24),
work began on the first real full-population scientific seed training run.
Two small, bounded decisions were required to render a runnable config
without inventing new science; both are recorded here rather than only in
code comments.

**Decision 1 — named run-profile mechanism.** `src/baseline/nh_config_generation.py`
previously merged exactly one hardcoded technical profile
(`_COMPACT_SMOKE_RUN_PROFILE`) into every generated config, always recording
`compact_smoke_run_profile: true` in the generation manifest. This is now a
named-profile registry (`_RUN_PROFILES`, keyed by
`COMPACT_SMOKE_RUN_PROFILE_NAME` / `INITIAL_SEED_RUN_PROFILE_NAME`) selected
via a new `run_profile_name` parameter on `build_nh_config_mapping`,
`generate_stage1_nh_config`, and `generate_stage1_full_population_nh_config_bundles`
(default unchanged: `compact_smoke_v1`, so every existing caller/test is
unaffected). The generation manifest now always carries a generic
`run_profile_name` / `run_profile_values` / `run_profile_note` block; the
legacy `compact_smoke_run_profile: true` key is preserved byte-for-byte only
when that profile is actually used, and is never written (not even as
`false`) for any other profile — omission, not a false value, marks a
non-compact-smoke run.

**Decision 2 — initial seed hyperparameter values.** `docs/stage1_scientific_baseline_design.md`
Sec 9c documents the seed profile as "initial seed / first-viable-config
only," with two fields given as ranges rather than exact values. Both were
resolved narrowly, without inventing outside the documented range:
  - `dropout` (~0.2–0.3 documented) → **0.25** (range midpoint). **Correction
    (2026-07-25):** this entry originally claimed the config key name was
    plain `dropout`, citing
    `scripts/build_stage1_neuralhydrology_january_pilot.py` as NH 1.13
    precedent. That script is an unrun placeholder template (explicitly
    commented "LSTM placeholder -- update before running"), not executed
    evidence, and the key name was wrong. The real seed-training job
    (45639408) crashed immediately on Moriah with
    `ValueError: ['dropout'] are not recognized config keys.` The correct
    key, confirmed directly against the installed NH 1.13 package
    (`neuralhydrology/utils/config.py`'s `Config.output_dropout` property,
    `self._cfg.get("output_dropout", 0.0)`), is **`output_dropout`**. Fixed
    in `_INITIAL_SEED_TRAINING_PROFILE`, its manifest note, and the
    corresponding tests; job resubmitted.
  - `epochs` ("max 30–50, with early stopping" documented) → **40** (range
    midpoint), trained as a fixed epoch count with per-epoch checkpointing
    (`save_weights_every: 1`, `validate_every: 1`). NH 1.13 has no confirmed
    native early-stopping/patience config key anywhere in this repo's prior
    source inspection; this project's own Sec 9d selection rule (best epoch
    by validation raw-space NSE, chosen post-hoc after training completes)
    already **is** the early-stopping mechanism for this project — no live
    early-stopping callback was implemented or is needed.
  - `loss` (Sec 7: "likely an NSE-family loss," target-scaling-dependent and
    left open) → resolved to NH's built-in `NSE` loss, consistent with that
    steer and with this project's own prior Smoke 1 run (job 45370873,
    `loss: NSE`).
  - `validate_n_random_basins` → set to the full 2,307-basin development
    population (not a subsample), mirroring the compact profile's own
    convention of covering every available basin every epoch. This is
    required (not merely a preference): the post-hoc checkpoint-selection
    step compares validation metrics across epochs, which is only a fair
    comparison if every epoch validates the identical basin set.
  - `hidden_size` (128), `batch_size` (256), `optimizer` (Adam), `learning_rate`
    (1e-3), and `model` (cudalstm) are taken directly from Sec 9c's exact
    values, unchanged.

Neither decision met the task's stop-and-ask bar (a genuinely unresolved,
contradictory value that prevents a runnable config): both ranges had a
defensible, non-inventive midpoint resolution, and the early-stopping
mechanism question was already answered by this project's own existing
checkpoint-selection convention.

**Not done in this entry.** No training was run yet. The raw-space (m³/s)
evaluation layer, the GPU training Slurm script, and the basin-area
self-derivation approach (package NetCDFs carry no `DRAIN_SQKM` field; area
is instead derived from the algebraic identity relating each basin's
diagnostic `qobs_m3s` series to its built `qobs_mm_per_h_lead06` target) are
addressed separately as part of the same seed-run implementation increment.

**Decision 3 — the one permitted resource correction (`--mem`).** After the
`output_dropout` key fix, the first real training attempt (job 45639481)
started cleanly (CUDA detected, both guards passed, the full 2,307-basin
dataset loaded) but was killed by the Slurm cgroup OOM handler ~26 minutes
in, before completing epoch 0 or writing any checkpoint (`sacct -j 45639481`:
`OUT_OF_MEMORY`, `MaxRSS=66741204K` against the script's original
`--mem=64G`; stderr: "Detected 1 oom-kill event(s)"). This is a genuine
infrastructure sizing problem, not a model-skill or hyperparameter issue —
`--mem` is a Slurm resource request, not a training hyperparameter. Per the
task's "exactly ONE narrow, documented resource correction" allowance,
`run_stage1_full_population_lead06_seq24_seed_train_moriah.sbatch`'s
`--mem` was raised from `64G` to `128G` (catfish-04 has ~1TB RealMemory, so
ample headroom); no other setting (partition, GRES, batch size, workers,
etc.) was changed. Job resubmitted after this fix.

**Decision 4 — user-directed mid-run `--cpus-per-task`/`num_workers` increase
(2026-07-25, separate from the one `--mem` correction above).** After the
`--mem` fix, job 45640083 ran cleanly through epochs 1-3 with
`--cpus-per-task=8` / `num_workers=4`: training took ~40min (epoch 1, includes
one-time setup), ~19min (epoch 2), ~19min (epoch 3); validation (2,307 basins)
took ~20min (epoch 1), ~10min (epoch 2), ~10min (epoch 3) (measured from
on-disk checkpoint-file timestamps and log inspection; validation ran at a
flat ~2.1 basins/sec throughout, consistent with a CPU-bound per-basin
data-loading bottleneck rather than GPU compute). The user explicitly asked,
mid-run, to stop after epoch 3's validation finished (confirmed via the
appearance of the epoch 4 training progress bar in the log) specifically to
capture this before/after timing baseline, then raise `--cpus-per-task`
(8->16) and the run directory's own `config.yml` `num_workers` (4->12) and
resume, to see whether it speeds up the CPU-bound validation phase. This is a
Slurm-resource and dataloader-parallelism change only, not a model or
training hyperparameter, and was explicitly directed by the user rather than
an autonomous correction. Verified against
`neuralhydrology/nh_run.py`'s `continue_run()` (loads `run_dir/config.yml`
fresh on every resume; only overridden if an external `--config-file` is
explicitly passed, which this script's `continue` call never does), so
editing the run directory's `config.yml` directly before resubmitting is
sufficient — no risk of the resume silently reverting to the old
`num_workers` value. Job 45640083 was cancelled cleanly (not wall-time-killed)
at 2:00:04 elapsed with epoch 3's checkpoint already on disk, and resubmitted
after these changes.

**Decision 5 — user-directed follow-up `--mem` increase after a second OOM
(2026-07-25).** The job resubmitted under Decision 4's `num_workers=12`/
`--cpus-per-task=16` (job 45640233) correctly resumed from epoch 3's
checkpoint but was OOM-killed 19:30 into epoch 4 *training* (not data
loading), at `MaxRSS=133360076K` (~133.4G) against the then `--mem=128G`
limit (`sacct -j 45640233`: `OUT_OF_MEMORY`; stderr: "Detected 1 oom-kill
event(s)"). No `model_epoch004.pt` was written, so the safe resume point
remained epoch 3's checkpoint. Raising `num_workers` 3x (4->12) evidently
added enough per-dataloader-worker memory overhead to exceed the 128G ceiling
that had been sufficient at `num_workers=4` — this is itself a useful,
concrete finding about the memory/parallelism tradeoff for this dataset size.
Consulted the user on how to proceed (raise `--mem` further and keep
`num_workers=12`; dial `num_workers` back to a smaller compromise value; or
revert to the known-good `--cpus-per-task=8`/`num_workers=4`/`--mem=128G`
configuration). User chose to raise `--mem` further while keeping
`num_workers=12`/`--cpus-per-task=16` unchanged. `scontrol show node
catfish-01` showed ~849G free of ~1TB total `RealMemory` at the time, so
`--mem` was raised from `128G` to `224G` in
`run_stage1_full_population_lead06_seq24_seed_train_moriah.sbatch`; no
model/training hyperparameter was touched. Job resubmitted after this fix.

## 2026-07-26 — Stage 1 full-population seed-run closure decisions

Closure and handoff task, not a new experiment. The job resubmitted under
Decision 5's `--mem=224G` (job 45640243) was cancelled cleanly by the user
at the epoch-11 checkpoint ceiling, `MaxRSS=234046840K` (~223.2 GiB against
the 224G allocation — within ~1 GiB of a third OOM). No epoch-12 checkpoint
was produced. A complete raw-space (m³/s) development-validation evaluation
(2,307 basins, calendar year 2024) was then run for all 11 checkpoints;
every epoch admitted an identical 19,747,262 samples. Full comparison:
`reports/seed_validation_review_v001/aggregate/seed_ckpt_comparison_report_epochs1to11.{json,md}`.
Per-epoch median NSE 0.2168–0.2401, mean NSE -69.80 to -7.73, pooled NSE
0.4234–0.4651 — median (epoch 7) and pooled (epoch 6) disagree, mean (epoch
9) is outlier-dominated. No monotonic trend across epochs; training had
plateaued well before the epoch-11 cancellation.

**Decision 6 — seed-run outcome.** The full-population seed run (2,307
development basins, `qobs_mm_per_h_lead06`, `seq_length: 24`, epochs 1–11)
is closed as a **successful pipeline proof and initial optimization
baseline**. It is explicitly **not** a tuned model and **not** the official
Stage 1 benchmark. No temporal-test or spatial-holdout data was accessed at
any point in this run or its evaluation.

**Decision 7 — median per-basin raw-space NSE is the primary selection
metric.** Because the three natural cross-basin aggregations of per-basin
NSE (median, mean, pooled) disagree on the top checkpoint (epoch 7, 9, and 6
respectively) and mean NSE is dominated by extreme negative outliers on a
small subset of basins, **median per-basin raw-space NSE on development
validation** is adopted as the primary run/checkpoint-selection statistic
project-wide going forward. Mean per-basin NSE and pooled NSE are retained
as secondary diagnostics only. This resolves the gap flagged in
`docs/stage1_scientific_baseline_design.md` §7 (mean-NSE-can-hide-failure)
and formalizes the previously undocumented `selection_basis:
"development_validation_only_raw_space_median_nse"` convention already used
by `scripts/evaluate_stage1_seed_raw_space.py`.

**Decision 8 — no scientifically meaningful winner across the plateau.**
Epoch 7 (max median NSE, ≈0.2401) is recorded as the deterministic
representative checkpoint of this seed run under the Decision 7 rule, but
this is **not** a claim that epoch 7 is scientifically meaningfully
superior to nearby checkpoints (6, 9, 10 are within noise on median NSE).
NSE-sign fractions (~78–81% positive, ~12–13% > 0.5, ~19–22% negative) and
all secondary metrics are essentially flat across all 11 epochs.

**Decision 9 — required distribution reporting.** Future raw-space
evaluations must report the per-basin metric distribution
(p1/p5/p10/p25/p50/p75/p90/p95/p99) and NSE sign fractions (>0, >0.5, <0),
not just a single summary statistic — this is what surfaced the Decision 7
disagreement and must not be lost in future reporting.

**Decision 10 — early-stopping policy for future Stage 1 runs.** Save every
epoch's checkpoint. No stop before epoch 6. Run the official raw-space
validation every 2–3 epochs (not every epoch — validation throughput is the
CPU-bound bottleneck, see Decision 11 and
`docs/stage1_neuralhydrology_preflight.md`). Minimum meaningful improvement:
0.005 median NSE between successive official validation events. Patience: 3
validation events without meeting the minimum improvement. Maximum 30–40
epochs. Retain the best checkpoint by median NSE. Temporal-test and
spatial-holdout data are never used for stopping or selection decisions.

**Decision 11 — the 12-worker/224G configuration must not become the
default.** The `--cpus-per-task=16`/`num_workers=12` change tested in
Decision 4 produced no measurable training or validation speedup (validation
held a flat ~2.1 basins/sec before and after — see
`seed_ckpt_comparison_report_epochs1to11.md`) while requiring the `--mem`
ceiling to be raised to 224G (Decision 5) and running within ~1 GiB of a
third OOM at cancellation. This combination is a **known-expensive,
no-benefit configuration** and must not be used as the default for future
Stage 1 runs without first diagnosing the actual validation bottleneck
(suspected: per-basin data loading, not GPU compute or worker count).

**Decision 12 — resume integrity finding, formalized.** The epoch-3 →
epoch-4 continuation (Decisions 3–5) restores model weights and full Adam
optimizer state correctly via NeuralHydrology's `continue_run()`, but
reseeds `random`/`numpy`/`torch`/`torch.cuda` RNG to the fixed `cfg.seed`
rather than continuing the pre-interruption stream, and NeuralHydrology has
no dataloader shuffle-state serialization. **The continuation is
scientifically valid but not bitwise-equivalent** to an uninterrupted
11-epoch run — a standing caveat on any comparison spanning the epoch-3/
epoch-4 boundary, and on any future run that resumes after an interruption.

**Decision 13 — learned static representation deferred to next phase.** The
checkpoint-comparison plateau, combined with the current static-attribute
handling (raw concatenated attributes, no learned embedding), indicates a
learned static representation will likely be required to meaningfully move
past this plateau. This is **not** designed or implemented here — it is
explicitly in scope for the next phase ("Stage 1 validation and
optimization foundation").

**Not done in this entry.** No training, no re-evaluation, no temporal-test
or spatial-holdout access. This entry only records closure decisions over
already-completed, already-evidenced work.

## 2026-07-26 — Stage 1 validation and optimization foundation — Parts A-K decisions

Design/tooling/documentation foundation phase, opened immediately after the
seed-run closure above (Decision 13). **No training run was launched in
this phase; no hyperparameter sweep was run; temporal-test and
spatial-holdout data were never accessed.** Full account:
`docs/stage1_validation_optimization_foundation.md`; evidence:
`reports/stage1_validation_optimization_foundation_v001/` (untracked).

**Decision 1 — static-pathway audit confirms a learned embedding is a
genuinely novel architectural variant.** Direct inspection of
`neuralhydrology/modelzoo/cudalstm.py` and `inputlayer.py` against the
seed run's own generated configs confirms `statics_embedding` was absent
(NH 1.13 resolves this to `nn.Identity()`, i.e. raw concatenation of all
473 static attributes). This resolves Decision 13's open question: a first
embedded-static candidate is not a relabeling of the seed's own
architecture, and is therefore in scope as a design-only candidate (see
Decision 5 below).

**Decision 2 — 400-basin frozen development-validation screening subset
adopted for future per-epoch comparisons.** Selected deterministically
(seed=42) from the 2,307 development-training basins. Validated against
all 11 seed-run checkpoints: the subset's per-epoch median NSE tracks the
full-population median NSE closely (Spearman 0.90, Kendall 0.82, max
absolute difference 0.0053). Adopted as the recommended per-epoch
comparison mechanism for future training runs, reserving full-population
validation for finalist checkpoints only (see Decision 6).

**Decision 3 — early-stopping policy (Decision 10 above) is now an
executable, restart-safe state machine**, not policy prose alone:
`config/stage1_early_stopping_policy_v001.yaml` +
`src/baseline/early_stopping.py`. Idempotent replay of the last recorded
event, hard rejection of out-of-order/inconsistent replay, and best-
checkpoint retention are all enforced in code, not left to a training
script's own bookkeeping. 29 focused tests pass, including a structural
proof that no public function accepts a test/holdout-shaped parameter.

**Decision 4 — optional W&B tracking module added, disabled by default.**
`config/stage1_wandb_tracking_policy_v001.yaml` (`enabled: false`, `mode:
disabled`) + `src/baseline/wandb_tracking.py`. Every logged item is
mirrored in-memory regardless of backend; credential-shaped keys are
rejected structurally; artifact references above a small size ceiling
(1 MiB default) are refused, so large prediction/checkpoint/NetCDF/Parquet
files can never be logged through this module. This module never launches
a sweep or a training run and does not itself decide which fields a future
training harness passes to it. 30 focused tests pass.

**Decision 5 — first embedded-static CudaLSTM candidate, design/config +
structural-smoke only.** `embedded_static_cudalstm_pilot` run profile added
to `src/baseline/nh_config_generation.py`: the existing compact-smoke
technical settings (small scale, 2 epochs) plus one addition,
`statics_embedding: {type: fc, hiddens: [128, 64], activation: tanh,
dropout: 0.1}`, validated structurally by a new
`validate_statics_embedding_spec()` function. **Not trained, not compared
against the seed run, no winner declared** — this is exactly the scope
Decision 13 flagged as the next phase's responsibility, and no further than
that.

**Decision 6 — corrected operational-defaults recommendation for the next
Stage 1 training run.** An initial draft of the next-run resource
recommendation (never committed) mistakenly proposed keeping the seed run's
mid-run-escalated `--cpus-per-task=16`/`num_workers=12`/`--mem=224G`
configuration as the default. This was caught and corrected before being
committed: per Decision 11 above, that configuration produced **no
measurable speedup** and only existed because Decision 4's (2026-07-25,
seed-run) worker increase forced Decision 5's (2026-07-25, seed-run) memory
increase. The corrected recommendation reverts to the last known-good,
comfortably-margined configuration: `--cpus-per-task=8`, `num_workers=4`,
`--mem=128G` — unchanged from the seed run's own Decision 3 fix, before its
Decision 4 experiment. The new recommendation this phase actually adds is
independent of that reverted point: use the Decision 2 screening subset for
per-epoch validation cadence, reserving full-population validation for
finalist checkpoints.

**Decision 7 — two ad hoc diagnostic scripts retained, not promoted or
discarded.** `scripts/aggregate_stage1_seed_checkpoint_report.py` and
`scripts/dump_per_basin_table.py` (both already used to produce the
committed-evidence-pending `reports/seed_validation_review_v001/` report)
are recommended to be kept and committed under `scripts/` unmodified — both
are thin, structurally test/holdout-safe (`--period` hardcoded to
`"validation"`) wrappers over already-certified, already-tested evaluation
functions, not generic library code warranting promotion into
`src/baseline/`.

**Not done in this entry.** No hyperparameter sweep. No embedded-static or
EA-LSTM training run. No temporal-test or spatial-holdout evaluation. No
change to the certified Compact Scientific Package or the canonical basin
splits. No commit performed automatically — see this phase's own §19
git-status/commit-structure proposal for a human-actionable recommendation
only.

## 2026-07-27 — Commit-readiness pass for the validation-and-optimization-foundation phase

Conservative pass resolving five small ambiguities flagged in strategic
review before committing the phase above. **No training run launched, no NH
inference run, no sealed-data access, no screening-subset redesign, no
across-epoch-median skill definition introduced, no full-population
embedded-static profile created, no commit performed.** Evidence:
`reports/stage1_validation_optimization_foundation_v001/commit_readiness_epoch7_epoch9_sensitivity/`
(untracked).

**Decision 1 — epoch-7 vs. epoch-9 anchor-epoch sensitivity check: retention
conditions fail; epoch-9 artifacts neither replaced nor auto-regenerated.**
Using already-persisted per-basin NSE (no inference rerun), the existing
`compute_skill_quartile_edges`/`assign_skill_stratum` functions were applied
to epoch 7 and compared against epoch 9 for all 2,307 development basins:
75.8% same skill stratum (1,749/2,307; 516 moved by one stratum, 42 by more
than one) — below the ~90% review heuristic. Regenerating the screening
subset and hydrograph atlas at epoch 7 (identical policy/seed) gave basin
overlaps of 82/400 (Jaccard 0.114) and 3/24 (Jaccard 0.067) against the
epoch-9 candidates — both far below ~90%. The epoch-7 screening-subset
candidate's subset-vs-full validation tracking is also markedly worse than
epoch 9's (Spearman 0.482 vs. 0.900, Kendall 0.345 vs. 0.818, top-3-epoch
overlap 1 vs. 2, max abs. median-NSE diff 0.0175 vs. 0.0053). Per this
check's own explicit stopping rule, the epoch-9 screening-subset and
hydrograph-atlas artifacts are **not** regenerated or replaced, and **no**
across-epoch-median or other new skill definition is introduced. This is
recorded as an open item for user review, not resolved in this pass.

**Decision 2 — embedded-static pilot profile scope clarified, not
retuned.** `embedded_static_cudalstm_pilot`'s `hiddens=[128, 64]`,
`activation=tanh`, `dropout=0.1` are unchanged. Confirmed structurally
already correct: the manifest always records `run_profile_name` +
`run_profile_note` (STRUCTURAL-SMOKE-ONLY wording already present), and
`scripts/generate_stage1_full_population_nh_config.py`'s own
`_KNOWN_RUN_PROFILES` tuple does not include this profile name, so it cannot
become the full-population generator's default even silently. Added one
clarifying paragraph to
`reports/.../part_i_embedded_static_pilot/part_i_embedded_static_cudalstm_pilot.md`
stating explicitly that this is a structural-smoke construction choice, not
the first scientific embedded-static candidate, and that full-population
embedded-static candidates are later, separately-scoped optimization-phase
work.

**Decision 3 — early-stopping and W&B documentation wording tightened to
distinguish "implemented and tested" from "operationally wired into
training."** No code change (Parts E/F's own evidence docs already used this
framing); `docs/stage1_validation_optimization_foundation.md` and
`docs/FLASHNH_CURRENT_STATE.md` now state explicitly, at the phase-index and
current-state level, that both modules are implemented and tested and that
real training-orchestration/harness integration remains pending, so neither
document can be misread as claiming a real run is already auto-stopped or
auto-logged.

**Decision 4 — screening-subset and hydrograph-atlas wording distinguishes
"selection design/candidate" from "settled, authoritative artifact."**
`docs/stage1_validation_optimization_foundation.md`'s Parts table now
describes Part D's output as a screening-subset *candidate* "to be frozen"
(not already frozen) and Part C's output as the atlas *selection design*
plus an epoch-9 candidate basin list, explicitly noting the final
observed-vs-predicted atlas is not yet generated. This is a wording
correction only — neither Part's underlying method or epoch-9 candidate
changed.

**Decision 5 — supersedes Decision 7 (2026-07-26) on the two diagnostic
scripts: excluded from the proposed foundation commit for now, left
untracked.** `scripts/aggregate_stage1_seed_checkpoint_report.py` and
`scripts/dump_per_basin_table.py` remain useful, unmodified, and undeleted,
but — to keep this commit-readiness pass conservative and because neither
script has a dedicated CLI test — they are recommended to stay untracked
provenance/reference scripts for now rather than entering the proposed
commit. They may be tested and committed later if reused in the real
optimization harness.

**Not done in this entry.** No training run. No NH inference run. No
sealed-data (temporal-test/spatial-holdout/California) access. No
screening-subset or hydrograph-atlas redesign. No replacement of the
epoch-9 artifacts. No across-epoch-median skill definition. No real
optimization harness. No W&B/early-stopping training integration. No new
full-population embedded-static profile. No full or repeated test-suite
run beyond what Part B's (already doc-only) change required. No commit
performed automatically.

## 2026-07-27 — Stage 1 validation and optimization foundation — final status resolution and commit closure

Resolves the open item from the commit-readiness pass above and closes out
the phase for commit. **No further scientific analysis, no additional
epoch comparison, no across-epoch skill definition, no regeneration of the
screening subset or atlas selection, no algorithm change, no policy change,
no full-population embedded-static candidate, no training, no inference, no
sealed-data access.**

**Decision 6 — 400-basin screening subset accepted as `provisional
operational screening subset v001`.** The existing epoch-9-based selection
is deterministic, reproducible, and stratified by geography, physical/
hydroclimatic attributes, flow variability, and seed skill; it tracks the
full 2,307-basin population well across the existing 11 checkpoints
(Spearman ≈0.90, Kendall ≈0.82, max abs. median-NSE diff ≈0.0053); the
epoch-7 sensitivity candidate performed materially worse on every one of
those measures. Exact basin membership is sensitive to the anchor checkpoint
because the design contains many small composite strata and seeded
within-cell draws — this sensitivity does **not** invalidate the subset's
operational purpose. **Not yet permanently frozen or scientifically
authoritative.** The full 2,307-basin development-validation population
remains authoritative for final checkpoint, run, architecture, and
hyperparameter selection. **Prospective validation rule:** use the subset
for frequent feedback and early pruning; over approximately the first 3-5
materially different future model runs, compare subset-based conclusions
against full-population validation; reconsider or formally freeze the
subset only after that prospective evidence exists. No search for a
supposedly optimal anchor checkpoint was performed or is planned now.

**Decision 7 — 24-basin hydrograph-atlas selection accepted as
`deterministic provisional hydrograph-atlas selection v001`.** The existing
epoch-9-based list is reproducible; balanced by validation-skill stratum,
basin-area class, and east/west geography; and provides useful HUC02/
macroregion breadth. Its purpose is structured visual inspection and
trust-building, not statistical estimation or model selection, so basin-
identity sensitivity to the skill-anchor checkpoint is acceptable for this
use. **The deterministic selection framework is complete; the final
observed-vs-predicted hydrograph atlas is not yet generated.** When the
actual atlas is built, the selected list may be retained or revised using a
later model or a more stable cross-model skill definition, without
reopening the selection framework itself.

**Decision 8 — general interpretation, binding on both artifacts.** Exact
membership stability is not required for either artifact; reproducibility,
stratification, transparency, and fitness for purpose are the requirements.
Neither artifact is an independent test set. Neither replaces full
development validation. Neither may include temporal-test, spatial-holdout,
or California information at any point.

**Decision 9 — supersedes Decision 5 (2026-07-27, above) only in
confirming, not changing, its conclusion.** The two diagnostic scripts
(`scripts/aggregate_stage1_seed_checkpoint_report.py`,
`scripts/dump_per_basin_table.py`) remain untracked and excluded from the
foundation commit: under the current state they have no dedicated CLI
tests. Not deleted; may be tested and committed later if reused in the
optimization harness.

**Commit closure.** Two commits proposed and created from the accumulated
phase diff: (1) foundation implementation — percentile diagnostics,
hydrograph-atlas selection/event foundation, screening-subset selection and
validation tooling, early-stopping policy engine, W&B tracking wrapper,
embedded-static structural-smoke config-generation support, associated
policy YAML files, associated tests, and reusable generation/analysis
scripts; (2) documentation closure — the five status documents listed at
the top of this entry's parent phase plus this decision log. Generated
evidence under `reports/` and the two untested diagnostic scripts remain
untracked. Exact commit hashes and push status are recorded in the
session's final report, not duplicated here.

**Not done in this entry.** No training run. No NH inference run. No
sealed-data access. No further epoch comparison. No across-epoch skill
definition. No screening-subset or atlas regeneration. No selection-
algorithm change. No early-stopping or W&B policy change. No full-
population embedded-static candidate. No repeated full test-suite run
(relies on the previously reported 1094/1094-effective regression result;
no production code changed since).
