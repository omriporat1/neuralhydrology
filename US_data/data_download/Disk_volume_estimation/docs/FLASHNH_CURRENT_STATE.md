# Flash-NH Current State

## Water-year rotation: both arms trained and picked; presentation list v001 fixed; 12 epochs and λ {0.5, 2, 8} kept; assessment-year scoring (stage C) committed (7648426), run on all five cycles and checked (job 46935449); comparison C1-C4 done and checked (job 46965448), results laid out per the presentation list; build choices confirmed and hydrograph figures v2 final (decision-log 2026-11-29, 2026-11-30); walkthrough results 1-5 and item 4 accepted, appendix left; supervisor meeting: event scores (full scope) first, then WY2026 opened once, then the longer-context LSTM (decision-log 2026-12-02); event threshold = per-basin 2-year / 5-year floods from our own hourly record, and event-score design decided, nothing computed (decision-log 2026-12-03); sealed sets WY2026 + 250 held-out basins: one frozen procedure, opened once per stage, reported apart, opening code written and in review; timing lags join the event-score report, code written and in review; development flow download for the thresholds running on h2o (decision-log 2026-12-06); opening code reviewed, fixed and pushed, held-out download queued behind the development one, event-score re-review passed (decision-log 2026-12-07); flood thresholds: 80 % usable year, three tiers, regional estimate with flag, floor 0.02 mm/h (e56e470), sealed event-score design choices 1-6 decided, step-runner fixes and O1/O6 in, development download restarted faster (decision-log 2026-12-08); event-score reader v002 on the tiered table with the answers Q1-Q7 and S1, reviewed and fixed (020affa, a5bf0e9), 3 % floor check runs when the download lands, long-context study planned as a four-arm ablation (decision-log 2026-12-09); flood thresholds built (PASS); development event scores WY2021-25 done at three floors (9abc5c7); event-CSI pick checked as sensitivity, adopted pick unchanged; sealed event-score entry with finalised read mode built, reviewed and pushed (63ebd57) (decision-log 2026-12-10 to 2026-12-13); package v003 (v002 + WY2026) built, checked and on Moriah; sealed-context page for the meeting; WY2026 development opening launched (claim 47346501); held-out opening prepared, claim fix in progress (decision-log 2026-12-14); WY2026 development opening completed after a finalise fix (33aa02a): finalise, flood counts acknowledged, event scores done; results read along two questions (replication, five-model diversity) (decision-log 2026-12-15); meeting with Efrat: stage 1 closes after the held-out opening with a summary and plan review on Dec 30, flood rule kept, F1 added as a standard event score, richer rain inputs parked (decision-log 2026-12-16); held-out questions answered, analysis plan v001 frozen, held-out claim/finalise code pushed, held-out opening launched (decision-log 2026-12-17); held-out opening stage 1 done: flood counts acknowledged, event scores run, reading outputs built on Moriah (decision-log 2026-12-20); held-out reading rebuild v002 with the frozen per-cycle counts-only rule, hourly ensemble and alarm vote (decision-log 2026-12-21); stage-1 messages settled (decision-log 2026-12-23); lead-time experiment approved, step 0 done, pilot in preparation (decision-log 2026-12-28, 2026-12-29); literature-review rules recorded (decision-log 2026-12-24)

**Today (2026-12-29; covers 2026-12-24 to 2026-12-29).** Lead-time experiment started, stage-1 page and IGS abstract written. Pilot of 3 training runs launched on 12-29; its scoring code is committed locally, not pushed. origin/master = **15a5785**.

- **Lead-time experiment approved** (decision-log 2026-12-28; outline `.scratch_local/lab_talk_litrev_20261220/LEAD_TIME_EXPERIMENT_OUTLINE_20261227.md`). Step 0, on the existing 6-hour forecasts in the 2,307 development basins, WY2021-25, is done:
  - Timing (`.scratch_local/control_20261228/tolerance/RESULT.md`): 2,292 of 8,124 floods detected (28 %); 1,706 (21 %) with at least 1 hour of warning. Tightening the tolerance to 3 and 1 hours gives 2,263 and 2,162 detected.
  - Rain (decision-log 2026-12-29; `.scratch_local/flood_rain_groups_20261229/RESULT.md`): of the 5,832 missed floods, late rain is a likely reason for 1,811 (31 %), may have helped in 1,082 (19 %), is not a good explanation for 2,574 (44 %), and 363 (6 %) had too little rain to tell. The split was chosen after the first results and does not prove the cause; with a stricter count of the long floods, 44 % becomes 28 %. Main numbers recomputed by a separate agent; one rank correlation in the timing result is 0.48, not 0.47.
- **Pilot launched 12-29** (lead times 1, 3 and 12 hours; rotation 3: training WY2021, 2022 and 2025, checkpoint year WY2024, test year WY2023), jobs 47728353 (1 h) and 47728740 (3 and 12 h), commit 15a5785. At 18:06 all three were running without errors: 1 h had finished its 12 training epochs, 3 h had finished 5, 12 h was loading data. Each run then predicts the checkpoint year, about 2 hours. **The Moriah checkout stays at 15a5785 until all three have finished.** One test year gives no conclusion; five are needed (Omri).
- **Pilot scoring code** (cf07a98, d67bb71, 8a7ea0b): the scoring session reports 64 tests passing, the saved 6-hour numbers reproduced, and a review with nothing blocking. It has not run on Moriah or on real 1, 3 or 12 hour predictions. Main number: share of floods with an alarm in time; "caught" second. The copy of the last measured flow needs a gauge, so it is a reference for gauged sites only. The table and figure are being changed to show this.
- **Approved by Omri, with conditions** (draft `.scratch_local/control_20261229/DECISION_LOG_DRAFT_lead_time_go_ahead.md`): push, 3 short GPU jobs and scoring once all three runs pass their checks; then 12 further runs (the other four rotations, about 56 GPU-hours) if the pilot is scored without errors and the 1-hour model catches at least as many floods as the 6-hour model. Status after this commit: `.scratch_local/control_20261229/HANDOVER_20261230.md`.
- **Before any new opening of WY2026 or the held-out basins, and before rerunning the 6-hour flood scoring:** renew the file-version list, because 15a5785 changed two files it checks.
- **Stage-1 summary page** for Dec 30, private: https://claude.ai/artifact/PD62gykeYA7LA9F1STZ2FP; offline copy `.scratch_local/stage1_summary_20261227/index.html`. Messages as in the decision log (2026-12-23, message 2 reworded 12-28).
- **IGS 2027:** registration done (12-24); abstract sent to Efrat by Omri (12-28), not submitted; deadline Dec 31.
- **Lab talk** moved to **Jan 13, 2027**; slides at v009 (`.scratch_local/lab_talk_litrev_20261220/`). Lasting decisions: decision-log 2026-12-24.
- **Waits on Omri:** Efrat's comments and submission of the IGS abstract; the IGS decision-log draft (after submission); three lead-time decision-log drafts (go-ahead, pilot, scoring).
- **Carried:** the origin of false alarms stays exploratory and parked (12-23); warned-before-the-rise split of caught floods and the "flow stays as it is now" reference (12-22); fix the Moriah id-check pattern before the next held-out reading (12-21); smallest detectable improvement, an idea for January (12-23).

**User decision (2026-11-11).** The water-year rotation PROPOSED on 2026-10-22 (below) is adopted: five cycles over WY2021-WY2025 with the P19 120 h baseline, checkpoint choice on all 2,307 development basins, a flood-aware checkpoint pick reported for every arm, the unchanged 12-epoch / 50k-update budget, WY2026 as the protected test year, and a second magnitude-weighted-loss arm whose specification must be approved before any rotation score is seen. Full entry, cycle table and gates: `docs/decision_log.md` (2026-11-11).

**Pre-launch gate — leak fix (done, 3dad779).** `FlashNHDataset` (`src/baseline/nh_dataset.py`) (a) blanks every training target whose target time lies outside all declared training periods, before the per-basin std and the scaler are computed, and (b) admits an issue hour only if both it and its target hour lie inside one period slice. Tests: `tests/test_nh_dataset_multislice.py`. The blanking also applies to single-period training (user decision 2026-11-12; earlier runs are no longer bit-reproducible with the new code).

**Pre-launch gate — split contract v001 FROZEN (done, dec4f03; user decision 2026-11-12).** `flashnh_wy_rotation_split_v001`, generated by `src/baseline/wy_rotation_split.py`, checksum `125b071b…7422983`: rotation table, 6 h lead, water-year UTC bounds, boundary-hour convention A, the 2,307-basin development population and the observation upper bound 2025-09-30 23:00 UTC. Calendar 2025 is no longer sealed for the development rotation.

**Loader sealing (done, 6f7310b; user decisions 2026-11-15).** Under `flashnh_split_contract` + `flashnh_rotation_cycle`, the loader reads observations only inside the cycle/period windows and never past the upper bound, and writes sealing receipts (`train_data/flashnh_split_sealing_{period}.json`). The raw-space scorer and the hydrograph-figure tool take basin area from the training windows only and require matching receipts. Contract keys under a dataset other than `flashnh` are refused at config load. The figure tool refuses result pickles outside their run folder. Other whole-file area tools must not be used on rotation runs until locked the same way. Tests: `tests/test_nh_split_sealing.py`. Three independent reviews; packet `.scratch_local/review_packets/20261112_loader_sealing_v001/`; decision-log entry 2026-11-15.

**Metric, checkpoint and arm-2 spec v001 FROZEN (d63497d; user decision 2026-11-16).** `docs/wy_rotation_metric_spec_v001.md` (sha256 `157ece67…a898`): per-basin NSE and Q98-normalised flood error, an NSE pick and a flood pick per run on the checkpoint year, the magnitude-weighted arm-2 loss at λ ∈ {0.5, 2, 8}, and the claim rules. Read together with the 2026-11-17 G1 erratum: a scored epoch holds every development basin except explained-missing ones (0 admissible targets, same set across epochs and arms; decision-log 2026-11-15 and 2026-11-17).

**Run plumbing (f5a186f, 80a8d99).** Five score-blind cycle configs from the unchanged P19 120 h config, per-epoch checkpoint-year evaluation, a runner with receipts and a verifier that accepts explained-missing basins. Canary 46731318 plus CPU re-verify 46748201: passed.

**W&B stage A (ec16ec4, fix 3b5fc61; decision-log 2026-11-16).** Project `flashnh-wy-rotation`, training-side logging only. 3b5fc61 uploads Flash-NH files under `flashnh/` and refuses W&B-reserved names, after CPU smoke 46762307 showed W&B overwriting the run's `config.yaml`. Stages B (checkpoint-year scores) and C (assessment-year scores) are not built.

**WY2026 (a17002e, 5db8e38).** Refetch and structural QC done; legacy USGS audit statistics clip at 2025-09-30 23:00 UTC. No WY2026 flow value has been looked at.

**Baseline cycle 1 trained and verified (job 46762920_0, 2026-11-17).** Commit 3b5fc61, catfish-01, 4 h 40 min (12 epochs × ~10 min training, ~2 h checkpoint-year evaluation). 2,289 basins evaluated plus 18 explained missing (WY2022); score-blind verifier passed; `config.yaml` sha matches the manifest; W&B `train/avg_loss` equals the log for all 12 epochs; no score was computed or sent. **No NSE or flood pick exists yet.** Evidence: `.scratch_local/wy_rotation_runs_v001/cycle1_evidence_46762920/`.

**Baseline cycles 2-5 trained (job 46774453, 2026-11-18).** All five baseline cycles are now trained under the score-blind runner. No score has been computed.

**Runner fixes (9c9f346, d8dfa5c; decision-log 2026-11-18).** Repeated runs are refused; a narrow `--resume-from-job`; resuming across a code change re-evaluates all epochs; W&B is closed in `finally`; the run lock and receipts are hardened. Pushed through 19b4f28.

**Gate 4 scorer PASSED and pushed (4cd6449, 2026-11-19).** Module: `src/baseline/wy_rotation_scoring.py`. Review: first review, then two delta re-reviews, the last with no required fix; 357 tests pass. Packet: `.scratch_local/review_packets/20261119_wy_rotation_scorer/`.
- Scoring refuses to run without the score-blind eligibility table.
- Picks and the stage B/C unlocks refuse a missing or stale round-E reconciliation.
- Score files record every training commit in the run's resume chain.
- A `PermissionError` stops a run as a defect.

Decisions Q1-Q3 and A-D: decision-log 2026-11-19. Decision C (acknowledgement flag to resume after a defect stop) implemented in 39c478b + d43e9b6 (decision-log 2026-11-22). Still open: optional hardenings E1, E2 and D2, D4, D6, D7.

**Score-blind eligibility table v002: done (commit 4242c7c, job 46897633; decision-log 2026-11-24).** The table now counts only history-valid hours (no gap timestamp in the 120 h input window), the same hours NeuralHydrology evaluates. It is tied to seq_length 120. The scorer's check against the table (round E) now requires the same basins, not only the same counts, with one exception Omri set: a basin the scorer leaves out for area (cycle 4: 10246846, 14198500). `SCORER_VERSION` = `wy_rotation_scoring_v002`; scoring, picks and unlocks refuse the v001 table and v001 records. All five cycles agree basin by basin. 16 basin-years changed flood eligibility from v001 (WY2021 −3/+2, WY2022 −2, WY2023 −9); no panel basin among them. Table `.scratch_local/wy_rotation_eligibility_v002/evidence_job46897633/` (sha256 `ab068fc5…2dde01`). Cause: diagnostic job 46883162 (`.scratch_local/wy_rotation_baseline_picks_v001/ROUND_E_DIAGNOSTIC.md`). Superseded: table v001 (job 46799971, sha256 `fb98fa88…`), kept on disk.

**Hydrograph reference panel FROZEN (d50abae, code 44a9ecd; decision-log 2026-11-22, C5 = option C).** `configs/wy_rotation_reference_panel_v001.json` (sha256 `c4bfabee…a3efa7`), 12 GAGES-II Ref basins, frozen before any rotation score; one annotated flood-ineligible basin-year (09470750, WY2025).

**Arm 2 (magnitude-weighted NSE loss) trained (decision-log 2026-11-22).** Gate 4 passed; code dd782cf. Canary 46867564 passed. Campaign array 46869978: 15/15 runs (5 cycles × λ ∈ {0.5, 2, 8}) COMPLETED. Score-blind post-run checks (2026-11-23): all receipts complete, weight constants match every run, per-row G4 job 46882208 passed on all 15 rows (0 differences in admitted observations vs the baseline). No arm-2 score computed. Evidence: `.scratch_local/wy_rotation_arm2_v001/`.

**Baseline checkpoint-year picks (stage B): done for all five cycles (job 46898940, 4242c7c, scorer v002; decision-log 2026-11-24).** NSE pick / flood pick by cycle: c1 (WY2022) epoch 10 / 4; c2 (WY2023) 2 / 7; c3 (WY2024) 1 / 8; c4 (WY2025) 11 / 6; c5 (WY2021) 11 / 5. Cycles 3-4 reproduce the v001 picks byte for byte. The NSE pick sits at the 12-epoch budget edge in 2 of 5 cycles, so it carries the "possibly budget-limited" label; the flood pick is not flagged. The label is accepted with 12 epochs (decision-log 2026-11-26; re-confirmed by Omri 2026-12-03). Context: the like-for-like held-out loss is flat over epochs 1-12 in every cycle (−5% to +3%; report section 6b, https://claude.ai/artifact/LPdDv27aQXzgkqsJQeuczL). Evidence: `.scratch_local/wy_rotation_baseline_picks_v002/` (`PICKS.md`). Superseded: v001 partial picks (job 46870524).

**Arm-2 checkpoint-year picks (stage B): done and accepted (job 46908620, 4242c7c, scorer v002; decision-log 2026-11-25).** 36 candidates per cycle (λ ∈ {0.5, 2, 8} × 12 epochs), procedure unchanged. NSE pick / flood pick by cycle: c1 epoch 12 λ0.5 / 4 λ8; c2 8 λ0.5 / 11 λ8; c3 7 λ0.5 / 11 λ8; c4 8 λ0.5 / 8 λ2; c5 11 λ0.5 / 5 λ8. NSE picks sit at the low λ edge in 5/5 cycles, flood picks at the high edge in 4/5 (Omri: expected). "Possibly budget-limited" now on 3 of 4 rules (baseline NSE, arm-2 NSE, arm-2 flood). Evidence: `.scratch_local/wy_rotation_arm2_picks_v002/` (`PICKS.md`).

**Assessment-year scoring (stage C): committed, pushed, run and checked (7648426; decision-log 2026-11-26).** `src/baseline/wy_rotation_assessment.py`, 36 tests, scripts and the tracked presentation list `docs/wy_rotation_presentation_list_v001.md` (sha256 `75b50375…9205`, required by every stage-C step). Moriah array 46935449: cycles 1-5 COMPLETED exit 0 (2026-11-26 23:15 to 11-27 03:03; 5 h 50 min to 9 h 38 min per cycle, above the 3-4.5 h estimate because NeuralHydrology reloads every basin per checkpoint in the test period). NeuralHydrology wrote `test/` folders into the real run folders, as agreed (Q2). Checks 2026-11-29: 38/38 per cycle passed; score-blind recheck job 46965202 found only the expected `test/` folders. Evidence: `.scratch_local/wy_rotation_assessment_v001/evidence_job46935449/`. The submit script's "already queued" gap (silent pass without `squeue`) is fixed in 454489c (2026-12-06, local).

**Stage-C comparison C1-C4: done, checked, laid out; no verdict (2026-11-29).** Job 46965448 COMPLETED 0:0; output copied with matching sha256 to `.scratch_local/wy_rotation_assessment_v001/evidence_job46965448/` (`assessment_comparison.json` sha256 `845c3eb5…7238`). Checks `checks/comparison_checks.json`: every required item passed; an independent local recount matched every cell. The record has no commit field; the commit is shown by the job's HEAD guard plus Moriah HEAD 7648426. Results in presentation-list order, numbers only: `.scratch_local/wy_rotation_assessment_v001/RESULTS_C1_C4.md`, figures `results_figures/` (designed figures plus `_zoom75` copies at ± the 75th percentile, Omri 2026-11-29), 15 hydrograph figures (extraction job 46968249; 46968190 failed on a script bug), appendix A5 and A8, region outlines from the USGS WBD HUC02 file (downloaded with Omri's approval; `huc02_download/provenance.json`). Interactive page: https://claude.ai/artifact/Vn3z1KKYtnTETBBiZVurE6. Safety copy: `.scratch_local/backups/wy_rotation_stage_c_results_20261129.tgz` (sha256 `050717da…f7089e`), also on Moriah under the same relative path.
- C1 headline (arm 2 vs baseline, flood pick; pooled median, basin-bootstrap 95% interval): flood gain +0.077 [+0.072, +0.084], ΔNSE −0.180 [−0.191, −0.169], quiet-hours change −37.5 pp [−39.5, −35.7]; same sign in 5/5 cycles for all three. C2 (NSE pick = λ 0.5 in every cycle): +0.032, −0.012, −3.4 pp. Full table: `RESULTS_C1_C4.md`.
- Build choices confirmed by Omri 2026-12-01 (decision-log 2026-11-29): commit evidenced by the job guard and post-run checkout (no commit field); A8 test settings as built; A5 uses the 5-year index of the scored series (same quartile as the frozen WY2024 index in 81% of basins); hydrograph basins, rows and axes as built.
- Walkthrough: Omri accepted the readings of results 1-3 (2026-11-29/30). Result 3: λ < 0.5 untested; the interpolated largest λ inside both reference scales is ≈0.6-0.7 (NSE pick) and ≈0.4 (flood pick), interpolation only. Results 4 (year by year) and 5 (maps, groups) and item 4 (gain-vs-cost scatter, new P90 view) accepted 2026-12-01 (decision-log 2026-12-01); only the appendix is left. λ < 0.5 is not being tested: λ {0.5, 2, 8} and no new runs stand (decision-log 2026-11-26). What to conclude is open (research, not selection).
- Item-4 P90 scatter: `results_figures/item4_scatter_C1_zoom90.png`, lose-lose and bounded-NSE notes in `results_tables/item4_loselose.json`; `RESULTS_C1_C4.md` regenerated. Bounded NSE not adopted as a view.
- Model-side event scores (recall, precision, CSI, plus peak and crossing lags): required, full scope (decision-log 2026-12-02), design decided 2026-12-03 and 2026-12-06, code written (local, in review), never computed. See the next two paragraphs.

**Event threshold (decision-log 2026-12-03, with addendum).** Each basin's own 2-year flood (main) and 5-year flood (secondary), from its USGS 15-minute record made hourly by the unchanged on-the-hour rule, WY ≤ 2025, at least 15 usable years (≥ 90% of hours). One observed threshold for observed and predicted flow. Dry-basin floor = max(own flood, floor × area); the floor value is chosen after the fetch, from observed thresholds only, in its own entry. Replaces the envelope route of 2026-12-02 and the 11-19 lines E5/E2/L_train for event scores. Fetch: the legacy USGS service is slowed (≈60 s per station-year; shutdown 2027-02-22), so a new reader for `api.waterdata.usgs.gov` is used, on condition the outcome is identical. **Status 2026-12-06 (decision-log 2026-12-06; session `local_c67f5aea…`):** development fetch running on h2o (from bf777be, free api.data.gov key, expected finish ~11-12 Dec); held-out fetch ready (b4913fd), not launched, outputs to stay sealed (checksums and row counts only). Hourly RBI (paired definition, daily cross-check) approved; computed in the observation-only build and pinned beside the thresholds. Raw data stay on h2o. Work folder: `.scratch_local/threshold_calibration_20261203/` (`SOURCES.md`, `CHECKS_20261203.md`, `SERVICE_CHECK_20261203.md`, `verify_new_api/`).

**Event-score design decided (decision-log 2026-12-03).** Design note `.scratch_local/event_score_design_20261203/DESIGN_NOTE_event_scores.md`. Event rule of 11-19 unchanged (MIT 24 h, τ ±6 h, greedy one-to-one, pooled per region-cycle, 30-event minimum, snow basins apart). New: hours with no prediction in any compared model join the gap rule; thresholds and observed event lists frozen with sha256 before any prediction is opened; difference arm minus reference with basin bootstrap (2,000, seed 20261115) and k of 5; C1 headline with C2 beside it; 7 regions; two descriptive near-threshold checks; report only, no verdict. Compute: a CPU job (~2 h) reads the stage-C result files kept in the run folders, with the stage-C reading code, and stops on any sha256 mismatch. Read-only listing 2026-12-03: 39/39 expected files present (18.6 GB, 26-27 Nov; `.scratch_local/control_20261203/moriah_stagec_listing/listing.tsv`). Event code needs tests and one review; the launch needs Omri's approval. Open: whether and when the note goes to Efrat (Omri leans to sending it; decide before 2026-12-16).

**Event-score code and timing (decision-log 2026-12-06).** `src/baseline/wy_rotation_event_scores.py` + tests + launch scripts, local commits 606b45f…f73cfac. Peak lag (timing headline) and crossing lag on both lines, censoring display, common-hit comparison for both lags (bootstrap, k of 5, 30-hit minimum, C1-C4), area official with quintile bins (slope, RBI interpretation only), the six area defaults, year-start gap count as one number (WY2021 to index 437). First review done and fixed; re-review of ae9aefb, 1ed1607, f73cfac pending. Launch = freeze, then scoring, each with its own go from Omri.

**Sealed sets (decision-log 2026-12-06).** WY2026 (2,307 development basins) and the 250 `spatial_holdout_nonca` basins: one frozen procedure, opened once per stage when ready, two reports never pooled; held-out basins scored on each cycle's assessment year and on WY2026. Two-tier freeze (Tier 1 locked at the first opening approval, Tier 2 extras labelled and made for both sets). Openings recorded by receipt plus `docs/sealed_openings_ledger.tsv`. Event scores on a sealed set: a separate CPU job after the opening finalises. Best dates: WY2026 ~17-19 Dec (gated by v003 and the WY2021-25 event scores), held-out ~22-31 Dec (gated by the sealed held-out download). Code local, awaiting one fresh-context review (11d4caa, b4f0a37, 90329f7, c3788eb, 053f3f5).

**Supervisor meeting 2026-12-02 (decision-log 2026-12-02).** Order: event scores on WY2021-25, then WY2026 opened once for all models and picks (hour-based and event scores), then the stage closes and work moves to the longer-context LSTM (literature review first; Claude may start it). Peak-timing statistics after WY2026 (changed 2026-12-06: timing is now part of the frozen event-score report, before any opening). Outcome and two-week plan: `journal/meetings/2026-12-02.md`; pages shown: `journal/meetings/2026-12-02_artifacts/`.

**Stage-C hydrograph figures v2: final (decision-log 2026-11-30).** Rain from read-only job 46977054 (HEAD 7648426); rain bars from the top; −1 d / +3 d window, −3 d / +5 d on the 25 of 75 basin-year rows the observed-only 96 h check flags; picks shown by marker; full frames. Gap explanation: one missing forcing hour blanks the next 5 days of predictions (WY2021: 118 missing hours → 2,209 h blanked in every basin). Outputs: `.scratch_local/wy_rotation_assessment_v001/results_figures/hydrographs_v002/`, notes `HYDROGRAPHS_V002.md`. The results page still shows v1.

**Waiting on Omri (2026-12-07).** Where the WY2021 year-start hours end (event-score O1, then O2); the design of the sealed event-score step (`.scratch_local/event_score_code_20261206/DESIGN_sealed_entry.md`); later the floor value, then the freeze and scoring launches. Not yet started: review of e24837b; the step-runner and its gate (hand-over `.scratch_local/wy2026_setup_20261206/HANDOVER_step_runner_W5_from_wy2026_setup.md`). Running: development flow download on h2o, held-out waiter behind it. Nothing running on Moriah.

**Waiting on Omri (2026-12-03, carried).** The appendix of the walkthrough; design-note question 11 (send to Efrat, before 12-16); reading the long-context literature review (session lit-review-longctx `local_ba17a78d…`; `.scratch_local/lit_review_long_context_20261203/`, proposals A-C in `DECISION_LOG_DRAFT_lit_review.md`, not recorded); the floor value after the fetch. The Bayesian-search paragraphs were sent to Efrat by Omri on 12-03. Nothing is running on Moriah; the threshold checks run on h2o.

**W&B checkpoint-year upload (stage B display): proposed, not built.** The lock and allowed-value list exist; the uploader that sends the score files to `flashnh-wy-rotation` does not.

**Presentation list v001 fixed (decision-log 2026-11-26).** `docs/wy_rotation_presentation_list_v001.md` (sha256 `75b50375…9205`), agreed before any assessment-year score was computed. Synthetic-data illustration: https://claude.ai/artifact/MrPPmBQYPg6eUSutyLvcHT.

**Configuration lineage table: reviewed by Omri and committed (402543b; decision-log 2026-12-03).** `docs/configuration_lineage.md`, rows 25-29 and notes b, d, e (e = not recorded).

**Event threshold of 2026-11-19 (superseded for event scores by decision-log 2026-12-03).** E5 (5% of the Saharia 2017 envelope) primary, E2 (2%) and L_train secondary; the nine counting parameters still stand. Evidence: observed-only count job 46791118 (COMPLETED); `.scratch_local/event_threshold_design_20261119/`.

**Pushed.** origin/master is at 2473698 (pushed 2026-12-07); e42e839, e24837b and the 12-07 docs close are local only. Moriah is at 7648426.

**Follow-up.** The panel file still cites the v001 table (`configs/wy_rotation_reference_panel_v001.json:486`); its basin selection is unchanged by v002.

**Next.**
1. Event scores: Omri's answer on the year-start end (O1) → O1/O2 fixes → short re-check → push; review of e24837b. Then bring Moriah up to date (Omri's go).
2. Threshold: development fetch finishes ~11-12 Dec → usable years, 2-/5-year floods, RBI → floor value (own entry); held-out fetch launches itself after it (approved 12-07), sealed.
3. Event scores on WY2021-25: freeze (observations only) → inspect → scoring + comparison, each launch with Omri's go → results laid out, no verdict. Design note covered at the 12-16 meeting (not sent).
4. Sealed sets: v003 package + identity check, readiness listing, sealed event-score entry design (Omri), step-runner + its own gate before 17 Dec → WY2026 opening ~17-19 Dec → held-out opening ~22-31 Dec.
5. IGS 2027 poster abstract (due 12-31): draft after the event-score results (~mid-Dec). EYAL (IAWR) 2027: abstracts open early January.
6. Omri: the appendix of the walkthrough; the long-context literature review.

The spatial holdout, California and WY2026 stay sealed, and job 45625077's test outputs stay unopened.

**Workflow change (2026-11-11).** The ChatGPT prompt relay is retired: the user works with Claude Code directly, and independent review happens at the gates in `docs/agent_handoff_rules.md` §3.2 (ChatGPT's reviewer role: `docs/chatgpt_reviewer_role.md`). Weekly planning: `journal/`.

**Parallel sessions (2026-11-17).** Mode A: parallel Claude sessions share one checkout on master; a daily control session owns `docs/decision_log.md`, this file and `journal/` (skills `/plan-day`, `/close-day`). Worktrees (mode B) are revisited at the first real file overlap. `docs/agent_handoff_rules.md` §3.4; decision-log 2026-11-17.

## HPO and sequence-length exploration stopped by user decision; the historical P19 120-hour configuration is the working Stage-1 baseline (not promoted, not claimed optimal); Common-336 length evidence recorded; water-year rotation design PROPOSED only (2026-10-22)

**[RECORD ONLY — NO NEW RUN, NO PROMOTION, NO CHANGE TO PROTECTED PERIODS OR SPLITS]**

**User decision.**
- Stage 1 moves on from HPO and from sequence-length exploration.
- The working Stage-1 baseline is the historical P19 configuration at 120 h (inputs `mrms_qpe_1h_mm` + `rtma_2t_K`, target `qobs_mm_per_h_lead06`, NSE loss, `mf12x50000`). It is a working baseline. It is not a final promotion and not a claim that 120 h is the optimal length.
- L240 and L336 both improved 2024 development NSE over L120 (below). Neither is settled as optimal for floods.

**Common-336 sequence-length evidence (development 2024 only; observation cutoff 2024-12-31 23:00 UTC).**
- Screen `seqlen_common336_seed3_v001`: L72/120/168/240/336 h × seeds A/B/C, code `6d1efc6` + launcher fix `e8b9278`. All 15 runs completed and qualified (212.58 L4 GPU-h). Within-seed difference of median NSE vs the same seed's L120, on the 400 screening basins, mean of 3 seeds: L72 −0.052, L168 +0.022, L240 +0.067, L336 +0.105. Evidence: `.scratch_local/seqlen_common336_qual_20261017/` (bundle sha256 `7947f9a3…16e0`).
- Full-development support build: job `46436645` PASSED, 2,307 basins, 18,325,647 admitted hours, contract checksum `4be82303…f5e8`. Code `6264d2e`. Evidence: `.scratch_local/c336_full_dev_support_v002/`.
- GPU canary `46442993` ended FAILED from a runner defect in a descriptive check (it assumed every basin's date coordinate starts at 2024-01-01T00). CPU close-out `46446690` completed the remaining checks (R1-R9 pass; R9 rests on size/mtime for 16 files, not byte identity).
- Nine-checkpoint, 2,307-basin comparison (L120/L240/L336 × 3 seeds; jobs `46484743` GPU, `46484750` CPU): all nine runs passed every prescribed qualification gate. Pooled median paired ΔNSE: L120→L240 +0.060 (69% of basin×seed pairs better), L240→L336 +0.018 (59%), L120→L336 +0.079 (71%). The 1,907 non-screening basins match the screening 400. Flood context separates L120 from the longer windows but not L240 from L336. Most L336 checkpoints sit at or near the 12-epoch limit.
- **Deviation, disclosed.** An extra cross-run check, stricter than the prescribed gates, required bit-identical observed series across runs. It **failed**: the L240 runs store a target scale differing by 1.3e-7 (relative, float32 rounding), so their denormalized observations differ by up to 2.5e-4 m³/s. The rule declared before the diagnostic (|ΔNSE| ≤ 1e-6 in every basin) also **failed** in 37-39 basins per L240 run, all with near-zero observed variance. A post-hoc robustness check (re-scoring against common observations) changed 0 better/worse classifications and no pooled median to 5 decimals. That post-hoc criterion is disclosed, not a pre-registered pass. Evidence: `.scratch_local/c336_full_dev_comparison_v001/` (`DECISION_MEMO.md`; `BUNDLE_SHA256SUMS.txt` sha256 `23bf201d…3b65`, 1,964 files verified 2026-10-22).

**Next design: water-year rotation — PROPOSED, NOT ENACTED.**
- Five retrospective cycles over WY2021-WY2025 (Oct 1-Sep 30), each with three training years, one checkpoint-choice year and one assessment year; each year assessed once. The five models would later be scored once on protected WY2026: five scores of model variation on one test year, not five test years, and never used to pick a model.
- This design is subject to a data-feasibility review and a frozen split contract. It does not change any current protection: calendar 2025, the spatial holdout and California stay sealed until a formal protection-boundary revision is recorded and reviewed.
- Historical HPO and length results keep their actual calendar periods (training through 2023-12-31, development 2024).
- Feasibility preflight (gitignored): `.scratch_local/wy_rotation_preflight_20261022/PREFLIGHT_MEMO.md`.

Supersedes the "sequence-length" item of the 2026-10-13 open decisions below. Narrative: `docs/decision_log.md` (2026-10-22 entry).

## RD1 P1-P24 / R1-R12 development-screening evidence stage CLOSED (36 trials × 400 basins); closure audit, errata and evidence index committed; no winner, no promotion, next step is a user decision (2026-10-13)

**[EVIDENCE-STAGE CLOSURE — DOCUMENTATION + INDEPENDENT RECOMPUTE ONLY; NOT A NEW ANALYSIS, NOT A SELECTION/PROMOTION, NOT A P25+ LAUNCH, NO SEALED-SCOPE ACCESS]**

**Scope and audit.**
- The stage built on the Session A recovery of P17/P18/P19 (jobs `46339847` → `46340136`) and the Session B dashboard v2. It covers 36 trials (P1-P24, R1-R12) × 400 Common-120 screening basins = 14,400 rows, all qualified basin-level evidenced. Conditions: Seed A `967139`, `mf12x50000`, development-validation only.
- `scripts/rd1_p1p24_stage_closure_recompute.py` independently re-derived from the dashboard's long table: population identity, upstream hashes, the P17-P19 values (epochs 4/5/7, 400/400 basins, 400 Q98 diagnostics, exact objective agreement), medians, win credit, exclusion sensitivities, joint improvement, Pareto fronts and shared-failure counts. All 34 checks pass.

**Decisive results.**
- **P18** is the median-NSE leader (0.454178) and nothing more. Its NSE rank is 1 (all basins), 2 (excluding 28 all-negative basins) and 10 (excluding 131 any-negative basins). Its win credit is lowest of the six on NSE/KGE/Q98.
- **P19** ranks below P9 on win credit on all five metrics. It has the top median KGE in every subset.
- **Pareto fronts.** Excluding P18, P13-P24 added 4 new points on the NSE-vs-Q98 front, or 5 distinct candidates across the three fronts. No R trial is on any front.

**Corrections and boundary.**
- Dashboard-v2 and Session A narrative errors (E1-E19) are recorded as errata. The checksummed bundles were not edited.
- The 2026-10-08 section below was corrected in place.
- The controlled comparison remains P1-P12 vs R1-R12 only. P13-P24 have no random counterpart.
- Single-seed screening evidence only.

**Open user decisions.**
- A flood-aware or multi-metric selection criterion.
- Another Bayesian block vs a search-design decision first.
- The disposition of P18 and P19.
- Seed replication, sequence-length or year-based CV work.
- The dataclass-default bug fix authorization.

Closure index, hashes, retention and errata: `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`; narrative: `docs/decision_log.md` (2026-10-13 entry).

## P17/P18/P19 basin-level recovery validated and imported into the v2 candidate dashboard (36-trial/14,400-row population); P18's flood weakness and non-robust NSE-top-1 ranking confirmed; P19 confirmed robust-but-partial on breadth; no winner selected (2026-10-08)

**[DASHBOARD REBUILD + SCIENTIFIC REASSESSMENT — NOT A COMMIT, NOT A NEW SLURM/W&B/NH-INFERENCE ACTIVITY, NOT A MODEL/HYPERPARAMETER PROMOTION, NOT A P25+ LAUNCH OR SEARCH-POLICY CHANGE]** Session A's P17/P18/P19 basin-level recovery (objective agreement with the pre-existing registry values is exact, abs. diff 0.0 *[corrected 2026-10-13 closure audit: was "to 1e-6", which was only the builder's assertion tolerance]*; *[corrected 2026-10-13: was "a wrong-root/Q98-argument evaluation-runner fix"]* the original, intact, non-retrained best-epoch artifacts — found at the Flash-NH repo-root `.scratch_local` after the earlier investigation had searched the wrong root — were evaluated fresh by a new direct-composition runner; that runner's own first run (job `46339847`) had a Q98-argument bug, fixed in the authoritative job `46340136`) was imported into the RD1 candidate-comparison dashboard, now covering all 36 trials (P1-24 + R1-12) × 400 basins = 14,400 rows (was 33×400). Evidence tier for all three upgraded `C+L` → `S`. **Key findings:** P18 (global scalar-objective leader, 0.454178) is worse than P9/P15/P19/P23 on all three flood metrics checked, has the lowest win-credit share of six compared candidates (P18/P9/P15/P19/P22/P23) on NSE, KGE and Q98-RMSE, with P22 lower on |volume bias| and |error at observed peak time| *[corrected 2026-10-13: was "on every main metric"]*, and its NSE-top-1 ranking is **not robust** to post-hoc sensitivity subsets (top-1 becomes P2 when the 28 all-negative basins are excluded, where P18 is rank 2, and P16 when the 131 any-negative basins are excluded, where P18 is rank 10). P19's strong KGE is robust but only partially broad (joint same-basin improvement vs P9 at 28-35% of basins across three flood metrics), with the lowest NSE of the six compared candidates. P13-P24 added four new non-P18 points on the NSE-vs-Q98 front (P14/P21/P22/P23), plus P15 on the NSE-vs-|volume bias| front, giving 5 distinct candidates across the three fronts *[corrected 2026-10-13: the "four" holds for the Q98 front only]*, but no qualitative gain — P18's own frontier membership is flagged as a methodological artifact of being the NSE maximum, not evidence of a good tradeoff. Shared-failure categories recounted for 36 trials: 29→28 (all-candidates-negative-NSE), 129→131 (any-candidate-negative-NSE), 297 unchanged (universal peak underprediction) — both shifts logically required, not a contradiction; qualitative conclusions (area/record length do not explain these sets) unchanged. The closed P1-12/R1-12 comparison boundary was **not reopened**. No winner is selected or recommended by this entry; the choice between another Bayesian block and a prior screening/search-design decision is left to the user. Full detail, all 6 posed-question answers, figures, tables, exclusion-sensitivity analysis, and manifest: `.scratch_local/rd1_candidate_dashboard_v2_20261008T093605Z/` (`dashboard_v2.html`); narrative: `docs/decision_log.md` (2026-10-08 entry, filed above the Post-P24 entry below). *[2026-10-13: the bundle's tables and figures were independently reproduced. Its narrative files are authoritative only as corrected by the errata in `docs/rd1_p1p24_r1r12_evidence_stage_closure.md` §7.]*

## Post-P24 consolidated nine-trial scientific assessment (P13-P24 vs P9); correction to the P9/P21/P22 entry below; P17/P18/P19 reclassified "existence unresolved"; further pure-NSE Bayesian search judged of limited value without a flood-aware screen or P18 resolution (2026-10-07)

*[Superseded in part (2026-10-08 / 2026-10-13): the P17/P18/P19 originals were later found intact and basin-level evaluated, so the "existence unresolved" status below is historical. See the 2026-10-08 section above and `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`.]*

*[Clarification (2026-10-14). The phrase below that P15 and P24 are "majority-better than P9 across fit and flood metrics simultaneously" refers to separate, metric-wise majority counts, not a same-basin joint majority.*
*Per the closure audit (`docs/rd1_p1p24_r1r12_evidence_stage_closure.md` §5), no candidate improved over P9 on both NSE and a flood metric in more than half of the 400 basins. The largest joint counts are 164/400 for Q98 error, 140/400 for |volume bias| and 134/400 for |error at observed peak time|.]*

**[CONSOLIDATED READ-ONLY ASSESSMENT — NOT A COMMIT, NOT A NEW SLURM/W&B/NH-INFERENCE ACTIVITY, NOT A MODEL/HYPERPARAMETER PROMOTION, NOT A P25+ LAUNCH OR SEARCH-POLICY CHANGE]** Consolidates the nine basin-level-evidenced continuation trials (P13-P16, P20-P24) against P9. **Two corrections to the entry below:** P22, not P9, has the highest scalar objective among P9/P21/P22 (P9 is lowest of the three); and scalar-vs-paired-median sign disagreement is present in all three originally-checked pairs and in 7 of 9 trials overall vs P9 (not absent, as previously stated) — explained as an expected consequence of `median(A)-median(B)` vs `median(A-B)` not being required to agree in sign, not a data error. **Headline finding:** scalar-objective gains over P9 are small (best +0.010144, P22) and the best-scalar trial is majority-worse than P9 on every basin-level flood metric checked (Q98-RMSE, |peak-magnitude error|, |volume bias|); only P15 and P24 — neither the scalar-best — are majority-better than P9 across fit and flood metrics simultaneously. **P17/P18/P19** reclassified from "confirmed unrecoverable" to **"checkpoint existence unresolved"** (no positive deletion evidence, no direct survival evidence either); P18 (0.454178, global scalar-best of all 24 trials) is the only one materially affecting conclusions and its evidence is circumstantial-timing-only. **Recommendation:** further pure-NSE Bayesian search is of limited incremental value without a flood-aware screening criterion or resolution of P18 — recommendation only, not implemented, does not authorize P25+ or a search-policy change. No training, inference, W&B/registry contact, or sealed-scope access occurred. Full detail, nine-trial table, figures, and reproducibility manifest: `.scratch_local/rd1_p13p24_post_assessment_20261007T184147Z/`; narrative: `docs/decision_log.md` (2026-10-07 entry, filed above the P9/P21/P22 entry below).

## P9/P21/P22 paired basin-level scientific comparison; P16 recovered (receipt + basin-level evidence + hydrograph figures); P17/P18/P19 confirmed unrecoverable within bounded scope — evidence/documentation only, no commit (2026-10-07)

*[Superseded in part (2026-10-08 / 2026-10-13): this session searched the wrong `.scratch_local` root. The P17/P18/P19 originals exist at the Flash-NH repo-root `.scratch_local` and were basin-level evaluated, so "confirmed unrecoverable" / "confirmed absent" below are historical. See `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`.]*

**[PAIRED SCIENTIFIC COMPARISON + BOUNDED RECOVERY + FIGURES — NOT A COMMIT, NOT A WINNER/PROMOTION DECISION, DOES NOT REOPEN THE CLOSED P1-12-VS-R1-12 COMPARISON]** P16 fully recovered this session (receipt hash-verified, `wandb_run_id=wc5hvgwr` exact match to task-specified target, all 12 epochs present, 400-basin evaluation completed on Moriah job `46331662`, `official_objective=0.4351436366120288` at best_epoch 4 cross-confirmed three independent ways). P17 has only an incomplete launch-stage lineage (no validation pickle); P18/P19 confirmed absent under every searched convention — neither pursued further, per the bounded-attempt limit. Paired basin-level comparison (400 basins) run for P9/P16/P21/P22 on NSE/KGE/Q98-normalized-RMSE/absolute peak-magnitude error; the task-specified P22-vs-P21 reconciliation example reproduced exactly (212/187/185/154 of 400). No pair shows a scalar-vs-paired-median sign disagreement; KGE-vs-NSE divergence is common across pairs. Six same-panel hydrograph overlays (P9/P16/P21/P22) rendered at the basins/windows already frozen by the prior RD1-C4-F run (no new event selection) on Moriah job `46331668`; visual review found a systematic peak-magnitude-underprediction pattern at larger-peak basins, one basin with opposite-direction candidate errors, and a false-alarm/over-response pattern at one low-flow basin. Full detail, exact counts, and reused/new artifact list: `docs/decision_log.md` (2026-10-07 entry, filed above the P13-P24/8-trial entry below).

## RD1 P13-P24 basin-level evidence extended to 8/12 continuation trials (Moriah job `46331427`); scalar-readout arithmetic correction; new unfixed dataclass-default bug found — evidence/documentation only, no commit (2026-10-07)

*[Superseded in part (2026-10-13): orders 16-19 later received basin-level evidence (P16 on 2026-10-07, P17-P19 on 2026-10-08). The dataclass-default bug remains unfixed, pending user authorization.]*

**[BASIN-LEVEL EVIDENCE EXTENSION + DOC CORRECTION + BUG FINDING — NOT A COMMIT, NOT A NEW COMPARISON, NOT A WINNER/PROMOTION DECISION]** Orders 13, 14, 15, 20, 21, 22, 23, 24 now have basin-level NSE/KGE/Q98/provenance evidence (400-basin fixed support), produced by a standalone untracked script that bypasses only the continuation roster's unsatisfiable exact-12-count gate; all 8 recovered `official_objective` values match the existing registry scalar readout exactly. Orders 16, 17, 18, 19 remain basin-level-absent (scalar/registry-qualified only — unchanged gap). Separately, a genuine arithmetic error was found and corrected (documentation-only) in `02_scientific_readout.md`'s P1-12/P13-24 descriptive-statistics table (P1-12 mean 0.420018 → correct 0.416423); the existing figures were already correct and need no regeneration. Also found, documented, and **deliberately left unfixed/uncommitted**: both `rd1_continuation_trial_authentication.py` and `rd1_continuation_results_runner.py` contain a Python-3.11-incompatible dataclass mutable-default field (`MappingProxyType({})`) that blocks importing the formal continuation entry points on the canonical Moriah interpreter; a correct fix was implemented, verified, then reverted via `git checkout --` pending explicit user authorization to commit. No training, inference, W&B/registry mutation, sealed-scope access, or cross-arm (vs. R1-12) statistical comparison occurred. Full detail: `docs/decision_log.md` (2026-10-07 entry).

## RD1-C4-F hydrograph legend-clipping repair + performance-stratified selection family PRODUCED (Moriah job `46185914`) — descriptive rendering repair/expansion only; not a classifier, winner, promotion, or tolerance decision; does not close RD1-C4 (2026-09-17)

**[RENDERING REPAIR + REPRESENTATIVE-EXAMPLE EXPANSION — C4-F EVIDENCE-RENDERING ONLY; NOT TRAINING/INFERENCE/RESCORING; NOT A NEW EVALUATION PRODUCT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR TOLERANCE DECISION; NOT A C4/C5/C6 CLOSURE]** Mandatory visual review of job `46185815`'s figures found the fig-level legend clipped at both canvas edges (`fig.tight_layout()` does not reserve space for a `fig.legend()` artist, and `savefig()` was missing `bbox_inches="tight"`). Fixed in `src/baseline/hydrograph_rendering.py` (legend `ncol` cap 4→3, `bbox_inches="tight"` added to `savefig`), with a new regression test in `tests/test_hydrograph_rendering.py` (76/76 passing). Committed at `4431027c2ac77cd1e97454bfd235a96e06f5cdbc`, pushed, synced into the isolated Moriah clone.

**New performance-stratified selection family (additive to the existing arm-difference family).** Percentile of per-basin median NSE across all 24 authenticated configurations combined (both arms): low/p10=`12086500` (−0.1551), typical/p50=`14199704` (0.4057), high/p90=`03151400` (0.6495) — zero overlap with the arm-difference family (`06600100`, `01464000`, `02303205`). Both families reuse the same 72-hour observed-peak-centered window, incumbent-trial resolution, shared axis scale, and MRMS QPE (`mrms_qpe_1h_mm`) precipitation panel.

**Rerun.** Moriah job `46185914`: `COMPLETED`, `ExitCode=0:0`, `Elapsed=00:00:57`; commit gate and all 5 input hashes confirmed matching; 6 figures produced.

**Evidence.** Retrieved and hash-verified (0 mismatches) into `.scratch_local/rd1_c4_f_hydrograph_legendfix_46185914_evidence/`: `manifest.json`, 6 figures, job log, `sacct`. All 6 figures visually re-inspected and confirmed clean (no legend clipping, arm-aware colors consistent, observed series dominant, precipitation panel present). Compact `selection_table.csv` and `selection_families_overview.md` built from the verified manifest.

**Scope.** This is a rendering-defect repair and additive representative-example expansion, descriptive run-progress evidence only. No training, inference, rescoring, W&B/controller contact, or sealed-scope access occurred. No classifier, winner, promotion, or tolerance decision was made. RD1-C4 is not closed by this entry. Full detail: `docs/decision_log.md` (2026-09-17 entry, "hydrograph legend-clipping repair + performance-stratified selection family").

## RD1-C4-F descriptive hydrograph supplement PRODUCED (Moriah job `46185509`) — descriptive run-progress evidence only; not a classifier, winner, promotion, or tolerance decision; does not close RD1-C4 (2026-09-17)

**[DESCRIPTIVE HYDROGRAPH SUPPLEMENT PRODUCED — C4-F EVIDENCE-RENDERING ONLY; NOT TRAINING/INFERENCE/RESCORING; NOT A NEW EVALUATION PRODUCT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR TOLERANCE DECISION; NOT A C4/C5/C6 CLOSURE]** A basin-ID identifier-representation defect (leading zeros silently stripped by pandas default dtype inference on an untyped basin-ID column) was corrected first, as a local identifier-representation/provenance repair only — no change to selected records, percentiles, metrics, or the selection rule. This gate was verified before any hydrograph work proceeded.

**Hydrograph extraction.** New module `src/baseline/rd1_c4_f_hydrograph_runner.py` reuses the qualified `evaluate_fixed_support_raw_space_metrics`/`derive_canonical_package_observed_series`/`authenticate_trial_roster` paths (never a parallel scientific computation) to render one same-panel, multi-candidate overlay figure per canonically selected basin: p10=`06600100`, p50=`01464000`, p90=`02303205` (frozen deterministic percentile-of-difference selection rule, `hydrograph_basin_selection_manifest.json`). Candidates are the 6 unique best-so-far incumbent trials across `{bayesian, random_control} x proposal_order {1,3,6,9,12}`, resolved via `build_incumbent_order_mapping` against the real 24-trial roster/configuration table used for RD1-C4-E. Each panel uses one frozen, symmetric ±36h peak-centered window (clipped, not shifted, to series bounds) and one shared axis scale.

**Remote run.** Same real inputs as RD1-C4-E (trial roster sha256 `01569743a7...`, contract sha256 `99fdc4f447...`, package root `stage1_scientific_package_v002`), plus the real selection manifest and configuration table. Moriah job `46185509`: `COMPLETED`, `ExitCode=0:0`, `Elapsed=00:00:35`, canonical `flash-nh` clone confirmed untouched. A first attempt (job `46185466`) completed successfully but its figures had a legend/title text-overflow rendering defect (full raw `trial_id` strings used as legend labels), found via mandatory visual review; fixed in `candidate_labels_from_manifest` (compact `arm@order` labels) and re-run.

**Evidence.** Retrieved and hash-verified into `.scratch_local/rd1_c4_f_hydrograph_46185509_evidence/`: `manifest.json` (provenance, peak windows, incumbent-order mapping) and 3 figures (`hydrograph_p10_06600100.png`, `hydrograph_p50_01464000.png`, `hydrograph_p90_02303205.png`), all visually confirmed legible. All 3 figures show observed peak discharge substantially exceeding every candidate's reconstruction, consistent with the previously documented shared high-flow/Q98 weakness across both search arms; no candidate or arm visually stands out as a systematic winner in these 3 examples.

**Scope.** This is descriptive run-progress evidence only. No training, inference, rescoring, W&B/controller contact, or sealed-scope access occurred. No classifier, winner, promotion, or tolerance decision was made. RD1-C4 is not closed by this entry. Full detail: `docs/decision_log.md` (2026-09-17 entry).

## RD1-C4-E provenance-envelope exceedance made report-only at `11e79faead3aaf3ab7abce8f07feeeece388ae32`; formal 24-trial results-production COMPLETED (Moriah job `46183269`) — evidence-only operational/measurement result; final audit policy, scientific classification, and C4 closure remain OPEN (2026-09-17)

**[FORMAL RESULTS BUNDLE PRODUCED — EVIDENCE-ONLY OPERATIONAL/MEASUREMENT RESULT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR AUDIT-POLICY DECISION; NOT A C4 OR C5/C6 CLOSURE]** The PROVISIONAL provenance-envelope exceedance identified in RD1-C4-D1 (below) was still wired as a fatal check in the formal results-production consumer, so the first formal-results attempt (job `46178103`) aborted after 1:51:26 at basin `06911000`/Bayesian proposal002. That check now returns a structured, report-only `ProvenanceAuditRecord` per trial×basin cell instead of raising; timestamp and observed-array-shape identity checks remain fatal, unchanged. No change to canonical Q98 facts, the official objective, or NSE/KGE/Q98 computation. Committed at `11e79faead3aaf3ab7abce8f07feeeece388ae32` (4 files: consumer, results runner, 2 test modules), pushed to `origin/master`, synced into the isolated Moriah clone. Focused suite: 85/85 passed.

**Rerun.** Same 24-trial roster/contract/package root as job `46178103`, Moriah job `46183269`, fresh output `results_11e79fa_20260917T074711Z`: `COMPLETED`, `ExitCode=0:0`, `Elapsed=02:01:55`. Full metric coverage: 9,600/9,600 cells finite for every NSE/KGE/Q98 field. `provenance_audit_summary`: `n_cells=9,600`, `n_cells_with_exceedance=152`, `n_elements_compared=80,349,432`, `n_elements_exceeding=11,352` — matching the frozen RD1-C4-D1 diagnostic exactly.

**Evidence.** Retrieved and hash-verified (against `manifest.json` and independent remote `sha256sum`) into `.scratch_local/rd1_c4_e_rerun_46183269_evidence/`: `per_basin_metrics.csv`, `q98_diagnostics.csv`, `basin_distribution_summary.csv`, `canonical_q98_facts.csv`, `provenance_audit.csv`, `review_identity.json`, plus logs/`sacct`. Four evidence-backed figures (NSE ECDF by arm, KGE ECDF by arm, Q98 diagnostics by arm, provenance-envelope diagnostic explicitly labeled provenance metadata, not skill failure) at `.scratch_local/rd1_c4_e_rerun_46183269_evidence/figures/`.

**Scope.** This is an operational/measurement result only. No tolerance, classifier, winner, promotion, or final NSE/KGE/Q98 publication decision was made; RD1-C4 is not closed by this entry. No sealed-scope access, training, inference, W&B, or controller contact occurred. Full detail: `docs/decision_log.md` (2026-09-17 entry).

## RD1-C4-D1 full 24-trial array + reduction COMPLETED at `a81873c751eb8f13d4209030882e146a57d80ac9` (Moriah array job `46176236`, reducer job `46176640`) — evidence-only operational/measurement result; final audit policy, scientific classification, and C4 closure remain OPEN (2026-09-16)

**[FULL ARRAY + REDUCTION COMPLETED — EVIDENCE-ONLY OPERATIONAL/MEASUREMENT RESULT; NOT A SCIENTIFIC CLASSIFIER, WINNER, PROMOTION, OR AUDIT-POLICY DECISION; NOT A C4 OR D1 CLOSURE]** Following the accepted disposable benchmark (below), the full 24-trial D1 array and its reduction ran to completion using the same authoritative inputs (trial roster sha256 `01569743a7fe69f180f2ca4a2be2f518e45ed70b2b2822642894b8e22cc52e4e`, contract sha256 `99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`, package root `stage1_scientific_package_v002`) at isolated-clone HEAD `a81873c751eb8f13d4209030882e146a57d80ac9` (== `origin/master`).

**Array.** `sbatch --array=0-23%4 scripts/rd1_c4_d1/rd1_c4_d1_array.sbatch`, job `46176236`, fresh store root `full_a81873c_20260916T144219Z/store` (never reused from the benchmark). All 24 tasks `COMPLETED`, `ExitCode=0:0`; exactly 24 receipts confirmed on the filesystem; zero failures; no retry pass needed; only one 0-23 array was ever submitted.

**Reduction.** First submission (job `46176609`) FAILED in 2s — the ad hoc submission script omitted the required `D1_PACKAGE_ROOT` variable (a submission-script omission, not a repository code defect; no repo file changed; `D1_OUT_DIR` was never created by the failed attempt). Second submission (job `46176640`), same fresh `D1_OUT_DIR`, COMPLETED in `00:01:36`, exit `0:0`, publishing atomically.

**Result summary (from the reducer's `summary.json`, hash-verified after transfer).** Exactly 24/24 trials, 400 basins/trial, 9,600-cell cross-product with `fraction_cells_compared = 1.0`; **all 9,600 cells status `ok`**, every other status category (`support_mismatch`, `package_missing`, `package_checksum_mismatch`, `nonfinite_canonical`, `pickle_load_error`, `area_derivation_inconsistent`, `basin_missing_from_trial`, `other_error`) `= 0`; exact 12 Bayesian / 12 random-control trial split (4,800 cells per arm ÷ 400 basins); single contract identity across all cells; Q98 consequence aggregates `n_basins_with_changed_frozen_decision = n_basins_with_changed_membership = n_basins_with_changed_peak_timestamp = 0` (n=9,600 records). Package-vs-pickle provenance comparison (diagnostic only, per frozen-scope rules): 80,349,432 elements compared, 11,352 exceeding the explicitly report-only provisional envelope; `final_rd1_c4_audit_policy: "unresolved"`; `scientific_classification: "not performed"`.

**Evidence.** Full reduced-output layer (~20.2 MB, 10 files) transferred via `scp -O` to `.scratch_local/rd1_c4_d1_full_46176236_reduce_46176640/` and hash-verified locally against the reducer's own `manifest.csv`/`checksums.sha256` (8/8 files OK). Compact evidence-only packet at `.scratch_local/rd1_c4_d1_full_46176236_reduce_46176640/EVIDENCE_PACKET.md`. Per-shard/per-element detail parquet remains on Moriah only (referenced by hash/size in `receipt_index.csv`).

**Scope.** This is an operational/measurement result only. No tolerance, classifier, winner, promotion, or final NSE/KGE/Q98 publication decision was made; RD1-C4 is not closed by this entry. No sealed-scope access, training, inference, W&B, or controller contact occurred. Full detail: `docs/decision_log.md` (2026-09-16, "full 24-trial array + reduction COMPLETED" entry).

## RD1-C4-D1 disposable single-trial benchmark ACCEPTED at `8330c0d8748e858bd6704c84e9dcefa9e3b65893` (Moriah job `46176003`) — operational/resource/evidence result only; the 24-trial array, reducer, final audit policy, and C4 closure remain OPEN (2026-09-16)

**[DISPOSABLE BENCHMARK ACCEPTED — OPERATIONAL/RESOURCE/EVIDENCE RESULT ONLY; NOT A SCIENTIFIC CONCLUSION; NOT ARRAY/REDUCER AUTHORIZATION; NOT A C4 OR D1 CLOSURE]** Following benchmark-gate qualification (below), the one authorized disposable, isolated, one-trial resource benchmark ran and was accepted. Repair history: `af7f92eb7d522ed5a1f6966fbdfbc10f262958e8` fixed Slurm spool-copy resolution; `8330c0d8748e858bd6704c84e9dcefa9e3b65893` — the commit this benchmark ran at — narrowly permits a real validation-result variable shaped `('date','time_step')` when `time_step` is singleton, while package-canonical observations remain strict one-dimensional. Neither is general production hardening.

**Result summary.** Job `46176003` (partition `glacier`, node `glacier-17`) ran the exact authenticated P2 frozen-roster trial and COMPLETED, exit `0:0`. Scheduler elapsed `00:10:22`; process-internal (GNU time) wall clock `10:07.38`; `TotalCPU ≈ 07:40.8` (≈75% of 1 CPU per GNU time); `MaxRSS ≈ 605,700 KB` (GNU-time peak ≈ 778 MB) — both well inside the `1 CPU / 8 GB / 4h` request, which is retained as operationally appropriate for this scale but does **not** set array concurrency. Outcome: `ok: 400`, all other cell statuses `0`; `detail_rows = 3,279,806`; `n_q98_records = 400`; progress publication ordered end-to-end to `task_end(outcome="published")`; fresh store, no shard reuse; all seven receipt-declared component hashes independently reproduced on Moriah; compact evidence transferred to `.scratch_local/rd1_c4_d1_benchmark_p2_46176003/` and hash-verified locally (the ~76 MB `elements.parquet` remained remote-only, with its size/compression/hash recorded), plus a hash-verified postrun supplemental record (`sacct` accounting and the raw fixed-support-contract-file SHA-256) at `.scratch_local/rd1_c4_d1_benchmark_p2_46176003/postrun_supplemental/`. Full detail, exact hashes, and provenance boundaries: `docs/decision_log.md` (2026-09-16, "disposable single-trial benchmark ACCEPTED" entry).

**Scope.** Exactly one accepted benchmark exists. Jobs `46175271` and `46175818` are not accepted evidence and yield no scientific conclusion. No array, reducer, scientific classifier, tolerance, final NSE/KGE/Q98 publication, C5/C6 work, or sealed-scope access is authorized here. Open full-array blockers: atomic shard/reducer publication and integrity, durability/race handling, final ULP/storage correction, final Slurm hardening, array-concurrency sizing, and final scientific audit policy.

> _(Note added 2026-09-16: the full 24-trial array and reducer have now run and COMPLETED — Moriah array job `46176236` and reducer job `46176640` at commit `a81873c`. See the "full 24-trial array + reduction COMPLETED" entry above and the matching `docs/decision_log.md` entry. This remains an operational/measurement result only; it does not set the final scientific audit policy and does not close RD1-C4.)_

## RD1-C4-D1 benchmark-store guard QUALIFIED for exactly one disposable one-trial benchmark — the benchmark itself has NOT run; the 24-trial array, reducer, final audit policy, and C4 closure remain BLOCKED (2026-09-16)

D1/Correction A's authoritative-input interfaces and the benchmark-store isolation guard (including the dangling-symlink correction, Moriah-qualified in job `46173923`, `1 passed in 0.16s`) are locally implemented, reviewed, and qualified to permit **exactly one disposable, isolated, one-trial resource benchmark**. **The benchmark has not yet run** — no benchmark Slurm job has been submitted and no real-trial resource measurement exists. The full 24-trial array, the reducer, the final audit tolerance/policy, and RD1-C4 closure all remain blocked and unauthorized. See `docs/decision_log.md` (2026-09-16 entry) for full detail.

> _(Note added 2026-09-16: the one authorized disposable benchmark has now run and was ACCEPTED — Moriah job `46176003` at commit `8330c0d`. See the "disposable single-trial benchmark ACCEPTED" entry above and the matching `docs/decision_log.md` entry. This is an operational/resource/evidence result only; it does not close RD1-C4, does not authorize the array/reducer, and does not change the guard qualification recorded in this entry.)_

## RD1-C2 configuration-level analysis core CLOSED — implemented, independently reviewed, committed, and pushed at `e03e957109769ca7e34f034668da4ff5e463c268` (parent `34c49873be57c01d331bab0472dd2bbb19f2c606`); Codex final resolution review APPROVE after four earlier MAJOR interface defects were corrected pre-commit; focused RD1-C2 suite 67 passed, relevant v1/v2 regression suite 124 passed; MACHINERY MILESTONE ONLY — NO real 12+12 scientific review performed, NO Bayesian-vs-random verdict, NO winner / promotion / selection, NO search-space / range change / >120 seq_length, NO P13+ / R13+, NO SHARED-A5 consumption, NO new training / NH-evaluation / W&B / controller / Slurm / Moriah contact, NO sealed / temporal-test / spatial-holdout / California access; RD1-C3 (basin-analysis primitives) is next, separately planned/authorized (2026-09-14)

**[CLOSED — MACHINERY MILESTONE ONLY; DOCS CLOSURE FOR AN ALREADY-PUSHED IMPLEMENTATION COMMIT; NO REAL 12+12 SCIENTIFIC REVIEW; NO BAYESIAN-VS-RANDOM VERDICT; NO WINNER / PROMOTION / SELECTION; NO EXACT TOP-GROUP ORDERING CONCLUSION; NO SEARCH-SPACE / RANGE CHANGE; NO SEQ_LENGTH > 120; NO P13+ / R13+ / FURTHER SEARCH; NO FULL-DEVELOPMENT EVALUATION; NO SHARED-A5 CONSUMPTION; NO NEW TRAINING / NH-EVALUATION / W&B / CONTROLLER / SLURM / MORIAH / REMOTE-RETRIEVAL CONTACT; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS DOCS TASK]**

**What closed.** RD1-C2 — the configuration-level analysis core for the frozen Stage-1 v2 12+12 scientific review (RD1-C1, `docs/stage1_v2_12plus12_review_design_v001.md`, untouched by this entry) — is implemented, independently reviewed, committed, and pushed to `origin/master` at commit `e03e957109769ca7e34f034668da4ff5e463c268` ("Implement RD1-C2 configuration analysis core"), parent `34c49873be57c01d331bab0472dd2bbb19f2c606`. The implementation commit contains exactly two files, `src/baseline/stage1_v2_12plus12_review_analysis.py` and `tests/test_stage1_v2_12plus12_review_analysis.py` (2,067 insertions). No design document, campaign config, execution script, or campaign evidence file changed in that commit.

**Independent review status.** The final independent Codex resolution review returned **APPROVE**. An earlier review pass had identified four MAJOR interface defects, all corrected before commit: (1) malformed exact-GPU-hour validation; (2) missing pooled P2-margin reporting; (3) incomplete proposal-aligned compute/yield consumer outputs; (4) incomplete proposal/configuration identity validation.

**Test evidence.** Final verified: RD1-C2 focused suite `tests/test_stage1_v2_12plus12_review_analysis.py` — **67 passed**; relevant v1/v2 regression suite (`test_sweep_v2_six_axis_review_analysis.py`, `test_sweep_v2_six_axis_config.py`, `test_sweep_v1_review_analysis.py`, `test_policy_v2_six_axis.py`) — **124 passed**. No claim of full-repository test-suite success is made; unrelated environment/package collection problems outside this patch are not addressed here.

**What C2 now authoritatively provides.** An explicit in-memory qualified-table consumer contract (`validate_review_table(...)`, `analyze_review_table(...)`), reusing the authoritative v2 six-axis legality/canonicalization already qualified in `sweep_v2_six_axis_campaign.py`. Frozen six-axis normalized geometry (learning rate log10, hidden size log2, embedding dropout linear, output dropout linear, batch size log2, seq_length linear/ordinal) feeding a six-axis RMS configuration distance, Bayesian novelty, and first-achieved Bayesian incumbent-distance semantics. Threshold-free top-k/top-3 summaries; frozen P2 near-incumbent yields at `0.01` and `0.005` with pooled P2-margin membership/counts; whole-sequence cumulative descriptors; duplicate-coordinate accounting without collapsing proposals; exact-GPU-hour validation/coverage; proposal-aligned cumulative exact compute; near-incumbent yield versus exact compute; champion-discovery and final-top-3 discovery compute; post-incumbent descriptors; and an explicit separation of random-arm descriptive ordering from Bayesian optimizer-learning semantics.

**Authority / interface boundary.** The upstream authorities remain `sweep_v2_six_axis_campaign.py` (legal six-axis domain and canonicalization) and a **future qualified evidence assembler** (arm identity, proposal order, proposal/configuration identities, the six hyperparameters, the official Common-120 objective, and optional already-qualified exact GPU-hours). RD1-C2's `validate_review_table(...)` and `analyze_review_table(...)` are the **consumer entry points** for that qualified in-memory table, not its producer; C2 then produces transparent configuration-level derived facts for later RD1 consumers.

**Semantics preserved.** The official Common-120 raw-space median per-basin NSE objective is unchanged; C2 does not qualify campaign validity; C2 does not infer exact GPU-hours from runtime; missing exact compute is not treated as zero; a malformed populated compute value fails the table contract; exact coordinate duplicates remain real proposals rather than being deduplicated away; exact objective ties retain the first-achieved incumbent; the random-control arm has no Bayesian novelty / incumbent-learning interpretation; the P2 `0.01` / `0.005` margins remain descriptive only, never equivalence bounds or promotion thresholds; equal weighting in the normalized six-axis distance is descriptive geometry, not evidence of equal scientific importance.

**Explicitly NOT authorized / NOT done by this closure.** RD1-C2 is a **machinery milestone only** — it does not mean the formal 12+12 scientific review has been performed, and no real P1–P12 / R1–R12 scientific analysis was performed by C2. Nothing here authorizes or records: a Bayesian-vs-random scientific verdict; a winner or promotion; exact top-group ordering; search-space narrowing or range changes; `seq_length > 120`; P13+ / R13+ or additional search; full-development evaluation; SHARED-A5 consumption; new training; NeuralHydrology inference/evaluation; W&B / controller / sweep activity; Moriah / h2o / Slurm activity; real `sacct` parsing; basin-level NSE analysis; P2/R2 basin comparisons; KGE; Q98; axis-confidence conclusions; rendering or a final review packet; sealed / temporal-test / spatial-holdout / California access. The implementation itself was pure, local, and synthetic-tested.

**Next.** The correct next implementation milestone is **RD1-C3 — basin-analysis primitives**, per the frozen sequence in `docs/stage1_v2_12plus12_review_design_v001.md`. This docs closure does not implement C3, does not pre-authorize later C4/C5/C6 work, and does not authorize any remote evidence retrieval or real campaign-evidence assembly. C3 is next for separate planning/authorization; the formal 12+12 scientific review remains downstream of the required RD1 implementation/data-consumer sequence.

## Stage-1 v2 six-axis 12+12 campaign EXECUTION/EVIDENCE CLOSURE — the user-authorized Bayesian continuation P9–P12 (controller `wta85z3b`) and the frozen random-control Wave 3 R9–R12 ran at `5a09bce` and each adjudicated VALID from checksum-valid local compact evidence; the planned 12 Bayesian + 12 random-control HARD STOP is reached and verified; RD1-C1 frozen methodology untouched; the evidence required for the RD1 scientific review is complete and preserved; docs-only; NO scientific 12+12 interpretation, NO Bayesian-vs-random comparison, NO winner / promotion / selection / axis-narrowing / sequence-extension / >120 seq_length, NO P13+ / R13+, NO new compute / W&B / controller / Slurm / Moriah / training / NH-evaluation / remote-retrieval contact (2026-09-10)

**[CLOSED — EXECUTION/EVIDENCE CLOSURE ONLY; DOCS-ONLY; NO SCIENTIFIC 12+12 INTERPRETATION; NO BAYESIAN-VS-RANDOM COMPARISON; NO WINNER / PROMOTION / SELECTION; NO AXIS-NARROWING / SEQUENCE-EXTENSION / >120 SEQ_LENGTH; NO P13+ / R13+ / FURTHER PROPOSALS; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO SHARED-A5 CONSUMPTION; NO NEW COMPUTE / W&B / CONTROLLER / SLURM / MORIAH / TRAINING / NH-EVALUATION / REMOTE-RETRIEVAL CONTACT; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS TASK]**

**What closed.** The user-authorized Bayesian continuation (Proposals 9–12, controller `wta85z3b`) and the frozen random-control Wave 3 (IID manifest rows 8–11, R9–R12) ran at repo commit `5a09bcee034748d85ed13fea8d0b098326e8988c` and completed. This entry records **execution/evidence closure only**: the campaign has reached the planned 12+12 hard stop, and the evidence for the separate RD1 scientific review is complete and preserved. It performs no Bayesian-vs-random comparison and makes no scientific decision — those belong exclusively to the RD1 review lane.

**RD1-C1 methodology untouched.** `docs/stage1_v2_12plus12_review_design_v001.md`, frozen in parent commit `1e32d577032fcdb33fd1d52ffd77f57fdd9cf8cf`, remains the authoritative frozen 12+12 review contract and is not modified or weakened here.

**Full valid 12+12 — exact counts.** Bayesian: exactly **12 valid proposals P1–P12**, no P13. Random-control: exactly **12 valid runs R1–R12**, no R13. P9–P12 and R9–R12 are each independently VALID from checksum-valid local compact evidence (`.scratch_local/v2_p9_p12_wave3_5a09bce/`): `execution_status`/`provenance_stage` VALID, `objective_eligible = true`, `workflow_status = pass`, strict-load `all_checks_pass` at `expected_commit = 5a09bce`, Seed A `967139`, fidelity `mf12x50000`, fixed-support contract SHA-256 `cb4ebe86…`, screening basin-ids SHA-256 `d4395d93…`, 12/12 model + 12/12 optimizer + 12/12 per-epoch `validation_results.p`, trajectory 1..12, `sealed_scope = false`. Bayesian W&B runs `ugt88sfz`/`pq6bc8a2`/`d2qftrg1`/`g4ueybn4` all `finished` / `flashnh/valid = true`; controller run-count 8→9→10→11→12, one new run per proposal, each behind the per-proposal read-only Part-D reconciliation; forbidden run-ids never queried. R9–R12 made zero W&B contact (`wandb_sweep_id`/`wandb_run_id` None). All bundle checksums re-verified (176 files, 0 failures).

**Objective is unchanged.** All 24 objectives are the best eligible epoch's `flashnh/common120_raw_space_nse_v001` — the median per-basin raw-space NSE over the frozen **400-basin screening population** on the frozen **Common-120** fixed candidate-independent temporal-evaluation support (120-hour floor; Common-120 is a support contract, not a basin population) — within the frozen `mf12x50000` fidelity, `evaluation_scope = development_validation_2024_only`. Per-trial objective values are recorded in `docs/decision_log.md` and the local adjudication evidence; **no ranking, winner, or Bayesian-vs-random conclusion is drawn** (screening-400 is not authoritative for ordering — SHARED-A5).

**Random-control manifest stayed frozen.** `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json`, SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`, git-tracked and unmodified; exactly 12 rows; Wave 3 consumed rows 8–11 in frozen order with no reorder/replace/add and no replacement search.

**Hard stop honored — no silent-extension path.** No Bayesian proposal beyond P12 (P12 `wandb_run_final.json`: `sweep_run_count = 12`, 12 distinct run-ids; `bayes_run_registry_v3.json` 11 rows, no P12 append by design). No random-control run beyond R12 (12-row frozen manifest; no Wave 4). The tracked launcher is a manual one-shot `sbatch` wrapper and the agent sbatch ends in `wandb agent --count 1` (one proposal per job, then exit) behind a `max_agents = 1` gate; no cron/at/systemd/daemon drives either. Completion pollers are bounded read-only `squeue`/`sacct` waiters that write `POLLER_DONE.sentinel` and exit — they submit nothing; P10/P11/P12 pollers and the re-armed Wave-3 collector ended on genuine `slurm_state = COMPLETED` and exited 0. The W&B bayes controller is pull-based and cannot issue a run with no agent alive and no queued job.

**Evidence complete and preserved for RD1.** All 24 configs retain 12/12 per-epoch `validation_results.p`, 12/12 model + 12/12 optimizer checkpoints, and provenance JSONs (`PRESERVATION_RD1.md` §2). The best-epoch validation product is retained for every config whichever epoch the review fixes as official best. The Moriah run directories remain the **sole** copy of the full per-epoch `validation_results.p` pickles; the RD1 preservation hold (`_RD1_PRESERVE_DO_NOT_DELETE.txt` markers at both protected roots) is binding until the 12+12 scientific-review lane closes. This task took no remote action; the execution lane, not this task, verifies live remote retention.

**Exact GPU-hour source available — no gap.** Authoritative `sacct` accounting retains every `omripo` record back to 2026-08-09; per-trial `ElapsedRaw` is available for all 24 (`PRESERVATION_RD1.md` §4; per-row `sacct.txt` in each bundle). No gap blocks exact per-trial reconstruction. Indicative totals (1× L4 per trial): Bayesian ≈ 33.7 GPU-h, random-control ≈ 26.6 GPU-h, campaign ≈ 60.4 GPU-h. Wall-clock elapsed time is not substituted for GPU-hours.

**Stability diagnostics — factual, not retroactive invalidity.** Authoritative best-minus-final: **P7 ≈ 0.395** (best epoch 8), **P12 ≈ 0.325** (best epoch 5), **P4 ≈ 0.120** (best epoch 5); all other 21 runs ≤ ≈ 0.040. **P12 is another severe late-training-deterioration case** and strengthens the existing high-learning-rate instability MONITOR concern — it occurred at approximately `learning_rate = 8.30e-4`, `batch_size = 128`, extending the earlier P4/P7 pattern (both `{learning_rate ≥ 8e-4 AND batch_size = 256}`) beyond `batch_size = 256`. This is an observed three-case pattern, **not** a causal single-axis claim and **not** a proven `learning_rate ≥ 8e-4` universal failure threshold. P4/P7/P12 each remain **VALID**: the official objective is the best eligible epoch within the complete frozen 12-epoch fidelity, and that best epoch precedes the divergence in every case (no evidence is asserted that the best-epoch objective was itself depressed by the instability). `best_minus_final` and the retained scalar trajectories capture the late behaviour; its scientific meaning is the RD1 review's to determine. No early-stopping rule, fidelity, search-space bound, or scoring rule is changed.

**No scientific decision made here.** No winner, promotion, selection, or causal hyperparameter inference; no search-space / range / `seq_length > 120` change; no narrowed ranges; no P13+ / R13+; no full-development evaluation; no SHARED-A5 consumption beyond standing conclusions. SHARED-A5 remains binding — the full-development evaluation / checkpoint-selection / promotion gate is mandatory downstream and no 12+12 finding may bypass it. The `seq_length` boundary-pressure tally (7/12 Bayesian at the 120 ceiling; P9–P11 = 120, P12 = 108) is a factual diagnostic for the RD1 review and authorizes nothing.

**Intended next state: `READY FOR 12+12 SCIENTIFIC REVIEW`.** The next phase is implementation and use of the prospectively frozen RD1 machinery — next local milestone **RD1-C2** (configuration-level analysis core) per the frozen design sequence — then the formal ChatGPT + user 12+12 scientific review. Compact adjudication/closure evidence (untracked, `.gitignore` `.scratch_local/`): `.scratch_local/v2_p9_p12_wave3_5a09bce/` — `ADJUDICATION_LOG.md`, `PRESERVATION_RD1.md`, per-trial compact bundles + `SHA256SUMS.txt`. This factual closure is carried by the docs-only change that adds this entry and the matching `docs/decision_log.md` entry; no tracked source/config/test/manifest/scientific-design change.

> _(Note added 2026-09-14: RD1-C2 is now CLOSED — implemented, independently reviewed (Codex APPROVE), committed, and pushed at `e03e957`. See the "RD1-C2 configuration-level analysis core CLOSED" entry at the top of this file. RD1-C3 (basin-analysis primitives) is next, separately planned/authorized. This does not change any 12+12 execution/evidence finding recorded above.)_

## Prospective 12+12 scientific-review methodology FROZEN (RD1-C1) — the read-only RD1-A interface archaeology is complete, and the user has now frozen the prospective Stage-1 v2 12+12 scientific-review design as a durable docs contract at `docs/stage1_v2_12plus12_review_design_v001.md`, before any substantive Bayesian Proposal 9–12 / random-control Wave-3 outcome was examined in this scientific-design lane; docs-only; no analysis code implemented; no compute; no W&B / controller / Moriah / h2o / Slurm / training / NeuralHydrology-evaluation contact; NOT proposal authorization; NO winner / promotion / selection; NO objective / fidelity / search-space / seed-policy change; NO >120 seq_length, range change, continued Bayesian search, additional random controls, full-development evaluation, or SHARED-A5 consumption; NO sealed / temporal-test / spatial-holdout / California access (2026-09-09)

**[CLOSED — PROSPECTIVE DESIGN FREEZE ONLY (RD1-C1); DOCS-ONLY; NO ANALYSIS CODE; NO COMPUTE; NO W&B / CONTROLLER / MORIAH / H2O / SLURM / TRAINING / NH-EVALUATION / REMOTE-RETRIEVAL CONTACT; NOT PROPOSAL AUTHORIZATION; NO WINNER / PROMOTION / SELECTION; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO >120 SEQ_LENGTH / RANGE CHANGE / P13+ / R13+ / FULL-DEVELOPMENT EVALUATION / SHARED-A5 CONSUMPTION; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS; NO COMMIT OR PUSH BY THIS TASK]**

**RD1-A archaeology complete.** A read-only interface-archaeology / review pass established how the already-approved RD1 review methodology maps onto the repository's actual producers, artifacts, schemas, and reusable analysis code. It changed no file and inspected no substantive P9–P12 / R9–R12 outcome. Its central data-contract finding: the compact local campaign receipts retain identities, the six hyperparameters, scalar objective results, best/final/stability diagnostics, fixed/natural **median** epoch trajectories, provenance, support identity, and some Slurm evidence — but **not** the full per-basin / per-timestamp scientific inputs (400-basin NSE distributions, P2/R2 paired basin comparison, KGE/components, Q98 diagnostics), which require the authoritative NeuralHydrology `validation/model_epochNNN/validation_results.p` products plus the frozen Common-120 support contract.

**RD1-C1 — prospective 12+12 review design FROZEN.** The user has frozen the prospective 12+12 scientific-review methodology as a durable design contract: **`docs/stage1_v2_12plus12_review_design_v001.md`**. It is the authoritative detailed specification for the planned formal 12-plus-12 review. Material frozen decisions: Common-120 is a temporal-support contract (screening-400 population, 2024 validation, fixed-support objective = median of 400 per-basin raw-space NSE at the best eligible epoch; natural support diagnostic only); 12 Bayesian + 12 random-control configurations are the unit of evidence and an ordinary t-test/Mann–Whitney is not the primary Bayesian-vs-random evidence; only Seed A is represented (no seed sensitivity); **P2 `0.4388098707961096`** is the frozen arm-neutral configuration-level near-incumbent anchor with descriptive margins 0.01 primary / 0.005 sensitivity (not equivalence bounds, not promotion thresholds; threshold-free top-k also required); **P2 and R2 `0.43276757946464195`** are both frozen basin-wise paired anchors; the core hydrological review is at each configuration's official best epoch only (24 best-epoch validation-result products), with the retained scalar epoch trajectories sufficient for the stability analysis; exact per-trial GPU-hours where authoritative Slurm/sacct evidence allows, otherwise marked unavailable with coverage reported; a six-axis normalized-distance geometry (lr log10, hidden_size log2, embedding/output dropout linear, batch_size log2, seq_length linear/ordinal; `d = sqrt(mean_k((x_k−y_k)^2))`; equal weighting is descriptive, not equal importance) with Bayesian novelty and incumbent-distance series; whole-sequence search-process analysis (legacy early/late `proposal_drift_evidence` demoted to a historical diagnostic); the frozen basin-level NSE core set (Q1/Q5/Q25/Q50/Q75/Q95/Q99/IQR + counts); basin paired-difference classification with a **machine-precision-only** numerical tie tolerance (not a scientific NSE margin); natural-support trajectory strictly secondary; full-support KGE-2009 + components (reusing the qualified repo implementation) as a secondary diagnostic; the frozen Q98 high-flow methodology (`np.quantile(obs, 0.98, method="linear")` per basin, candidate-independent `obs >= Q98` mask retaining ties; package = Q98-normalized RMSE, relative volume bias, observed-peak-time magnitude error, caveated high-flow NSE, always-reported sample count; ≥50-sample and finite-nonzero-denominator guards; a secondary diagnostic failure never invalidates a trial; high-flow KGE and event diagnostics exploratory); `src/baseline/high_flow_event_metrics.py` explicitly not authoritative for the new Q98 package; the RD1 interpretation of `seq_length = 120` is **"boundary pressure observed / measurable; expansion not authorized; strong combined evidence may motivate a separate targeted >120 experiment"** (not `"natural / N/A"`), with no symmetry requirement on the lower bound; an axis / interaction evidence matrix that exposes transparent lower-level evidence columns only — the final strong/suggestive/weak axis-confidence label remains a **human ChatGPT + user scientific-review judgment**, never a mechanical classifier, and Bayesian concentration alone can never establish strong axis evidence; a valid run with poor late stability remains a valid observation.

**P9–P12 scientific outcomes remain deliberately unreviewed in this scientific-design lane.** No P9–P12 / R9–R12 outcome was inspected or used to form any RD1-C1 decision; `.scratch_local/v2_p9_p12_wave3_5a09bce/` was not opened or enumerated. Pre-P9 evidence (P2, R2 identities and scores from committed docs) was used to freeze the references, as the design requires.

**Implementation not yet complete.** RD1-C1 implements no analysis code. The intended bounded implementation sequence is recorded in the design document: **RD1-C2** (configuration-level analysis core), **RD1-C3** (basin-analysis primitives), **RD1-C4** (fixed-support hydrological consumer + Q98 — highest-risk interface milestone, strong Codex-review candidate), **RD1-C5** (transparent axis/interaction evidence derivations, no automated verdict), **RD1-C6** (rendering + final review packet). The next local scientific-analysis implementation milestone is **RD1-C2**, after review/acceptance of this docs patch.

> _(Note added 2026-09-14: RD1-C2 is now CLOSED — implemented, independently reviewed (Codex APPROVE), committed, and pushed at `e03e957`. See the "RD1-C2 configuration-level analysis core CLOSED" entry at the top of this file. RD1-C3 (basin-analysis primitives) is next, separately planned/authorized; RD1-C4/C5/C6 remain not implemented and not pre-authorized. This does not change the RD1-C1 frozen methodology.)_

**Remote validation-product preservation is an execution-lane dependency.** The final 12+12 review depends on preservation of already-produced NeuralHydrology validation outputs — at minimum every valid configuration's official best-epoch `validation_results.p` (preferably all currently retained per-epoch products until RD1 closes), model checkpoints as fallback, the frozen Common-120 contract, the frozen screening-400 identity, the per-trial completion/provenance/checksum bundles, the Slurm/sacct evidence for exact GPU-hour accounting, and the tracked frozen random-control manifest. **Deletion of non-best-epoch validation products is not authorized.** This task takes no remote action and does not contact the execution lane; that lane — not this task — must verify actual remote retention.

**Scientific status unchanged.** Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations; no winner, no promotion, no selection; frozen six-axis search space, the Common-120 raw-space median per-basin NSE screening objective, the screening-400 population, Seed A `model_seed = 967139`, and the frozen `mf12x50000` fidelity all unchanged; SHARED-A5 conclusions remain binding and no 12+12 finding may bypass that downstream gate. This factual closure is carried by the docs-only change that adds this entry, the matching `docs/decision_log.md` entry, and the new design document (no tracked source/config/test change).

## Unattended Moriah W&B-agent launcher hardening CLOSED — the maintained tracked unattended submission path is `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>`; guarded Slurm-client / `SLURM_CONF` restore + a `wandb agent` credential-availability preflight (`$HOME/.netrc` fallback via stdlib `netrc`) added to the tracked sbatch; the strict `mode=production` manifest stays authoritative for the W&B sweep id / project / entity; independent Codex review APPROVE; NOT proposal authorization; NO P9, NO Proposals 9–12, NO random-control Wave 3, NO W&B / controller / Slurm / network / training contact (2026-09-08)

**[CLOSED — OPERATIONAL LAUNCHER HARDENING ONLY; NO SCIENTIFIC SCOPE CHANGE; NOT PROPOSAL AUTHORIZATION; NO P9–P12; NO RANDOM-CONTROL WAVE 3; NO W&B / CONTROLLER / SLURM / NETWORK / TRAINING CONTACT; NO WINNER / PROMOTION / SELECTION; NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE; NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** The post-P8 classification-B launcher-hardening operational milestone — flagged as the required next step in the post-P8 8-plus-8 campaign-health checkpoint entry below — is now closed. It is a small tracked operational-reproducibility change to the existing unattended agent-launch path; it makes no scientific decision and launches no compute. Independently reviewed by Codex, final verdict **APPROVE** (executable-capability test-gate blocker closed; focused Git-Bash suite `12 passed, 2 capability-skipped, 0 failed`; vertical fake-only integration closed and passing; Interface / Consumer Contract Gate closed; secret/auth review PASS; scientific/scope review PASS; no remaining blocking finding). Carried by two commits: the six-file implementation (`Harden unattended Moriah W&B agent launch`) and the docs-only closure that adds this entry and the matching `docs/decision_log.md` entry.

**Maintained unattended submission path.** `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>` (the manifest path may also be supplied through `FLASHNH_SWEEP_V2_PRODUCTION_MANIFEST`). The wrapper is intentionally a normal, non-executable, tracked `100644` shell file invoked through `bash` — not a `chmod +x` entry point. It forwards exactly one strict `mode=production` launch manifest to `sbatch --parsable --export="ALL,FLASHNH_SWEEP_V2_PRODUCTION_MANIFEST=<manifest>" scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch` and does nothing else — it sets no `WANDB_PROJECT` / `WANDB_ENTITY` and performs no controller reconciliation.

**Slurm behavior.** A usable inherited Slurm environment is left intact. Only when `sbatch` is not already resolvable does the wrapper guardedly prepend the documented Moriah Slurm client bin path; `SLURM_CONF` is guardedly restored only when it is absent and the documented config file exists. There is no `sbatch --version` / config-health probe — the real `sbatch --parsable` submission is the single authoritative consumer, so a broken client surfaces as a real submission failure rather than a spurious pre-check pass or a false green.

**Manifest / W&B identity (unchanged authority).** The strict `mode=production` manifest remains authoritative for the W&B sweep id, project, and optional entity. The production sbatch obtains them from the maintained pre-agent validator (`create_sweep_v2_six_axis_wandb_bridge_production_sweep.py validate-launch --manifest-path <m> --emit env` / `resolve_validated_production_launch`) and refuses a non-empty inherited `WANDB_PROJECT` / `WANDB_ENTITY` that contradicts the validated manifest before any W&B contact. The submission wrapper does not independently choose project or entity.

**Credential availability (observed-failure hardening).** Immediately before `wandb agent`, the tracked sbatch resolves the agent-login credential in this order: (1) a non-empty inherited `WANDB_API_KEY` in the job environment is used as-is; (2) otherwise the `api.wandb.ai` password is read from `$HOME/.netrc` via the Python standard-library `netrc` parser (the `wandb agent` CLI login path does not itself read `.netrc` — only `wandb.Api()` does — which was the documented cause of the P5 first-attempt "No API key configured" failure, job `46114607`, no W&B run created; retry job `46114616` succeeded); (3) otherwise the job fails now, before any W&B contact. The value is never logged, never copied into the project tree, and not length- or charset-policed; W&B remains authoritative for whether it actually authenticates.

**Part-D / proposal authorization is NOT affected.** The tracked technical submission wrapper is not proposal authorization. Before every user-authorized Bayesian proposal the campaign workflow must still perform the separate read-only controller-state reconciliation (Part-D condition): the expected prior N−1 runs exist and are terminal/valid, controller and config identity are authoritative, prior objectives reconcile with the recorded observations, and there is no unexpected / pre-existing / nonterminal Nth proposal. Mutable run IDs and objective values remain per-proposal evidence, not durable launcher state. No generic tracked Part-D framework is implemented or claimed.

**Review / evidence status.** Independent Codex review, final verdict APPROVE; Interface / Consumer Contract Gate closed. The vertical integration test is fake-only: tracked wrapper → fake `sbatch` → the actual tracked `sbatch` invocation form → real strict `validate-launch` → fake `wandb`. No real Slurm, W&B, controller, network, or training activity was required or performed for this qualification. Final reviewed implementation-candidate SHA-256 `01eb87c1d73b719468008d196edf8127a289dc5761c1520a180438bae7085597`.

**Scientific status unchanged.** Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations; no winner, no promotion, no selection. The frozen six-axis search space, the Common-120 raw-space median per-basin NSE screening objective, the screening-400 population, Seed A `model_seed = 967139`, and the frozen `mf12x50000` contract (12 epochs × 50,000 updates, save every epoch, `performance_early_stopping_enabled = false`) are all unchanged. SHARED-A5 conclusions remain binding.

**Explicitly NOT authorized by this closure.** P9; Bayesian Proposals 9–12; random-control Wave 3; any W&B / controller contact or proposal draw; a new W&B sweep; any training or new scientific evaluation; any winner, promotion, or selection; sealed / temporal-test / spatial-holdout / California access. The next scientific/campaign step returns to the user / ChatGPT strategy layer for a separate decision.

## V2 Stage-1 six-axis campaign — post-P8 8-plus-8 health checkpoint complete; sequential Bayesian Proposals 5–8 and random-control Wave 2 ran at `c91a0ff` and each adjudicated VALID from checksum-valid local compact evidence; eight valid Bayesian + eight valid random-control v2 observations now exist; bounded campaign-health review done (READY for a user decision on P9–P12 + Wave 3, one item flagged); NO winner, NO promotion, NO formal near-12 scientific review, NO P9+, NO Wave 3 (2026-09-08)

**[CLOSED — CAMPAIGN-HEALTH CHECKPOINT ONLY; NO WINNER, NO MODEL/CONFIG PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE, NO FORMAL NEAR-12 SCIENTIFIC REVIEW, NO PROPOSAL 9–12, NO RANDOM-CONTROL WAVE 3, NO NEW W&B CONTACT / CONTROLLER DRAW / SWEEP MUTATION, NO NEW TRAINING, NO NEW FULL-DEVELOPMENT EVALUATION, NO OBJECTIVE / FIDELITY / SEARCH-SPACE / SEED-POLICY CHANGE, NO EARLY STOPPING, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS, NO COMMIT OR PUSH BY THIS REVIEW]** After the Proposal-4 closure, a bounded sequential Bayesian Proposal 5–8 block (controller `wta85z3b`, one new draw per proposal) and random-control Wave 2 (frozen IID manifest rows 4–7, SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`, zero W&B contact) were explicitly user-authorized and executed at repo commit `c91a0ff6f809272a746c8f4a85e1b7f4ffb05514`. Their compact completion evidence was retrieved read-only from Moriah into the canonical retained-evidence location `.scratch_local/post_p8_8plus8_review_v001/` and checksum-verified (145/145 files OK across five internal `SHA256SUMS.txt`, 0 failed; source-tarball and frozen-manifest SHA-256s recorded in `retrieval_manifest/`). Each of P5–P8 and R5–R8 is independently adjudicated **VALID** (`execution_status = VALID`, `provenance_stage = VALID`, `objective_eligible = true`, `review_records.workflow_status = pass`, fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef` identical to P1–P4/R1–R4). **Eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8) v2 observations now exist.** This entry records the health checkpoint only; it changes no scientific policy and launches no compute. No code, test, config, manifest, launcher, evidence bundle, W&B state, or remote run output was changed.

**Objective unchanged.** All 16 objectives are the best-epoch `flashnh/common120_raw_space_nse_v001` (fixed-support Common-120 raw-space median per-basin NSE over the frozen 400-basin screening population) across the frozen `mf12x50000` budget (12 epochs × 50,000 updates, save every epoch, `performance_early_stopping_enabled = false`), Seed A `model_seed = 967139`, `evaluation_scope = development_validation_2024_only`, `sealed_scope = false` for all 16. The two arms are NOT paired: the Bayesian order is adaptive (dependent observations); the random order is the frozen manifest order.

**Descriptive campaign-health findings (n = 8 per arm; descriptive only, no inferential test, no causal claim).**
- **Objective distribution.** Bayesian P1–P8: mean `0.4115`, median `0.4198`, range `[0.3662, 0.4388]`, sd `0.0248`. Random R1–R8: mean `0.3830`, median `0.3708`, range `[0.3185, 0.4328]`, sd `0.0369`. The Bayesian distribution is shifted up as a whole; the two top-1 values are a near-tie (Bayesian P2 `0.4388` vs random R2 `0.4328`, Δ `0.006`). The Bayesian arm's apparent advantage is in the typical/median draw (it avoids the low region), not in the single best configuration.
- **Cumulative best vs trial count.** BOTH arms reached their final incumbent at trial 2 (Bayesian P2 `0.4388`; random R2 `0.4328`) and neither improved in trials 3–8. Six further Bayesian proposals (P3–P8) produced no new incumbent.
- **Cumulative best vs GPU-hours (loosely comparable — same L4, one GPU/trial, same fidelity; per-trial cost varies with `hidden_size`/`batch_size`).** Both arms reached the final incumbent by ~4.8–6.1 GPU-h. Brief note only; not a controlled efficiency comparison.
- **P1–P4 vs P5–P8 Bayesian concentration.** P1–P4 mean `0.4004` (sd `0.0304`, range `0.0726`); P5–P8 mean `0.4226` (sd `0.0074`, range `0.0186`) — a descriptively clear, tight upward concentration. Frequency ≥ `0.40` (descriptive reference, not a threshold): 2/4 → 4/4. Frequency ≥ `0.42`: 2/4 → 2/4. P5–P8 search-space locations: `seq_length` 108–120 (all four), `hidden_size` 64–128 (never 256), `batch_size` 128 (three of four). The controller moved toward high `seq_length` / smaller `hidden_size` / smaller `batch_size`.
- **R1–R4 vs R5–R8 (control for "later trials just score higher").** R1–R4 mean `0.4005`; R5–R8 mean `0.3654` (lower, wider). The random arm's second half did not show the same upward concentration; this argues against a simple shared later-trial trend, but does not establish a causal Bayesian advantage.
- **Six-axis behavior over all 16.** `learning_rate` sampled `1.30e-4` (R2) to `8.89e-4` (R8/P7) — nothing in `[1e-4, 1.30e-4]` or `[8.9e-4, 1e-3]`. `seq_length` levels 72 and 84 never sampled by either arm. Bayesian pinned at the `seq_length` upper bound 120 in 4/8 proposals (genuine boundary pressure at the top). Bayesian abandoned `batch_size` 512 after P1 and converged toward 128. All `hidden_size` levels used. No exact config duplicates (all 16 `configuration_id` distinct). No controller collapse: run counts 4→5→6→7→8, one new run per proposal, method stays `bayes`, all eight W&B runs `finished`.
- **Sequence-length association update (prior 4+4 finding → 8+8).** STRENGTHENED. Objective by `seq_length` bucket over all 16: sl48 n=1 `0.319`; sl60 n=6 mean `0.368`; sl96 n=1 `0.417`; sl108 n=4 mean `0.424`; sl120 n=4 mean `0.429`. Monotone increase, and it holds independently within each arm. Still descriptive and confounded with the other five axes; **no causal claim**; n = 8 per arm.

**All-16 late-epoch instability.** Only two runs show a clearly large late-epoch decline from best to epoch-12, both Bayesian: **P4** (`best − final ≈ 0.1201`, epoch-12 `0.301`, model still functional, best epoch 5) and **P7** (`best − final ≈ 0.3948`, epoch-12 `0.033`, model effectively destroyed by epoch 12, best epoch 8). These are the only two clearly large late-epoch declines among the 16 observed runs; the largest random-control `best − final` is R2 at ≈ `0.032`. Both P4 and P7 show substantial late degradation, with P7 far more severe (P4's epoch-12 model remains functional; P7's is effectively destroyed). The two share exactly one search-space corner: `{learning_rate ≥ 8e-4 AND batch_size = 256} = {P4, P7}`; R6 (`lr 7.98e-4`, `bs 256`, just below the lr value) is stable (`best − final 0.006`); P6 and R8 (`lr ≈ 8.5–8.9e-4`, `bs 128`) show only mild give-back (`≈ 0.02`). Training losses for P4 and P7 are FINITE throughout (no NaN/Inf) but diverge after the best epoch. Both P4 and P7 had a SUSTAINED good region before divergence (P4 epochs 2–5 plateau ~0.395–0.421; P7 epochs 1–9 plateau ~0.393–0.428), so the best-epoch objective is not rewarding a single transient spike. P4 and P7 each carry 12/12 model + 12/12 optimizer checkpoints with `strict_load` `all_checks_pass: true`, and each best-epoch checkpoint is from a pre-divergence epoch. `best_minus_final` is recorded for every one of the 16 trials and does capture this.

**Is there enough repeated evidence to REQUIRE escalation before P9? — NO, with mandatory user disclosure.** The P4/P7 pair (two independent trials, same describable search-space corner, same divergence-after-best failure mode) crosses from single-run noise to a pattern and MUST be an explicit, documented input to the P9–P12 scoping decision — the campaign should not roll to P9 on autopilot. It does not REQUIRE escalation now because the pattern is (a) confined to a describable sub-region of one axis pair, (b) fully captured by an existing recorded per-trial diagnostic (`best_minus_final`), and (c) downstream-gated by the already-mandatory SHARED-A5 full-development evaluation / checkpoint-selection / promotion gate: the screening-400 objective alone cannot authorize final promotion, so these runs cannot be promoted on the screening objective alone, and the existence of valid pre-divergence best checkpoints does not bypass later promotion review (this does not predict which checkpoint that gate will ultimately select). **P4 → MONITOR. P7 → MONITOR** (individually closer to escalation — model destroyed by epoch 12 — but its objective is from a valid saved pre-divergence checkpoint, its trial provenance is VALID, and it is one trial). **The objective and the frozen fidelity are NOT changed and no early stopping is introduced** — two late-deteriorating runs out of 16 do not warrant a fidelity-policy change, and the best-epoch objective already handles them correctly.

**SHARED-A5 remains binding.** Screening-400 remains the economical Stage-1 v2 HPO / candidate-screening population; it is NOT authoritative for exact within-top-group ordering, absolute expected full-development NSE, checkpoint selection, or promotion; the later full-development evaluation / checkpoint-selection / promotion gate remains mandatory. This health checkpoint performed no full-development evaluation and reopens nothing.

**Launcher-helper classification: B — small tracked operational hardening is the chosen next step before another unattended P9–P12 block; this is an operational reproducibility issue, not a scientific campaign redesign.** The home helper `/sci/home/omripo/moriah_bayes_launch.sh` (untracked) wraps the tracked bridge + `scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch`; a narrow inspection of the retained helper snapshot found NO embedded credential (`WANDB_API_KEY` is resolved from `~/.netrc` at runtime and never logged). Two real gaps recurred that the tracked path does not cover: (1) `SLURM_CONF`/`PATH` are not exported for detached non-interactive children (the `profile.d` Slurm hook is interactive-only); (2) the tracked sbatch has no `~/.netrc` fallback for the `wandb agent` CLI login path — the documented cause of the P5 first-attempt failure (job `46114607`, "No API key configured", no W&B run created; retry job `46114616` succeeded). Not A (the gaps are real and recurred); not C (the orchestration structure did its job). A prepared, non-applied hardening sketch (an `SLURM_CONF`/`PATH` guard block in the sbatch; a tracked `scripts/flashnh_wandb_env_harden.sh`; focused tests) is in the review directory; it is a separate tracked change with its own review, not part of this docs closure. It is not a scientific reason to redesign the HPO campaign, and is not skippable merely because the campaign-health verdict is READY: the user has approved a workflow in which this hardening is completed and reviewed before another unattended P9–P12 block.

**Readiness verdict: READY FOR A USER DECISION on Bayesian Proposals 9–12 + random-control Wave 3**, with one material item the user must explicitly weigh when scoping P9–P12: the P4/P7 `{learning_rate ≥ 8e-4, batch_size = 256}` training-loss-divergence pattern — whether to (a) constrain or watch the `learning_rate` upper region, (b) require per-proposal `best_minus_final` reporting, and/or (c) apply the classification-B launcher hardening. None of these blocks a decision; they are inputs to it. **The next project step is: (1) launcher hardening + its focused review; (2) then a separate user decision/authorization for Bayesian Proposals 9–12 + random-control Wave 3; (3) followed by the planned formal 12-plus-12 scientific review.**

**Explicitly NOT authorized / NOT done by this checkpoint.** No winner; no model/configuration promotion; no formal near-12 scientific review; no Proposal 9, 10, 11, or 12; no random-control Wave 3; no new W&B contact / controller draw / sweep mutation; no new training; no new full-development evaluation; no change to search space, objective, fidelity, screening population, or seed/sampling policy; no early stopping; no sealed / temporal-test / spatial-holdout / California access; no commit or push by this review. Full evidence, the authoritative machine-readable 16-row table, the comparability validation, the figure package, and the complete analysis are in `.scratch_local/post_p8_8plus8_review_v001/` (untracked; `.gitignore` `.scratch_local/`) — `COMPLETION_REPORT.md`, `tables/`, `figures/`, `retrieval_manifest/`, `docs_patch/`. This factual closure is carried by the docs-only change that adds this entry and the matching `docs/decision_log.md` entry; no tracked source/config/test change.

> _(Note added 2026-09-08: the classification-B launcher-hardening step identified in this entry — "the next project step is: (1) launcher hardening + its focused review" — is now COMPLETE and CLOSED; see the "Unattended Moriah W&B-agent launcher hardening CLOSED" entry at the top of this file. The maintained unattended submission path is `bash scripts/submit_sweep_v2_six_axis_wandb_agent_moriah.sh <production-manifest-path>`. This does not authorize Bayesian Proposals 9–12 or random-control Wave 3, which remain a separate user decision, and changes none of this entry's campaign-health findings, the frozen fidelity/objective, or the SHARED-A5 conclusions.)_
>
> _(Note added 2026-09-10: step (2) is COMPLETE — the user subsequently authorized the Bayesian continuation P9–P12 and the frozen random-control Wave 3 R9–R12; both ran at `5a09bce`, each adjudicated VALID, and the campaign reached the planned 12+12 hard stop. Step (3) — the formal 12-plus-12 scientific review — is not done; RD1-C1 froze its methodology (2026-09-09 design freeze) and execution/evidence closure is recorded in the "Stage-1 v2 six-axis 12+12 campaign EXECUTION/EVIDENCE CLOSURE" entry at the top of this file. The "eight valid Bayesian (P1–P8) + eight valid random-control (R1–R8)" counts in this entry are superseded by 12+12; the campaign-health findings, frozen fidelity/objective, and SHARED-A5 conclusions are unchanged.)_

## V2 Bayesian Proposal 4 adjudicated VALID (Bayesian observation 4) — explicitly user-authorized as a single sequential proposal after SHARED-A5 closed; full frozen `mf12x50000` fidelity; objective `0.42119978965037297` at epoch 5; close-human-review-through-Proposal-4 phase complete; four valid Bayesian + four valid random-control v2 observations now exist; NO winner, NO promotion, NO Proposal 5–8, NO random-control Wave 2 (2026-09-07)

**[CLOSED — DOCUMENTATION-ONLY CLOSURE; NO WINNER, NO MODEL/CONFIG PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE, NO PROPOSAL 5–8, NO RANDOM-CONTROL WAVE 2, NO NEW W&B CONTACT / CONTROLLER DRAW / SWEEP MUTATION, NO NEW TRAINING, NO NEW FULL-DEVELOPMENT EVALUATION, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** Bayesian Proposal 4 from controller `wta85z3b` was explicitly user-authorized as a single sequential proposal after the SHARED-A5 screening-adequacy audit closed. It ran at exact commit `a0c5e7516944d5b2c26372408c5edc76b61ee0ae` and has been independently verified from its compact completion bundle (`.scratch_local/v2_proposal4_completion_a0c5e75_46113284_20260907T172619Z/`, local checksum verification 25/25 OK) and adjudicated **VALID (v2 Bayesian observation 4)**. This entry records the result only; it changes no scientific policy and launches no compute.

**Run / config identity.** Controller `omri-porat1-huji/flashnh-stage1/wta85z3b`; `search_arm=bayesian`, `proposal_order=4`, `execution_generation=1`, wave `six_axis_q12_48_120_v001_wave1`; `configuration_id=sweep_v2_cfg_5697a85648162f8ecbd8`; `trial_id=stage1_phase_b_sweep_v2_six_axis_common120_v001__bayesian__proposal004__sweep_v2_cfg_5697a85648162f8ecbd8__mf12x50000__seedA967139__attempt001`. W&B run `omri-porat1-huji/flashnh-stage1/ioo96j7p` (state `finished`, `flashnh/valid=true`; exactly one Proposal-4 run in sweep `wta85z3b`). Slurm job `46113284` (`catfish`/`catfish-02`, one NVIDIA L4, `COMPLETED` ExitCode `0:0`, elapsed `03:10:45`, `Restarts=0`, no requeue). Launch-manifest SHA-256 `7e82b0ffff998102fb65f27af7565043ba92d3733a2372e3e36c36a569a91a84`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening basin-ids SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (policy `stage1_provisional_operational_screening_subset_v001`, 400 basins). Seed A `model_seed=967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`.

**Six proposed axes (ONE Bayesian observation, not selected/promoted; optimizer input/telemetry only).** `learning_rate=0.00082420903810797349`, `hidden_size=256`, `embedding_dropout=0.28748777796959363`, `output_dropout=0.29998679047464538`, `batch_size=256`, `seq_length=108` (raw controller axes ≡ resolved overrides ≡ W&B run config ≡ applied NH config; `seq_length=108` on the `q_uniform(48,120,12)` grid).

**Coverage and outcome.** Full frozen fidelity completed: `target_epoch=12`, `max_updates_per_epoch=50000`, `save_weights_every=1`, `performance_early_stopping_enabled=false`; 12/12 model checkpoints + 12/12 optimizer states + 12/12 screening evaluations, all `evaluation_status=PASS`. Direct per-epoch evidence supplement from the large checkpoints: per-parameter optimizer `state['step']` = 50,000 × epoch every epoch (cumulative 50,000 → 600,000), and exactly the frozen 400 screening basins every epoch (per-epoch `validation_results.p` sorted-id SHA-256 `3d7203b134987de9ab9d2571b22808252a82e82edc2579169a575ada0b97d0ab` = frozen `validation_basins.txt`, byte-identical across all 12 epochs). `execution_provenance.json` `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`, `retry_history=[]`, `retry_of_trial_id=null`, `failure_category=null`; `review_records.json` `trial_summary.workflow_status=pass`; `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`. **Objective `flashnh/common120_raw_space_nse_v001` = `0.42119978965037297` at `best_epoch=5`** (maximize); epoch-12 fixed-support score `0.3011203273126656`; **best-minus-final `0.12007946233770739`**; `best_score_10 = best_score_12 = 0.42119978965037297`; `late_gain_10_to_12=0.0`; `late_best=false`; runtime 11,389.8 s. W&B `run.summary` objective == `execution_provenance.objective_score` == review-record `objective_score` exactly; one finite objective-history row. `publication_state="not_published"` / `valid_result_order=null` in `review_records.json` is the downstream human-review ledger state — the execution-spine state captured before the in-run W&B bridge logs the objective, and a review-slice ordinal assigned only when a formal Bayesian review table is consolidated — not a defect or a W&B publication failure. The in-run bridge did publish the objective and `flashnh/valid=true` to run `ioo96j7p`, which is how the controller consumes the observation. No retry; no sealed access; Proposal 5 not requested or launched.

**P4's best-to-final decline is a diagnostic observation, not a fidelity-policy change.** P4's best−final `0.12008` is ~3× the next-largest (P2 `0.04042`) and coincides with the set-highest `learning_rate` (`8.2e-4` across all eight v2 configs) and an epoch-6 training-loss spike. It is treated as ONE observation. Because the screening objective is the best-epoch score across the 12 epochs, the controller receives P4 as a good observation regardless of the late decline. **The frozen 12 × 50,000 fidelity is unchanged and no early stopping is introduced.** Best epochs across P1–P4 are (1, 9, 9, 5) — no repeated early-peak pattern across the four Bayesian observations.

**Controller now holds exactly four valid completed Bayesian observations** (observations, not selected/promoted configurations; no causal hyperparameter effect is inferred from four adaptive observations): P1 `0.36621751839318467` (epoch 1); P2 `0.4388098707961096` (epoch 9); P3 `0.37530856722966427` (epoch 9); P4 `0.42119978965037297` (epoch 5). Together with the four independently-VALID random-control Wave-1 observations (R1 `0.36989789510584137`, R2 `0.43276757946464195`, R3 `0.3717623575075273`, R4 `0.42770033214795594`), **four valid Bayesian + four valid random-control v2 observations now exist.** The close-human-review-through-Proposal-4 phase is complete. Descriptive local review evidence (untracked, `.gitignore` `.scratch_local/`): `.scratch_local/post_p4_transition_review_v001/` — same-panel P1–P4 objective trajectories, per-arm screening-objective comparison (P1–P4 vs R1–R4), 6-D search-space coverage of the eight configs, and the exact source-value table.

**SHARED-A5 remains binding.** Screening-400 remains the economical Stage-1 v2 HPO / candidate-screening population; it is NOT authoritative for exact within-top-group ordering, absolute expected full-development NSE, checkpoint selection, or promotion, and the later full-development evaluation / checkpoint-selection / promotion gate remains mandatory. P4 was not part of the SHARED-A5 seven-configuration audit and does not reopen it; no new full-development evaluation was performed.

**Explicitly NOT authorized / NOT done by this closure.** No winner; no model/configuration promotion; no Proposal 5, 6, 7, or 8; no random-control Wave 2; no new W&B contact / controller draw / sweep mutation; no new training; no new full-development evaluation; no change to search space, objective, fidelity, screening population, or seed/sampling policy; no early stopping; no sealed / temporal-test / spatial-holdout / California access; no commit or push by this milestone. The next user decision is whether to authorize a bounded Bayesian Proposal 5–8 block (sequential) plus random-control Wave 2 (frozen manifest rows 4–7, runnable in parallel), followed by a paused eight-plus-eight campaign-health review. This factual closure is carried by the docs-only commit that adds this entry and the matching `docs/decision_log.md` entry (no tracked source/config/test change).

> _(Note added 2026-09-08: the "no Proposal 5, 6, 7, or 8; no random-control Wave 2" clause of this closure is now superseded — a bounded sequential Bayesian Proposal 5–8 block and random-control Wave 2 (frozen manifest rows 4–7) were subsequently and explicitly user-authorized, ran at repo commit `c91a0ff`, and each completed VALID (eight valid Bayesian + eight valid random-control v2 observations now exist). See the "V2 Stage-1 six-axis campaign — post-P8 8-plus-8 health checkpoint" entry at the top of this file. That authorization changes none of this entry's Proposal-4 adjudication, the frozen fidelity, the objective definition, or the SHARED-A5 conclusions. The formal near-12 scientific review, a winner, and promotion remain not done and separately gated.)_

## `[SHARED-A5]` development-population Common-120 screening-adequacy audit **CLOSED** — all seven canonical 2,307-basin audit rows complete; screening-400 vs full-development seven-configuration comparison frozen; top-3 group membership unchanged; Tier-C escalation NOT triggered; screening-400 retained as the economical Stage-1 HPO screening population but is NOT authoritative for exact top-group ordering or final promotion; a later full-development checkpoint-selection / promotion gate remains required (2026-09-07)

**[CLOSED — SCREENING-ADEQUACY AUDIT ONLY; NO WINNER, NO MODEL/CONFIG PROMOTION, NO PROPOSAL 4, NO RANDOM-CONTROL WAVE 2, NO NEW W&B CONTACT, NO NEW TRAINING, NO NEW SEARCH SPACE, NO FULL-DEVELOPMENT MULTI-EPOCH CHECKPOINT SELECTION, NO SEALED / TEMPORAL-TEST / SPATIAL-HOLDOUT / CALIFORNIA ACCESS]** SHARED-A5 is now scientifically closed. The SHARED-A3 design (population transfer only: screening-selected `best_epoch` held fixed per configuration; only the evaluation population changes from screening-400 to the canonical 2,307-basin development population) has been executed for all seven configurations and the prospectively-frozen SHARED-A3 §7 rubric applied.

**Execution — decision-relevant facts only.** P1 (`sweep_v2_cfg_26daf2a8f293007dd60b`, Bayesian Proposal 1) was the prior qualified audit-path canary and is **reused unchanged** — its canonical row is byte-identical to the pre-hardening reference (SHA-256 `3166aba529ef780c0a3ce35aaed26ac54286dd04a0eb3ae18db2fb57c0190097`, full-development median Common-120 raw-space NSE `0.36470379840322187`). The six remaining configurations P2/P3/R1/R2/R3/R4 each completed one full-development NeuralHydrology evaluation (Slurm GPU jobs `46112127` P2, `46112145` P3, `46112155` R1, `46112157` R2, `46112159` R3, `46112161` R4; partition `catfish`, one L4 each; independent, no job array) plus one dependent CPU-only canonical scoring job (`46112140`, `46112154`, `46112156`, `46112158`, `46112160`, `46112162`; partition `glacier`, `afterok`). Generic per-entry preflight ran as prep job `46112006` (6/6 PASS). All twelve jobs `COMPLETED` ExitCode `0:0`. Every one of the six canonical rows: exactly 2,307 basins, **0 missing / 0 extra / 0 excluded**; `canonical_completeness` / `canonical_population_verified` / `provenance_verified` all true; shared `membership_ids_sha256 = 397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f`, shared `contract_checksum_sha256 = 1100c736693f2db3dd15f34cfdd89da6c06f59320b9afd0d3a78cfc2427ed46b`, shared `population_role = development_train`, `expected_population_size = 2307` — identical across all seven rows. Source/staged checkpoint, config and scaler byte identities were unchanged pre vs post evaluation. No W&B runtime contact; all evaluation under Slurm; no epoch reselection or training. The first replacement-run GPU launch attempt failed at Slurm allocation for a purely operational sbatch-header reason and was corrected with no scientific change; the final scientific rows come only from the valid replacement executions. The optimized evaluator (`2222a80`) scored each full-development row in ~5–11 min. Compact evidence: `reports/devpop_audit_common120_seven_config_v001/` and `.scratch_local/devpop_audit_remaining_six_v001/evidence/devpop_audit_six_bundle_20260907T123328Z/`; the six ~488 MB result pickles remain on Moriah and were not transferred.

**Frozen seven-configuration comparison.** Produced locally by the committed aggregator `aggregate_devpop_audit_seven_rows(..., allow_fixture_rows=False)` (no exact tie — it fails closed on one and did not). Output `reports/devpop_audit_common120_seven_config_v001/seven_config_comparison_v001.json`, SHA-256 `590000b2af62ed608d6999885b7c374e96fa54f26ddead6d2a4a69573d9a9f7a`; `selection_manifest_sha256 = 3b1a471164d6d85dd0071f45c069f9c5619ad89e3f4fafc269a8fb23ae19b9f9`.

| full rank | label | configuration_id | arm | screening `best_epoch` | screening-400 median NSE | full-development 2,307 median NSE | signed Δ (full − screening) | screening rank |
|---|---|---|---|---|---|---|---|---|
| 1 | R2 | `sweep_v2_cfg_5f9f8c5442fb1200d68e` | random_control | 6 | `0.43276757946464195` | `0.431472951033149` | `-0.0012946284314929724` | 2 |
| 2 | P2 | `sweep_v2_cfg_dd9f7b847381f637439d` | bayesian | 9 | `0.4388098707961096` | `0.4274593325275011` | `-0.01135053826860849` | 1 |
| 3 | R4 | `sweep_v2_cfg_54d75cc3479d174bfa7e` | random_control | 5 | `0.42770033214795594` | `0.4266591028699196` | `-0.0010412292780363486` | 3 |
| 4 | R3 | `sweep_v2_cfg_54476936ed984e3a4d64` | random_control | 5 | `0.3717623575075273` | `0.36679743945469` | `-0.004964918052837275` | 5 |
| 5 | P1 | `sweep_v2_cfg_26daf2a8f293007dd60b` | bayesian | 1 | `0.36621751839318467` | `0.36470379840322187` | `-0.0015137199899628029` | 7 |
| 6 | P3 | `sweep_v2_cfg_00be6b4182e764f24f15` | bayesian | 9 | `0.37530856722966427` | `0.36272353973025173` | `-0.012585027499412538` | 4 |
| 7 | R1 | `sweep_v2_cfg_a476ab2b0f9fb7b42863` | random_control | 10 | `0.36989789510584137` | `0.36257972359430857` | `-0.0073181715115328005` | 6 |

- **Cross-population.** Screening top-3 = `{P2, R2, R4}`; full-development top-3 = `{R2, P2, R4}` — **top-3 group membership unchanged** (`top3_membership_stable = true`, `entered_top3 = []`, `exited_top3 = []`). Internal ordering changed: P2 ↔ R2 swap at ranks 1–2 (`internal_top3_order_changed = true`). Spearman `0.7857142857142857`, Kendall τ `0.6190476190476191`, `4` pairwise rank reversals. All seven full-minus-screening median-NSE deltas are **negative** (full-development median below screening median), absolute range ≈ `0.00104` (R4) to `0.01259` (P3); the two largest absolute transfer drops are the Bayesian configurations P2 (`-0.01135`) and P3 (`-0.01259`). No absolute NSE-delta threshold is defined or introduced.
- **Rubric outcome.** `interpretation.tier = null`, `escalation_required = false`, `escalation_reason = null`. The sole mechanically-crisp SHARED-A3 §7 escalation rule (Tier C = top-3 membership change) is **not triggered**. Characterization: top-3 stable; some Tier-B-type internal movement (P2↔R2 top swap, 4 pairwise reversals, P3 rank 4→6), but not decision-changing for continued screening use. Distinguishing a formal Tier A from Tier B is human scientific judgement and is not forced here.

**Approved scientific interpretation (user-authorized 2026-09-07).**
- **Decision.** Screening-400 is **adequate as the economical working screening population for continued Stage-1 v2 HPO / candidate screening.** The basis is not perfect rank preservation: the same three configurations form the top group under both populations, that top-3 group stays clearly separated from the remaining four, and no result changes the substantive conclusion about which configurations occupy the strong-candidate group.
- **Qualification.** Screening-400 is **not authoritative for exact within-top-group ordering or for absolute expected full-development NSE** (P2/R2 swap ranks 1–2; four pairwise reversals; per-configuration population-transfer shifts vary; all seven full-population medians sit below their screening medians). Therefore: continue using screening-400 as the economical screening population; treat its exact within-top-group ranking cautiously; do not use screening scores alone for final promotion; the already-required later **full-development evaluation / checkpoint-selection / promotion gate remains mandatory**.
- Screening and full-development evaluation are **not** claimed equivalent. No causal claim is made that Bayesian optimization produces poorer population transfer.

**Explicitly NOT authorized by this closure.** No winner; no model/configuration promotion; no Proposal 4; no random-control Wave 2; no new W&B contact; no new training; no new candidate/search space; no full-development multi-epoch checkpoint selection; no sealed / temporal-test / spatial-holdout / California access. Those remain later user decisions. The next phase is a return to optimization planning; a fresh review conversation will determine the next bounded optimization milestone. This factual closure is carried by the docs-only commit that adds this entry (no tracked source/config/test change).

> _(Note added 2026-09-07, later the same day: the "no Proposal 4" clause above is now superseded — Proposal 4 was subsequently and explicitly user-authorized as a single sequential Bayesian proposal and completed VALID as Bayesian observation 4. See the "V2 Bayesian Proposal 4 adjudicated VALID" entry at the top of this file. That authorization is separate from this audit closure and changes none of the SHARED-A5 screening-adequacy conclusions. Random-control Wave 2 remains unlaunched and separately gated.)_

## `[SHARED-A5]` Phase A — remaining-six audit execution plumbing CLOSED: configuration-generic per-entry preflight, one-entry canonical scorer, seven-row SHARED-A3 comparison collector, and execution-time scaler-provenance path are implemented and tested (commit `f6ad90b`); Codex found one seven-row-collector provenance-binding defect, now repaired (embedded checkpoint identity + evaluator provenance are bound to the row and the frozen manifest entry; the P1→P2 relabel is rejected); finding-specific re-review PASS; 212 focused tests pass; the six P2/P3/R1–R4 evaluations are still NOT launched (2026-09-07) _(SUPERSEDED — see the SHARED-A5 screening-adequacy audit CLOSED entry above; all six ran on 2026-09-07)_

**[CLOSED — EXECUTION PLUMBING ONLY; NO PRODUCTION RUN, NO SEVEN-ROW COMPARISON, NO SCREENING-ADEQUACY CONCLUSION, NO WINNER / PROMOTION / PROPOSAL 4 / WAVE 2 / SEALED ACCESS]** The producer/consumer vertical is now closed for the remaining-six execution path: a validated frozen selection-manifest entry drives a configuration-generic preflight and one-entry canonical scoring through the unmodified SHARED-A2 evaluator, and seven canonical rows feed the thin SHARED-A3 §7 comparison collector (only the mechanically-crisp top-3-membership-change → Tier C escalation rule is encoded; no tie rule, no NSE-delta threshold invented). Execution-time scaler byte provenance is recorded (`audit_execution_time_scaler_provenance` + optional `expected_scaler_sha256` gate); historical screening-time scaler identity remains unavailable and is not claimed.

**Codex review.** Codex initially found one material provenance-binding defect in the seven-row collector: the embedded `checkpoint_identity` / verified evaluator provenance were not cross-checked against the row's outer identity or the frozen manifest entry, so a valid row could be relabelled to another configuration's identity while keeping the original nested provenance. Repaired by binding trial/configuration identity, checkpoint epoch, checkpoint filename, checkpoint SHA-256, provenance schema, and `provenance_verified` to both the row's own authoritative identity and the corresponding frozen manifest entry; the exact P1→P2 relabel regression is now rejected. Finding-specific Codex re-review returned PASS. Final focused Phase-A test result: 212 passed, 1 pre-existing warning. Committed as `f6ad90bd33b6aa05b697fa35a18997e0c9e786c7` (parent `2222a8094360718fac00c75c4e4e61c9df143ed0`); this factual closure is carried by the docs-only commit that adds this entry.

**Explicitly NOT done.** _(HISTORICAL / SUPERSEDED by the SHARED-A5 screening-adequacy audit CLOSED entry at the top of this file, 2026-09-07: the six P2/P3/R1–R4 evaluations, the seven-row comparison, and the screening-adequacy conclusion are now done. Still not done / not authorized: any winner or promotion, full-development multi-epoch checkpoint selection, Proposal 4, random-control Wave 2, new W&B contact, and sealed-scope access.)_ At the time this plumbing entry was written: the six P2/P3/R1–R4 development-population evaluations had not been launched; there was no seven-row real scientific comparison, no screening-vs-full ranking-stability result, no screening-adequacy conclusion, no winner, no promotion, no full-population checkpoint-selection study, no Proposal 4 / random-control Wave 2 authorization, and no sealed / temporal-test / spatial-holdout / California access. No objective, search-space, fidelity, sampling-policy, or interpretation-rule change.

## `[SHARED-A5]` development-population Common-120 audit production execution — canonical 2,307-basin artifact materialized + verified; the P1 audit-path qualification canary is COMPLETE and passed every gate; the per-basin evaluator performance defect is repaired and committed (`34138c27`) and now qualified byte-identical on real P1 data (Slurm `46103139`); the seven-entry selection manifest is materialized on Moriah; P1 canary + evaluator-hardening qualification CLOSED; remaining six configs NOT run; no winner/promotion (2026-09-06) _(SUPERSEDED — see the SHARED-A5 screening-adequacy audit CLOSED entry above; the remaining six ran and the audit is scientifically closed on 2026-09-07)_

**[SUPERSEDED 2026-09-07 — this entry recorded the P1-only audit-path canary state; the full seven-configuration screening-adequacy audit is now CLOSED (see the top entry). Retained for the P1 canary + evaluator-hardening qualification detail, which stands unchanged.]** SHARED-A5 opens the real screening-400 vs full-2,307-basin development-population audit designed in SHARED-A3 and made implementation-ready in SHARED-A4. The `[SHARED-A4]` entry below is now **historical** for the "explicitly NOT done" list — the real artifact and the first real evaluation exist; its design/review content stands.

**Canonical Common-120 support artifact — materialized and verified.** `common120_devpop_audit_support_contract_v001.json`, file SHA-256 **`6868a1b2cb11454b538deda225369993b7a70bf06876ee3311d895e9712dc339`**, internal canonical checksum **`1100c736693f2db3dd15f34cfdd89da6c06f59320b9afd0d3a78cfc2427ed46b`**, built once via `common120_support_builder.build_common120_support_for_development_population` over the canonical development population (membership-ids SHA-256 **`397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f`**, 2,307 basins, role `development_train`); lead 6, target `qobs_mm_per_h_lead06`, 2024 validation window, seq-length floor 120, zero zero-support basins. Shared unchanged and checksum-pinned across all seven configurations.

**Seven-entry checkpoint-selection manifest — populated, frozen, and materialized on Moriah.** `.scratch_local/devpop_audit_a5/devpop_audit_selection_manifest_v001.json`, materialized byte-identically for the production audit at `/sci/labs/efratmorin/omripo/Flash-NH/runs/devpop_audit_common120_v001/devpop_audit_selection_manifest_v001.json`; file SHA-256 **`4ce75f1e7fb74becf765ab59e17ffdaea44f2dd5f71cf827468e87388b9ac1a0`**, internal order-independent `manifest_sha256` **`3b1a471164d6d85dd0071f45c069f9c5619ad89e3f4fafc269a8fb23ae19b9f9`**. Committed validator (`load_devpop_audit_selection_manifest`) passes: exactly seven entries — P1/P2/P3 (Bayesian {1,2,3}) + R1/R2/R3/R4 (random-control {1,2,3,4}) — no duplicate trial/config identities, each entry's frozen screening score + `screening_best_epoch` + `checkpoint_filename` + `checkpoint_sha256` present and grammar-cross-checked. The Moriah copy carries the same file SHA-256 and is shared and immutable across all seven configurations.

**P1 audit-path qualification canary — COMPLETE.** Configuration `sweep_v2_cfg_26daf2a8f293007dd60b` (Bayesian Proposal 1), screening-selected `best_epoch=1`, checkpoint `model_epoch001.pt` SHA-256 `71c920e2e8afa155c24f2083c226bd488fe1413709eddc502b09ea834f63a763`.
- **Two producer defects found and repaired (both committed before this patch).** (1) frozen PT dynamic inputs were initially omitted from the prepared audit run dir — fixed in `012ffd6` ("Preserve frozen PT inputs in devpop audit runs"); (2) a reused pilot setting `validate_n_random_basins=1000` silently truncated the intended full 2,307-basin evaluation — fixed in `4bce760` ("Evaluate full development population in devpop audit"). The corrected P1 NeuralHydrology full-development evaluation is Slurm job **46099909** (`COMPLETED`); its result object contains exactly the canonical 2,307 basins (set equality, membership SHA-256 match, 0 missing / 0 extra).
- **Canonical scoring — Slurm job 46101232 — passed all gates.** Gate 0 identity preflight, Gate 1 canonical expected-population spec, Gate 2 result-object membership, Gate 3 result-shape (2,307 basins, 2024 window), Gate 4 provenance receipt, Gate 5 canonical contract validation, Gate 6 `evaluate_devpop_common120_audit_row(require_canonical=True)`, Gate 7 paired comparison. Row: `canonical_completeness=true`, `canonical_population_verified=true`, `provenance_verified=true`, `n_basins_evaluated=2307`, `n_basins_excluded=0`, **full-development P1 median Common-120 raw-space NSE `0.36470379840322187`**.
- **Paired observation (one data point, not a conclusion).** Screening-400 P1 median `0.36621751839318467`; full-2,307 P1 median `0.36470379840322187`; signed delta (full − screening) **`-0.0015137199899628029`**. This is a technical audit-path qualification plus a single paired point; **P1 alone does not establish whether the screening-400 population is globally adequate** and does not touch the SHARED-A3 §7 prospectively-frozen interpretation rubric (top-3 membership change remains the escalation criterion).

**Evaluator performance defect — confirmed from code, repaired, and committed as `34138c27` ("Harden devpop audit evaluator").** `deserialize_contract_support` unconditionally re-ran `validate_devpop_audit_contract`, whose checksum step re-serializes (`json.dumps`) and SHA-256s the entire ~contract-sized payload; the SHARED-A2 evaluator calls it once per basin inside its per-basin loop, so the canonical 2,307-basin contract was fully re-serialized and hashed ~2,307 times — an O(N_basins × contract_size) pathology (**Gate 6 evaluator wall time 7,763.6 s ≈ 2.16 h** for P1). Repair (semantics-preserving, additive): a new **private, internal** fast accessor `_deserialize_contract_support_prevalidated(contract, basin_id)` in `devpop_common120_audit_contract.py` (underscore-prefixed, deliberately **not** in `__all__`, not a public unvalidated entry point) performs only the O(1) membership check + shared date-array decode and is used by `_basin_support_metrics` because `evaluate_devpop_common120_audit_row` already validates the immutable contract once at its boundary. That evaluator now builds exactly one local plain-dict snapshot (`validated_contract = dict(contract)`), validates that object, and reads every subsequent contract field — identity checks, target/lead/period, the per-basin support accessor, the completeness gate, the returned identity/checksum fields — from that same validated snapshot (it never validates one mapping and later consumes another). `deserialize_contract_support` stays the public, safe accessor with its scientific meaning unchanged (it now validates, then delegates to the private helper). The full contract validator is now invoked a small constant number of times per audit row (boundary + completeness gate), independent of basin count. No scientific/evaluator semantics change: schema, checksum, canonical population identity, Common-120 support identity, provenance, timestamp matching, completeness, finite-NSE, zero-exclusion, and sealed-scope protections are all unchanged and still enforced before any successful canonical row. Focused + adjacent regression tests added and green.

**Real-data equivalence qualification — COMPLETE and PASSED (CPU-only Slurm job `46103139`, `COMPLETED 0:0`, elapsed `00:11:53`; no GPU, no NH inference, P1 run dir untouched).** The optimized canonical evaluator at `34138c27` re-scored real P1 and reproduced the pre-hardening result exactly: **`nse_median == 0.36470379840322187`**, contract internal checksum `1100c736…`, membership-ids SHA-256 `397ab432…`, checkpoint SHA-256 `71c920e2…`, `canonical_completeness` / `canonical_population_verified` / `provenance_verified` all true, 2,307 evaluated, 0 excluded, `basins_excluded=[]`, zero non-finite sim at admitted support. Stronger: full canonical audit-row structural equality against the pre-hardening reference row (Slurm `46101232`) — differing paths `[]`, all 2,307 per-basin rows deep-equal, aggregate / provenance / completeness deep-equal, **28/28** explicit equivalence checks passed, and the new canonical row is **byte-identical** to the reference (SHA-256 `3166aba529ef780c0a3ce35aaed26ac54286dd04a0eb3ae18db2fb57c0190097`). Evaluator call time fell from **`7763.6 s` to `649.4 s` (~12×)** — engineering evidence only, not a scientific acceptance threshold. The evaluator optimization is therefore **qualified on real P1 data as scientifically equivalent**; the P1 audit-path canary and the evaluator-hardening qualification are **CLOSED**. Compact evidence: Moriah `/sci/labs/efratmorin/omripo/Flash-NH/evidence/devpop_audit_p1_equivalence_46103139/`, local `.scratch_local/devpop_audit_a5/evidence_devpop_audit_p1_equivalence_46103139/`.

**Explicitly NOT done / NOT decided.** _(HISTORICAL / SUPERSEDED by the SHARED-A5 screening-adequacy audit CLOSED entry at the top of this file, 2026-09-07: the remaining six evaluations, the seven-row aggregation, and the screening-adequacy conclusion are now complete. Still not done / not authorized: any winner or configuration promotion, full-population multi-epoch checkpoint selection, Proposal 4, random-control Wave 2, new W&B contact, and sealed-scope access.)_ At the time this entry was written the campaign was ready for the remaining six P2/P3/R1–R4 development-population evaluations, but those six had **not** been launched; there was no seven-row aggregation, no screening-vs-full ranking-stability result, no screening-adequacy conclusion, no winner, no configuration promotion, no full-population checkpoint-selection study, no Proposal 4 or random-control Wave 2 authorization, no sealed / temporal-test / spatial-holdout / California access, and no change to objective, search space, fidelity, sampling policy, or interpretation rules. The evaluator-hardening commit `34138c27` is on `master`; this factual closure is recorded by the docs-only commit that carries this update.

## `[SHARED-A4]` closes the LOCAL/SYNTHETIC development-population Common-120 audit orchestration implementation (seven-entry selection-manifest contract + audit evaluation-run producer + vertical producer→A2 path); independently reviewed PASS; NO real checkpoints, NO real artifact, NO execution (2026-09-05)

**[CLOSED — LOCAL/SYNTHETIC IMPLEMENTATION READINESS ONLY; NOT THE SCIENTIFIC AUDIT; NO REMOTE/W&B/SLURM/NH/SEALED ACCESS]** This closes SHARED-A4 *implementation readiness* for the seven-configuration screening-400 vs full-2,307-basin development-population audit. It does **not** open, run, or conclude the scientific audit itself — that remains SHARED-A5+ gated work requiring separate authorization.

**Implemented — four new files, local/synthetic tests only** (`src/baseline/devpop_audit_selection_manifest.py`, `src/baseline/devpop_audit_eval_run_producer.py`, `tests/test_devpop_audit_selection_manifest.py`, `tests/test_devpop_audit_eval_run_producer.py`):
- One **atomic seven-entry checkpoint-selection manifest contract** — Bayesian proposals 1–3 + frozen random-control Wave-1 rows 0–3 (`proposal_order` 1–4); composition is exact and fail-closed.
- Manifest identity is **hash-pinned** (`manifest_sha256`, order-independent over the seven entries). Recorded `screening_best_epoch` is carried through, **never recomputed**.
- **Fail-closed checkpoint identity**: `checkpoint_filename` must equal the existing `weight_stem(screening_best_epoch) + ".pt"` convention (reused, not duplicated); filename, SHA-256, and source bytes are all verified before any copy/rename.
- **Audit-specific evaluation-run producer** consumes the *validated full seven-entry manifest plus an entry selector*, proves selected-entry membership, preserves the exact `selection_manifest_sha256` into its persisted run manifest, prepares the full-development validation configuration via existing lower-level machinery (freshly re-derived development population), and verifies canonical population, target, lead 6, the 2024 validation window, screening configuration identity against the loaded fixed-support contract, checkpoint identity, and copied scaler/checkpoint provenance.
- **One vertical local/synthetic path demonstrated end to end**: validated seven-entry manifest → selected member → producer → persisted manifest/checkpoint/config provenance → A2 provenance receipt → existing unmodified A2 evaluator → one canonical synthetic audit row.

**Independent review.** First Codex review found two material provenance defects: (1) the producer was not tied to the exact atomic seven-entry manifest (it accepted an arbitrary standalone entry); (2) `screening_best_epoch` was not bound to the source checkpoint filename/epoch. Both were repaired at a minimal, additive level. Focused Codex re-review returned **PASS** — exact seven-entry manifest binding closed, epoch/checkpoint mismatch closed, vertical producer→A2 contract closed, no new material defect.

**Test evidence (not rerun for this docs closure).** 22 SHARED-A4 tests passed; 206 relevant regression tests passed.

**Explicitly NOT done — SHARED-A5+ gated, separate authorization required.** No recovery of the seven real training-run/checkpoint locations; no real checkpoint hashes computed or frozen; no real populated seven-entry selection manifest; no canonical real 2,307-basin Common-120 support artifact materialized; no Moriah/h2o/W&B/Slurm contact; no NeuralHydrology execution; no canary; none of the seven real development-population evaluations; no real audit-row aggregation; no scientific comparison result; no winner selection or configuration promotion; no sealed-scope access; no Proposal 4 / random-control Wave 2 authorization; no change to objective, search space, fidelity, sampling policy, or interpretation rules.

> **HISTORICAL / SUPERSEDED (see the SHARED-A5 entry at the top).** The "Explicitly NOT done" list above was accurate at the 2026-09-05 A4 closure. As of the 2026-09-06 SHARED-A5 entry it is stale: the canonical 2,307-basin Common-120 support artifact **is** materialized and verified, the seven-entry selection manifest **is** populated and validator-passing, and the P1 audit-path qualification canary **has** run end to end on real NeuralHydrology output (one real development-population evaluation). Still genuinely not done: the remaining six evaluations, the seven-row aggregation, any screening-vs-full conclusion, any winner/promotion, Proposal 4 / Wave 2, and any sealed-scope access. The A4 design and review content below remains valid.

## `[SHARED-A3]` closes the development-population Common-120 audit scientific-entry and producer-contract design freeze; still no execution, checkpoint population, or real artifact (2026-09-05)

**[CLOSED — DOCUMENTATION-ONLY DESIGN FREEZE; NO PRODUCTION AUDIT, NO CHECKPOINT-HASH POPULATION, NO REMOTE/W&B/SEALED ACCESS]** Full detail is frozen in `docs/stage1_devpop_common120_audit_contract_v001.md`; only a concise summary is kept here.

**Frozen.** The seven-configuration audit isolates population transfer only (screening-selected `best_epoch` held fixed per configuration; only the evaluation population changes from screening-400 to the canonical 2,307-basin development population) — it does not select a winner, determine what full-population validation itself would pick, or promote anything. Screening-selected `best_epoch` is explicitly **not** automatically authoritative for eventual promotion, which requires its own future full-population checkpoint-selection study. A single seven-entry, hash-pinned checkpoint-selection manifest design is frozen (fields + authority only — not populated with real checkpoint paths/hashes here). The canonical Common-120 support builder (`common120_support_builder.build_common120_support_for_development_population`) is confirmed as the sole authoritative entry point, built once and shared unchanged across all seven configurations. The producer -> A2-consumer vertical path is frozen; neither `pilot_full_validation.build_pilot_full_validation_bundle` nor `nh_seed_evaluation.prepare_development_population_eval_run_dir` is frozen as the reused producer as-is (wrong scope/marker semantics) — SHARED-A4 must build an additive, explicitly cross-checked producer atop lower-level shared primitives. A thin seven-row aggregation contract is frozen. A pre-result interpretation rubric is frozen **prospectively** (evidence dimensions, escalation tiers keyed on top-3 membership stability) with no post-hoc NSE-delta threshold. Failure/restart/overwrite fail-closed principles are frozen. The milestone boundary is corrected: **SHARED-A4** is local/synthetic implementation only (no Moriah/W&B/Slurm, no real checkpoint hashes, no real artifact, no real NH run); **SHARED-A5** is the separately-gated future milestone for real evidence recovery, artifact materialization, and production execution.

**Not done (at the A3 design-freeze; see the SHARED-A4 closure above for current local/synthetic implementation status).** No checkpoint paths/hashes populated; no Common-120 2,307-basin artifact materialized; no NH run; no remote/W&B contact; no promotion; no Proposal 4 / Wave 2 authorization.

## `[SHARED-A1]` + `[SHARED-A2]` close the LOCAL reusable development-population Common-120 audit foundation; production orchestration, checkpoint-selection, the real seven-configuration 2,307-basin audit, and scientific acceptance criteria remain future gated work (2026-09-03)

**[CLOSED — LOCAL REUSABLE FOUNDATION ONLY; NO PRODUCTION AUDIT, NO CHECKPOINT SELECTION, NO REMOTE/W&B/SEALED ACCESS]** The screening-400 vs full-population development-validation audit (the next gate, below) no longer has a wholly undefined implementation. Two local increments now establish its reusable foundation.

- **`[SHARED-A1]` — committed at HEAD `ffc798b` ("Add development-population Common-120 audit contract").** The canonical development-population Common-120 audit contract and its strict, fail-closed completeness boundary: an explicit `ExpectedPopulationSpec`, the diagnostic `common120_raw_space_nse_devpop_audit_v001` contract, frozen per-basin admitted-timestamp support, and a completeness gate that forbids any excluded basin (`src/baseline/devpop_common120_audit_contract.py`, `src/baseline/common120_support_builder.py`, `fixed_support_contract_v2.py`; contract tests).

- **`[SHARED-A2]` — this closure.** The one-configuration audit consumer/evaluator seam (`src/baseline/devpop_common120_audit_evaluator.py` + `tests/test_devpop_common120_audit_evaluator.py`): explicit caller-supplied trial/checkpoint identity → an authoritative producer→consumer provenance receipt binding trial id, configuration id, period, checkpoint epoch, checkpoint filename/hash, and canonical period-results relative path/hash → fail-closed verification of the actual checkpoint and result-artifact **bytes** → consumption of the already-produced NH period-results → exact Common-120 support alignment (no silent realignment or truncation) → the qualified raw-space path (`derive_basin_area_km2_from_netcdf`, `evaluate_basin_raw_space`, `aggregate_raw_space_metrics`) reused verbatim → the A1 completeness gate → one fixture-or-canonical-labelled audit row. A single synthetic vertical test drives the whole boundary through the real qualified raw-space helpers (not monkeypatched) and preserves fixture-vs-canonical label separation; canonical completeness is recognised only by routing through A1's gate, with no forgeable row-level "assert canonical" helper.

**Review.** Independent review of A2 found two material interface defects — a result↔checkpoint/trial provenance gap and a forgeable canonical-row assertion. One consolidated correction resolved both; targeted re-review found no new material regressions and closed the Interface / Consumer Contract Gate. Focused A2 tests: 18 passed; A1 contract tests unchanged and passing.

**Still future gated work (not decided, not executed here).** Checkpoint-selection policy (which checkpoint(s) to audit); production evaluation/inference orchestration; real producer provenance-receipt emission during that evaluation; compute/remote plan and any Moriah/Slurm/W&B execution; the actual seven-configuration 2,307-basin development-validation audit; and the scientific acceptance / ranking-stability interpretation criteria. Each requires a separate inspected planning milestone.

**Preserved.** Seven valid, materially varied v2 configurations (three Bayesian + four random-control) still stand. The screening-400 ranking remains provisional and descriptive. No winner, no promotion, no causal hyperparameter inference. Proposal 4 and random-control Wave 2 remain unlaunched and separately gated behind this audit.

## V2 Proposal 3 adjudicated VALID (Bayesian observation 3); random-control Wave 1 (frozen rows 0–3) independently adjudicated VALID; seven valid materially-varied v2 configurations now exist; screening-400 vs full-population development-validation audit is the next gate; Proposal 4 and random Wave 2 remain unlaunched and separately gated (2026-09-02)

**[CLOSED — DOCUMENTATION-ONLY; NO WINNER, NO PROMOTION, NO CAUSAL HYPERPARAMETER INFERENCE]** Two v2 Stage-1 validation-optimization executions that ran concurrently at exact commit `b4fe5eda96f15276354fa4de882c1291c93710a7` have completed and been independently adjudicated by read-only scientific + operational completion review: the third sequential Bayesian proposal from controller `wta85z3b`, and the first four-job wave of the frozen IID random-control arm. Each result is a valid observation, not a selected, promoted, or winning configuration; the frozen search domain, fidelity, objective (`flashnh/common120_raw_space_nse_v001`, maximize), sampling design, and scientific policy are unchanged.

**Proposal 3 — VALID, v2 Bayesian observation 3.** Controller `omri-porat1-huji/flashnh-stage1/wta85z3b`; W&B run `voo2a4i1` (state `finished`, `flashnh/valid=true`); Slurm job `46017631` (`catfish`/`catfish-02`, one NVIDIA L4, `COMPLETED 0:0`, runtime `02:52:51`). `search_arm=bayesian`, `proposal_order=3`, `execution_generation=1`, `configuration_id=sweep_v2_cfg_00be6b4182e764f24f15`, `trial_id=…__bayesian__proposal003__sweep_v2_cfg_00be6b4182e764f24f15__mf12x50000__seedA967139__attempt001`; Seed A `model_seed=967139`; fidelity `mf12x50000`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`. Launch-manifest SHA-256 `7b96c3636a13b1c76a3c9c33ba49d2c2dd3648eccedb7017efeb2e239d8d95c8`; generated NH config SHA-256 `ef134d8b2dd9cd4b37e1caecabcd150554d45b78776ab410fafb94c4ba336d72`; fixed-support contract SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening basin-ids SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (policy `stage1_provisional_operational_screening_subset_v001`, 400 basins). `execution_provenance.json`: `provenance_stage=execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`, `retry_history=[]`, `retry_of_trial_id=null`. `review_records.json`: `trial_summary.workflow_status=pass`, `failure_category=null`.

**Proposal 3 — six proposed axes (ONE Bayesian observation, not selected/promoted).** `learning_rate=0.00049221944330504037`, `hidden_size=256`, `embedding_dropout=0.32902259001994533`, `output_dropout=0.37382255853365531`, `batch_size=256`, `seq_length=60` (raw controller axes ≡ normalized ≡ W&B run config; `seq_length=60` on the `q_uniform(48,120,12)` grid). These values are optimizer input/telemetry only.

**Proposal 3 — coverage and outcome.** Exactly 12 model checkpoints + 12 optimizer states (epochs 1–12); the direct-count evidence supplement confirms exactly **50,000 actual optimizer updates every epoch** (cumulative 50,000 → 600,000, read from per-parameter `state['step']` in each `optimizer_state_epochNNN.pt` via `pilot_orchestration.actual_optimizer_updates_by_epoch`); screening PASS for epochs 1–12 with **exactly the same frozen 400 screening basins each epoch** (per-epoch `validation_results.p` sorted-id SHA-256 `3d7203b134987de9ab9d2571b22808252a82e82edc2579169a575ada0b97d0ab` = frozen `validation_basins.txt`, identical across all 12 epochs, no duplicate/missing/extra); fixed-support Common-120 and natural-support raw-space evaluations complete and finite for epochs 1–12; `blocked=false`, `stopped=false`, `stop_reason=null`, `final_status=monolithic_training_and_screening_complete`. **Objective `0.37530856722966427` at epoch 9** (`best_epoch=9`); **epoch-12 fixed-support score `0.36099580201812653`**; **best-minus-final `0.014312765211537737`**; `best_score_10 = best_score_12 = 0.37530856722966427`; `late_gain_10_to_12=0.0`; `late_best=false`; runtime 10,264.16 s. Maximum absolute fixed-support / natural-support epoch-wise divergence ≈ `0.005318` at epoch 4. W&B publishes one finite objective-history row; `run.summary`, `run.history()`, `execution_provenance.objective_score`, and the review record agree within ordinary float representation. `publication_state="not_published"` / `valid_result_order=null` is the downstream human-review ledger state, not a defect or a W&B publication failure. No retry; no sealed access; Proposal 4 not requested or launched.

**Controller now holds exactly three valid completed Bayesian observations** (observations, not selected or promoted configurations; no causal hyperparameter effect is inferred from three adaptive observations): Proposal 1 `0.36621751839318467` at epoch 1; Proposal 2 `0.4388098707961096` at epoch 9; Proposal 3 `0.37530856722966427` at epoch 9.

**Random-control Wave 1 — frozen rows 0–3, all four independently VALID.** Frozen manifest `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json` (byte SHA-256 `59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`), frozen **after Bayesian observation 1** — scientifically independent of Proposal 1 but **not** a fully pre-outcome-frozen prospective control. Wave 1 = frozen rows 0–3. All four trials ran from `b4fe5eda…` with `search_arm=random_control`, `execution_generation=1`, Seed A `967139`, fidelity `mf12x50000`, `wandb_sweep_id=None` (zero W&B contact), `sealed_scope=false`; each completed 12 epochs, performed exactly 50,000 actual optimizer updates per epoch, evaluated exactly the frozen 400 screening basins per epoch, completed 12/12 screening evaluations, had no retry, and is **independently adjudicated VALID** (no row's classification depended on another row's outcome). Deployed output root `…/data/stage1_phase_b_sweep_v2_six_axis_random_control_v001/wave1_20260901T154518Z`.

| Row | proposal_order | Slurm job | elapsed | config suffix | lr | hidden | emb_do | out_do | batch | seq | best (epoch) | epoch-12 | best−final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 46018446 | 02:25:28 | a476ab2b0f9fb7b42863 | 0.00038637832918302144 | 256 | 0.16324049036760591 | 0.32315075660579679 | 256 | 60 | 0.36989789510584137 (10) | 0.36001047867320574 | 0.009887416432635632 |
| 1 | 2 | 46018447 | 02:22:54 | 5f9f8c5442fb1200d68e | 0.00013016182151779704 | 64 | 0.19310104981894816 | 0.31371031433387786 | 512 | 108 | 0.43276757946464195 (6) | 0.4003737377555962 | 0.032393841709045745 |
| 2 | 3 | 46018448 | 02:16:35 | 54476936ed984e3a4d64 | 0.00027138903592439174 | 64 | 0.27494538782218808 | 0.19665000313541278 | 512 | 60 | 0.3717623575075273 (5) | 0.35945905704764963 | 0.012303300459877653 |
| 3 | 4 | 46018449 | 02:14:49 | 54d75cc3479d174bfa7e | 0.00025723895769944868 | 128 | 0.21073170668108956 | 0.29293576343030359 | 128 | 108 | 0.42770033214795594 (5) | 0.4217216973619983 | 0.005978634785957615 |

All four Slurm states `COMPLETED 0:0`; all `late_gain_10_to_12=0.0`, `late_best=false`. Maximum fixed/natural-support divergence per row ≈ 0.00633 (row 0, epoch 4), 0.00286 (row 1, epoch 11), 0.01348 (row 2, epoch 3), 0.00307 (row 3, epoch 5) — small in absolute NSE terms, with no defect pattern. Descriptive best-score ordering within Wave 1: row 1 > row 3 > row 2 > row 0 (descriptive only — not a selection).

**Shared scientific status (bounded observations, not decisions).** There are now **seven valid, materially varied v2 configurations**: three sequential Bayesian observations + four frozen IID random-control observations. Their seven best Common-120 objectives span ≈ **0.3662 to 0.4388**. Provisional descriptive best-score order across all seven, restricted to the 400-basin screening subset: Bayesian Proposal 2 `0.4388098707961096` > random row 1 `0.43276757946464195` > random row 3 `0.42770033214795594` > Bayesian Proposal 3 `0.37530856722966427` > random row 2 `0.3717623575075273` > random row 0 `0.36989789510584137` > Bayesian Proposal 1 `0.36621751839318467`. The four random draws vary materially across learning rate, hidden size, batch size, dropout, and sequence length. These results do **not** justify a winner declaration, model promotion, a causal hyperparameter-effect claim, or any change to the search space, objective, fidelity, or sampling design.

**Next gate.** The approved roadmap's trigger for comparing screening-400 conclusions with the full development-validation population was approximately **3–5 materially different valid configurations**. The campaign reached seven valid configurations because Proposal 3 and Wave 1 executed concurrently — a **bounded operational overshoot, not a policy failure**. The **screening-400 vs full-population development-validation audit is now due and should occur before authorizing further Proposal-4 or Wave-2 execution.** That audit's implementation, checkpoint-selection rule, compute plan, and acceptance threshold are deliberately **not** predefined here; they require a new inspected planning milestone. **Proposal 4 and random Wave 2 remain unlaunched and separately gated.**

**Evidence (untracked per `docs/repo_policy.md`; local + Moriah).** Proposal 3: `.scratch_local/v2_proposal3_completion_b4fe5ed_46017631_20260901T201745Z/` (22-file bundle, `SHA256SUMS.txt` verified 22/22 OK) with immutable sibling `supplement_direct_counts_20260901T204205Z/` (`SUPPLEMENT_SHA256SUMS.txt` verified OK; the original `SHA256SUMS.txt` was not modified). Wave 1: `.scratch_local/v2_random_control_wave1_completion_b4fe5ed_20260901T203307Z/` (`CHECKSUMS.txt` verified 12/12 byte-identical against the Moriah copies; per-row `execution_provenance.json` / `review_records.json` / `generation_manifest.json` + `cross_row_summary.md`). Full per-epoch trajectories live in those bundles and are not duplicated here. See `docs/decision_log.md`'s 2026-09-02 entry (top).

## V2 production Proposal 2 executed and adjudicated VALID; countable as v2 Bayesian observation 2/N; a separate execution step from Proposal 1; not a winner, promotion, or Stage-1 optimum; Proposal 3 remains unlaunched and separately gated (2026-09-01)

**[CLOSED — TWO VALID v2 PRODUCTION TRIALS; NO PROMOTION; NO HYPERPARAMETER-EFFECT INFERENCE]** The second real proposal from the accepted v2 production controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) ran to completion at exact commit `0090e94606383209ec9cb58e5dec6295e9bc5179` and is adjudicated **VALID** by a read-only scientific + operational completion review. It counts as **v2 Bayesian observation 2**. No configuration is selected, promoted, or called a winner; the frozen search domain, fidelity, objective, and scientific policy are unchanged.

**Identities.** `proposal_order=2`, `execution_generation=1`, `search_arm=bayesian`; campaign `stage1_phase_b_sweep_v2_six_axis_common120_v001`; domain `six_axis_q12_48_120_v001`; objective `common120_raw_space_nse_v001` (`flashnh/common120_raw_space_nse_v001`, maximize). `configuration_id=sweep_v2_cfg_dd9f7b847381f637439d`; `proposal_id=…__bayesian__proposal002`; `trial_id=…__proposal002__sweep_v2_cfg_dd9f7b847381f637439d__mf12x50000__seedA967139__attempt001`. Slurm job `46013192` (`catfish`/`catfish-04`, `COMPLETED 0:0`, `02:37:07`, `gres/gpu=1` one NVIDIA L4, 8 CPU / 128 GB, MaxRSS.batch `83,463,732K` ≈ 79.6 GiB, TotalCPU `02:36:43`); `squeue` shows the job absent; only two v2 production agent jobs have ever existed (`46009495` Proposal 1, `46013192` Proposal 2) — no retry, no duplicate, no replacement. W&B run `y4przhjs` (`swept-sweep-2`), terminal state `finished`; controller run count exactly **2** (`txd8mer9` finished, `y4przhjs` finished). Launch-manifest canonical SHA-256 `f48d5ef57d9c0eb3188a77354f9c79c512b8068ba3ba306c6fe200751b064397`; generated NH config SHA-256 `775e1ee67eb4bd352716bb361cc99414cf7d8f408c45c0acd5e41f968c7ffd2d`; fixed-support contract `common120_raw_space_nse_v001` SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening basin-ids SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (policy `stage1_provisional_operational_screening_subset_v001`, 400 basins); development-split SHA-256 `397ab432564c18c3abc5158a47ada2b28840bbf6f0c213d2475444fded33858f` (identity pin only). Seed A `model_seed=967139`; fidelity `mf12x50000` (frozen 12 epochs × 50,000 updates); `target_epoch=12`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`.

**Six proposed axes — ONE BAYESIAN OBSERVATION, NOT selected or promoted hyperparameters.** `learning_rate=0.0007223610500908302`, `hidden_size=128`, `embedding_dropout=0.27237327958287133`, `output_dropout=0.3494365141157241`, `batch_size=128`, `seq_length=120`. Raw controller axes ≡ normalized controller axes ≡ W&B run config; `seq_length=120` lies on the `q_uniform(min=48, max=120, q=12)` grid (upper endpoint). These values are optimizer input/telemetry only.

**Execution coverage (complete, frozen fidelity).** Exactly 12 model checkpoints `model_epoch001..012.pt` and 12 `optimizer_state_epoch001..012.pt`; actual optimizer updates exactly **50,000 per epoch** for all 12 epochs (cumulative 600,000; tfevents `train/loss` 12,000 points, last global step 600,000), every epoch cap-compliant; screening PASS for epochs 1–12 with **400/400** basins each (12 identical-size `validation_results.p`; `validation_basins.txt` = 400 lines; `require_full_screening_population` enforced by `fixed_support_contract_v2`); fixed-support Common-120 and natural-support raw-space evaluations complete and finite for epochs 1–12. `blocked=false`, `stopped=false`, `stop_reason=null`, `final_status=monolithic_training_and_screening_complete`, performance early stopping disabled; all 12 `epoch_trajectory` rows `evaluation_status=PASS`. No truncation.

**Authoritative outcome.** `execution_provenance.json`: `provenance_stage=VALID`, `execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`. `review_records.json`: `trial_summary.workflow_status=pass`, `failure_category=null`. **Objective `0.4388098707961096` at epoch 9** (`best_epoch=9`). **Epoch-12 fixed-support score `0.3983907128864448`.** **best-minus-final `0.04041915790966483`**; `best_score_10 = best_score_12 = 0.4388098707961096`; `late_gain_10_to_12=0.0`; `late_best=false`. Runtime 9,234.52 s (~2.57 h).

**Fixed-support / natural-support trajectory equality.** The 12-epoch fixed-support and natural-support median-NSE trajectories are **identical at every epoch** (maximum epoch-wise divergence **0.0**). This is expected, not a defect: `seq_length=120` exactly equals the frozen Common-120 120-hour common-support lookback floor, so each screening basin's naturally-available prediction window coincides with its frozen per-basin support window and the per-basin NSE — hence the medians — match. (Contrast Proposal 1 at `seq_length=60` below the floor, where natural support spans extra earlier timesteps and the two trajectories differ by ≈ 0.0047 at most.)

**W&B objective-publication equality.** The published metric `flashnh/common120_raw_space_nse_v001 = 0.4388098707961096` is **exactly equal** across `run.summary`, `run.history()`, `execution_provenance.objective_score`, and the review record `trial_summary.objective_score` — no float-repr difference (unlike Proposal 1). `flashnh/valid=true`; `flashnh/trial_id` matches the attempt trial_id; `scan_history` is 1 row (objective + W&B internals only; no placeholder/rehearsal metric).

**Descriptive Proposal-1 comparison (two observations only — no winner, no hyperparameter-effect inference).** Proposal 1 best objective `0.36621751839318467` at epoch 1; Proposal 2 best objective `0.4388098707961096` at epoch 9; difference **≈ +0.0725923524** in favour of Proposal 2 (epoch-12 difference ≈ +0.0512528762). Proposal 2 is materially higher on the optimizer objective and its trajectory improves over training (peak at epoch 9) whereas Proposal 1 never exceeds its epoch-1 value. With only two observations, no causal hyperparameter effect is inferred, no winner is declared, and the search domain / fidelity / objective are not touched.

**Boundary.** Development validation 2024 only; no temporal-test / spatial-holdout / California / sealed-set access (`sealed_scope=false`; only the 12 validation-period `validation_results.p` exist); `retry_history=[]`, `retry_of_trial_id=null`; exactly one `wandb agent` job and one launched command; no second run; no Proposal 3; no promotion/winner decision; no change to domain, fidelity, objective, or scientific policy. Counters: manifests inspected 1 · agents submitted by this review 0 · W&B runs for Proposal 2 = 1 · W&B proposals total 2 · retries 0 · Proposal 3 = 0 · sealed-scope accesses 0 · W&B mutations 0.

**Completion evidence.** `.scratch_local/v2_proposal2_completion_0090e94_46013192_20260901T140200Z/` (37 files incl. consolidated `SHA256SUMS.txt`; `adjudication_summary.{json,md}`, `proposal1_vs_proposal2.md`, `trajectory_table.txt`, `BOUNDARY_AND_COUNTERS.txt`, `attempt_execution_provenance.json`, `attempt_review_records.json`, `attempt_generation_manifest.json`, `optimizer_update_counts.json`, checkpoint/optimizer/eval inventories, `wandb_readonly.json`, `slurm_sacct.txt`, NH `output.log`/`config.yml`, agent log head/tail/keylines). Local checksum verification **36/36 OK, 0 failures**. Read-only Moriah collection scratch remains under `$HOME/tmp/` (home, not repo). Untracked per `docs/repo_policy.md`.

**Limitation (non-blocking, identical to Proposal 1).** `gpu_hours`, `operations.slurm_job_id`, and `operations.slurm_state` are `null` in `review_records.json` (post-run Slurm-accounting enrichment not attached). Job identity is independently fixed by `sacct` and the agent `.err`/`.out` logs (~2.62 L4-GPU-h from Slurm elapsed).

**Related status.** The v2 six-axis IID random-control readiness milestone remains committed and pushed at `45b7a830a0c2d6122d8879d231d57a716297ffc9` ("Add v2 six-axis random-control readiness"); **random Wave 1 remains unlaunched and separately gated**. Proposal 3 (the next sequential Bayesian proposal) **remains unlaunched and separately gated** — under the approved roadmap it requires separate explicit user authorization; the controller is healthy with exactly 2 completed valid observations. See `docs/decision_log.md`'s 2026-09-01 Proposal-2 entry (top).

## v2 six-axis IID random-control manifest FROZEN (after Bayesian observation 1) + offline readiness implemented; campaign roadmap approved as policy; no execution authorized (2026-09-01)

**[AUDIT → AUTHORIZED FREEZE → OFFLINE READINESS; NOT COMMITTED, NOT EXECUTED]** A read-only audit at commit `0090e94606383209ec9cb58e5dec6295e9bc5179` (`master` = `origin/master`) first established that the repository held **only** the historical Sweep-v1 five-axis random-control contract and no compatible v2 six-axis manifest. The user then authorized exactly one v2 six-axis IID random-control manifest and the lean offline execution-readiness path for it. All new/edited files are uncommitted; no W&B contact, no Slurm submission, no training.

**Frozen manifest.** `config/stage1_phase_b_sweep_v2_six_axis_random_control_v001_random_control_manifest.json` — 12 rows, `proposal_order` 1..12, byte SHA-256 **`59be6726b60863aeed1c25e86782bd7a5e1623434ce23c956e66eb54c527c095`** (sidecar `.sha256`; pinned as `RANDOM_CONTROL_MANIFEST_SHA256_V2`). Drawn once from `random.Random(158987734)` over the exact `SEARCH_DOMAIN_V2` priors, per-row draw order `_AXES_V2` = (`learning_rate`, `hidden_size`, `embedding_dropout`, `output_dropout`, `batch_size`, `seq_length`); `seq_length` uses the committed `q_uniform(48,120,12)` wire semantics `int(round(U(48,120)/12)*12)` — not a categorical prior. One-shot realization: no filtering/stratification/balancing/Sobol/LHS/dedup/coverage optimization. Realized rows are all-distinct (12 distinct `configuration_id`s); `seq_length` distribution `{48:1, 60:4, 84:1, 96:3, 108:2, 120:1}`. Identity: `campaign_id="stage1_phase_b_sweep_v2_six_axis_common120_v001"`, `domain_version="six_axis_q12_48_120_v001"`, `objective_id="common120_raw_space_nse_v001"`, `fidelity_id="mf12x50000"` (Seed A `967139`, 12 epochs, `max_updates_per_epoch=50000`, `save_weights_every=1`), `support_contract_sha256="cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef"`.

**Seed derivation (recorded).** Namespace `stage1_phase_b_sweep_v2_six_axis_random_control_v001` → SHA-256 `0979f5d60aa60db35d6f0b5c248bfdf73ac24b734b1b5fcb9753db8517299ea2` → first 8 hex `0979f5d6` → integer **`158987734`**. Verified ≠ Seed A (`967139`) and ≠ v1 manifest seed (`20260822`); collision would be a hard stop with no fallback.

**Label — frozen after Bayesian observation 1.** Scientifically independent of Proposal 1 (its config/trajectory/objective play no part in generation) but **not** a fully pre-outcome-frozen prospective control, because Bayesian observation 1 was already recorded when it was authorized. Documented honestly as such in the manifest payload (`frozen_after_bayesian_observation: 1`, `prospective_pre_outcome_frozen: false`).

**Offline implementation (uncommitted).** New: `src/baseline/sweep_v2_six_axis_random_control.py` (static contract/generator/validator — no launcher/NH/W&B; never contacts `wta85z3b`); `scripts/prepare_phase_b_sweep_v2_six_axis_random_control_manifest.py` (offline write/verify/audit); `scripts/run_sweep_v2_six_axis_random_control_trial.py` + `scripts/run_sweep_v2_six_axis_random_control_moriah.sbatch` (one Slurm allocation = one committed row; W&B-free; runtime provenance pinned via the shared `sweep_v1_runtime_contract.verify_commit_and_interpreter` — canonical Moriah workdir/interpreter, explicit full-40-hex expected commit, exact HEAD match, tracked-tree-clean refusal that preserves untracked artifacts — before any execution; explicit retry lineage via `sweep_v2_six_axis_retry.derive_exact_retry_identity_v2`; identical prepare→write→execute→interpret spine as the Bayesian bridge); `tests/test_sweep_v2_six_axis_random_control.py` (13 generator/identity tests) + `tests/test_sweep_v2_six_axis_random_control_consumer.py` (25 focused tests: vertical frozen-row → prepare → persist → synthetic execution seam → interpreted result, adapter refusals, Bayesian-front-door isolation, retry-lineage resolution, and static runner/launcher contract). Additive edits: `SEARCH_ARMS_V2` → `{"bayesian","random_control"}` (Bayesian front door still pinned via `expected_arm="bayesian"`; W&B sweep config untouched); `prepare_random_control_proposal_v2` in `sweep_v2_six_axis_production_adapter.py`; `run_prepared_trial_in_production_v2` in `sweep_v2_six_axis_execution.py`; stale "v2 has no random_control arm" comments corrected in `sweep_v2_six_axis_review_analysis.py` + test. Full offline `prepare` still needs the external ~130 MB fixed-support contract + package root + splits, so it completes only at Moriah launch time. Intended execution shape: **three waves of four concurrent independent jobs** (row indices 0–3, 4–7, 8–11), each writing to `output_root/<trial_id>`. Infrastructure retries retain `configuration_id`/`proposal_id`, advancing only the attempt suffix (`execution_generation`).

**Reusable components adapted:** `sweep_v1_campaign` generator/manifest pattern; `sweep_v2_six_axis_campaign` identity/normalization; `sweep_v2_six_axis_execution` execution spine + provenance + Slurm accounting; `sweep_v2_six_axis_retry` recovery identity; `sweep_v1_execution._derive_validity` (via the v2 module); `fixed_support_contract_v2` + Common-120 contract; `sweep_v2_six_axis_objective_recovery`; non-W&B launch template `run_sweep_v1_random_control_trial.py` + `run_sweep_v1_random_control_moriah.sbatch`.

**Approved campaign operating roadmap (policy — does not authorize execution).** (1) random-control arm = 12 independent IID trials; (2) intended execution = three waves of four concurrent independent jobs (four-way random concurrency allowed); (3) Bayesian optimization stays sequential — each valid result reaches `wta85z3b` before the next proposal; (4) close human review through ~Proposal 4, no routine approval before every later ordinary Bayesian trial; (5) bounded sequential Bayesian execution after initial stability; (6) formal Bayesian scientific reviews near 12 and 24 valid observations, proposal issuance pauses near those boundaries with bounded overshoot only; (7) Common-120 (`flashnh/common120_raw_space_nse_v001`) is the sole optimizer objective, secondary metrics stay diagnostic; (8) compare screening-400 vs full-population development-validation conclusions after ~3–5 materially different valid configurations before freezing screening-400 for final selection.

**Status separation.** Approved operating policy = the 8 points above. Frozen scientific manifest = DONE (seed `158987734`, SHA-256 `59be6726…`). Offline implementation readiness = DONE (generator/validator/runner/sbatch; the production consumer and the Moriah launcher contract are focused-tested — 38 focused tests across the two random-control test files; Moriah-time `prepare` still needs external artifacts). Live execution authorization = NOT granted (random arm; Bayesian beyond Proposal 2 — which has since run to completion and been adjudicated VALID as Bayesian observation 2, not a winner or promotion; Proposal 3 remains not launched and separately gated). No commit/push. See `docs/decision_log.md` 2026-09-01 top entry.

## V2 production Proposal 1 executed and adjudicated VALID; countable as v2 Bayesian observation 1/N; proposed axes are one observation, not a selected or promoted configuration; Proposal 2 is a separate execution step (2026-09-01)

**[CLOSED — ONE VALID v2 PRODUCTION TRIAL; NOT A WINNER; NO PROMOTION]** The first real proposal from the accepted v2 production controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) ran to completion at exact commit `6eb301e8206f8c4b6d76a33be5ed888966ef5afd` and is adjudicated **VALID** by a read-only scientific + operational completion review. It counts as **v2 Bayesian observation 1**. No configuration is selected, promoted, or called a winner.

**Identities.** `proposal_order=1`, `execution_generation=1`, `search_arm=bayesian`; campaign `stage1_phase_b_sweep_v2_six_axis_common120_v001`; domain `six_axis_q12_48_120_v001`; canonicalization `sweep_v2_six_axis_canonical_json_v001`; objective `common120_raw_space_nse_v001` (`flashnh/common120_raw_space_nse_v001`, maximize). `configuration_id=sweep_v2_cfg_26daf2a8f293007dd60b`; `proposal_id=stage1_phase_b_sweep_v2_six_axis_common120_v001__bayesian__proposal001`; `trial_id=…__proposal001__sweep_v2_cfg_26daf2a8f293007dd60b__mf12x50000__seedA967139__attempt001`. Slurm job `46009495` (`catfish`/`catfish-03`, `COMPLETED 0:0`, `03:32:42`, `gres/gpu=1` one NVIDIA L4, 8 CPU / 128 GB, MaxRSS.batch `91,478,352K` ≈ 87.2 GiB, TotalCPU `05:09:17`). W&B run `txd8mer9` (`revived-sweep-1`), terminal state `finished`; controller run count exactly **1**. Launch-manifest canonical SHA-256 `09a324f670575f62618479b6a7270344064a9b3fe994780c283965b05838688a` (manifest file byte SHA-256 `43bf8e5f51ef11854dbb05a80386f6523d4ecff74fd6079382c362c1da1db4e2`); generated NH config SHA-256 `dc8711c17f473439284fab9bec0877dba42a865fafeaf765ab96597ac8e14607`; fixed-support contract `common120_raw_space_nse_v001` SHA-256 `cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`; screening basin-ids SHA-256 `d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372` (policy `stage1_provisional_operational_screening_subset_v001`, 400 basins). Seed A `model_seed=967139`; fidelity `mf12x50000` (frozen 12 epochs × 50,000 updates); `target_epoch=12`; `evaluation_scope=development_validation_2024_only`; `sealed_scope=false`.

**Six proposed axes — ONE BAYESIAN OBSERVATION, NOT selected or promoted hyperparameters.** `learning_rate=0.00026727483167567154`, `hidden_size=256`, `embedding_dropout=0.1203941658997464`, `output_dropout=0.3947011313328828` (≡ `0.39470113133288282`), `batch_size=512`, `seq_length=60`. Raw controller axes ≡ normalized controller axes ≡ W&B run config; `seq_length=60` lies on the `q_uniform(min=48, max=120, q=12)` grid. These values are optimizer input/telemetry only.

**Execution coverage (complete).** Exactly 12 model checkpoints `model_epoch001..012.pt` and 12 `optimizer_state_epoch001..012.pt`; `pilot_orchestration.actual_optimizer_updates_by_epoch` = exactly **50,000 per epoch** for all 12 epochs (cumulative 600,000), every epoch cap-compliant; screening PASS for epochs 1–12 with **400/400** basins each (12 identical-size `validation_results.p`); fixed-support Common-120 and natural-support raw-space evaluations complete and finite for epochs 1–12. `blocked=false`, `stopped=false`, `final_status=monolithic_training_and_screening_complete`, performance early stopping disabled.

**Authoritative outcome.** `execution_provenance.json`: `provenance_stage=VALID`, `execution_status=VALID`, `artifact_identity_status=PASS`, `prepare_status=PASS`, `objective_eligible=true`. `review_records.json`: `trial_summary.workflow_status=pass`, `failure_category=null`. **Objective `0.36621751839318467` at epoch 1** (`best_epoch=1`). **Epoch-12 fixed-support score `0.3471378366389816`.** **best-minus-final `0.01907968175420305`**; `best_score_10 = best_score_12 = 0.36621751839318467`; `late_gain_10_to_12=0.0`; `late_best=false`. Runtime 12,686.18 s (~3.52 h). The fixed-support and natural-support 12-epoch trajectories were both complete and **closely aligned** (identical epoch-1 peak; max epoch-wise divergence ≈ 0.0047 at epoch 6).

**W&B objective-publication equality.** The published metric-history value `flashnh/common120_raw_space_nse_v001 = 0.36621751839318467` **exactly equals** the Flash-NH authoritative objective. `flashnh/valid=true`; `flashnh/trial_id` matches the attempt trial_id; `scan_history` is 1 row. (`run.summary` shows the 16-digit float repr `0.3662175183931846` — display only; the optimizer consumed the exact value.)

**Boundary.** No sealed-scope access (`sealed_scope=false`; spatial-holdout / development split SHA-256 present as identity pins only); `retry_history=[]`, `retry_of_trial_id=null`; exactly one `wandb agent` job and one launched command; no second run; no Proposal 2 within this trial. Counters: manifests 1 · agents 1 · controller runs 1 · retries 0.

**Completion evidence.** `.scratch_local/v2_proposal1_completion_6eb301e_46009495_20260901T072828Z/` (33 files incl. `SHA256SUMS.txt`; adjudication summary JSON/Markdown, terminal provenance, review records, optimizer-update counts, checkpoint/optimizer/eval inventories, compact trajectory table + figure, W&B read-only snapshot, boundary/counter record). Local checksum verification **32/32 OK, 0 failures**; Moriah mirror re-verified **ALL OK**. Untracked per `docs/repo_policy.md`.

**Limitation (non-blocking).** `gpu_hours`, `operations.slurm_job_id`, and `operations.slurm_state` are `null` in `review_records.json` (post-run Slurm-accounting enrichment was not attached). Job identity is independently fixed by W&B `wandb-metadata.json` and `sacct` (~3.55 L4-GPU-h from Slurm elapsed).

**Scientific note — frozen fidelity is not reopened.** The objective peaking at epoch 1 and declining across the frozen 12 × 50,000-update budget (this configuration: `hidden_size=256`, `lr≈2.67e-4`, `output_dropout≈0.39`) is **a scientific observation about this single configuration only**. It is not grounds to change the frozen Seed-A 12-epoch × 50,000-update fidelity after one configuration; the fidelity remains as designed.

**Proposal 2.** Executed as a **separate** step under the same controller (`proposal_order=2`, `execution_generation=1`) — see the 2026-09-01 decision-log entry (top). Proposal 1 being VALID does not make its axes selected or promoted.

## V2 production W&B controller `wta85z3b` registered exactly once and read-only verified; accepted as the v2 production controller; Proposal 1 is a distinct execution step (2026-08-31)

**[CLOSED — ONE REAL PRODUCTION CONTROLLER REGISTRATION; NO PROPOSAL / RUN / AGENT / TRAINING]** Exactly one real `wandb.sweep(...)` call registered the reusable v2 six-axis *production* controller `wta85z3b` (`omri-porat1-huji/flashnh-stage1/wta85z3b`) at exact commit `ddd39646599b610ebb850f6b7207ec7ef6356ba3`. CPU Slurm job `46009198` (`glacier`/`glacier-25`, 2 CPU / 8 GB, `COMPLETED 0:0`, `00:01:24`) ran the single `register-controller` invocation, which exited 0 with `Create sweep with ID: wta85z3b` and a `status=success` receipt. No `register-controller` retry and no job resubmission.

**Read-only verification.** A live `wandb.Api()` read (no mutation) confirmed method `bayes`; optimizer metric exactly `flashnh/common120_raw_space_nse_v001` (goal `maximize`); program exactly `scripts/run_sweep_v2_six_axis_wandb_bridge.py`; static command exactly `["${interpreter}", "${program}"]` (no `${args}`, no embedded manifest); the authoritative committed v2 six-axis domain (`learning_rate` log-uniform-values `1e-4`–`1e-3`; `hidden_size` `{64,128,256}`; `embedding_dropout` / `output_dropout` uniform `0.0`–`0.4`; `batch_size` `{128,256,512}`; `seq_length` `q_uniform(min=48, max=120, q=12)`) with no extra parameters; controller state `PENDING`; run count exactly zero. All 16 identity/config checks plus 7 per-parameter checks passed (`phase4_readonly_verification.json`, wandb 0.28.1). The forbidden sweeps `4x3btz2s` (frozen v1) and `oz5p4csb` (disposable rehearsal) were not contacted or queried.

**Boundary at registration.** No production launch manifest, proposal, `proposal_order`/`execution_generation` reservation, `wandb agent`, W&B run, GPU allocation, training, inference, scientific evaluation, or objective-value publication existed or occurred; no Common-120 regeneration; no sealed-set access; no documentation edit, commit, or push during the registration job (`phase5_boundary_statement.json`: `wandb_sweep_calls_attempted = 1`, all other counters `0`/`null`).

**Evidence.** Compact untracked bundle `.scratch_local/v2_production_controller_registration_ddd3964_20260831T131151Z/moriah_evidence/` (29 files, `SHA256SUMS.txt`), independently re-verified locally 29/29 with 0 failures. Untracked per `docs/repo_policy.md`.

**Decision.** `wta85z3b` is accepted as the v2 production controller. Proposal 1 — one real Bayesian proposal, one strict `mode=production` manifest, one `wandb agent --count 1`, and one L4 GPU training run — remains a **distinct execution step** performed separately. See `docs/decision_log.md`'s 2026-08-31 entry (top).

## Offline v2 production controller-registration and one-agent launch-readiness tooling implemented, focused-tested, independently approved, and committed (`8b80a96`); NO production sweep, proposal, manifest, agent, or training run (2026-08-30)

**[IMPLEMENTED AND COMMITTED — NOT LIVE REGISTRATION OR EXECUTION AUTHORIZATION]** Local, offline tooling now exists to (later, under separate explicit authorization) register the reusable v2 six-axis *production* W&B controller and launch exactly one production agent. It was focused-tested and independently approved, and is committed and pushed as `8b80a960394bb70c8c3aa4454c2a4588587a3c32` ("Add v2 production controller launch readiness"). No production sweep, proposal, manifest, agent, or training run has been created or executed; no W&B/Slurm/Moriah/h2o contact occurred. Live production registration and agent/training execution remain separately gated and unauthorized.

- `scripts/build_sweep_v2_six_axis_production_sweep_config.py` — serializes `build_production_sweep_config_v2(...)` offline (no `import wandb`). The production controller command is static (`["${interpreter}", "${program}"]`) and embeds no proposal-specific manifest.
- `scripts/create_sweep_v2_six_axis_wandb_bridge_production_sweep.py` — one narrow injectable `wandb.sweep(...)` boundary (never auto-retries; preserves the returned controller id in a durable partial-failure receipt), a strict `mode=production` manifest builder for a given `proposal_order`/`execution_generation` (fresh proposal/attempt output path; refuses overwrite), a `wandb agent --count 1` invocation builder that now *consumes a loader-valid `mode=production` manifest and derives the agent's sweep id from it* (a redundant supplied id must match exactly or the build fails; rehearsal-mode, malformed, and forbidden-id manifests are rejected before any invocation is produced), and a maintained `validate-launch` CLI subcommand / `resolve_validated_production_launch(...)` helper — the authoritative pre-agent manifest/controller join used by the launcher: it loads the manifest through the strict authoritative loader (checksum + schema + full v2 identity), requires `mode=production` / `stop_before_training=false` / `max_agents=1`, rejects both forbidden production sweep ids, cross-checks an optional redundant `WANDB_SWEEP_ID` for exact equality, prints only the one authoritative sweep id, and imports/contacts no W&B (proven by a poisoned-`wandb` subprocess test).
- `src/baseline/sweep_v2_six_axis_wandb_bridge_registration.py` — shared offline primitives (descriptor authority, validators, error/receipt classes) reused by both the closed rehearsal registration script and the new production script; the generic `_assert_safe_sweep_id` stays permissive so historical rehearsal manifests remain valid, and a new production-only `_assert_production_safe_sweep_id` refuses any id in the authoritative `FORBIDDEN_PRODUCTION_SWEEP_IDS` set before delegating.
- `src/baseline/sweep_v2_six_axis_campaign.py` — single authoritative forbidden-set location: `FORBIDDEN_PRODUCTION_SWEEP_IDS = {FORBIDDEN_V1_SWEEP_ID "4x3btz2s", CLOSED_DISPOSABLE_REHEARSAL_SWEEP_ID "oz5p4csb"}`.
- `src/baseline/sweep_v2_six_axis_wandb_bridge_manifest.py` — the strict loader keeps the all-modes v1 refusal and adds a mode-sensitive rule: a `mode=production` manifest must not target any forbidden production sweep id; historical `mode=rehearsal` manifests naming `oz5p4csb` stay loader-valid.
- `scripts/run_sweep_v2_six_axis_wandb_bridge.py` — bridge resolves its manifest source (preserved rehearsal positional arg **or** `FLASHNH_SWEEP_V2_PRODUCTION_MANIFEST`; agreement required if both; clear refusal on absence/contradiction) *before* importing/initializing W&B or writing proposal intake, and adds a mode-aware defense-in-depth guard that refuses a `mode=production` manifest targeting a forbidden production sweep id before `wandb.init()`.
- `scripts/run_sweep_v2_six_axis_wandb_agent_moriah.sbatch` — one-agent production launcher: the strict manifest path is the sole launch identity; before any W&B contact it refuses a non-empty inherited `FLASHNH_SWEEP_V2_BRIDGE_SELFTEST` (then unsets it), mirrors both forbidden sweep-id literals for shell-level pre-contact refusal (a test guards them against drift), runs the `validate-launch` pre-agent join with the canonical interpreter, and passes the validated manifest-derived sweep id to the sole `wandb agent --count 1` line; holds no credentials and dumps no environment. The rehearsal launcher is unchanged.

Authority flow: strict `mode=production` manifest → `validate-launch` pre-agent join (all checks before any W&B) → validated sweep id → `wandb agent --count 1 <validated id>` → bridge (re-loads and re-rejects via the strict loader; mode-aware guard before `wandb.init()`).

Registration of the production controller, creation of a real production proposal, and any production agent/training remain **separately gated** and unauthorized. The frozen v1 sweep `4x3btz2s` and the disposable rehearsal sweep `oz5p4csb` are forbidden for every production path; historical `mode=rehearsal` manifests for `oz5p4csb` remain valid and its closed rehearsal evidence is unchanged.

## V2 disposable CPU W&B one-agent rehearsal CLOSED / SUCCEEDED; disposable proposal 900001 and run `8aj5ldxq` are operational-only; production planning and disposable-sweep retirement remain separately gated (2026-08-30)

**[CLOSED — OPERATIONAL REHEARSAL, NO SCIENTIFIC RESULT]** This entry supersedes only the "REAL CPU AGENT REHEARSAL — NOT PERFORMED / SEPARATELY GATED" line of the V2 registration entry immediately below; that entry's registration and preparation history is unchanged and remains the historical record.

**What this means in practice.** The disposable v2 six-axis controller/manifest/bridge/stop path now has an end-to-end operational proof: a single `wandb agent --count 1` against disposable sweep `oz5p4csb` consumed exactly one disposable proposal, created exactly one W&B run (`8aj5ldxq`, `usual-sweep-1`, terminal state `finished`), crossed the manifest-driven proposal-intake and preparation path, and stopped before training. Exact-commit pinning (`1dc27478ff9b9e49edaecfd8da689b8d1ca324bd`, clean detached HEAD on Moriah), the pre-agent read-only identity/configuration gate, `--count 1`, absolute no-retry after the first agent contact, and `stop_before_training=true` all behaved as designed.

**Operational conclusion.** Pre-agent gate: Slurm job `45986888` (`glacier`/`glacier-04`, 2 CPU / 8 GB / no GPU, `COMPLETED 0:0`, `00:00:44`) recorded a fresh read-only sweep state of `PENDING` with run count 0, the exact controller identity/configuration, and the qualified helper SHA-256 `0140bf60156652a2d67b6f7a2e9e350a4d9acdf662063abdf7e454b011a2b9f0`. Mutation-boundary rehearsal: Slurm job `45986910` (`glacier`/`glacier-37`, same resources, `COMPLETED 0:0`, `00:01:19`) ran the one agent invocation. Bridge outcome: `prepare_only=true`, `prepare_status=PASS`, final pre-stop provenance stage `executor_mode_selected`, selected executor mode `monolithic`, `objective_score=null`; the only Flash-NH/project-specific run-summary fields are `flashnh/rehearsal_stopped_before_training=true` and `flashnh/trial_id` (the exact local trial identity), with zero W&B history rows and no metric value published. Authoritative post-run read-only verification: Slurm job `45986928` (`glacier`/`glacier-33`, `COMPLETED 0:0`, `00:00:36`) returned `POSTRUN_VERIFIED` with 24/24 checks passing, sweep run count exactly 1, run `8aj5ldxq` `finished`, W&B trial ID equal to local intake, and no metric values anywhere. The strict rehearsal manifest byte SHA-256 stayed `78abc0483b314843d85d772d3be0338270fc0f55c1c9b7d5643a5cfa411f735c` throughout.

**Exact non-scientific boundary.** The proposed axes that crossed the controller/bridge interface (`batch_size=256`, `embedding_dropout=0.24247769820599452`, `hidden_size=128`, `learning_rate=0.00028381477465092816`, `output_dropout=0.13121329813483537`, `seq_length=84`) are recorded **only** as operational evidence that a well-formed six-axis proposal was received and prepared. They are not a model result, a winning configuration, a candidate promotion, an optimization observation, or a recommendation. No second agent, proposal, or run; no training; no model inference; no scientific evaluation; no sealed-scope access (`sealed_scope=false`, `evaluation_scope=development_validation_2024_only`); no production-objective value and no placeholder-metric value published; no frozen-v1 or production-sweep contact; no new sweep registration; no manifest mutation; Common-120 was loaded and validated through the intended read-only code path only, with no regeneration, copying, rewriting, requalification, training, or scientific evaluation (filesystem non-mutation is inferred from the inspected read-only code path, not independently syscall-audited during this rehearsal); no commit or push during execution.

**Evidence-hygiene incidents (non-blocking).** The first post-run verifier (job `45986919`) established the major result but skipped the local/W&B trial-ID equality check because its local-discovery predicate still expected the earlier `proposal_intake` stage after the single `execution_provenance.json` had already advanced in place to `executor_mode_selected`. Only the read-only verifier was repaired (superseded launcher SHA `4692989e…` → authoritative `c65f498c95211de2e86c41bf4c1c9899a3bace2683b3ed755a25c274884f38e1`); the `wandb agent` was **not** retried. Separately, the original Moriah post-run evidence used a deeply nested trial path that was not portable to the local Windows transfer; the six authoritative output-root payloads were preserved byte-identically under `evidence_postrun_45986928/output_root_snapshot_flat/`, all six hashes matching both the original long-path entries and `output_root_SHA256SUMS.txt`, and a complete authoritative `PORTABLE_SHA256SUMS.txt` was added. Original historical checksum manifests and all evidence payload bytes were unchanged by either repair.

**Compact local evidence.** Portable, checksum-verified bundle `.scratch_local/v2_real_disposable_rehearsal_1dc2747_20260830T121257Z/` with authoritative manifest `PORTABLE_SHA256SUMS.txt` (88 entries) and portability note `EVIDENCE_PORTABILITY.md`. Portable archive `.scratch_local/v2_real_disposable_rehearsal_1dc2747_20260830T121257Z_portable.tar` (SHA-256 `df2deffadc073d1f96df36a0becf133e1e7b5e0e4c470be8ec3bc8caab7d6460`, 378,880 bytes); fresh-extraction validation returned 88/88 OK, 0 missing, 0 mismatch, no unexpected regular files, one safe top-level directory, no absolute paths or traversal, no credential material. Untracked per `docs/repo_policy.md`.

**Next phase, separately gated.** Production planning/readiness for a **separately designed v2 production controller and execution path** is the next gate and requires separate explicit user authorization; passing this rehearsal proves only the operational controller/manifest/bridge/stop path, not production readiness. No v2 production sweep has been created or registered. Retirement of the disposable rehearsal sweep `oz5p4csb` is likewise a separate user gate and is **not** authorized or performed here. The frozen v1 production sweep `4x3btz2s` is not a target and must not be contacted; `oz5p4csb` is disposable and its single authorized operational proposal is already consumed — it is not reusable for production.

**Status, precisely.** PREPARATION A — CLOSED. PREPARATION B — CLOSED. LINUX/OFFLINE QUALIFICATION — CLOSED. REAL DISPOSABLE REGISTRATION — CLOSED. PRE-AGENT EXECUTION PREFLIGHT — QUALIFIED. REAL ONE-AGENT CPU REHEARSAL — CLOSED / SUCCEEDED. DISPOSABLE PROPOSAL 900001 — CONSUMED FOR OPERATIONAL REHEARSAL ONLY. DISPOSABLE W&B RUN 8aj5ldxq — FINISHED / STOPPED BEFORE TRAINING. TRAINING — NOT PERFORMED. SCIENTIFIC EVALUATION — NOT PERFORMED. OPTIMIZER OBJECTIVE — NOT PUBLISHED. PRODUCTION SWEEP — NOT CREATED / NOT AUTHORIZED. PRODUCTION AGENT OR TRAINING — NOT AUTHORIZED. DISPOSABLE SWEEP RETIREMENT — NOT PERFORMED / SEPARATELY GATED. See `docs/decision_log.md`'s 2026-08-30 rehearsal-closure entry (top) for the durable decision.

## V2 disposable rehearsal sweep registration CLOSED; disposable sweep exists and is inert; CPU agent rehearsal separately gated (2026-08-30)

**[CLOSED — ONE REAL DISPOSABLE REGISTRATION]** This entry supersedes the pre-registration status snapshot immediately below (the 2026-08-29 entry's "REAL DISPOSABLE REGISTRATION — NOT PERFORMED / SEPARATELY GATED" line): the one real, disposable v2 registration that entry gated has now been performed exactly once and independently reviewed for documentation.

**What was created.** Exactly one real `wandb.sweep(...)` call created the disposable, non-production v2 six-axis controller sweep `oz5p4csb` (`omri-porat1-huji/flashnh-stage1/oz5p4csb`). Its swept domain is the frozen v2 six-axis domain: `learning_rate` log-uniform-values `1e-4`–`1e-3`; `hidden_size` `{64,128,256}`; `embedding_dropout` uniform `0.0`–`0.4`; `output_dropout` uniform `0.0`–`0.4`; `batch_size` `{128,256,512}`; `seq_length` `q_uniform(min=48, max=120, q=12)`. The optimizer metric is the rehearsal placeholder `qualification/rehearsal_placeholder_metric_v2` (goal `maximize`) — deliberately **not** the production objective `flashnh/common120_raw_space_nse_v001`. Method `bayes`; program `scripts/run_sweep_v2_six_axis_wandb_bridge.py`; command `["${interpreter}", "${program}", "<canonical rehearsal manifest path>"]`.

**Strict manifest identity.** The registration published the strict rehearsal manifest at `.scratch_local/sweep_v2_six_axis_wandb_bridge_launch_manifests/rehearsal_v001.json` via the atomic no-clobber writer. The semantic manifest checksum (`manifest_sha256`, the canonical-JSON identity) is `329125a56e29c22e1ccfe12b58d88400ba1be8cb1d694bffd8af44e3ffae2797`; the manifest loader re-validated it (`checksum_match: true`, `validation: "PASS"`). Manifest fields: `mode=rehearsal`, `proposal_order=900001`, `execution_generation=900001`, `max_agents=1`, `stop_before_training=true`, `expected_commit=1dc27478ff9b9e49edaecfd8da689b8d1ca324bd`, screening binding `screening_basin_ids_sha256=d4395d93ebc567cf09e149c0121463d75cf4f7ecc02c07a7c4a7999763baa372`, Common-120 binding `fixed_support_contract_sha256=cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef` (the descriptor's *internal canonical* contract checksum, not the external serialized-file SHA-256 — the two remain distinct identities per the Common-120 entry below). `proposal_order=execution_generation=900001` is a disposable, non-scientific rehearsal namespace: it is not Proposal 1, not a production execution generation, and not countable toward any HPO/trial budget.

**Read-only verification (final preserved record).** A separate read-only verification (W&B `Api` query only, no mutation) recorded sweep `oz5p4csb` in state `PENDING` with run count zero; method `bayes`; the exact placeholder metric; the exact program and command (the command embeds the canonical rehearsal manifest path); all six swept parameters exactly matching the manifest with no extra parameters; and the frozen v1 production sweep `4x3btz2s` not targeted (`all_checks_pass: true`, timestamp `2026-08-30T07:57:19Z`). W&B normalises the `min: 0.0` dropout bounds to `0`; parameter equality still holds.

**Non-blocking verification-harness incident.** Phase 2 (registration) exited 0, W&B returned sweep id `oz5p4csb`, and the success receipt plus the strict manifest were already durable and loader-valid. The *initial* in-job read-only verifier then failed: it parsed the whole receipt file as JSON and could not tolerate the two W&B stdout banner lines (`Create sweep with ID: …` / `Sweep URL: …`) preceding the JSON object (`json.decoder.JSONDecodeError: Expecting value: line 1 column 1`). The orchestrator recorded `phase3_rc=1 phase2_rc=0` and, correctly, **never retried registration**. A separate read-only job with corrected receipt parsing then completed verification successfully against the same sweep. Neither verifier mutated any W&B state. This was a non-blocking read-only verification-harness defect only; it does not affect registration success or sweep identity. The pre-repair verifier *body* was not byte-preserved, but its SHA-256, the quoted failing source line inside the preserved traceback, the triggering receipt, and the exit-code records all survive in the evidence.

**Scheduler and local evidence.** Job `45983252` (`flashnh-v2-rehearsal-real-register`, partition `glacier`, node `glacier-34`, `COMPLETED`, exit `0:0`, elapsed `00:00:46`, 2 CPU / 8 GB) performed the Phase 1 gate (PASS), Phase 2 registration (exit 0), Phase 2b loader validation (PASS), and the failed initial verify. Job `45983254` (`flashnh-v2-rehearsal-phase3-readonly`, `glacier`/`glacier-34`, `COMPLETED`, exit `0:0`, elapsed `00:00:08`, 2 CPU / 8 GB) performed the successful read-only re-verification. Local compact evidence, independently checksum-verified and untracked per `docs/repo_policy.md`: `.scratch_local/v2_real_disposable_registration_1dc2747_20260830T074704Z/` (22/22 payload files) and a follow-up scheduler/failure-material bundle `.scratch_local/v2_real_disposable_registration_followup_1dc2747_20260830T082056Z/` (14/14 payload files, adding final authoritative `sacct` for both jobs and the preserved raw first-verifier failure material). The follow-up collection briefly used a transient helper script under `$HOME` on Moriah rather than a project-local path; it was removed after use and did not touch Git, credentials, evidence integrity, or user material. Corrective rule: future Flash-NH temporary helpers must be created only in project-local `tmp/` or `.scratch_local/`.

**What did not happen.** No `wandb agent` ran; no W&B run exists in the preserved verification; no proposal was consumed; no manifest `output_root` was created; no training or evaluation occurred; no optimizer objective was published; no production sweep was created. Common-120 runtime non-access is inferred from the recorded descriptor-only registration, preflight, and read-only code paths; it was not syscall-audited. Registration success is **not** CPU-agent-rehearsal success — real CPU agent rehearsal remains a distinct, separately gated later step contingent on inspecting this registration evidence first. Production sweep / production training remains unauthorized.

**Status, precisely.** PREPARATION A — CLOSED. PREPARATION B — CLOSED. LINUX/OFFLINE QUALIFICATION — CLOSED. REAL DISPOSABLE REGISTRATION — CLOSED. DISPOSABLE SWEEP — EXISTS, PENDING, ZERO RUNS AT FINAL PRESERVED CHECK. REAL CPU AGENT REHEARSAL — NOT PERFORMED / SEPARATELY GATED. PROPOSAL CONSUMPTION — NONE. TRAINING/EVALUATION/OBJECTIVE PUBLICATION — NONE. PRODUCTION SWEEP/TRAINING — NOT AUTHORIZED. See `docs/decision_log.md`'s 2026-08-30 entry (top) for the durable operational decision and the scratch-policy corrective rule.

## V2 Rehearsal Preparation A/B CLOSED; registration seam Linux/offline-qualified; real disposable registration remains separately gated (2026-08-29)

**[CLOSED — IMPLEMENTATION + LINUX/OFFLINE QUALIFICATION ONLY]** The V2 Common-120 fixed-support artifact identity closure below is unchanged. Building on it, the disposable CPU W&B rehearsal preparation milestone it named is now split into two closed increments:

- **PREPARATION A — CLOSED** (`ba1f130274f82c6b76506f5b5c99d9155b4c4c1d`, "Add v2 rehearsal sweep config serializer"): offline v2 six-axis rehearsal sweep config serialization, no W&B contact.
- **PREPARATION B — CLOSED** (`aa0a2bd93c1163a348893a20b72acfc85a737456`, "Add v2 rehearsal sweep registration seam"): the registration seam (`scripts/create_sweep_v2_six_axis_wandb_bridge_rehearsal_sweep.py`, `src/baseline/sweep_v2_six_axis_wandb_bridge_manifest.py`). It validates the one committed descriptor (`config/stage1_v2_common120_fixed_support_artifact_identity_v001.json`); prospectively assembles and validates a strict rehearsal manifest before any external call; runs the runtime/Git/interpreter contract before registration; confines all real W&B interaction to a single `wandb.sweep(...)` call (`_call_wandb_sweep`, the module's sole online boundary); on a post-registration failure (unsafe returned sweep id, or a manifest write failure after a real sweep was created) preserves the returned identity in a `partial_failure` receipt and never retries automatically; and publishes the manifest via a genuinely atomic no-clobber writer (`os.link`, never `os.replace`). The manifest's `fixed_support_contract_sha256` binds to the descriptor's *internal canonical* contract checksum, not the external serialized-file checksum — the two are deliberately distinct identities (see the Common-120 entry below).

**LINUX/OFFLINE QUALIFICATION — CLOSED (2026-08-29).** A focused, fully offline Linux qualification of Preparation B's registration seam ran on Moriah at commit `aa0a2bd…` (Slurm job `45972985`, `v2_prepb_linux_qual`, partition `glacier`, host `glacier-31`, `COMPLETED`, exit `0:0`, elapsed `00:00:41`): the exact six-file focused pytest suite (123 passed, 0 skipped/failed/errors, 29.61s); a direct Moriah-filesystem `os.link` probe proving both the same-device no-clobber-failure case (existing destination raises `FileExistsError`, both files' bytes unchanged) and the successful-independent-link case (link survives removal of the source pathname); and an offline `--preflight-only` run with a poisoned `wandb.py` first on `PYTHONPATH` (import raises immediately), exit 0, empty stderr — proving `run_preflight()` never imports or contacts W&B. The preflight used the rehearsal placeholder metric and the real six-axis identity, confirmed `stop_before_training=true`/`max_agents=1`, confirmed the intended manifest absent both before and after, and used `proposal_order=execution_generation=2147483647` strictly as an in-memory preflight sentinel — never a reservation, never written to disk or sent externally. Local evidence, independently checksum-verified: `.scratch_local/v2_rehearsal_preparation_b_linux_qual_aa0a2bd_20260829T111017Z/` (23/23 files) and a follow-up scheduler/Git corroboration bundle `.scratch_local/v2_rehearsal_preparation_b_linux_qual_followup_aa0a2bd_20260829T112702Z/` (9/9 files, including raw `sacct` accounting for job `45972985` and current Git identity/reflog/ancestry evidence). Accepted, non-blocking evidence-scope limitations (e.g., no captured pre-sync Git transcript in the original bundle; external `output_root` non-creation inferred from the inspected code path rather than a direct filesystem probe) are recorded in the follow-up bundle and do not contradict the qualification. See `docs/decision_log.md`'s 2026-08-29 entry (top) for full detail.

**Status, precisely.** PREPARATION A — CLOSED. PREPARATION B — CLOSED. LINUX/OFFLINE QUALIFICATION — CLOSED. REAL DISPOSABLE REGISTRATION — NOT PERFORMED / SEPARATELY GATED (no sweep, run, manifest, proposal, or agent has been created; the poisoned import guard proved that no W&B import or contact occurred). REAL CPU AGENT REHEARSAL — NOT PERFORMED / SEPARATELY GATED, and remains a distinct later gate after real registration evidence is inspected — registration alone does not authorize agent execution. PRODUCTION SWEEP/TRAINING — NOT AUTHORIZED. No agent, Common-120 runtime access, training, evaluation, or objective publication occurred as part of this closure.

## V2 Common-120 fixed-support artifact identity recorded; disposable CPU W&B rehearsal preparation remains separately gated (2026-08-28)

**[CLOSED — ARTIFACT IDENTITY RECORDING ONLY]** The independently qualified authoritative v2 Common-120 fixed-support contract is external and untracked at `data/fixed_support_contracts/stage1_v2_common120_fixed_support_contract_v001.json`; its compact tracked identity record is [`config/stage1_v2_common120_fixed_support_artifact_identity_v001.json`](../config/stage1_v2_common120_fixed_support_artifact_identity_v001.json). The 130,593,808-byte serialized file SHA-256 (`99fdc4f44768779661a735d25974e25b64a5d7f502ec8ffa4c5d2bab42bc34d6`) and internal canonical-contract SHA-256 (`cb4ebe86afa501ef3d5929ead5b455f8df06e7d38b58ebf4148f8545fe6851ef`) are distinct identities. It was generated once and independently qualified (`QUALIFIED`) against all 400 memberships and the full packaged MRMS+RTMA gap mask.

The approximately 98.04% figure is mean retained finite-qobs membership divided by the 8,537 already-history-valid Common-120 issue times, not a 72h-to-120h sequence-length retention ratio. No v2 disposable W&B sweep exists; no real v2 rehearsal, production sweep, training, objective publication, production proposal request, or proposal-order ledger exists. The next milestone is **V2 DISPOSABLE CPU W&B REHEARSAL PREPARATION**, separately gated; this record does not authorize W&B contact.

## Sweep-v1 attempt005 CLOSED as the countable Proposal-1 result (1/36); STARTED-stage provenance-clobbering root cause repaired; objective-recovery mechanism operationally qualified (2026-08-26)

**[CLOSED — TECHNICAL AUDIT + REPAIR, ONE SCIENTIFIC RESULT ACCEPTED]** attempt005 (Slurm job `45948021`, `execution_generation=5`, `retry_of_trial_id=attempt001`, W&B run `ardib08c`/sweep `4x3btz2s`, `proposal_order=1`) is adjudicated **VALID** after a completion audit independently recomputed all 12 epochs' raw-space NSE from the original checkpoints/validation pickles via the repository's own qualified evaluation helper — every value matches the persisted result exactly, 400/400 basins every epoch, 0 exclusions, 0 non-finite. `best_epoch=1`, `objective_score=0.391678449944578`, unchanged and un-republished. **NO CONTRADICTION FOUND — VALID stands.** attempt005 is Proposal 1's sole countable trial (1/36); attempts 1–4 remain non-countable (attempt001 INVALID; attempt002/003 operational failures; attempt004 a disposable rehearsal). The audit's own log-scan step required a correction first: the 58MB Slurm stdout is tqdm-carriage-return-heavy, and a naive line-based scan silently covers almost none of it — fixed by CR-normalization, verified against independent positive controls, then re-confirmed clean (0 errors/OOM/NaN/exceptions across the full file).

The audit also found (no scientific impact) that attempt005's terminal `execution_provenance.json` is missing `retry_history`/`executor_mode`, because `execute_prepared_trial` wrote a fresh provenance-dict literal at both its STARTED and terminal stages instead of merging onto the already-accumulated durable envelope. Root-cause repaired prospectively (does not and cannot retroactively touch attempt005's immutable original record): `enrich_layer_b_provenance` now merges onto any existing on-disk record with identity-conflict detection; `execute_prepared_trial`/`run_prepared_trial_in_production` now thread an `executor_mode` field through both writes. 20 new regression tests (`tests/test_sweep_v1_provenance_lifecycle_repair.py`) walk the real intake→prepared→STARTED→terminal lifecycle reproducing attempt005's exact shape.

Separately, the objective-recovery mechanism (`src/baseline/sweep_v1_objective_recovery.py`) — previously enforcing only 3 of 8 required rejection properties — was completed (5 new rejection checks: non-VALID, incomplete, missing source hash, non-finite objective, changed-objective idempotency; `assert_matches_pinned_identity` now also checks `wandb_run_id`) and **operationally qualified via a real, disposable, online Moriah exercise** (CPU-only `glacier` partition, no GPU/training, never `wandb.agent()`, hard-refusing any match against production sweep `4x3btz2s`/run `ardib08c`). Two real bugs were found and fixed by the first two qualification attempts — a genuine `run.sweepId` → `run.sweep.id` production fix (the local unit-test fake had baked in the same bug, so only the real online run caught it) and a harness-only stale-`wandb.Api()`-cache readback bug — before job `45950255` passed cleanly: all 8 negative cases correctly rejected, one successful publication, proven idempotent repeat (with `wandb` poisoned out of `sys.modules`), clean W&B finish, disposable-only identities throughout. Evidence independently verified locally (SHA-256, 10/10 files byte-identical to the Moriah-computed checksums).

Commits `f8fc878`/`aaa630c`/`7fe4a2b`, pushed and Moriah-synced. attempt005's original evidence, objective, checkpoints, and config are unmodified; proposal 2 remains unlaunched; the controller remains paused. See `docs/decision_log.md`'s 2026-08-26 entry (top) for full detail.

## Production exact-retry launcher migrated to manifest-driven entry point; attempt004 rehearsal durably reserved; attempt005 next permissible retry (2026-08-25)

**[CLOSED, implementation only]** `scripts/run_sweep_v1_exact_retry_moriah.sbatch` now invokes `main_from_manifest` (one positional launch-manifest argument) instead of the legacy multi-flag CLI — the same manifest-driven entry point, runtime contract (`run_full_runtime_contract`), identity resolution, W&B init helper, config preparation, and executor selector already exercised by the disposable rehearsal launcher; they differ only in Slurm resources and the manifest's own `mode` field. The legacy `main()` CLI route can no longer reach the real production sweep (`4x3btz2s`): `_execute_retry` now hard-fails before any durable-intake write or `wandb` import unless `runtime_contract_verified=True`, which only `main_from_manifest` sets. **attempt004** (Slurm job `45942761`, disposable W&B sweep `bgx4yovw`/run `6ikc3xgh`) is now durably reserved in the project-local prior-attempts record as a disposable, zero-training startup rehearsal — non-scientific, permanently reserved, not countable toward the 36-trial budget, same status class as generations 2–3. **attempt005** (`execution_generation=5`, `retry_of_trial_id=attempt001`) is the next permissible production retry, carrying the complete attempts-2–4 operational history; proposal 2 remains untouched. See `docs/decision_log.md`'s 2026-08-25 entry (top).

## Sweep-v1 trial-1 (attempt001) INVALID; monolithic-execution repair committed and qualified (2026-08-24)

**[CLOSED — TECHNICAL, NOT SCIENTIFIC]** The first real Sweep-v1 Bayesian launch (proposal_order=1, Slurm job `45935704`) hit `blocked_continuation_overshoot_conflict`: the old bounded-chunk executor's second `continue_run` call found epoch 2 already trained flat (Sweep-v1's generated config trains the full 12-epoch budget in one `start_run`). **attempt001 is adjudicated INVALID — not a valid scientific trial, no proposal consumed, no objective.** Repair: new `pilot_orchestration.execute_prepared_pilot_run_monolithic` trains once through `target_epoch`, requires all 12 checkpoints, then screens every epoch post hoc via the existing raw-space screening path; wired into `sweep_v1_execution.run_prepared_trial_in_production` in place of the bounded-chunk executor. Also fixed: `review_records.json.operations.slurm_job_id` (previously always `null`) now populated from the live `SLURM_JOB_ID`. Committed `2d750db`, pushed, Moriah canonical clone fast-forwarded. Non-authoritatively qualified against attempt001's own real checkpoints (copied to a separate untracked path, never mutating attempt001): `execution_status=VALID`, all 12 epochs screened PASS, exactly 50,000 optimizer updates/epoch (cap-compliant), 400/400 basins every epoch, `best_epoch=1`/`objective_score=0.391678449944578` — never published to W&B, not counted toward the 36-trial budget. attempt001's real evidence verified byte-unchanged after qualification. Exact `attempt002` retry contract (same proposal/configuration/hyperparameters/seed, fresh `execution_generation=2`, `retry_of_trial_id` set, no proposal 2 consumed, new W&B run under the same sweep rather than resuming attempt001's crashed run) is specified but **not launched**. See `docs/decision_log.md`'s 2026-08-24 entry (top).

## Sweep-v1 launch-command seam repaired — no real trial consumed (2026-08-24)

**[CLOSED, implementation only]** A launch-readiness inspection found the production W&B sweep config had no explicit `command`; W&B's default would have appended the five swept hyperparameters as CLI flags the bridge's argparse does not accept, failing before `wandb.init()`/proposal intake. `build_production_sweep_config` now declares `"command": ["${interpreter}", "${program}"]` (no `${args}`, no `${env}`, no hardcoded paths). Because W&B itself now constructs the bridge's argv, the four operational inputs (package root, screening basin ids, output root, proposal order) are supplied via `FLASHNH_SWEEP_V1_*` environment variables exported by `scripts/run_sweep_v1_wandb_agent_moriah.sbatch` and resolved by the bridge with strict CLI/environment precedence (agreement/one-supplied accepted; contradiction/absence hard-fails before proposal intake). The sweep-config builder now refuses to silently overwrite `--output` without `--force`. New `tests/test_sweep_v1_launch_command_contract.py` (20 tests) includes a real OS-level subprocess test of the exact W&B-constructed argv. Full focused Sweep-v1 suite: 97 passed, 14 skipped (no local torch), 0 failed. No sweep/run/proposal created, no Slurm submitted, no training run, no production trial consumed. See `docs/decision_log.md`'s 2026-08-24 entry. Next operational milestone remains one serialized real Bayesian proposal/trial (proposal order 1).

## Sweep-v1 local production integration CLOSED — independently approved for commit (2026-08-23)

**[CLOSED]** Building on the prepared-execution consumer contract closure
immediately below, Sweep-v1's local production integration layer is now
CLOSED and independently reviewed as APPROVE PRODUCTION INTEGRATION FOR
COMMIT (commit `a3ae86b91569e27b6e183666675c06f0e7dc89d4`). Production
execution consumes `PreparedPilotExecutionResult` directly, with
`actual_optimizer_updates_by_epoch` as the authoritative update evidence;
VALID/INVALID scientific interpretation, the committed
`derive_trajectory_diagnostics` objective, and the 50,000-update
`max_updates_per_epoch` cap semantics stay authoritative in Flash-NH.
Bayesian and frozen random-control trials share one prepare/execute/validity
path and one-allocation/one-agent/`count=1` production launch shape. W&B is
proposal/telemetry only — never validity or objective authority. Proposal-
intake Layer-B provenance is written durably before any preparation/config
failure point, so an exact retry recovers identical scientific proposal/
config identity while only its attempt identity changes.

Config generation (`write_generated_config` /
`write_prepared_proposal(..., allow_layer_b_provenance=True)`) no longer
uses the earlier unsafe `force=True` escape hatch: protected generated
targets (`train_basins.txt`, `validation_basins.txt`, `test_basins.txt`,
`config.yaml`, `generation_manifest.json`, the holdout marker file) can
never be allowlisted as pre-existing, an allowlisted pre-existing name must
be a regular file, and same-trial `execution_provenance.json` coexistence
requires an exact present `trial_id` match (a missing/null/mismatched
`trial_id` hard-fails before any write). The final focused safety gate
passed 220 tests, 0 skipped, including torch-capable golden VALID/INVALID
bridge paths. No real Sweep-v1 production trial has been consumed yet; the
next operational milestone is one serialized real Bayesian proposal/trial.
See `docs/decision_log.md`'s 2026-08-23 closure entry.

## Prepared-execution consumer result contract CLOSED — Phase-B Sweep-v1 production integration unblocked (2026-08-23)

**[CLOSED]** The gap identified by the entry immediately below is resolved.
Prepared-execution mechanics remain CLOSED (unchanged). The prepared
executor's consumer-facing result/evidence contract is now also CLOSED:
`execute_prepared_pilot_run` (`src/baseline/pilot_orchestration.py`) returns
a typed `PreparedPilotExecutionResult` — a generic, campaign-agnostic
factual execution receipt exposing physical checkpoint inventory (via
`discover_physical_checkpoints`), the complete epoch-ordered screening
history (`screening_events`), and stopping/state facts
(`stopped`/`stop_reason`/`early_stopping_state`/`blocked`/`blocked_reason`).
Actual optimizer-update evidence remains available through the existing
authoritative `actual_optimizer_updates_by_epoch` helper rather than being
folded into the eager receipt. As part of this closure, full screening
history is now correctly reconstructed across resumed
`execute_prepared_pilot_run`/`run_pilot` calls (previously a resumed call's
evidence bundle silently carried only that invocation's newly-processed
screening epochs, not the run's full history). An independent review
(Interface / Consumer Contract Gate, `docs/agent_handoff_rules.md` §5)
verified field authority, resume-history correctness, `run_pilot` backward
compatibility, and a vertical consumer-contract test proving a generic
consumer can establish checkpoint/optimizer-update/NH-evaluation/screening
coverage and the raw-space NSE trajectory from the receipt alone, with no
filesystem archaeology or re-derived metrics; all tests passed
(commit `63c31a983b2a494e3078ad18a5e97c3cf3b876ee`). No scientific policy
changed. Sweep-v1 production integration may now resume against this
closed contract; see `docs/decision_log.md`'s 2026-08-23 closure entry.

## Phase-B Sweep-v1 production integration PAUSED before real launch (2026-08-23; superseded by the closure above)

Prepared-execution mechanics (the generic prepared executor and its
qualification evidence) are committed and reusable. Sweep-v1 production
integration — wiring that executor as the W&B Bayesian/random-search
consumer — is **paused before any real launch**: the generic prepared
executor does not yet expose the complete structured authoritative execution
receipt that Sweep-v1 needs to determine trial validity (see the 2026-08-23
workflow entry in `docs/decision_log.md` and the Interface / Consumer
Contract Gate in `docs/agent_handoff_rules.md` §5). No Bayesian or random
scientific trial has been consumed because of this gap. The next technical
step is to define, review, and implement that generic execution result
contract before resuming the W&B/Sweep-v1 bridge; the contract itself is not
specified by this entry. The frozen Sweep-v1 launch design below is
unaffected.

## Phase-B Sweep-v1 launch contract frozen (2026-08-22; not launched)

**[DECIDED]** The completed five-candidate epoch-budget calibration freezes
Sweep-v1 medium fidelity at 12 epochs, 50,000 updates/epoch, Seed A,
every-epoch authoritative raw-space screening, and no performance stopping.
The objective is best eligible median per-basin raw-space NSE through epoch
12. The cohort directly supported epoch 10 for its tested configurations;
12 is the deliberate precautionary margin for untested joint configurations.
Sweep v1 has 36 valid Bayesian and 12 frozen IID-random trials over LR
log-uniform `1e-4`--`1e-3`, H `{64,128,256}`, both dropouts uniform
`0.0`--`0.4`, and batch `{128,256,512}`. The detailed frozen contract,
boundary reviews, visualization requirements, online-W&B qualification gate,
and deferred items are canonical in
`docs/stage1_phase_b_sweep_v1_launch_contract.md`. No W&B implementation,
random manifest, or Sweep-v1 launch has occurred.

## Historical Phase-B Track-A epoch-budget calibration design (2026-08-21; superseded by completed closure)

**[HISTORICAL — CALIBRATION DESIGN]** The five-candidate Seed-A calibration was designed to determine whether the common Sweep-v1 epoch budget should be 8, 10, 12, or 14. It used one logical continuous trajectory through epoch 14 per candidate, at 50,000 updates/epoch, checkpointed every epoch, with performance stopping disabled and authoritative raw-space screening eligible at every epoch 1--14. NH's existing epoch-specific evaluation and Flash-NH's existing raw-space path could operate post-training; continuation was recovery-only. Cohort: C1 `3e-4/H128/B256`; C2 `1e-4/H128/B256`; C3 `1e-3/H128/B256`; C4 `3e-4/H64/B256`; C5 `3e-4/H256/B128` (joint convergence-stress corner). Shared PT/seq72/[128,32]-tanh/0.10 embedding-dropout/0.25 output-dropout/Adam/Seed-A/lead6 contract remained frozen. Its completed closure and current Sweep-v1 decision are recorded above and in `docs/stage1_phase_b_sweep_v1_launch_contract.md`.

## Phase-B Task-A design review and first `output_dropout` / `batch_size` plumbing increment (2026-08-20)

**Sweep-v1 decisions.** The five search axes are `learning_rate`,
`hidden_size`, `embedding_dropout`, `output_dropout`, and `batch_size`.
Adam is fixed for Sweep v1. `initial_forget_bias`, weight decay,
learning-rate schedules, and optimizer search are excluded from this first
joint-search scope only; they are not declared permanently irrelevant.

**Medium-fidelity policy.** Sweep-v1 candidates use the same
`max_updates_per_epoch=50,000` across batch sizes, deliberately holding
optimizer-update opportunity constant rather than sample exposure. Authoritative
raw-space screening occurs every epoch, and there is no performance-based
scientific early stopping: each candidate receives the complete predefined
budget and is scored from its best observed eligible screening checkpoint.

**[DECIDED FOR SWEEP V1]** `batch_size={128,256,512}` is operationally
qualified under the reviewed H256/L4 eight-update envelope; no batch-size
winner was selected. **Provisional and open items.** `output_dropout` has a continuous-uniform
working range of `0.0`--`0.4` (not previously characterized one-dimensionally).
The preferred `batch_size` set is `{128, 256, 512}`, pending technical and
operational qualification. The epoch budget, exact Bayesian/random trial
counts, and Bayesian concurrency remain open. This implementation increment
adds `output_dropout`/`batch_size` configuration, identity, and
provenance plumbing; it creates no HPO controller, W&B sweep, or training run.

Last updated: 2026-08-20 (Phase-B Task-A design review and first local
`output_dropout` / `batch_size` plumbing increment; no HPO/sweep/training
launched). Historical 2026-08-19 transition context follows.

## Historical transition context (2026-08-19)

Stage-1 Evaluation Framework v1 + Phase-B
Bayesian HPO Design — documentation-only transition handoff following
Dynamic-Input-Family-A's closure. Records the accepted scientific
motivation, data roles, HPO objective, Bayesian-vs-random-control
methodology, hyperparameter-search framing, fidelity open question,
Evaluation Framework v1 architecture, evaluation hierarchy, benchmark
plan, seed strategy, and W&B/Slurm architecture requirement for the next
phase, all as **decisions already made about design**, not as HPO/sweep/
event-separator implementation or new training/evaluation. Canonical
document: `docs/stage1_phase_b_hpo_evaluation_plan.md`. See the section
immediately below for detail; see further below for the
Dynamic-Input-Family-A closure this transition follows, and the earlier
Dynamic-Input-Family-A design freeze, Sequence-Length-A closure,
implementation task, design freeze, Embedding-Dropout-A closure,
implementation task, design freeze, hidden-size closure, hidden-size
design freeze, W&B launch-contract qualification, LR-A closure, 50k
embedding-shape closure, 25k neighborhood screening, `max_updates_per_epoch`
calibration, prior W&B qualification, `emb128x64_seedA` hydrograph-atlas
evaluation, and post-`emb128x64_seedA` roadmap entries it builds on.)

## Stage 1 — Evaluation Framework v1 + Phase-B Bayesian HPO Design: documentation-only transition handoff (2026-08-19)

Documentation-only transition task recording scientific decisions made about the next phase after Dynamic-Input-Family-A's closure, so they are captured before new ChatGPT/Claude sessions and multiple parallel workstreams begin. Full text: `docs/stage1_phase_b_hpo_evaluation_plan.md` (new canonical design/handoff document); decision text: `docs/decision_log.md`'s 2026-08-19 entry (topmost).

**Two parallel tracks adopted.** Track A (Phase-B joint multidimensional HPO, W&B Bayesian search + seeded random-search control, initial objective = median per-basin raw-space NSE on the frozen ~400-basin 2024 development-validation screening subset) and Track B (Evaluation Framework v1: exact-hour categorical/operational metrics including conditional POD, plus a deterministic variable-duration observed-only hydrologic event separator and event diagnostics) proceed in parallel. HPO does not wait for Track B to complete; Track B does not replace the Sweep-v1 HPO objective.

**Data roles, sealed sets unchanged.** ~2,307 development-training basins (`2020-10-14`–`2023-12-31`); the ~400-basin screening subset is a subset of the development population, evaluated on `2024-01-01`–`2024-12-31` — repeated HPO querying makes this population/year part of tuning, not an independent test. 2025 temporal test, non-CA spatial holdout, and California remain sealed and unaccessed by this document, per existing `docs/stage1_scientific_baseline_design.md` §8/§8b/§8c policy (unchanged).

**Not decided by this entry, explicitly open.** Exact Sweep-v1 search-space dimensions/ranges (batch size, forget-gate bias, weight decay, LR schedule, optimizer-fixed-vs-searched all under review); medium-fidelity Phase-B training/evaluation protocol (update cap, epoch budget, cadence — `50k`×`12` is an example under discussion, not frozen); exact W&B sweep-agent/Slurm architecture, Bayesian concurrency, and trial budgets; exact Seed-B finalist count; canonical high-flow threshold(s) and event-separator algorithm. Full open-question register in the new document §15.

**Not done by this entry.** No HPO launched, no W&B sweep implemented, no event separator implemented, no training launched, no new scientific evaluation run, Dynamic-Input-Family-A not reopened, no sealed-set access. `docs/stage1_validation_optimization_foundation.md` (roadmap note only) and `docs/stage1_wandb_user_guide.md` (planned-Phase-B-sweep note, clearly labeled future/unimplemented) received narrow consistency updates; no other source/test/config files touched.

**Next.** Two separate read-only/design-first tasks, not started by this entry: Task A (Phase-B Bayesian HPO Launch Design Review) and Task B (Evaluation Framework v1 Scientific Design). See `docs/stage1_phase_b_hpo_evaluation_plan.md` §16.

## Stage 1 — Dynamic-Input-Family-A CLOSED: `PT` (precipitation + temperature) adopted as the provisional Stage-1 working family; PTM/PTMW not promoted; no H256 rescue warranted (2026-08-16)

Final scientific closure of the Dynamic-Input-Family-A campaign, following the design freeze below, the four-candidate base campaign (whole-record raw-space evaluation across all 6 epochs), a true multi-candidate hydrograph-overlay review (8 frozen basin/event panels, Obs + P + PT + PTM + PTMW on shared axes), and a dedicated population-level high-flow/event audit (400-basin conditional Q90/Q95 analysis plus a deterministic 1,200-event peak/volume/shape/timing audit). This entry closes the **predictor-family decision only** — it does not launch Phase B, does not implement Stage-1 Evaluation Framework v1, and does not launch any new training. Full decision text: `docs/decision_log.md`'s 2026-08-16 CLOSED entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.22; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-16 closing section. Campaign implementation/training commit `a3bf51266859a8706b40cc9e862acab793ce15c7` — the scientific campaign state against which the closure figure/evidence pack was generated. The scientific closure decision and reusable evaluation tooling are recorded in a separate closure commit on top of this campaign commit.

**Whole-record result (400-basin dev-validation screening population, all 6 epochs).** PT beats P in 63-71% of matched basins at every epoch (median NSE gain ≈0.03-0.06 per epoch); this is the one robust, repeated, basin-general improvement found anywhere in the campaign. PT also achieves the campaign's single strongest observed whole-record skill (epoch 3, median NSE ≈0.3726). PTM shows no reproducible incremental benefit over PT (near-zero median diff, basin-improvement fraction oscillating around the 0.5 coin-flip line across epochs). PTMW is a near-tie with PT on whole-record skill (median diff within ±0.02, fraction PTMW-better ≈0.43-0.57 with multiple sign flips across epochs) — "no reproducible whole-population PTMW advantage over PT" at the whole-record level.

**True hydrograph-overlay review.** The frozen 8-basin panel (Obs + all 4 candidates, shared axes, same event window) showed 3 of the 8 basins (`07261000`, `08072300`, `14301500`) with apparently meaningful PTM/PTMW improvement during specific high-flow events — illustrative only, not population-level evidence, and this observation motivated the population-level event audit below.

**High-flow/event audit (400/400 basins, 1,200 deterministically selected Q95 events, top-3/basin, 72h peak separation, 24h-before+48h-after window, event-weighted and basin-balanced views).** Conditional analysis (flow ≥ basin Q95): PT vs P is clearly positive (58-64% of basins improve on RMSE/KGE/|PBIAS|); PTMW vs PT shows a small-but-checkpoint-robust edge (52-60% of basins) — "real but modest." Event-level analysis: PT vs P remains positive on peak magnitude, event volume, and event shape (55-61%); PTMW vs PT is essentially a near-tie on peak magnitude and event volume (~50-51%) and only a small positive tendency on event shape — the conditional PTMW edge does **not** translate into a broad event-level peak/volume advantage. Peak timing is tie-dominated for both comparisons (~44-50% ties) and is not discriminative. Severity stratification (high `[Q95,Q99)` vs extreme `≥Q99`, note the event-selection protocol itself skews toward severe events): no detectable increase in PTMW benefit was observed across the severity strata represented by the selected event population — this is **not** a claim that severity dependence has been ruled out generally, only that none was detected within this sample. Per-basin cross-check against the 8 frozen overlay basins confirmed the 3 flagged basins (`07261000`, `08072300`, `14301500`) sit in the favorable tail of the 400-basin population, while 2 other frozen basins (`06894200`, `08061540`) show the opposite pattern — a small conditional improvement that reverses into an event-level regression — validating that the overlays are interpretation/sanity evidence, not model-selection votes.

**Final decision (binding, provisional).** `PT` — exactly `mrms_qpe_1h_mm` + `rtma_2t_K` — is adopted as the **provisional Stage-1 Dynamic-Input-Family-A working family**. It is explicitly **not** called "the final optimal dynamic-input family," "globally optimal," "permanently superior to PTMW," or "proof that humidity/wind do not matter." Rationale: (1) PT is the one robust, repeated, basin-general improvement over P; (2) PT achieves the strongest observed whole-record skill; (3) PTM shows no reproducible incremental benefit; (4) PTMW is near-tied with PT on general whole-record skill; (5) PTMW's modest reproducible conditional high-flow advantage does not translate into a broad event-level peak-magnitude or event-volume advantage; (6) the added moisture/wind complexity has not earned promotion over PT at this Stage-1 fidelity; (7) no H256 rescue is warranted by the evidence; (8) PTMW remains documented as the nearest broader credible alternative, not dismissed as useless. PT epoch 3 (median NSE ≈0.3726, 75,000 cumulative optimizer updates) is identified as the **best observed PT checkpoint in this specific Phase-A campaign** — this is not converted into a universal training-budget rule; Dynamic-Input-Family-A closes the predictor-family decision, not the future training-duration decision.

**Reusable evaluation capabilities retained (committed by this entry).** `render_multi_candidate_basin_panel()` (`src/baseline/hydrograph_rendering.py`) — general-purpose true N-candidate overlay renderer (arbitrary candidate set, shared axes, observed-series consistency checks), not Dynamic-Input-specific. `select_high_flow_events()` (`src/baseline/hydrograph_atlas_events.py`) — deterministic, observed-only, candidate-independent high-flow event selector (explicit threshold/separation/window semantics); retained alongside the pre-existing `select_atlas_events()`, which serves a distinct magnitude-stratum purpose. `src/baseline/high_flow_event_metrics.py` (new) — `basin_high_flow_threshold()`, `high_flow_conditional_metrics()`, `event_metrics()`, reusing `raw_space_metrics()` rather than reimplementing metric math. All three, plus their test suites, judged general enough for future HPO-finalist/sequence/architecture/lead-time evaluation work, not campaign scratch.

**Not done by this entry.** No new training launched, no H256 rescue run, no Phase B started, no Stage-1 Evaluation Framework v1 implemented, no sealed temporal-test/spatial-holdout/California data accessed. Campaign-specific drivers (`dynfam_event_audit_runner.py`, `dynfam_event_audit.sbatch`) remain untracked scratch, not committed. Generated figures/reports/evidence remain project-local and gitignored under `.scratch_local/moriah_evidence/dynamic_input_family_a_closure/`.

## Stage 1 — Dynamic-Input-Family-A design frozen, not launched: four-family P/PT/PTM/PTMW dynamic-input hierarchy at the `seq_length=72` anchor, gap channels removed from model inputs, dewpoint deliberately omitted, U/V wind kept paired (2026-08-16)

Documentation-only design-freeze task, immediately followed in the same session by the campaign's minimum implementation (`PilotRunSpec.dynamic_inputs` override machinery, config-gen/manifest/identity threading, continuation-safety guard, and the `dynamic_input_family_seedA_25k_v001` campaign closure script) — see the implementation entry that follows this one once that work is separately reported closed. Full decision text: `docs/decision_log.md`'s 2026-08-16 entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.21; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-16 section.

**Evidence re-confirmed at full 2,307-basin development-training/19,528-basin-window development-validation scale.** Gap-flag audit (`gap_flag_channel_leakage_audit_20260815.json`): 0 MRMS/RTMA flag-positive admissible windows anywhere; package reconciliation clean (138 canonical gap timestamps, symmetric difference 0). Physical-variable audit (`dynamic_input_family_audit_20260815.json`): 6 physical `v001-core` variables, no sentinel/clipping/scaling pathology; dewpoint-vs-specific-humidity Pearson ≈0.9512 globally (Spearman ≈0.9947), consistently strong across seasons/temperature regimes/basins; both directly sourced RTMA fields.

**Gap-channel decision.** `_gap` channels remain in the certified package for QC/provenance (package variables) but leave the NH model `dynamic_inputs` vector for this campaign (model predictor variables) — they are constant-zero for every admissible development input window under current hard exclusion policy. The package itself is not changed or version-bumped for this modeling-input decision.

**Moisture decision (cautious wording, binding).** `rtma_2sh_kgkg` (specific humidity) is the primary single moisture representation. This is a Phase-A structural-simplification choice — strong empirical redundancy with dewpoint, simplicity, avoiding two Kelvin-valued thermal/moisture channels in the smallest family — **not** evidence that dewpoint is inherently inferior, and **not** justified by the historical (fixed) dewpoint lookup-key bug. Both-moisture use remains a possible later ablation.

**Wind decision.** U/V (`rtma_10u_ms`/`rtma_10v_ms`) physically plausible, non-degenerate; always travel together (no U-only/V-only); a separate structural family step, not automatic inclusion.

**Frozen family matrix (the four Dynamic-Input-Family-A candidates — 5 physical channels total, not 6; dewpoint omitted from the hierarchy; both gap flags package-only for this experiment).** P: `mrms_qpe_1h_mm`. PT: + `rtma_2t_K`. PTM: + `rtma_2sh_kgkg`. PTMW: + `rtma_10u_ms`, `rtma_10v_ms`.

**Common anchor (unchanged from the Sequence-Length-A-closed contract).** Seed A (967139), `[128,32]` learned-FC embedding (tanh), `hidden_size=128`, `learning_rate=3e-4`, `output_dropout=0.25`, `embedding_dropout=0.10` (profile default, unset), `seq_length=72`, lead 6h, target `qobs_mm_per_h_lead06`, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, the fixed development-training population, the fixed ~400-basin development-validation screening population. Every candidate varies only `dynamic_inputs`.

**Rescue policy (rule only, not exercised by this design freeze).** At most one standardized H256 capacity probe if a non-reference family is weak/ambiguous; `P` is reference and is never "rescued"; no pre-created/trained H256 variants; not a second search dimension.

**Deferred.** Dewpoint/both-moisture ablation, `v001-fullmet` (pressure/cloud/visibility/gust/ceiling), longer `seq_length` testing, Phase B, sealed-set evaluation.

**Not done by this entry.** No candidate launched, no Slurm job submitted, no real NeuralHydrology training or checkpoint evaluation, no W&B run, no hydrograph panel rendered, no package rebuild, nothing committed.

## Stage 1 — Sequence-Length-A closed: `seq_length=72` adopted as provisional working anchor, `seq_length=48` nearest alternative, hydrograph sanity check clean, dynamic-input family characterization next (2026-08-15)

Documentation-only closure task recording the completed campaign (four real Moriah training runs, infrastructure commit `4646a55`, training jobs `45861222`-`45861225`) and the separately-executed, human-reviewed fixed 8-basin hydrograph sanity check plus a supplemental single-basin diagnostic. No new training, evaluation, or rendering performed by this task. Full decision text: `docs/decision_log.md`'s 2026-08-15 entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.20; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-15 closing section.

**Result.** Four candidates (`seq_length` = 12/24/48/72), all other settings frozen at the Embedding-Dropout-A-closed contract (Seed A, `[128,32]` embedding, `hidden_size=128`, `learning_rate=3e-4`, `output_dropout=0.25`, 25k-update cap, six epochs). Natural-support raw-space median NSE, a new common-support-corrected evaluation, true per-basin paired comparisons, and late-window behavior all agree on the same ordering at every evaluated epoch: `seq72 > seq48 > seq24 > seq12`. The common-support correction did not materially change the ranking.

**Hydrograph sanity check.** Frozen 8-basin panel rendered for `seq24`/epoch5, `seq48`/epoch6, `seq72`/epoch5, with the displayed antecedent window widened to 72h (presentational only; frozen event/peak identity never re-selected) so all three candidates' longest tested context is visible together. Consistent with the quantitative ranking; no repeated `seq72`-specific pathology. A supplemental diagnostic confirmed basin `06131200`'s severe extreme-event failure is shared identically across all three rendered sequence lengths — a near-zero-flow basin/model pathology, not a `seq72`-specific defect.

**Decision.** `seq_length=72` becomes the provisional Stage-1 working anchor within the tested 12-72h range — the strongest-performing tested value, not proven to be the final optimum. `seq_length=48` remains the nearest credible alternative. Performance had not clearly saturated by 72h; whether longer context would help further is an open question, deferred to later work. No longer-lookback campaign launched by this entry.

**Comparative-hydrograph convention (new).** For small candidate sets: same frozen event/time window and observed hydrograph, shared axes/scales, all candidates overlaid on one panel; event selection independent of candidate performance and never re-run once frozen; only the *displayed* antecedent window may widen, and only for experiments that specifically vary historical context. Not a mandate that every future panel use a 72h window.

**Revised roadmap.** (1) Reusable Phase-A/HPO campaign infrastructure consolidation — unaffected, still pending. (2) Sequence-Length-A — closed by this entry. (3) Dynamic-input family characterization — next milestone, at the new `seq_length=72` anchor. (4) Phase B joint HPO — still deferred.

**Not done by this entry.** No Moriah/h2o access beyond sync/verification of a previously identified temporary workaround, no new Slurm submission, no evaluation of any sequence length beyond 72h, no dynamic-input-family characterization started, no Phase B started, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no final Stage 1 sequence-length selection beyond the provisional working anchor.

## Stage 1 — Embedding-Dropout-A closed: weak sensitivity over `0.00`-`0.40`, `drop10` retained as provisional anchor, hydrograph sanity check clean, revised Phase-A/Phase-B roadmap adopted (2026-08-13)

Documentation-only closure task recording the completed L.17/L.18 campaign (five real Moriah training runs — `drop10` job 45789423, `drop00` job 45790661, `drop05` job 45790662, `drop20` job 45790663, `drop40` job 45790664 — plus retrospective diagnostic-evaluation jobs 45790996-45791000 and optimizer/update verification job 45791007) and the separately-executed, human-reviewed fixed 8-basin hydrograph sanity check (job 45791211). No training, evaluation, rendering, Moriah/h2o compute, or new analysis performed by this task. Full decision text: `docs/decision_log.md`'s 2026-08-13 entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.19; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-13 closing section.

**Result.** Embedding dropout is weakly sensitive over `{0.00,0.05,0.10,0.20,0.40}` at this Seed-A/25k-cap/6-epoch fidelity; no candidate robustly dominates across epoch-6 median NSE, late-window behavior, paired-basin differences, or the hydrograph review; ranking is cadence-sensitive (`drop00` leads epoch 6, `drop10` has the strongest late-window summary and best single checkpoint, `drop20` is among the most stable late-window candidates); `drop40` shows no validation-performance cliff. Fresh `drop10` and the historical H=128/dropout=0.10 comparator are exactly/deterministically reproducible. `embedding_dropout=0.10` remains the provisional working anchor — not proven optimal, retained because it sits safely inside the broad viable region, has a strong late-window result, and exactly reproduces the historical run. Final selection deferred to Phase B; the tested range must not be aggressively narrowed.

**Hydrograph sanity check.** Frozen 8-basin panel rendered for `drop00`/epoch6, `drop10`/epoch5, `drop20`/epoch6; broad similarity across most basins, basin/event-specific divergences at 3 of 8 basins each implicating a different candidate, no repeated candidate-specific pathology, no contradiction of the quantitative near-tie.

**Revised roadmap (supersedes older wording that permanently excluded sequence length from calibration — see the forward-pointing notes added at this document's 2026-08-05 entry, `docs/decision_log.md`'s 2026-08-05 entry, and `docs/stage1_validation_optimization_foundation.md` Part L.1/L.10; all preserved as historical).** (1) Reusable Phase-A/HPO campaign infrastructure consolidation, including a new durable artifact/evidence self-identification requirement discovered while reviewing this closure's hydrograph evidence (generic filenames/titles become ambiguous once separated from their parent directory — not a defect in, and no regeneration required of, existing evidence). (2) Sequence-Length-A: `seq_length={12,24,48,72}` at the best-supported anchor, now a bounded/calibratable structural parameter. (3) Dynamic-input family characterization. (4) Phase B joint HPO (LR × hidden size × embedding dropout × output dropout).

**Not done by this entry.** No Moriah/h2o access, no Slurm submission, no training or evaluation, no rendering, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout/California data accessed, no final Stage 1 embedding-dropout selection.

## Stage 1 — Embedding-Dropout-A implementation complete, preparation-only validated, ready for Moriah launch review (2026-08-11)

Implementation and local/preparation-only validation task, under unchanged commit `eea9f4c09bbfdb92b757ec4165b0bb61a7b466ba` (branch `master`), following the design freeze immediately below. Full decision text: `docs/decision_log.md`'s topmost 2026-08-11 entry; technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.18; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new implementation subsection.

**Implemented, all 8 items of the design freeze's minimum implementation plan.** `PilotRunSpec.embedding_dropout` override field (additive, default-preserving); `load_pilot_policy()`'s per-profile `statics_embedding.dropout` `0.1` gate made override-aware — **deliberate deviation from the design-freeze plan's wording:** the top-level, policy-wide `embedding_dropout: 0.1` gate remains strict and unchanged (not made override-aware), preferred on independent review as safer since it keeps all non-overridden policy behavior identical; explicit candidate variation reaches the generated config only through `PilotRunSpec.embedding_dropout`, and Embedding-Dropout-A's five new run specs are spliced into the already-loaded/validated base policy in memory, so the committed policy-wide default is never exercised against a dropout-varying entry; `validate_embedding_dropout_override()` + `build_nh_config_mapping()` threading (`[0,1)` bound, `0.00` recorded as explicit `0.0`); `GeneratedConfigBundle`/manifest provenance (`embedding_dropout_override`/`resolved_embedding_dropout`); `build_pilot_run_identity()` extension; `enforce_pilot_embedding_dropout_identity()` continuation-safety guard (persist-on-first-call, compare-and-raise-on-mismatch), following `enforce_pilot_hidden_size_identity()`'s template; closure-splice launcher `scripts/run_stage1_embedding_dropout_range_seedA_closure.py` + `..._moriah.sbatch` (`EMBEDDING_DROPOUT_A_MAX_TARGET_EPOCH=6` fixed, exactly five trainable run_ids, `REFERENCE_RUN_ID` reachable only via `--status-only`); tests across all 8 planned categories.

**Preparation-only validation (real, unmocked, two layers).** The pytest suite's real `prepare_pilot_run_only()` calls for all five candidates against a synthetic package covering the full 2,557-basin development/spatial-holdout union, plus a standalone non-pytest CLI-subprocess audit invoking the real closure-launcher script with `--prepare-only` for all five run_ids. Both confirm: `resolved_embedding_dropout` exactly matches each candidate (`0.0/0.05/0.1/0.2/0.4`); `hidden_size=128`, `learning_rate=3e-4`, `output_dropout=0.25`, seed 967139, `seq_length=24` identical across all five; pairwise config diffs limited to `experiment_name`/basin-list paths/`run_dir`/`statics_embedding`; `training_started`/`evaluation_started`/`wandb_backend_initialized` all `False`.

**Tests.** Focused suites (`test_nh_config_generation.py` 154, `test_pilot_tracking.py` 42, `test_pilot_orchestration.py` 102/5 skipped, `test_pilot_lead06_config.py` 52), 3 dedicated campaign test files (130 passed), wider related-suite (455 passed/17 files), full local regression suite excluding 6 pre-existing torch/neuralhydrology collection-error files: 2070 passed, 5 skipped, 1 pre-existing unrelated Windows file-locking flake (`test_package_audit.py`, `os.rename`/`WinError 5`).

**Not done by this entry.** No embedding-dropout candidate launched, no Slurm job submitted, no real NeuralHydrology training or checkpoint evaluation, no W&B Sweep, no scientific-design change, no hydrograph panel rendered, nothing committed.

## Stage 1 — Embedding-dropout range characterization (Phase-A) design frozen, ready for implementation (2026-08-11)

Documentation-only design-freeze task, under unchanged commit `e5c6679464160e89d597363d1e1ae24d58310893` (verified against local `HEAD` and `origin/master` before this update; clean tracked tree), following the accepted read-only Embedding-Dropout Design Survey earlier in this session. Full decision text: `docs/decision_log.md`'s 2026-08-11 entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.17; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-11 section.

**Design frozen.** Five new run_ids — `emb128x32_seedA_drop00_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop05_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop10_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop20_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_drop40_h128_lr3em4_cap25k_cal` — varying only `embedding_dropout` (`{0.00,0.05,0.10,0.20,0.40}`). Endpoint meaning: `0.00` = no-regularization control; `0.05` = light; `0.10` = inherited historical default (never itself evidence-selected); `0.20` = moderate; `0.40` = a deliberate high boundary intended to probe whether stronger embedding regularization becomes harmful at this Phase-A fidelity — a range characterization, **not** an optimized search grid. Everything else frozen at the LR-A/Hidden-size-A contract: `[128,32]` embedding (tanh activation, shape unchanged), Seed A (967139), `learning_rate=3e-4` fixed, `hidden_size=128` fixed, output dropout 0.25 (untouched), `seq_length=24`, Adam, no scheduler, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin training population, the fixed 400-basin screening subset, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, no continuation beyond epoch 6. Campaign: `embedding_dropout_range_seedA_25k_v001`.

**All five candidates fresh, including `0.10` (binding).** Unlike LR-A's reused `1e-3` reference, no candidate here reuses a historical run — the inherited `0.10` default is retrained fresh for uniform campaign identity/provenance/tracking. The fresh Hidden-size-A H=128 run (`emb128x32_seedA_h128_lr3em4_cap25k_cal`, `embedding_dropout=0.10` already, trained under the tracked-W&B contract) is retained strictly as an optional, read-only reproducibility comparator against the fresh `drop10` candidate — never a sixth member, never a substitute.

**Fidelity reuse + dropout-specific caveat.** Reuses the existing 25k-cap/6-epoch/Seed-A fidelity unchanged. New caveat: dropout can affect optimization speed differently than LR/hidden size, so poor performance at this fidelity is evidence "at this fidelity" only, not absolute rejection — full six-epoch trajectories matter more here than in prior Phase-A axes.

**Evaluation design.** Raw-space median NSE (400-basin screening subset) primary, unchanged; subset remains non-authoritative. Official cadence epochs 3/6; retrospective epochs 1/2/4/5 via the already-qualified `pilot_diagnostic_eval.py`, reused unmodified. Full epoch 1-6 trajectories required for all five candidates. No composite "winner score" and no predefined single winner-selection statistic — consistent with the standing "no single decision statistic" rule.

**Hydrograph rule + explicit non-goal.** The frozen 8-basin `phase_a_validation_hydrograph_panel_v001` panel remains the standing Phase-A sanity check, to be rendered in a later closure task for the provisionally strongest dropout value — not rendered by this entry. Monte-Carlo dropout, stochastic repeated inference, and inference-time-dropout experiments are explicitly out of scope: this campaign characterizes `embedding_dropout` as a training-time hyperparameter only.

**W&B contract.** Adopts the Hidden-size-A standard: default to the reviewed offline-enabled policy, hard-fail a real launch on tracking failure or null-backend resolution, unless explicitly waived.

**Not launched by this entry.** No dropout candidate has been trained, no Slurm job submitted, no code changed — design freeze only. The `embedding_dropout` override plumbing (including making `load_pilot_policy()`'s two hard-equality gates override-aware), continuation-identity guard, and closure-splice launcher/sbatch remain to be implemented in a later, separate task.

## Stage 1 — Hidden-size range characterization (Phase-A) closed; validation-compatible fixed 8-basin hydrograph panel v001 frozen and accepted (2026-08-10)

Documentation-only closure task recording the completed Moriah-executed hidden-size campaign (design freeze `785e631`, four real training runs) and a separately-executed, human-reviewed hydrograph sanity-check panel. No training, evaluation, Slurm job, config/HPO change, or basin reselection performed by this task; only change is a one-line fix to an untracked evidence-assembly script plus a metadata-only `status` field update in an already-committed selection driver script. Full decision text: `docs/decision_log.md`'s 2026-08-10 entry (topmost); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.16; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s 2026-08-10 closing sections.

**Result.** Hidden size is not sharply sensitive over `{64,128,256,512}` at this Seed-A/LR=3e-4/25k-cap/6-epoch fidelity (epochs-4-6 median-of-medians NSE spans only ~0.255-0.278, non-monotonic in hidden size). H=128 is the provisional working anchor (not a final winner); H=64 is a genuine near-tie and a live Phase-B alternative (single best observed median NSE in the campaign, 0.2922 at epoch 6); H=256 a plausible upper useful capacity point; H=512 shows no demonstrated validation benefit and is dropped from the default Phase-B search space. Preferred Phase-B hidden-size support: `{64,128,256}`. Fresh-vs-historical H=128 audit: exact/deterministic reproducibility under the nominally equivalent Seed-A config (not cross-seed evidence). LR×hidden-size interaction unresolved, deferred to Phase B.

**Hydrograph panel.** `phase_a_validation_hydrograph_panel_v001` — 8 frozen basins (`01315000, 06894200, 07165565, 07261000, 08061540, 08072300, 12210900, 14301500`), built from the canonical 400-basin screening-validation population, distinct from the broader train-pool hydrograph atlas. Accepted findings: no systematic H64-vs-H128 hydrological superiority (consistent with the near-tie); modest LR=3e-4 edge over LR=1e-3; shared (not candidate-specific) limitations at basins 01315000/07165565/14301500 and systematic extreme-peak underprediction — none overturn the numerical conclusions. Geographically imbalanced (5/8 basins in `plains_missouri_south_central`), **not** CONUS-representative, not a second optimization objective. Selection status now `"frozen"` (was `"candidate"`); membership/windows unchanged. Standing rule adopted: render this same panel after each future one-dimensional Phase-A milestone as a sanity check only.

**Evidence-manifest bug fixed.** Self-referential checksum entry in `MANIFEST_SHA256.txt` (cosmetic; 72/73 real files always verified clean) fixed by excluding the manifest from its own `find` listing. Corrected packet: 72/72 OK, archive SHA256 `d88990b30b9452080acf44f46b127c8ad042bdab6b73f604f3ae173cc126d104`. Evidence (untracked, gitignored): `.scratch_local/moriah_evidence/phase_a_validation_hydrograph_panel_v001/` and `.tar.gz`.

**Not done.** No sealed-set access, no final Stage 1 hyperparameter selection, no basin reselection, no embedding-dropout implementation or training. **Next:** embedding-dropout design survey; Phase B later revisits LR×hidden-size×dropout jointly.

## Stage 1 — Hidden-size range characterization (Phase-A) design frozen, ready for implementation (2026-08-09)

Documentation-only design-freeze task, under unchanged commit `785e631f0111fd352035b5b234aec4a774f4aa97` (verified against local `HEAD` and `origin/master` before this update; clean tracked tree). Full decision text: `docs/decision_log.md`'s 2026-08-09 entry (the newest, above the W&B qualification entry); technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.15; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s new 2026-08-09 section.

**Design frozen.** Four new run_ids — `emb128x32_seedA_h64_lr3em4_cap25k_cal`, `emb128x32_seedA_h128_lr3em4_cap25k_cal`, `emb128x32_seedA_h256_lr3em4_cap25k_cal`, `emb128x32_seedA_h512_lr3em4_cap25k_cal` — varying only `hidden_size` (`{64,128,256,512}`). Everything else frozen at LR-A's contract: `[128,32]` embedding (not scaled with hidden size), Seed A (967139), `learning_rate=3e-4` fixed for all four (not re-tuned per hidden size), `seq_length=24`, output dropout 0.25, Adam, no scheduler, target `qobs_mm_per_h_lead06`, lead 6h, the fixed 2,307-basin training population, the fixed 400-basin screening subset, `max_updates_per_epoch=25000`, six epochs, one uninterrupted segment, no continuation beyond epoch 6. Campaign: `hidden_size_range_seedA_25k_v001`.

**Fresh H=128, not reused (corrects an earlier proposal).** The campaign trains a fresh `emb128x32_seedA_h128_lr3em4_cap25k_cal` rather than reusing the historical LR-A `3e-4` candidate (which also has `hidden_size=128`) — for uniform campaign identity/provenance/tracking, since the historical run predates this campaign's mandatory tracked-W&B contract and ran with tracking disabled. The historical run is retained read-only as a non-pooled reproducibility comparator only; that comparison is explicitly deferred until after the fresh H=128 run completes.

**W&B contract (new, strict).** The campaign launcher must default to the reviewed offline-enabled policy and must hard-fail a real launch if tracking initialization fails or resolves to backend `null`, unless an explicit human waiver is given — closing LR-A's item (9) operational gap for this campaign going forward.

**Evaluation design.** Official cadence epochs 3/6; retrospective epochs 1/2/4/5 via LR-A's already-qualified `pilot_diagnostic_eval.py`, reused unmodified. Full epoch 1-6 trajectories required in the final packet; no 3/6-only interpretation.

**Caveats recorded.** LR×hidden-size interaction is deliberately untested and deferred to Phase B (LR held fixed, not tuned per hidden size); the fixed `[128,32]` embedding's capacity relative to the recurrent pathway changes across the sweep (not scaled with H) — a deliberate simplification, not an oversight.

**Not launched by this entry.** No hidden-size candidate has been trained, no Slurm job submitted, no code changed — design freeze only. The `hidden_size` override plumbing, continuation-identity guard, `require_tracking` hard-fail contract, and closure-splice launcher/sbatch remain to be implemented in a later, separate task.

## Stage 1 — W&B offline tracking launch-contract qualification implemented and qualified, closing item 12(i) of the LR-A closure entry (2026-08-09)

Implements and qualifies the smallest generic, reusable fix for the LR-A closure entry's item (9)/(12)(i) W&B finding (all four LR-A runs used the disabled default policy, backend `null`, no real run IDs — an operational omission, not a scientific defect). Full decision text: `docs/decision_log.md`'s 2026-08-09 entry (the one above the LR-A closure entry); user-facing detail: `docs/stage1_wandb_user_guide.md` status item 6.

**Built.** `config/stage1_wandb_tracking_policy_offline_v001.yaml` (`enabled: true`, `mode: offline`; committed disabled default unchanged). `scripts/wandb_offline_launch_contract_qualification.py` + `..._moriah.sbatch`: exercises the real `--wandb-policy-path`/`WANDB_POLICY_PATH` launcher contract → real `load_tracking_policy` → real generic `init_tracking_run`, tagged unmistakably non-scientific (`launch_contract_qualification: true`); shares no code with the now-closed LR-A launcher beyond common boilerplate; never imports neuralhydrology/torch, never touches a sealed set. 30 new focused tests (7 script + 23 sbatch structural) plus 1 policy-load test extending `tests/test_wandb_tracking.py`.

**Qualified, real `wandb`, both locally and on Moriah.** Local (Windows, ephemeral venv, `wandb` 0.28.1): run id `em21le9y`, all 9 checks true. Moriah (`glacier` partition, CPU-only, Slurm job `45775192`, commit `fb2d6ae773993e8dd5a8cde65894fda14f5b4df7`, ephemeral venv, commit pin verified): `COMPLETED 0:0` in 00:01:09, run id `8hhayk8n`, all 9 checks true. Both: `backend="wandb"`, `mode="offline"`, non-null run id, real local offline run files created, no network dependency.

**Evidence.** Moriah evidence (720K, 6 files) transferred via `scp -O` to `.scratch_local/moriah_evidence/wandb_offline_launch_contract_qualification_45775192/` (untracked, gitignored), SHA256 verified byte-identical 6/6.

**Future-launch contract (recorded, not enforced by code).** Future real experiment launchers must explicitly provide the reviewed offline policy (or an explicit documented waiver); pre-launch qualification should verify `enabled=true`, `mode=offline`, backend `wandb`, non-null run id.

**Not done.** No hidden-size or other HPO screening; no new training/evaluation; LR-A's launcher/campaign machinery untouched; no scientific config generated by the qualification script.

## Stage 1 — LR-A (bounded learning-rate range characterization) closed: range evidence recorded, `3e-4` adopted as provisional Phase-A working anchor (2026-08-09)

Documentation-only closure task recording the completed, Moriah-executed LR-A campaign (design freeze `f300cb9`, implementation `bc8f253bed9231fc4a98233ffb2b92b16af8f743`, both already merged). No training, evaluation, Slurm job, W&B sync, package generation, or new analysis was run by this task; no source code was modified. Full decision text: `docs/decision_log.md`'s 2026-08-09 entry; technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.14; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s final 2026-08-09 closing section.

**Runs complete.** Four new candidates (`1e-4`, `3e-4`, `3e-3`, `1e-2`) trained on Moriah under the frozen contract (`[128,32]` embedding, Seed A, `max_updates_per_epoch=25000`, six epochs, 150,000 cumulative optimizer updates each); the `1e-3` candidate is the reused historical reference (`emb128x32_seedA_cap25k_cal`), never retrained. All five evaluated at all six epochs (30/30 cells).

**Result (range characterization, not final selection).** Epoch-6 median NSE ordering: `3e-4 (0.268) > 1e-4 (0.259) > 1e-3 (0.253) > 3e-3 (0.178) > 1e-2 (0.021)`. Useful LR region approximately `1e-4`-`1e-3`; `3e-4` adopted as the **provisional Phase-A working anchor** (not a final selected learning rate); `3e-3`/`1e-2` clearly too high for this model family at this fidelity. This is not proof `3e-4` is globally optimal — Phase B will revisit learning rate jointly with other hyperparameters.

**Cadence finding.** A 3/6-only evaluation cadence would have missed the true best-observed checkpoint for all 5/5 candidates; a 2/4/6 cadence recovered it for only 2/5. Future broad HPO should use denser evaluation or a sustained-performance objective, not a single endpoint.

**W&B finding.** All four new runs ran with tracking disabled (default policy, no offline-enabled override supplied) — an operational tracking omission with no effect on scientific validity. Fix planned as the next small increment, not implemented here.

**Evidence.** Durable local copy (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/lr_a_five_lr_evidence_v001/` and `lr_a_five_lr_evidence_v001.tar.gz` (SHA256 `624c5df4e1823e00b00a303a1c577790c3a72005cc217fcee5dc3e65f186f61c`); manifest verification 23/23 files OK.

**Not done by this entry.** No training/evaluation/Slurm/W&B/package-generation work; no source-code change; no generated evidence staged or committed; no final Stage 1 learning-rate selection.

## Stage 1 — LR-A implementation and preparation-only validation complete, ready for Moriah launch review (2026-08-08)

Implementation task following the design freeze immediately below: no Slurm job submitted, no real NeuralHydrology training or checkpoint evaluation, no W&B Sweep, no scientific-design change, nothing committed automatically. Full detail: `docs/decision_log.md`'s "LR-A implementation and preparation-only validation complete" 2026-08-08 entry; technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.13; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s "LR-A implementation complete" 2026-08-08 section.

**Built.** `learning_rate` override on `PilotRunSpec`/`nh_config_generation.py` with explicit manifest provenance; `pilot_diagnostic_eval.py` (all six checkpoints evaluable, off-cadence epochs tagged `retrospective_diagnostic`/non-authoritative, on-cadence epochs tagged `official`, early-stopping state never touched); `scripts/run_stage1_lr_range_seedA_closure.py` + matching `.sbatch` launcher (four new run_ids only, reused `1e-3` reference reachable read-only via `--status-only`); `checkpoint_comparison.py` (N-vs-1-reference table, late-window trajectory summary, cadence-sensitivity view — no composite score, matching the design freeze's "no single decision statistic" rule).

**Validated (preparation-only, real code, no mocking).** All four new candidates' generated configs and generation manifests confirmed to match the frozen LR-A contract exactly and to differ from each other only in `learning_rate` plus unavoidable identity/path metadata — checked against a real synthetic package covering the actual full basin population, not a byte-level diff against the historical `1e-3` reference (which remains external/read-only; see the reuse-equivalence audit's one flagged-not-blocking caveat, still open).

**Not done.** No LR candidate launched, no Slurm job submitted, no real training/evaluation call, no full-population validation, no hydrograph package.

## Stage 1 — LR-A (bounded learning-rate range characterization) design frozen: five-candidate range, all-epoch evaluation gap identified and planned, `1e-3` reuse from existing candidate, multidimensional HPO roadmap recorded (2026-08-08)

Documentation-only design-freeze task (no Moriah access, no Slurm submission, no training/evaluation, no experiment launch in this task), performed under unchanged commit `9b3b56f7dd68e876c9d02c8a6e5993698b0a9437` (verified against local `HEAD` and `origin/master` before this update; clean tracked tree, only pre-existing untracked scratch/report artifacts present). Full technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.12; decision text: `docs/decision_log.md`'s 2026-08-08 entry; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s 2026-08-08 section.

**Design frozen.** Five learning-rate candidates (`1e-4`, `3e-4`, `1e-3`, `3e-3`, `1e-2`), `[128,32]` embedding fixed, Seed A, `max_updates_per_epoch=25000`, fixed six-epoch budget per candidate regardless of trajectory shape, checkpoint every epoch, evaluated at every epoch 1-6 on the existing fixed 400-basin screening set. Purpose: characterize the useful LR region around the current 0.001 baseline and inform checkpoint-cadence/objective design for a later multidimensional HPO phase — explicitly not final LR optimization and not a five-candidate tournament decided by any single statistic.

**Evaluation-path audit.** The official screening wrapper rejects off-cadence epochs (1, 2, 4, 5) by design; the lower-level evaluation primitives it is built from are epoch-agnostic and safely reusable for all six epochs without touching early-stopping state. This is a real but small implementation gap — a diagnostic-evaluation helper — planned but not built by this entry.

**Reuse decision.** The existing `emb128x32_seedA_cap25k_cal` candidate (2026-08-05 embedding-shape neighborhood screening) is reused as the LR-A `1e-3` reference without retraining, on the strength of a field-by-field scientific-equivalence audit and confirmed zero code/config drift since it was generated.

**Not launched by this entry.** No LR candidate has been trained, no Slurm job submitted, no code changed — this is a design freeze only. The four new candidates, the diagnostic-evaluation helper, the closure-splice launcher, and the generalized paired-comparison tool remain to be implemented and then executed in a later, separate milestone.

## Stage 1 — 50k Seed-A embedding-shape comparison closed: `[128,32]` adopted as working default, further embedding-shape exploration paused, bounded learning-rate calibration approved next (2026-08-06)

Documentation-only closure (no Moriah access, no Slurm submission, no training/evaluation, no new experiment launch in this task) recording a completed real Moriah closure run under unchanged commit `a4c5456331d97af61c71167a39bf5a6a0644d1ab` (verified against local `HEAD` before this update; clean tree before editing). Full technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.11; decision text: `docs/decision_log.md`'s 2026-08-06 entry; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s 2026-08-06 section. Evidence: Moriah `/sci/labs/efratmorin/omripo/Flash-NH/evidence/cap50k_closure_comparison_audit_2026-08-06/` and archive `cap50k_closure_comparison_audit_2026-08-06.tar.gz` (SHA256 `9ff1960bf7537da78ea62e5046805c28c0436bd1804395086e12c13c1a347207`); local extracted copy (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/cap50k_closure_comparison_audit_2026-08-06/`.

**Closure completed.** The 2026-08-05 (L.10) "next approved structural phase" ran to completion exactly as designed: the existing Seed-A `[128,64]` trajectory (`emb128x64_seedA_cap_low_cal`, job 45762223, continued from its epoch-6 state) and a new Seed-A `[128,32]` trajectory (`emb128x32_seedA_cap_low_cal`, job 45762224, fresh Seed-A initialization) both reached the fixed epoch-12 closure bound cleanly — exit `0:0`, final status `PAUSED_AT_MAX_TARGET_EPOCH`, physical checkpoints and official screening through epoch 12, no overshoot, no sealed-data access, no W&B sync. Both share Seed A (967139), target `qobs_mm_per_h_lead06`, lead 6 h, `seq_length=24`, `hidden_size=128`, learned FC static embedding, tanh activation, embedding dropout 0.1, output dropout 0.25, Adam `lr=0.001`, NSE-style training loss, `max_updates_per_epoch=50000`, the fixed 2,307-basin training population, and the fixed 400-basin development-validation screening set — differing only in `statics_embedding.hiddens`.

**Official raw-space result (400-basin screening population, median NSE).**

| Epoch | Incumbent `[128,64]` | Challenger `[128,32]` |
|---|---|---|
| 3 | 0.2418 | 0.2480 |
| 6 | 0.2547 | 0.2541 |
| 9 | 0.2367 | 0.2569 |
| 12 | 0.2427 | 0.2464 |

**True per-basin paired result (challenger minus incumbent, 400/400 matched basins, tie tolerance ±0.01).**

| Epoch | Median ΔNSE | Q25 | Q75 | Challenger better | Incumbent better | Tied |
|---|---|---|---|---|---|---|
| 3 | +0.0136 | -0.0293 | +0.0650 | 53.5% | 35.0% | 11.5% |
| 6 | +0.0145 | -0.0294 | +0.0640 | 53.25% | 34.75% | 12.0% |
| 9 | +0.0160 | -0.0330 | +0.0636 | 54.25% | 33.25% | 12.5% |
| 12 | +0.0072 | -0.0447 | +0.0709 | 48.5% | 41.5% | 10.0% |

**Adopted interpretation (cautious).** `[128,32]` is at least comparable to `[128,64]` and shows a small, directionally consistent paired advantage at epochs 3, 6, and 9; the advantage weakens by epoch 12 (median ΔNSE narrows to +0.0072 and the win-rate margin narrows to 48.5%/41.5%, down from roughly 53-54%/33-35% at the earlier epochs). The effect is modest relative to cross-basin heterogeneity — the paired IQR (Q25-Q75) spans roughly 0.10 at every epoch, an order of magnitude wider than the median shift. The comparison rests on one seed only (Seed A, 967139); no independent seed replication was run at this fidelity. Transformed-space training-loss diagnostics (`docs/stage1_lead06_pilot_v001.md`'s 2026-08-06 section) point in the same direction — challenger's training loss is consistently lower than incumbent's across all 12 epochs — but per standing policy this is a training diagnostic only, never the official scientific benchmark.

**Adopted decision: `[128,32]` becomes the working default embedding shape.** Not because it is decisively superior — it is not — but because it is at least as competitive as `[128,64]` on the official raw-space and paired evidence while being more economical (fewer static-embedding parameters). This decision does not imply that static attributes are unimportant, and does not imply that static attributes should be removed — the comparison is between two learned-embedding widths, not between the embedded and raw static pathways (that separate, still-open question is unaffected by this entry).

**Further embedding-shape (width/depth) exploration is paused.** Given the `[128,64]`/`[128,32]`/`[64,32]`/`[256,64]` evidence gathered across the 25k neighborhood screening and this 50k closure, further exploration of this axis now has low expected value relative to other open hyperparameters. This is a pause, not a permanent close — new evidence could reopen it. No model-family switch is proposed by this entry.

**Early-stopping / closure interpretation.** Both trajectories share best official screening epoch 6 under the current early-stopping history (incumbent best value 0.25474, challenger 0.25414); neither met an early-stopping condition (`stopped=false`, `stop_reason=null`) before epoch 12 in either trajectory. Termination at epoch 12 was caused solely by the fixed `CLOSURE_MAX_TARGET_EPOCH=12` closure bound, not by early stopping. Both evidence bundles' generic `continuation_status.next_intended_screening_epoch=15` / `safe_to_continue_automatically=true` fields describe what the unbounded 36-epoch policy would do next — they were never executed and must not be read as a planned or approved continuation.

**Next approved scientific phase (design only, not launched): bounded learning-rate calibration.** `[128,32]` fixed as the working embedding; current baseline learning rate 0.001; exact candidate values not yet frozen (no existing approved document specifies them); same fixed 400-basin raw-space validation contract; staged promotion (coarse fidelity first) rather than running every candidate to epoch 12 automatically. **Not launched by this entry.**

**Operational efficiency item (deferred engineering work, not a blocker).** Each nested NH continuation boundary (`continue_training_from_epochNNN/`) reloaded the full dataset, recalculated target standard deviations, and rebuilt lookup tables and dataloaders, adding roughly 20-40 minutes per boundary against a roughly 4-minute steady-state epoch — approximately 25-45% of total wall time across the two continuation boundaries in this comparison. Quantified from checkpoint-file mtimes (both evidence bundles' `epoch_timing_table` is empty). Recorded as a future optimization target; **not fixed by this entry.**

**Not done by this update.** No Moriah access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout access, no learning-rate experiment implemented or launched.

## Stage 1 — 25k Seed-A embedding-shape neighborhood screening closed: `[128,64]`/`[128,32]` structural survivors, next 50k comparison approved, sequence length reframed as a separate model-family axis, learning-curve/hydrograph standards revised (2026-08-05)

Documentation-only closure (no Moriah access, no Slurm submission, no training/evaluation in this task) recording a completed real Moriah screening batch run earlier in this same session under unchanged commit `5aba586dc4856ecb05945b41d3ff29a34f096cb7` (verified against local `HEAD` and `origin/master` before this update; both identical, clean tree before editing). Full technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.10; decision text: `docs/decision_log.md`'s 2026-08-05 entry; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s 2026-08-05 section. Local evidence (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/embedding_shape_neighborhood_seedA_25k_v001/`.

**Screening closed.** Three new capped-update (`max_updates_per_epoch=25000`) candidates — `emb64x32_seedA_cap25k_cal` (`[64,32]`), `emb128x32_seedA_cap25k_cal` (`[128,32]`), `emb256x64_seedA_cap25k_cal` (`[256,64]`) — were trained and compared against the pre-existing, untouched `emb128x64_seedA_cap25k_cal` reference (`[128,64]`). All four share Seed A (967139), `hidden_size` 128, embedding activation tanh, embedding dropout 0.1, output dropout 0.25, Adam `lr` 0.001, NSE loss, `seq_length` 24, `qobs_mm_per_h_lead06`, the fixed 2,307-basin development-training population, and the fixed 400-basin development-validation screening subset — differing only in `statics_embedding.hiddens`. All three new candidates completed successfully, performed exactly 25,000 optimizer updates in every one of 6 epochs (directly verified from each `optimizer_state_epochNNN.pt` Adam step counter — 25,000/50,000/75,000/100,000/125,000/150,000 cumulative, zero drift), reached 150,000 cumulative updates at epoch 6, created checkpoints 1-6 and no epoch 7, stayed offline in W&B throughout, and accessed no sealed population.

**Provisional interpretation (coarse-screening resolution only).**
1. **No tested candidate shows broad, consistent superiority over the `[128,64]` reference.**
2. **`[128,32]` shows the mildest positive edge**: positive median paired per-basin difference vs. `[128,64]` at 5 of 6 epochs (only epoch 2 slightly negative), but its paired win rate against the reference never exceeds ≈0.53 in any epoch — a plausible challenger, not a demonstrated winner.
3. **`[64,32]` stays broadly close to `[128,64]`**: positive median paired difference at all 6 epochs, but no stable or broad advantage (a one-off epoch-5 spike is not sustained at epoch 6) — no compelling reason to prioritize it further.
4. **`[256,64]` is the weakest tested shape**: negative median paired difference vs. the reference in 4 of 6 epochs, and the lowest official median NSE at both official screening epochs (3 and 6) — provisionally rejected at this 25k structural-screening tier.
5. **The 25k cap remains useful for divergence detection and rejecting clearly weak regions** (it separates `[256,64]` as weakest) **but is not precise enough for fine ranking** among `[64,32]`/`[128,32]`/`[128,64]`, whose paired win rates all sit close to chance.

**Structural survivors for the next phase: `[128,64]` (incumbent) and `[128,32]` (challenger).** Neither is described as the final architecture.

**Next approved structural phase (not yet started): existing Seed-A `[128,64]` trajectory continued to 50k vs. new Seed-A `[128,32]` trajectory at 50k.** Design: `max_updates_per_epoch=50000`, target up to epoch 12, official screening at epochs 3/6/9/12, existing early-stopping policy authoritative (stopping-eligible from epoch 6, minimum improvement 0.005, patience 3 eligible screening events), every epoch saved, retrospective checkpoint evaluation usable diagnostically, no cross-fidelity checkpoint reuse. The new `[128,32]` 50k candidate starts from the original Seed-A initialization; the existing `[128,64]` 50k candidate (`emb128x64_seedA_cap_low_cal`) may continue only within its own unchanged candidate identity and fidelity. **Not launched by this entry.**

**Sequence length reframed (adopted, binding for the current model family).** Sequence length is fixed at 24 for the current model family and is **not** an ordinary near-term tuning-funnel hyperparameter — alternative sequence lengths define separate temporal-context model families (different scientific information, antecedent-memory assumptions, input construction, compute/memory cost, and cross-basin response-time interpretation). A later sequence-length study may compare alternative model families against a mature 24-hour model, but that is not part of the current hyperparameter phase. `docs/stage1_validation_optimization_foundation.md` Part L.1's Stage B dimension list is corrected accordingly. **Further revised (2026-08-13, see this document's 2026-08-13 entry and `docs/stage1_validation_optimization_foundation.md` Part L.19):** the Embedding-Dropout-A closure schedules a dedicated Sequence-Length-A characterization (`seq_length={12,24,48,72}`), reframing sequence length as a bounded, structural/calibratable model parameter — this passage is preserved as historical, not rewritten.

**Revised hyperparameter order within the fixed `seq_length=24` model family:** (1) close embedding structure at 50k (`[128,32]` vs. `[128,64]`); (2) learning rate (bounded contrast around 0.001, exact values not yet authorized); (3) LSTM hidden size (bounded capacity contrast, exact candidates not yet authorized); (4) embedding dropout; (5) output dropout; (6) small integration/interaction checks among independently promising settings; (7) Seed-B confirmation for only the top integrated candidates; (8) uncapped authoritative finalists; (9) a separate, later temporal-context model-family study for sequence length. Ordering rationale: expected scientific/optimization impact, dependency/interaction structure, experimental clarity, and operational cost.

**Learning-curve standard (adopted for future serious-triage/finalist packets).** Training diagnostics: mean training loss vs. epoch and vs. cumulative optimizer updates. Validation/scientific diagnostics: median raw-space per-basin NSE vs. epoch, a p25-p75 (or equivalent) distributional band, `frac(NSE>0)`, and explicit official-vs-retrospective evaluation markers. Transformed-space validation loss may be included only if already available or cheaply/deterministically derivable, and only as a training diagnostic — **never as the official scientific model-selection metric.** The existing scientific rule is preserved: NH training/validation losses are diagnostics in transformed target space; official Flash-NH benchmark metrics remain computed after full inverse conversion to raw m³/s; raw-space screening metrics remain authoritative for candidate selection. Raw-space median NSE must not be labeled "validation loss."

**Hydrograph-demonstration standard (design update; not yet implemented — see `docs/stage1_validation_optimization_foundation.md` Part L.3d).** For future 50k-promoted candidates: a fixed eight-basin compact panel with basin area (km², authoritative basin-area field) in every title; basin-average hourly MRMS QPE precipitation (mm h⁻¹) as blue bars descending from a secondary right-hand axis (zero at top, increasing downward); rainfall plotted at its physical valid time, observations at physical discharge time, lead-6 predictions at their target valid time (no artificial six-hour shift); matched time windows/discharge limits/precipitation limits/plot conventions across compared candidates; a compact-panel metrics table; and a short interpretation covering peak magnitude/timing, false peaks, recession, baseflow, basin-specific bias, and rainfall-runoff timing. The full 24-basin atlas remains reserved for ambiguous cases, integrated candidates, or authoritative finalists — not required for every 50k candidate. Cadence: 25k coarse screening uses strategic metrics/learning curves only (no routine hydrograph package); 50k serious triage uses the compact panel + compact metrics + short interpretation; integrated/uncapped finalists use the compact panel + full 24-basin atlas + standardized 6-8 figure package + comprehensive summary.

**W&B status (already-qualified capability only; nothing new qualified by this entry).** Offline W&B remains the operational mode for all four screening runs above (`tracking_generation=g1`, no `wandb sync` run for any of them); the previously-qualified controlled post-run sync (`docs/stage1_wandb_user_guide.md` §17) covers two other, unrelated single-segment runs and is unaffected by this entry; the private project remains entity `omri-porat1-huji`, project `flashnh-stage1`; W&B stays the experiment-index/comparison interface, not scientific authority; online training and multi-segment offline-run reconciliation remain unqualified; no automatic sync or `--sync-all` workflow is approved.

**Not done by this update.** No Moriah access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no generated evidence committed or staged, no sealed temporal-test/spatial-holdout access. The next approved 50k comparison (`[128,64]` continuation vs. new `[128,32]`) is approved in design only and has not been launched.

## Stage 1 — `max_updates_per_epoch` capped-update calibration complete: mechanism qualified, provisional fidelity workflow adopted, static embedding reopened as a bounded hyperparameter family (2026-08-04)

Documentation-only closure (no Moriah access, no Slurm submission, no training/evaluation in this task) consolidating three real Moriah calibration exercises run earlier in this same session under unchanged commit `ac98f6b3ad9b1687a26a7509f98a02df3c06381b`: (1) an uncapped-reference/two-cap calibration (`cap_learning_diagnostics_v001`), (2) a matched raw-vs-embedded 50k comparison (`emb50k_architecture_diagnostic_v001`), and (3) a four-candidate parallel batch at 25k/50k caps across both static pathways and both seeds (`cap_parallel_batch_v001`). Full technical detail: `docs/stage1_validation_optimization_foundation.md` Part L.9; decision text: `docs/decision_log.md`'s 2026-08-04 entry; candidate-level detail: `docs/stage1_lead06_pilot_v001.md`'s 2026-08-04 calibration section. Local evidence (untracked, gitignored, never staged): `.scratch_local/moriah_evidence/{cap_learning_diagnostics_v001,emb50k_architecture_diagnostic_v001,cap_parallel_batch_v001}/`.

**Mechanism: operationally qualified.** Across all runs above (uncapped reference, 100k/50k initial caps, 25k/50k parallel batch, raw and learned-embedding static pathways, Seed A 967139 and Seed B 1729, sequential and parallel GPU execution), the configured cap matched the actual per-epoch optimizer-update count exactly, every epoch, verified from each run's own persisted `optimizer_state_epochNNN.pt` step counter (never inferred from wall time or logs). Run-identity isolation, per-epoch checkpointing, continuation-cap safeguards, screening, evidence-bundle generation, and offline W&B all behaved as designed; no scientific hyperparameter, split, early-stopping, or sealed-population access was affected. The true full-population uncapped optimizer-updates-per-epoch count is now measured: **237,298** (Seed A, raw pathway, real Moriah NeuralHydrology 1.13) — this closes the measurement gap previously left open in Part L.5/L.8.

**Performance interpretation: coarse screening only, not fine ranking.** Median per-basin raw-space NSE, `frac(NSE>0)`, and `frac(NSE<-1)` stayed broadly coherent across every capped candidate and every fidelity tested (25k/50k/100k, both pathways, both seeds) — no divergence, collapse, or runaway gain at any epoch. But true per-basin paired differences (matched by basin, not epoch-aggregate deltas) are consistently wider than the aggregate/architecture/seed effects under study: e.g. the four-candidate batch's epoch-6 Seed-A cap-sensitivity comparison (25k vs the protected 50k reference) shows a raw-pathway median paired diff of +0.0108 (400/400 finite pairs, p25/p75 -0.037/+0.064, 56.5% of basins favoring the 50k reference) and an embedded-pathway median paired diff of -0.0092 (55% favoring 25k) — small, sign-inconsistent aggregate effects sitting well inside a roughly 0.10-wide paired IQR. **Capped runs are therefore useful for coarse rejection/triage, not fine ranking; capped performance must not be read as proof that fewer updates are scientifically superior, and capped checkpoints must not be promoted to authoritative full-fidelity trajectories.**

**Runtime interpretation: fixed costs dominate; do not assume linear wall-time scaling.** Halving the per-epoch update budget (50k reference to 25k) roughly halved training-loop optimizer work, but total Slurm-elapsed time through epoch 6 improved by only ~12-18% in the two matched pairs available (raw: 2625.16s vs 3213.3s, 18.3% faster; embedded `[128,64]`: 2657.5s vs 3020.2s, 12.0% faster) — validation, startup, and checkpointing overhead are a large, largely fixed share of total elapsed time and do not shrink with the update cap.

**Provisional fidelity workflow (adopted, not binding as a final scientific method).** 25k = first-pass coarse rejection; 50k = second-stage triage for plausible candidates; uncapped/full fidelity = finalists only. Safeguards: each fidelity is a distinct run identity; a promoted candidate restarts from its original seed at full fidelity, never continuing from a capped checkpoint; capped results remain provisional; only full-fidelity finalists may support a final architecture decision. **This is a provisional workflow decision, not a final scientific result.**

**Evaluation cadence (adopted for the current diagnostic phase only).** Official screening at epochs 3/6/9/etc. and current early-stopping semantics are preserved; every epoch is still saved; retrospective, diagnostic-only per-epoch (1/2/4/5) evaluation is used selectively for close/promising/puzzling/new-family candidates during this structural-calibration phase, and must never feed back into authoritative early-stopping or checkpoint-selection state. For later routine broad campaigns, every-epoch retrospective evaluation is **not** automatic for every 25k candidate — routine coarse rejection keeps the lighter official cadence only.

**Static embedding: still open, reframed as a bounded hyperparameter family.** The matched 50k raw-vs-`[128,64]`-embedded comparison (Seed A, identical settings otherwise) shows the embedded pathway with a modest directional edge across most of epochs 1-6 (per-basin win share favors embedded at every epoch, narrowing by epoch 6 to 44.25%/42.25% raw/embedded with a median paired diff of only -0.0025) — but basin-level spread (IQR ~0.35-0.37) is an order of magnitude larger than this aggregate gap. **Raw and learned `[128,64]` embedding remain close; direction and magnitude vary with epoch, seed, and fidelity; this is not a resolved comparison.** Static embedding architecture is now treated as a bounded hyperparameter family (raw; `[64]`; `[128]`; `[128,64]`), not a settled raw-vs-embedded question. **Next approved, not-yet-started structural batch:** one-layer `[64]` and one-layer `[128]` embeddings, Seed A, 25k cap, compared against the existing Seed-A raw/`[128,64]` references — embedding activation (tanh), embedding dropout (0.1), output dropout (0.25), `hidden_size` (128), learning rate (0.001), and all data/split settings held fixed. No dropout/learning-rate/hidden-size/broad-HPO tuning is in scope until this shape axis narrows. **These runs have not started.**

**Strategic review packet standard.** A 7-component compact-evidence-bundle standard for *future* structural-comparison tasks was added to `docs/decision_log.md` (not applied retroactively to the runs above): `PROVENANCE.json`, a per-candidate/per-epoch metrics table, true basin-paired comparison stats, a runtime/updates table, a config-diff matrix, 6 compact plots, and a `strategic_summary.md`. Compact tables/summaries are authoritative for strategic review; plots are diagnostic aids; large checkpoint/pickle/W&B-binary files are excluded from the local packet by default.

**Not done by this update.** No Moriah access, no Slurm submission, no training or evaluation, no production code/tests/config/policy-YAML change, no numerical cap adopted for production use, no generated evidence committed, no sealed temporal-test/spatial-holdout access. The next embedding-shape batch (`[64]`/`[128]`, Seed A, 25k) is approved in direction only and has not been launched.

## Stage 1 — W&B tracking qualification status (documentation + tests + local no-network smoke only) (2026-08-02)

W&B tracking (`src/baseline/wandb_tracking.py`,
`src/baseline/pilot_tracking.py`) ahead of possible live use on
`raw_seedA`, per the adoption sequencing in
`docs/stage1_validation_optimization_foundation.md` Part L.4. No training,
evaluation, Moriah/h2o access, Slurm submission, online W&B use, sweep,
`raw_seedA` launch, or repository staging/commit occurred.

**Status, precisely.** Stage (1) wrapper contract — fake-backend pytest
only (`tests/test_wandb_offline_qualification.py` + integration coverage
in the tracking/orchestration test files) — **qualified**. Stage (2) real
package, offline mode — real, installed **wandb 0.28.1**, two independent
OS processes, no network, no API key
(`scripts/wandb_real_offline_qualification_smoke.py`) — **qualified**.
Stage (3) online mode — **not qualified**. Stage (4) sweeps — **not
implemented**. Two failure-mode gaps (backend-call failure isolation;
stable run identity across bounded Slurm continuations, including a
`tracking_generation` fix for a deliberate restart-from-scratch) were
found and fixed in both wrapper modules. One prior assumption was
corrected by the real-package evidence: offline `resume="allow"` does not
locally continue a prior run directory; each invocation gets a fresh local
directory, and reconciliation happens only server-side at `wandb sync`
time. Wrapper default is unchanged: `enabled: false` / `mode: disabled`.
`raw_seedA` remains the next scientific candidate; this update does not
launch it and does not itself decide to enable tracking for it.

Full technical detail and scope limits:
`docs/stage1_validation_optimization_foundation.md` Part L.4. Concise
decision/rationale: `docs/decision_log.md`'s two 2026-08-02 W&B entries
(top of file). User-facing guide: `docs/stage1_wandb_user_guide.md`.
Candidate-specific integration status: `docs/stage1_lead06_pilot_v001.md`'s
"W&B tracking" section.

**Next step:** none launched by this update. `raw_seedA` remains the
preferred next Stage A candidate, pending separate review/launch decision.

## Stage 1 lead-6 pilot — `emb128x64_seedA` real 24-basin hydrograph-atlas evaluation + rendering complete, visual review adopted (2026-08-02)

Real Moriah execution (not documentation-only): a disposable, evaluation-only
derivative of `emb128x64_seedA`'s selected epoch-6 checkpoint (same weights,
same fitted scaler, same config, never retrained) was built and evaluated
against the fixed 24-basin hydrograph atlas for the validation period only
(job `45729427`, `PASS`), then rendered into 24 individual atlas panels plus
a deterministic 8-basin compact panel (job `45729449`, `PASS`), reusing the
existing rendering tooling and raw-space conversion/metric code unchanged.
Original run directory, checkpoint, scaler, config, and the ~400-basin
screening validation results pickle are verified byte-identical before and
after. **Diagnostic/visualization only** — not authoritative for checkpoint,
architecture, or hyperparameter selection, and not a replacement for the
provisional ~400-basin screening result.

**Adopted visual interpretation (diagnostic observation, not formal proof).**
Genuine hydrologic signal, with many predicted events in approximately the
correct temporal neighborhood and no obvious universal six-hour displacement
or global raw-space conversion failure — but performance remains weak and
hydrologically inconsistent: large observed peaks are commonly attenuated,
some basins show false/exaggerated predicted peaks, recession/baseflow
behavior is often poor, and bias varies strongly by basin. Supports
continuing structural optimization; does **not** establish model adequacy,
architecture superiority, full development-validation performance, or final
Stage 1 readiness. The atlas's aggregate median NSE (≈0.14) is not
representative of the ~400-basin screening metric.

**No sealed-set access, no full-population evaluation, and no
model-selection change resulted from this update.** `raw_seedA` remains the
preferred next Stage A structural candidate; W&B offline-mode qualification
remains the immediate next operational preparation before that launch.
Full technical/operational detail: `docs/stage1_validation_optimization_foundation.md`
Part L.3c; full decision text: `docs/decision_log.md`'s 2026-08-02 entry
(same date, above the roadmap entry below); full evidence write-up
(untracked): `reports/stage1_validation_optimization_foundation_v001/part_l_atlas24_eval_emb128x64_seedA_v001/`.

**Next step:** none launched by this update. `raw_seedA` remains the
preferred next Stage A candidate, pending separate review/launch decision.

## Stage 1 lead-6 pilot — post-`emb128x64_seedA` roadmap: Stage A/Stage B, hydrograph timing, W&B sequencing, multi-fidelity direction (2026-08-02)

Documentation-only roadmap patch, written after `emb128x64_seedA`'s
completion below. Full text: `docs/decision_log.md`'s 2026-08-02 entry;
full framing: `docs/stage1_validation_optimization_foundation.md` Part L;
pilot-specific next step: `docs/stage1_lead06_pilot_v001.md`'s "Current
status and next step" section.

**Adopted, binding.** Stage A (this six-run structural pilot) is distinct
from Stage B (proper HPO, deferred) and is not a hyperparameter sweep.
Preferred next candidate: `raw_seedA` — not a launch authorization; the
remaining four runs are reviewed between candidates, not auto-launched.
Hydrographs move earlier as an early diagnostic, not a mandatory gate.
W&B adoption is sequenced (tracking → offline test → live → sweeps after
Stage B freezes); repository code stays authoritative, never W&B.
Preferred multi-fidelity mechanism: NeuralHydrology's
`max_updates_per_epoch`. Full framing and rationale:
`docs/stage1_validation_optimization_foundation.md` Part L (linked above).

**Provisional, not binding.** Fidelity fractions (low ≈10-15%, medium
≈25-50%, full uncapped) and the screening-only/restart-from-seed
capped-update recommendation are starting points only — the real
full-epoch update count is unresolved against Moriah NeuralHydrology 1.13,
and capped-update stopping/promotion semantics remain an open design item.
Full caveats and open questions: Part L.5-L.6 of the same document.

**Not done by this update.** No run launched or reviewed as a result of
this entry; no hydrograph generated; no W&B tracking enabled; no
`max_updates_per_epoch` value set anywhere in the repository; no code,
config, or Slurm script changed.

## Stage 1 lead-6 optimization pilot — `emb128x64_seedA` candidate complete: continuation adopted, epochs 12 and 15 screened (job 45722908) (2026-07-30)

The production `pilot_accepted_continuation.json` manifest (real SHA-256
hashes, filename-bound to each entry's own key epoch per the trust-binding
correction) was used in job `45722908` (partition `catfish`, source commit
`af8945d04451d7699ab54b13082eaf870f04f28e`, elapsed `00:10:34`, `COMPLETED`,
exit `0:0`) to adopt the existing epoch 6→15 continuation with **no
retraining**; epochs 12 and 15 were evaluated sequentially. Final screening:
epoch 6 median NSE `0.20454161610527344` (best), epoch 9
`0.18124855313577198`, epoch 12 `0.1993193615763258`, epoch 15
`0.17125263282608943` — no improvement after epoch 6, so early stopping
fired at epoch 15 (`patience_exhausted`). **Epoch 6 is the selected
checkpoint for the `emb128x64_seedA` candidate only**, not the final Stage 1
production model — that requires comparing all six run specifications in
the wider optimization campaign, which is the next phase. Sealed
temporal-test and spatial-holdout populations were not accessed. This
closes the continuation-repair/adoption sequence described in the entry
below. Full detail: `docs/decision_log.md`'s 2026-07-30 closure entry;
`docs/stage1_lead06_pilot_v001.md`'s "Fifth Moriah result" section.

## Stage 1 lead-6 optimization pilot — `emb128x64_seedA` epoch 6→15 continuation: provenance review + explicit adoption mechanism (2026-07-30)

Direct inspection of the real job-45705457 continuation evidence
(`flashnh_emb128x64_seedA_continuation_evidence_2026-07-29.txt`) confirmed
epochs 7-15 come from one single, uninterrupted `Continue training from
epoch 6` invocation at the frozen pilot config — **conditionally safe to
adopt**. A narrow, run-specific adoption mechanism was then implemented in
`src/baseline/pilot_orchestration.py`: a strictly opt-in
`pilot_accepted_continuation.json` manifest (base run directory, never
committed, no general CLI override) pins one epoch's model+optimizer
checkpoint by SHA-256; `_advance_chunk_via_continuation` consults an entry
only when that epoch is the exact chunk currently being resolved, so an
accepted epoch 15 is never consulted while epoch 12 is still due, and stays
unused if early stopping fires at epoch 12. 10 new focused tests added
(`tests/test_pilot_orchestration.py`, 44 passed total). See
`docs/decision_log.md`'s 2026-07-30 entry for the full provenance verdict and
manifest contract, and `docs/stage1_lead06_pilot_v001.md` for the schema.
**Superseded:** the real epoch-12/epoch-15 SHA-256 hashes were subsequently
filled in and the manifest used in a real Moriah adoption/screening run —
see the closure entry above, "`emb128x64_seedA` candidate complete."

## Stage 1 lead-6 optimization pilot — real Moriah verification (job 45718742): launcher classification fix confirmed, rerun-idempotency defect found and fixed (2026-07-30)

Slurm job `45718742` (partition `catfish`, source commit
`7c6b02a599b885682a97081a3f166d97097bd4ec`, elapsed `00:03:17`, no stderr)
confirmed the previous launcher-status fix works: the launcher correctly
classified the run as `BLOCKED_MANUAL_REVIEW_REQUIRED`
(`pilot_final_status: blocked_continuation_overshoot_conflict`,
`safe_to_continue_automatically: false`, overshoot epochs 10-15, exit code
1). **No training occurred; scientific state was not modified.** But
before reaching that clean overshoot block, the Python pilot process
crashed: `PilotEarlyStoppingError: epoch 6 is not after the last recorded
epoch 9 -- out of order`, from `run_pilot() -> run_pilot_chunk() ->
record_screening_event(epoch=6)`. Root cause: `run_pilot()` always
restarts its chunk walk from epoch 6 on every call, and the screening
loop had no check for an epoch already present in this run's persisted
`pilot_orchestration_state.json` (`logged_screening_epochs: [3, 6, 9]`),
so it re-fed already-screened epoch 6 into the early-stopping state
machine after the persisted history's last entry had already advanced to
epoch 9. Fixed narrowly in `src/baseline/pilot_orchestration.py`: an
already-logged screening epoch is now skipped outright (no
re-evaluation, no re-record), with a light consistency check against the
reloaded early-stopping history so genuinely inconsistent state is never
silently skipped. New focused test
`test_run_pilot_end_to_end_rerun_of_fully_screened_earlier_chunks_is_idempotent`
reproduces job 45718742's exact shape; verified to fail with the real
job's exact error before the fix and pass after it, with both persisted
state files unchanged. **No further Moriah run should occur until this
narrow local rerun-idempotency fix is committed.**

## Stage 1 lead-6 optimization pilot — real Moriah recovery (job 45718473): correct scientific recovery, launcher status-propagation defect found and fixed (2026-07-30)

Recovery job `45718473` (partition `catfish`, one L4 GPU, elapsed 00:08:12,
`COMPLETED`/exit 0:0) ran the continuation-nesting/additive-epoch fix
described below against the real `emb128x64_seedA` artifact. Scientifically
correct: no training occurred, the existing
`continue_training_from_epoch006/model_epoch009.pt` checkpoint was reused,
epoch 9 was screened and logged exactly once (median per-basin raw-space
NSE `0.18124855313577198`), epoch 6 remains best (`0.20454161610527344`),
`events_since_best_improvement: 1`, `stopped: false`, and overshoot
checkpoints 10-15 remain preserved and untouched.

However the launcher (`scripts/run_stage1_lead06_pilot_moriah.sbatch`)
reported an internally inconsistent result: `status: COMPLETED`,
`pilot_final_status: null`, `blocked_reason: null`, alongside a correctly
computed `safe_to_continue_automatically: false` and
`overshoot_epochs: [10, 11, 12, 13, 14, 15]`. Root cause: the pilot CLI's
primary stdout JSON was unavailable when the launcher read it, so the
launcher's own documented fallback path (computing status fields directly
from on-disk state via `compute_pilot_status_fields`) correctly restored
`overshoot_epochs`/`safe_to_continue_automatically`, but left
`pilot_final_status`/`blocked_reason` as `None` — and the launcher's
classification only branched on `pilot_final_status`, so it fell through to
`elif pilot_status == 0: COMPLETED`. Confirmed by direct code reading that
`pilot_orchestration.run_pilot()` itself already propagates a blocked
chunk's `final_status`/`blocked_reason` correctly through its own return
value (new end-to-end test,
`test_run_pilot_end_to_end_propagates_blocked_continuation_overshoot_conflict`
in `tests/test_pilot_orchestration.py`) — the loss was isolated to the
launcher's fallback classification, not to `run_pilot()`.

Fix (local only, not yet re-run on Moriah): the launcher's fallback now also
derives `pilot_final_status = 'blocked_continuation_overshoot_conflict'` and
a non-null `blocked_reason` whenever the fallback-computed
`safe_to_continue_automatically` is `False` with a non-empty
`overshoot_epochs`, reusing the exact status string
`pilot_orchestration.run_pilot()` already uses for this condition; the pilot
CLI (`scripts/run_stage1_lead06_pilot.py`) now also exits `1` (the
launcher's own existing "needs a human" convention) when `final_status`
is `blocked_continuation_overshoot_conflict`, rather than always exiting 0.
No training, evaluation, metric, stopping, checkpoint, or overshoot logic
changed. Two new behavioral tests in `tests/test_pilot_sbatch_launcher.py`
extract and execute the launcher's status-classification snippet standalone
(no Slurm) against job 45718473's exact on-disk shape, confirming it now
reports `BLOCKED_MANUAL_REVIEW_REQUIRED` (not `COMPLETED`), and that an
ordinary completed/stopped run is unaffected. **No further Moriah job
should run until this local status-propagation fix is committed** — a
resubmission before that would repeat the same misleading `COMPLETED`
report on the next blocked chunk. Full detail: `docs/decision_log.md`'s
2026-07-30 status-propagation entry.

## Stage 1 lead-6 optimization pilot — second qualification-run failure, continuation-nesting/epoch-semantics corrected (2026-07-30)

The resumed Moriah job (`45705457`), continuing `emb128x64_seedA` from
epoch 6 toward the epoch 9 chunk boundary, exposed a second, independent
orchestration bug on top of the one below. Root cause: NH's `continue_run`
unconditionally nests output into a new
`continue_training_from_epoch{start:03d}/` subdirectory on every call, but
the original chunk-continuation code treated the overlay's `epochs:` key as
an absolute target epoch rather than additive relative to the resumed
checkpoint. Told `epochs: 9` while resuming from checkpoint 6, NH trained 9
*more* epochs (additive 6+9=15), leaving
`continue_training_from_epoch006/model_epoch007.pt`-`model_epoch015.pt` on
disk with no valid epoch-9 screening result.

Fix (local only, not yet re-run on Moriah), entirely within
`src/baseline/pilot_orchestration.py`: `TrainChunkRequest` now separates
`current_epoch` (checkpoint resumed from), `additional_epochs` (additive
count for this chunk), and `logical_target_epoch`
(`current_epoch + additional_epochs`); a new
`discover_physical_checkpoints()` recursively inventories checkpoints
across the base run directory and arbitrarily-nested continuation
directories, failing loudly on any duplicate epoch claim;
`resolve_trusted_chunk_checkpoint()`/`untrusted_overshoot_epochs()`
distinguish a checkpoint this pilot's own chunk sequence produced from one
that merely exists on disk at the right epoch under untrusted
circumstances; the shared `_advance_chunk_via_continuation()` helper
resumes from a trusted checkpoint idempotently, blocks with a
manual-review reason if untrusted checkpoints already occupy the target
range, or blocks with an already-exists reason if NH's target continuation
directory exists but is empty/incomplete — never silently retraining over
existing files or guessing which checkpoint is authoritative;
`compute_pilot_status_fields()` now reports four distinct fields
(`highest_physical_checkpoint_epoch`, `highest_screened_epoch`,
`next_intended_screening_epoch`, `overshoot_epochs`,
`safe_to_continue_automatically`) consumed identically by the Slurm
launcher and evidence bundle. Applied to the exact real job-45705457
evidence, the corrected orchestration safely recovers and screens exactly
epoch 9 (no retraining, no manual checkpoint movement required) and halts
any further automatic continuation past epoch 9 with a blocked status
rather than resuming from the wrong checkpoint or retraining over the
preserved 10-15 checkpoints. No scientific
hyperparameter, split, screening-membership, or early-stopping policy
changed. Eight pilot test files now carry 146 tests (was 125), all passing
— including 6 new low-level checkpoint-discovery/trust unit tests, 2 new
direct unit tests of `_continuation_overlay` (the overlay-dict helper
extracted from `default_train_chunk` during self-review, since that
function had no direct test coverage of its own before), and a full
end-to-end reproduction of the real job-45705457 evidence shape; full
suite re-run: 1173 passed, same 6 pre-existing `neuralhydrology`/`torch`
import-only collection errors as before (expected in this local
environment), 1 Windows file-lock flake in an unrelated, untouched
package-builder test confirmed to pass in isolation — zero regressions
attributable to this work. One residual risk flagged but not resolved (the
`continue_from_epoch` NH-Config-property claim is unverified locally; see
`docs/decision_log.md`'s 2026-07-30 entry). Full detail: `docs/stage1_lead06_pilot_v001.md`'s
"Second Moriah failure and continuation-nesting/epoch-semantics correction"
section and `docs/decision_log.md`.

**Current status: epoch-9 recovery is safe; further training is not.**
`emb128x64_seedA` remains paused after epoch 6. **Superseded:** see the
"`emb128x64_seedA` candidate complete" entry above (job `45722908`) —
`emb128x64_seedA` is now complete, epoch 6→15 was adopted without
retraining, and early stopping fired at epoch 15.
`continue_training_from_epoch006/model_epoch009.pt` sits in exactly the
directory this pilot's own chunk sequence would produce, so it is trusted:
one controlled recovery invocation of the corrected orchestration reuses
that checkpoint, screens epoch 9, and records the event — no retraining,
no manual checkpoint movement/deletion required first. Continuing training
past epoch 9 is not yet safe while checkpoints 10-15 remain in the
existing continuation layout — those stay preserved, untouched,
scientifically-unused artifacts, and `safe_to_continue_automatically=False`
blocks any further 9→12 chunk attempt pending a later decision. This
epoch-9 recovery has not been executed on Moriah; it is expected behavior
of the locally tested repair only, and no resume has been submitted since
this correction. The other five pilot runs have not started.

## Stage 1 lead-6 optimization pilot — qualification run paused, orchestration corrected (2026-07-29)

The pilot's first real Moriah job, `emb128x64_seedA` (Slurm job 45695059),
trained successfully through epoch 6 (checkpoints + optimizer states 1-6
intact, peak RSS ~96.4GB) but then failed post-training with
`NHSeedEvaluationError: missing validation results pickle`. Root cause:
NH's in-training `validate_every: 3` validation does not reliably persist
`validation/model_epochNNN/validation_results.p`, but
`pilot_orchestration.py` assumed it always did. Confirmed by a separate
evaluation-only job (45698612) that explicitly produced both epoch-3 and
epoch-6 result pickles (400 basins each, ~84.6MB each; 11:34 elapsed,
~1.96GB peak RSS on an L40S — a single observation, not a general resource
requirement).

Fix (local only, not yet re-run on Moriah): `pilot_orchestration.py` now
calls a new `ensure_validation_results()` before every screening
checkpoint, which reuses an existing result pickle unchanged or explicitly
invokes NH evaluation (`default_evaluate_checkpoint`, mirroring
`scripts/run_stage1_nh.py`'s `eval` subcommand) via an injectable
`evaluate_checkpoint_fn` seam, then fails loudly if the pickle still isn't
produced. `nh_seed_evaluation.period_results_path()` is now the single
canonical helper for the result-pickle path. No scientific hyperparameter,
split, screening-membership, or early-stopping policy changed. Eight pilot
test files now carry 125 tests (was 95, then 124, then 125 after a
pre-commit adversarial review added one more focused test for a
repeated-call logging-handler leak found and fixed during that review),
all passing; full suite re-run after the adversarial review: 1155 passed,
0 failed, same 6 pre-existing `neuralhydrology`/`torch` import-only
collection errors as before (expected in this local environment) -- zero
regressions attributable to this work; the 2 Windows file-lock flakes in
unrelated, untouched package-builder tests seen in the prior run did not
reproduce this time (load-dependent race, not evidence of a fix). Full
detail:
`docs/stage1_lead06_pilot_v001.md`'s "Moriah workflow-qualification run and
orchestration correction" section and `docs/decision_log.md`'s adversarial-
review entry.

**Current status: not complete.** `emb128x64_seedA` remains paused after
epoch 6 pending a resumed Moriah job with the corrected orchestration; no
resume has been submitted. The other five pilot runs have not started.
**Superseded:** see the "`emb128x64_seedA` candidate complete" entry above
(job `45722908`) — `emb128x64_seedA` is now complete, epoch 6→15 was
adopted without retraining, and early stopping fired at epoch 15.

## Stage 1 lead-6 optimization pilot — implementation and tests complete (2026-07-27)

Local implementation-only increment, opened immediately after the
validation-and-optimization foundation phase below. **No Moriah job has
been submitted, no training has been run, and no temporal-test or
spatial-holdout data has been accessed.** Full documentation:
`docs/stage1_lead06_pilot_v001.md`; machine-readable run matrix:
`config/stage1_lead06_pilot_v001.yaml`.

Delivered: a closed six-run pilot matrix (raw static concatenation vs. a
learned FC static embedding in three shapes `[128,64]`/`[64]`/`[128]`,
crossed with two seeds — historical Seed A 967139 recovered read-only from
the frozen seed run's own config, and Seed B 1729) built entirely on the
seed run's frozen hyperparameters, with no seq_length/batch_size/lr/
scheduler/hidden_size/dropout variation and no EA-LSTM or automated sweep;
a pilot-specific 36-epoch early-stopping sub-cap layered on top of the
unmodified, still-binding general early-stopping policy (`max_epoch_budget`
40) via `src/baseline/pilot_early_stopping.py`, restart-safe with
idempotent-replay/contradictory-replay handling; a provisional-screening-
subset evaluation interface with epoch-3-diagnostic / epoch-6-stopping-
eligible cadence classification and sealed-population rejection; a
full-population validation readiness interface (not yet exercised against
a real run); an optional, disabled-by-default W&B tracking wrapper with a
confirmed-safe failure-downgrade path; a compact, checkpoint-byte-free
evidence bundle writer; a bounded-chunk restart-safe orchestration driver;
a CLI wrapper and a Slurm sbatch launcher (both prepared, neither
submitted/executed — the launcher's correctness was checked only by static
text inspection and a `bash -n` syntax check). Eight new focused test
files, 95 tests, all passing; full pre-existing repository suite re-run
alongside them with zero regressions attributable to this work (3
Windows file-lock flakes in unrelated, untouched package-builder tests
confirmed to pass in isolation; 6 pre-existing `neuralhydrology`/`torch`
import-only collection errors, expected in this local environment).

**Not done in this increment:** no Moriah connection, no Slurm submission,
no training, no full-population evaluation, no temporal-test or
spatial-holdout access, no change to the certified Compact Scientific
Package or canonical split membership, no screening-subset regeneration,
no hydrograph atlas, no automated sweep, no EA-LSTM work, nothing generated
by this pilot committed. The first job this pilot will eventually run is
`emb128x64_seedA` (the workflow-qualification run) — prepared, not
launched.

## Stage 1 validation and optimization foundation — Parts A-K complete (2026-07-26)

Design/tooling/documentation foundation phase, opened immediately after the
seed-run closure below. **No training run was launched in this phase.**
Full index: `docs/stage1_validation_optimization_foundation.md`; evidence:
`reports/stage1_validation_optimization_foundation_v001/` (untracked).

Delivered: seed percentile-diagnostic closure — the center of the NSE
distribution (p25-p99) was effectively flat across all 11 epochs, while
lower-tail percentiles (p1/p5) were unstable and non-monotonic; supports the
adopted early-stopping policy without yet justifying making it more
aggressive from one raw-static run (Part A); confirmation that the seed run
used raw static-attribute concatenation, not a learned embedding (Part B,
static-pathway audit); a **deterministic provisional hydrograph-atlas
selection v001** — selection/event-design tooling complete, 24-basin
realization balanced by skill stratum/area class/east-west geography; the
final observed-vs-predicted atlas is not yet generated and the realization
may be revised when it is, without reopening the selection framework (Part
C); a **provisional operational screening subset v001** — 400 basins,
deterministic, reproducible, multiply stratified, tracking the full
2,307-basin population well across all 11 seed-run epochs (Spearman 0.90,
Kendall 0.82, max abs. diff 0.0053); accepted for operational use, not yet
permanently frozen or scientifically authoritative; full population remains
authoritative for final run/checkpoint/architecture/hyperparameter
selection; prospective subset-vs-full comparison planned over the first ~3-5
materially different future optimization runs (Part D); an early-stopping
policy engine, implemented and tested, with real training-orchestration
integration still pending — reviewed after ~3-5 future optimization runs,
not tightened now (Part E, `src/baseline/early_stopping.py`); an optional,
disabled-by-default W&B tracking wrapper, implemented and tested, with
integration into a real training/validation harness still pending — future
runs are not yet automatically logged (Part F,
`src/baseline/wandb_tracking.py`); evidence-grounded next-run operational
defaults (Part G); an architecture-strategy status note declaring no winner
(Part H); a first embedded-static CudaLSTM candidate profile,
`embedded_static_cudalstm_pilot` — a **structural-smoke-only** config
profile; `[128, 64]`/tanh/dropout 0.1 are untuned construction values;
embedding dimension, depth, activation, and dropout remain future
architecture-specific hyperparameters; based deliberately on compact-smoke
settings; not authorized for full-population scientific training; the first
real full-population embedded-static candidates will be created in the
optimization phase, not now (Part I, extends
`src/baseline/nh_config_generation.py`); disposition of two retained
diagnostic utility scripts, left untracked pending dedicated tests (Part J,
revised 2026-07-27); and full test verification (Part K: 189 new/extended
focused tests, full-repository regression suite effectively 1094/1094
passing).

**Commit-readiness pass and final status resolution (2026-07-27):** an
epoch-7 vs. epoch-9 anchor-epoch sensitivity check for Parts C/D's skill
stratification found exact basin membership is sensitive to the anchor
checkpoint (75.8% stratum retention, 11.4%/6.7% basin-overlap Jaccard) —
expected given the selection design's many small composite strata and
seeded within-cell draws. This does not invalidate either artifact's
operational purpose; both are reclassified as provisional (above) rather
than settled, and the epoch-9 candidates are retained unchanged (no
regeneration, no replacement, no new skill definition). See
`docs/stage1_validation_optimization_foundation.md` ("Commit-readiness
pass" section), `docs/decision_log.md` (2026-07-27 final status resolution
entry), and
`reports/stage1_validation_optimization_foundation_v001/commit_readiness_epoch7_epoch9_sensitivity/`.

**Not done in this phase** (unchanged, next phase's scope): no hyperparameter
sweep, no embedded-static or EA-LSTM training run, no temporal-test or
spatial-holdout evaluation, no change to the certified Compact Scientific
Package or canonical basin splits.

## Stage 1 full-population seed training run — CLOSED (2026-07-25 training / 2026-07-26 evidence closure)

**Scope.** First full-population CudaLSTM training run on the certified 2,307
development-training basins (Gate 4 package, non-California). Target
`qobs_mm_per_h_lead06`, `seq_length: 24`. Training ran epochs 1–11 (epochs
1–3 as the initial job, epochs 4–11 as a resumed continuation after two OOM
kills — see `docs/decision_log.md` Decisions 3–5) and was then stopped
(clean cancellation at the epoch-11 checkpoint, not a crash). A complete
raw-space (m³/s) development-validation evaluation (calendar year 2024) was
run for **all 11 checkpoints**: 2,307 basins evaluated, 0 area-excluded,
**19,747,262 admitted samples for every single checkpoint** (identical
denominator across all 11 epochs — confirms no silent sample-set drift
between checkpoints). **No temporal-test or spatial-holdout data was
accessed at any point.** Full evidence bundle:
`reports/seed_validation_review_v001/` (local, untracked; see
`docs/decision_log.md` for the closure decisions and checksums).

**Checkpoint comparison result: a broad validation plateau, no scientifically
clear winning epoch.** Per-basin raw-space NSE (development validation,
2024):
- Epoch **7** has the maximum **median** per-basin NSE (≈0.2401) — adopted
  as the primary run-level selection statistic (see decision below).
- Epoch **6** has the maximum **pooled** (sample-concatenated) NSE (≈0.4651).
- Epoch **9** has the least-negative **mean** per-basin NSE, but mean NSE is
  dominated by a handful of extreme negative outliers and is not used as the
  primary selection criterion.
- All three aggregation methods disagree on the top epoch.
- Roughly 78–81% of basins have NSE > 0, ~12–13% have NSE > 0.5, ~19–22%
  have NSE < 0, essentially flat across all 11 epochs with no improving
  trend — consistent with training having already plateaued well before the
  epoch-11 cancellation.

**Decisions adopted at closure (full text: `docs/decision_log.md`,
2026-07-26 entries):**
1. **Median per-basin raw-space NSE** on development validation is the
   primary run/checkpoint-selection metric going forward.
2. Mean per-basin NSE and pooled NSE are retained as **diagnostics**, not
   primary selection metrics.
3. Future evaluations report the full distribution (p1/p5/p10/p25/p50/p75/
   p90/p95/p99) plus NSE sign fractions, not just a single summary number.
4. Early-stopping policy for future runs: save every epoch; no stop before
   epoch 6; official validation every 2–3 epochs; minimum meaningful
   improvement 0.005 median NSE; patience 3 validation events; max 30–40
   epochs; best checkpoint retained; temporal-test/spatial-holdout data is
   never used for stopping or selection.
5. Test sets (temporal-test, spatial-holdout) remain sealed during
   optimization.
6. **This seed run is a successful pipeline proof and an initial
   optimization baseline — it is not a tuned model and not the official
   Stage 1 benchmark.**
7. Epoch 7 may be recorded as the deterministic representative of the
   plateau under the adopted median-NSE rule, but is **not** scientifically
   meaningfully superior to the nearby checkpoints (6, 9, 10 are all within
   noise on median NSE).

**Operational findings** (full detail: `docs/stage1_neuralhydrology_preflight.md`):
raising the training job to `--cpus-per-task=16`/`num_workers=12` (from
`8`/`4`) produced no measurable training or validation speedup (validation
held a flat ~2.1 basins/sec before and after) while pushing peak memory to
~223 GiB against a 224G allocation — **this configuration must not become
the default** for future Stage 1 seed runs. The epoch-3→epoch-4 resume
restored model weights and full Adam optimizer state correctly but reseeds
RNG to the fixed `cfg.seed` rather than continuing the pre-interruption
stream (NeuralHydrology has no dataloader shuffle-state serialization) — the
continuation is scientifically valid but not bitwise-equivalent to an
uninterrupted run.

**Not established by this run:** final hyperparameters, sequence length,
lead time, the full architecture (in particular a learned static
representation, not yet designed), temporal-test or spatial-holdout
performance, or W&B tracking. **Next phase: "Stage 1 validation and
optimization foundation"** — percentile diagnostics, a deterministic
hydrograph atlas, a learned static representation, a screening validation
subset, W&B tracking, and the first embedded-static CudaLSTM candidate.

## Commit-readiness review of the full-population NH config-generation increment — two safeguard fixes (2026-07-24)

Review-only pass (no transfer/Moriah/Slurm/training) over the increment directly below. Found and
fixed two gaps in distinguishing the `spatial_holdout` bundle from a trainable experiment (a
custom marker cannot live inside `config.yaml` itself — NH 1.13's `Config._check_cfg_keys` rejects
unrecognized keys): (1) the holdout bundle's default `experiment_name` now gets a
`_spatial_holdout_test_only_eval` suffix instead of colliding with the development bundle's name;
(2) `write_generated_config` now writes a sibling `TEST_ONLY_DO_NOT_TRAIN.txt` for the holdout
bundle only, and `check_generated_config_structure`'s holdout-role path requires it to exist. Added
9 tests (full-population totals now 14 + 15 = 29 passing). Re-ran the synthetic dry run and this
time directly read the generated `config.yaml`/marker/basin-list files; ran the preflight CLI
end-to-end (`--skip-dataset-construction`) — PASS, 56 OK, 0 errors. Full suite: 889 passed, 0 failed
(known Windows `os.rename` flake in `test_package_builder.py` did not reproduce this run; separately
re-confirmed passing in isolation, unrelated to this patch). Nothing committed. Full detail:
`docs/decision_log.md` (2026-07-24 "Commit-readiness review..." entry).

## Full-population (development + spatial-holdout) NH config-generation + structural-preflight local implementation increment (2026-07-24)

**Local-only** (no h2o/Moriah access, no package rebuild, no training). Extends the 2026-07-22
compact-package config-generation/structural-preflight machinery (below) to the certified full
non-California package (Gate 4, below: 2,307 development-training + 250 spatial-holdout basins).
Renders the single lead06/seq24 scientific configuration as **two strictly separated bundles**:
a `development` bundle (train == validation == temporal-test, the 2,307 development basins across
different date periods) and a test-only `spatial_holdout` bundle (train/validation lists are the
development population, never a holdout basin; test list is the 250 holdout basins). New basin-
membership validation requires the package's basin set to equal exactly the
`development_train` ∪ `spatial_holdout_nonca` union (no California, no overlap, no missing/extra,
exact 2,307/250 counts). New `src/baseline/nh_structural_preflight.py` check
(`check_flashnh_external_scaler_test_construction`) constructs only the holdout `test`-period
dataset, reusing the development-fitted scaler unchanged and never touching the holdout config's
`train_dir`. Two new CLIs: `scripts/generate_stage1_full_population_nh_config.py` and
`scripts/check_stage1_full_population_nh_config_preflight.py` (package root always supplied via
`--package-root`, never hard-coded). 20 new tests passing (10 in `tests/test_nh_full_population_
config_generation.py`, 10 in `tests/test_nh_full_population_structural_preflight.py`); all 41
pre-existing compact-package tests unaffected. Verified via a local dry run against a synthetic
2,557-basin fake package (matching the real split union): generator produced the expected
development/holdout basin-count contracts; preflight (`--skip-dataset-construction`) reported PASS,
55 OK checks, 0 errors. **Not done:** package transfer, real Moriah Slurm preflight, real
full-population dataset loading, training, or the remaining 15 lead × sequence-length
configurations. Full detail: `docs/decision_log.md` (2026-07-24 entry, same title).

## Gate 4 — Full non-California Scientific Package (v002) independently audited — PASS (2026-07-24)

The Gate 4 independent auditor (`src/baseline/package_audit.py`, commit
`98b7d42f23963e76e02ad3991d7298d3ada98ee3`) reran for real on h2o, in full mode, against
`/data42/omrip/Flash-NH/tmp/stage1_scientific_package_v002` (2,307 development-training + 250
spatial-holdout non-California basins, build commit `61d3819deb55240652276765c6a96d12ed3ce539`).

**Result: PASS — 0 errors, 1 warning, 260,870 OK checks.** Audit output:
`/data42/omrip/Flash-NH/tmp/stage1_scientific_package_v002_gate4_audit/full_rerun_20260724T110557Z`.
Evidence archive SHA-256 `9cc9f8e63d6c9825c2bf765106a20a58ce0560a1d733bc815ec0846f02071ed0`,
transferred locally and independently verified (checksums, arithmetic tally, provenance).

The single warning, `imputed_value_mask_basin_order`, is non-blocking: exact mask basin-index
membership passed with zero missing/extra basins (`imputed_value_mask_basin_membership`: OK); only
row order differs, and every downstream imputation-placement check re-indexes the mask by basin
label, so order alone cannot affect correctness.

This rerun follows and fixes an earlier FAILED full audit (errors=9) of the same package. The
auditor patch (same commit) introduced: (1) a 1-float32-ULP tolerance for the non-authoritative
QC-CSV-versus-NetCDF finite comparison only, absorbing a confirmed xarray/netcdf4 write-path
rounding artifact; (2) separate strict mask-membership (ERROR) and non-blocking mask-order
(WARNING) checks, replacing a single check that conflated the two.

**The package itself was not rebuilt** (`build_git_commit` unchanged), and no static artifact or
other source input was modified. No Moriah transfer, no NeuralHydrology configuration generation,
and no training occurred. **This closes the production package build-and-independent-audit phase
for `stage1_scientific_package_v002`; it does not establish scientific model skill.** Full detail:
`docs/decision_log.md` (2026-07-24 Gate 4 entry).

## Full non-California static-attribute preparation — real h2o run PASS (2026-07-24)

Real (not synthetic/dry-run) execution of `scripts/prepare_stage1_full_static_attributes.py`
on h2o against the canonical `stage1_static_attributes_v002` matrix. Development-only median
imputation (fit on the 2,307 development-training basins only) followed by a development-only
exact post-imputation zero-variance trainability projection, both frozen and applied unchanged
to the full 2,557-basin non-California package population (2,307 development-training + 250
spatial holdout). The spatial holdout did not influence either fit.

**Result: 473 candidate `model_input` columns → 473 retained, 0 excluded.** All 473 canonical
static model-input columns will be used by the first full-population Stage 1 model — the
canonical package contract is unchanged at 473 columns. No column was entirely missing in the
2,307-basin fit population, and zero missing values remain anywhere after imputation. Because 0
columns were excluded, the retained static table is byte-identical to the imputed static table.
The 32-basin compact-smoke 13-column zero-variance exclusion (2026-07-23 "Compact
NeuralHydrology integration smoke" Finding 1, below) is compact-population-specific historical
evidence only and was confirmed **not** reused, inherited, or reopened by this run.

Output (h2o-resident, generated evidence, **not committed**):
`/data42/omrip/Flash-NH/tmp/stage1_full_static_attributes_v001/` (`imputed_static_attributes.parquet`,
`imputed_value_mask.parquet`, `retained_static_attributes.parquet`, manifests, column lists,
`run_summary.json`).

Key checksums (SHA-256):
```
input matrix (stage1_static_attributes_v002.parquet):
4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297

imputed_static_attributes.parquet / retained_static_attributes.parquet (identical):
5be00a3b068351bffd40a3cf72991a3df888700034831123c91823b8bd4b6e24
```

Full counts, per-artifact checksums, and the modeling decision: `docs/decision_log.md`
(2026-07-24 entry). **No NetCDF package was built by this run.** Next step: full 2,557-basin
v002 package build and independent audit — see `docs/stage1_baseline_package_implementation_plan.md`.

## Development-population zero-variance trainability projection — mechanism implementation (2026-07-23)

Added a reusable fit/apply mechanism in `src/baseline/static_preparation.py`
(`ZeroVarianceFit`, `fit_zero_variance_projection`,
`apply_zero_variance_projection`, `build_zero_variance_manifest`,
`write_zero_variance_manifest`) that identifies static `model_input` columns
with exactly zero variance over the Stage 1 development-training population
(2,307 basins) **after** development-only median imputation
(`fit_development_median_imputation`, above/below). This is a **run-specific
trainability projection, not a package-schema change**: the canonical static
matrix and Compact/full package contract remain **473 `model_input`
columns**, unmodified. The fit uses exact post-imputation constancy (no
near-zero-variance threshold), is fitted once on the 2,307-basin
development-training population, and its frozen retained/excluded column
list is meant to be applied unchanged — never recomputed — to validation,
temporal-test, and spatial-holdout populations. The compact-smoke 13-column
exclusion list (`docs/decision_log.md` "Finding 1", 2026-07-23) is historical
evidence for the 32-basin smoke population only and is explicitly not
reused, imported, or asserted here. **This patch implements the mechanism
only: it does not compute the real 2,307-basin excluded-column list (no
h2o access), does not build a package, and does not generate NeuralHydrology
configs.** 18 focused tests added in `tests/test_static_preparation.py`
(52/52 passing). Full detail: `docs/decision_log.md` (2026-07-23 entry).

## Versioned package schema (`date`) for future scientific packages (2026-07-23)

**Schema-support implementation addendum** (code, tests, and documentation
together — not a docs-only change). Added an explicit,
versioned NetCDF package-schema registry (`src/baseline/package_netcdf.py`)
so future full scientific packages can use temporal coordinate `date`
(`stage1_scientific_package_v002`, version 2) while the certified compact
package below **remains exactly as built and certified: frozen, on disk,
with coordinate `time`** (`stage1_compact_scientific_package_v001`, version
1, unchanged default at the low-level serializer). The package-builder CLI
now requires an explicit `--package-schema` choice — no default, no
inference from basin count/path/output name — so a future production build
cannot silently emit a legacy `time` package by omission. Provenance now
records both the (corrected, deprecated-but-preserved)
`package_schema_name` builder-manifest identity and five new explicit
fields (`builder_manifest_schema_name`, `builder_manifest_schema_version`,
`netcdf_package_schema_name`, `netcdf_package_schema_version`,
`netcdf_time_coordinate`). The independent auditor
(`src/baseline/package_audit.py`) now checks the declared/actual NetCDF
schema and coordinate from disk without importing the schema registry it
audits. `FlashNHDataset`'s `time`→`date` compatibility adapter
(`src/baseline/nh_dataset.py`) is renamed `_adapt_temporal_index_to_date`
and now handles all four coordinate-presence combinations explicitly
(pass through `date`; rename `time`; fail loudly on both or neither, in
either direction). Structural NH compatibility with a `date`-coordinate
package does not imply stock `GenericDataset` reproduces Flash-NH's own
sample-validity filtering — `FlashNHDataset` remains required either way.
**No real package was built by this patch; h2o/Moriah were not accessed;
the certified compact v001 package was not touched.** Full detail:
`docs/decision_log.md` (2026-07-23 "Versioned package schema" entry) and
`docs/stage1_compact_package_independent_audit.md` (2026-07-23 addendum).

---

## Current milestone

**Compact NeuralHydrology integration smoke — CLOSED (CPU preflight + GPU
training + explicit validation/test evaluation all PASS, 2026-07-23).** This
closes the compact-package NH integration-validation effort opened by the
2026-07-22 config-generation/structural-preflight increment (below). Three
Moriah Slurm jobs, run in sequence against the certified 32-basin Compact
Scientific Package (Gate 4, below), all passed:

- **CPU structural preflight — job `45624926`** (Moriah `glacier`
  partition/CPU node class). 39 checks OK, 0 warnings, 0 errors. Real
  `FlashNHDataset` construction succeeded for train, validation, and test;
  the training scaler was finite; validation and test reused the training
  scaler unchanged; every admitted sample inspected by the preflight was
  finite. Admitted sample counts: train 851,339; validation 274,347; test
  263,637.
- **GPU training smoke — job `45625002`** (Moriah `catfish` partition,
  NVIDIA L4). Target `qobs_mm_per_h_lead06`, sequence length 24, 32 basins,
  2 epochs, 460 static inputs (see exclusion note below). Epoch 1 average
  loss 0.40205; epoch 2 average loss 0.38727. Run directory:
  `/sci/labs/efratmorin/omripo/Flash-NH/runs/stage1_nh_config_lead06_seq24_v001/runs/stage1_compact_lead06_seq24_v001_2307_135829`.
  Retained artifacts: `config.yml`, `model_epoch001.pt`, `model_epoch002.pt`,
  `optimizer_state_epoch001.pt`, `optimizer_state_epoch002.pt`,
  `train_data/train_data_scaler.yml`, `output.log`, TensorBoard event file.
- **Explicit validation + test evaluation — job `45625077`.** Evaluated the
  epoch-2 checkpoint from the run above: validation period calendar-year
  2024, test period calendar-year 2025. Evaluation audit: 217 OK, 0
  warnings, 0 errors. Metrics produced: NSE, RMSE, KGE, Pearson-r, Beta-KGE.
  Retained outputs: `validation/model_epoch002/validation_metrics.csv`,
  `validation/model_epoch002/validation_results.p`,
  `test/model_epoch002/test_metrics.csv`,
  `test/model_epoch002/test_results.p`. Metric values are not interpreted
  scientifically here — this was an integration smoke, not a tuned or
  reportable baseline experiment.

**What this proves.** The Stage 1 package-to-NeuralHydrology pipeline can,
end to end: (1) construct real datasets from the certified Compact
Scientific Package; (2) apply filtering and reuse a single training scaler
across periods without leakage; (3) train on Moriah GPU; (4) save and
reload checkpoints; (5) evaluate held-out validation and test periods; (6)
retain metrics and prediction artifacts on disk.

**What this does not prove.** Final model skill; final hyperparameters;
final sequence length; final static-feature set for the full basin
population; final production-package temporal-coordinate convention;
performance at lead 1 h, 3 h, or 12 h; any spatial-holdout or
full-population scientific conclusion. This closure is an integration gate,
not a scientific result, and is not itself grounds to begin ad hoc
hyperparameter tuning.

**Two findings recorded, not resolved, by this closure** — see
`docs/decision_log.md` (2026-07-23 entry) for full detail:

1. *Compact-smoke-only zero-variance static exclusion.* Across the 32-basin
   smoke population only (not the full package), 13 static attributes had
   zero standard deviation and were excluded for this smoke only (460 of 473
   used): `CANALS_MAINSTEM_PCT`, `CDL_DURUM_WHEAT`, `CDL_ORANGES`,
   `CDL_RICE`, `HGBC`, `PCT_6TH_ORDER_OR_MORE`, `glc_pc_u01`, `glc_pc_u18`,
   `pnv_pc_u02`, `wet_pc_u02`, `wet_pc_u03`, `wet_pc_u07`, `wet_pc_u09`. The
   full 473-column Compact Scientific Package remains authoritative and
   unchanged; this exclusion list must **not** be inherited automatically by
   the full-population baseline, which must independently identify
   zero-variance columns over its own training population.
2. *`time` vs. `date` temporal-coordinate adapter.* The certified compact
   v001 NetCDFs use dimension/coordinate name `time`; NeuralHydrology 1.13
   requires `date` internally. `FlashNHDataset` applies an in-memory
   index-name-only adapter (`src/baseline/nh_dataset.py`); on-disk v001
   files are unchanged. The final on-disk temporal-coordinate convention
   must still be explicitly resolved before the production package format is
   frozen; any such change belongs in a new package version, not a silent
   rewrite of v001.

**Next phase.** Planning the first scientifically meaningful Stage 1
baseline experiments (hyperparameters, sequence-length/lead sweep, the
static-feature set for the full population, spatial-holdout evaluation) —
not implied or started by this closure.

---

### Predecessor: NH config-generation + structural-preflight local implementation increment (2026-07-22)

> **Superseded (2026-07-23):** the "no training" scope below describes
> accurately what this specific increment did. Real dataset construction,
> GPU training, and explicit validation/test evaluation have since run and
> passed — see "Current milestone" above.

**NH config-generation + structural-preflight local implementation increment
(2026-07-22, local-only, no h2o/Moriah access, no training).** Following
Gate 4 certification (below), this increment implements the first local
foundation for compact-package NH integration-validation, strictly scoped
to the first configuration only (lead 6 h, sequence length 24 h, target
`qobs_mm_per_h_lead06`, 8 approved dynamic inputs in binding order, 473
static `model_input` attributes, temporal split train 2020-10-14→2023-12-31
/ validation 2024 / test 2025, same 32 certified compact basins in all three
periods). Scope: `src/baseline/nh_config_generation.py` (config rendering +
basin/date/static-list contracts), `src/baseline/nh_structural_preflight.py`
(two-layer preflight: Layer 1 file-only structural checks against a
generated config bundle; Layer 2 real `FlashNHDataset` construction —
train/validation/test — against synthetic fixtures only, never the real
package), `scripts/generate_stage1_nh_config.py`,
`scripts/check_stage1_nh_config_preflight.py`. Test coverage: 38 tests
passing (25 in `tests/test_nh_config_generation.py`, 13 in
`tests/test_nh_structural_preflight.py`), plus the pre-existing
`tests/test_nh_dataset.py` suite unaffected. No h2o/Moriah access, no data
transfer, no NH training, no Slurm job, no W&B, and only this single
configuration was rendered — not the full 16-config matrix. The certified
Compact Scientific Package itself was not modified or rebuilt.

**Notable discovery: NeuralHydrology 1.13 upstream mutable-default-argument
scaler bug.** `neuralhydrology.datasetzoo.basedataset.BaseDataset.__init__`
declares `scaler: Dict[...] = {}` as a mutable default argument, shared by
Python across every call site in a process that omits `scaler=`. A second
train-period `get_dataset(..., is_train=True, ...)` call in the same
process (no explicit `scaler=`) inherits the first call's already-populated
dict, so its own `not scaler` check is False, `_setup_normalization` is
skipped, and NH silently reuses a stale, unrelated scaler — whose
intersecting xarray arithmetic (`xr - center`) can silently drop dynamic
input/target columns absent from that stale scaler. This only manifests
when a single Python process constructs more than one train-period NH
dataset without passing `scaler={}` explicitly (e.g. a shared pytest
session, or interactive/dev usage) — a real training job (one Slurm
process, one train-dataset construction) is unaffected. Fix applied:
`scaler={}` is now passed explicitly at every train-period `get_dataset`
call site in `nh_structural_preflight.py` and `tests/test_nh_dataset.py`.
This is an NH-mechanics/dev-tooling finding, not a Stage 1 scientific
decision.

**Known documentation debt (not yet resolved):** the committed policy
config declares `nh.dataset: generic`, while the task-mandated / generated
config's `build_nh_config_mapping` hardcodes `dataset: flashnh`. Both are
intentional for their respective purposes (the policy YAML documents the
underlying NH dataset family; the generated config selects the registered
`FlashNHDataset` class) but the discrepancy is not yet called out in-line
in either file and should be reconciled or explicitly annotated in a future
increment.

---

## Compact Scientific Package — Gate 4 certification (2026-07-22)

**Compact Scientific Package — built and independently certified
(2026-07-22).** The 32-basin Compact Scientific Package (built via
`scripts/build_stage1_baseline_nh_package.py`, commit
`89c4dd162f7043419b4b227de5c2bc1b3b230da6`) has been built and promoted on
h2o at `/data42/omrip/Flash-NH/tmp/stage1_compact_scientific_package_v001`
(non-authoritative QC evidence at `..._v001_evidence`, run logs at
`..._v001_run_logs`). Builder-level self-validation and an independent
ChatGPT inspection of its compact review bundle are complete. Package facts:
32 per-basin NetCDF files; 45,720 hourly rows/basin; period 2020-10-14
00:00 through 2025-12-31 23:00; 8 approved dynamic inputs; diagnostic raw
`qobs_m3s`; 4 lead targets (1/3/6/12 h); 473 static model-input columns; 138
global gap timestamps (136 MRMS + 2 RTMA); one 15-character basin ID
`393109104464500`.

**Gate 4 independent audit: PASS.** The genuinely independent auditor
(`src/baseline/package_audit.py`,
`scripts/audit_stage1_compact_scientific_package.py`,
`tests/test_package_audit.py`, `docs/stage1_compact_package_independent_audit.md`
— committed `4b524b3851b16baa080d4237622fa7da30e05cea`) was run for real on
h2o against the real package and real source artifacts, in full mode, at
`2026-07-22T08:58:52Z`. Result: **status PASS, 0 errors, 0 warnings, 3,114 OK
checks, exit code 0.** Audit output:
`/data42/omrip/Flash-NH/tmp/stage1_compact_scientific_package_v001_gate4_audit`.
The auditor re-derives every scientific/structural claim from raw
sources — it does not import
`package_builder`/`package_assembly`/`package_netcdf`/`units`/
`lead_targets`/`gap_mask_io`, so a shared bug cannot pass both the build and
the audit. The build commit (`89c4dd162...`) and the auditor commit
(`4b524b385...`) are intentionally distinct identities. The transferred
audit evidence bundle was independently reviewed by ChatGPT and found
internally consistent; the generated evidence files remain untracked and
are not committed to this repository.

**The package is built and independently certified.** NeuralHydrology
configuration generation is now unblocked. See
`docs/decision_log.md`'s 2026-07-22 certification entry and
`docs/stage1_compact_package_independent_audit.md`'s Status section for
full detail.

---

**Static-attribute matrix v002 — ACCEPTED as canonical Stage 1 baseline
(2026-07-20).** `stage1_static_attributes_v002` (source-checksum-verified
29/29 PASS build via `scripts/build_stage1_static_attribute_matrix.py`,
independently audited PASS by
`scripts/audit_stage1_static_attribute_matrix.py`) is accepted as the
canonical Stage 1 v001-core static-attribute matrix, superseding
`stage1_static_attributes_v001` for modeling. Canonical path:
`/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v002/`
(`stage1_static_attributes_v002.parquet`,
`stage1_static_attributes_v002_column_manifest.json`,
`stage1_static_attributes_v002_provenance.json`,
`stage1_static_attributes_v002_audit_summary.md`). Matrix: 2,843 rows × 523
total columns — **473 `model_input`** (authoritative, no longer provisional),
2 split-support, 4 diagnostic lat/lon, 12 diagnostic record/network/QA, 1
deferred-ambiguous (`lka_pc_use`), 29 categorical-deferred, 2 flag. Sentinel
decoding (`stage1_static_sentinel_decode_v1`) replaced 15,018 values across
the 12 mapped columns; the 8 infrastructure-distance `RAW_*` columns are
excluded via the pre-existing `>20%` high-missingness mechanism, not by
name; `PERHOR`/`STRAHLER_MAX` retained `model_input` with sentinels decoded;
`dor_pc_pva`/`dis_m3_pyr`/`run_mm_syr` retained unchanged; direct-coordinate,
record/network/QA, and `lka_pc_use` exclusions all verified; the HydroATLAS
5-basin gap is unchanged and explicitly handled. Independent audit: PASS, 0
errors, 0 warnings, 32 OK checks. Canonical matrix sha256
`4954a320d9e720dfaef29c05f77a505183e10bae4891cf06161958e17cdb2297`;
companion checksums (column manifest, provenance, audit summary) recorded in
`docs/decision_log.md` (2026-07-20 acceptance entry). The full 473-column
`model_input` list is not duplicated in prose — see the canonical column
manifest.

**Compact static-imputation v002 — ACCEPTED (2026-07-20).** Rebuilt against
the accepted v002 matrix via `scripts/prepare_stage1_compact_static_attributes.py`
(algorithm `stage1_static_median_imputation_v1`, unchanged primitive).
Canonical generated output path:
`/data42/omrip/Flash-NH/tmp/stage1_compact_static_imputation_v002`. Input
matrix checksum matches canonical v002 exactly. Output: 32 basins × 473
`model_input` columns; fit scope development-training-only (2,307-basin fit
population); applied to the 32 accepted compact basins; all fit columns had
valid medians; 168 total values imputed, all on a single basin
(`393109104464500`, the same designated compound-edge-case diagnostic basin
noted below); zero remaining NaNs. Output checksums (`imputed_static_attributes.parquet`,
`imputed_value_mask.parquet`) recorded in `docs/decision_log.md`.

**Both v001 artifacts (`stage1_static_attributes_v001` matrix and
`stage1_compact_static_imputation_v001`) remain preserved as historical
provenance — not deleted, not invalid — but are superseded for modeling.**
The selector and canonical split artifacts were **not** rerun; the accepted
32-basin Compact Scientific Package selection (below) remains valid as-is;
the static-imputation primitive (`src/baseline/static_preparation.py`) is
unchanged. No NH package has yet been built; no training has run. Full
detail: `docs/stage1_static_attribute_matrix_plan.md` §12,
`docs/stage1_scientific_baseline_design.md` §3, `docs/decision_log.md`
(2026-07-20 acceptance entry). **Next milestone: Compact Scientific Package
builder planning and implementation (not yet started).**

**Compact Scientific Package selection — ACCEPTED (2026-07-20).** The fully
enriched h2o run of `scripts/generate_stage1_compact_package_selection.py`
(selector commits `71467b5`, `65af017`) is accepted as the project's Compact
Scientific Package basin list. Enriched run inputs: canonical
`split_assignment.csv` (`development_train`, 2,307 basins), canonical
`stage1_static_attributes_v001` matrix + column-role manifest, canonical
`stage1_static_attributes_v001` full-period qobs/target-status table. All
acceptance checks PASS: count=32; development-pool membership PASS;
California exclusion PASS; spatial-holdout leakage PASS; qobs enrichment and
static missingness evaluated for all 32 selected basins; input/artifact
checksums PASS. Accepted characteristics: 13 distinct HUC02s, 7 macro-regions,
east/west split 19/13; area classes high/low/middle = 12/10/10; hydro classes
high/low/middle/missing = 10/11/10/1; qobs completeness high/mid/low =
15/16/1; static missingness none/high = 31/1. Two designated diagnostic
basins: `393109104464500` (compound edge case — `unusual_identifier` +
`hydro_stratifier_gap` + `static_missing_value_case`, 169 missing
`model_input` static attributes) and `05568800` (lowest qobs completeness in
the selection, coverage fraction ≈0.8746). Canonical evidence path on h2o:
`/data42/omrip/Flash-NH/tmp/stage1_compact_package_selection_v001_evidence`
(generated artifact; its `selection_manifest.json` correctly still reports
`"status": "candidate"` per the tool's own generated-artifact convention —
per policy, generated evidence is never hand-edited; **project-level
acceptance is recorded here and in `docs/decision_log.md` instead**). Full
32-basin ID list is not duplicated in this document — see
`compact_basin_ids.txt` in the evidence bundle above, or the local
split-based candidate run described in
`docs/stage1_compact_package_selection.md`. Building the 32-basin NH package
is a separate, not-yet-started step.

> **Superseded (2026-07-21):** the 32-basin NH package has since been built
> and promoted on h2o (build commit `89c4dd162f7043419b4b227de5c2bc1b3b230da6`);
> see the current-state block at the top of this document and
> `docs/stage1_compact_package_independent_audit.md`. It is not yet
> independently certified.
>
> **Further update (2026-07-22):** the package has since been independently
> certified — Gate 4 PASS, 3,114 OK / 0 errors / 0 warnings; see the
> current-state block at the top of this document.

**Scientific target-transformation + static-preparation primitives increment
(2026-07-20).** Reviewed existing code before writing anything new (reuse-first):
`src/baseline/units.py` (m³/s↔mm/h conversion) and `src/baseline/lead_targets.py`
(1/3/6/12 h lead-target shifting) already fully satisfy the discharge-transform
and lead-semantics requirements, with existing test coverage in
`tests/test_units.py`/`tests/test_lead_targets.py` — no new code needed there.
`src/baseline/validity_mask.py` already implements the history/boundary
validity split needed for forcing-gap awareness. Two genuine gaps were found
and filled: (1) `src/baseline/static_preparation.py` — development-train-only
median imputation for `model_input` static-attribute columns, per the
already-signed-off policy (`config/stage1_scientific_baseline_v001.yaml::static_attributes.imputation`,
`docs/stage1_baseline_package_implementation_plan.md` §15); (2)
`src/baseline/gap_mask_io.py` — a loader/writer converting the Milestone 2K-E
forcing-audit's missing-hour-product inventory into the flat
`masks/gap_timestamps.json` format `src/baseline/nh_dataset.py` already
expects but that no script previously produced. Neither changes any signed
scientific decision. **Not done in this increment:** no NH package built, no
`FlashNHDataset`/NH-registration/launcher changes, no training, no Moriah use,
no full 2,752-basin package. See `docs/decision_log.md` for full detail.

> **Superseded (2026-07-21):** the 32-basin NH package has since been built
> (see the current-state block at the top of this document); the
> `FlashNHDataset`/NH-registration/launcher/training/Moriah/full-population
> items in this sentence remain not done.

**2K-G-I I-A1-I-A5 (spatial/temporal split generation through canonical
promotion) COMPLETE (2026-07-16).** Seeded stratified split candidate
(I-A2) passed an independent auditor (I-A3: PASS, 0 errors,
`scripts/audit_stage1_baseline_splits.py`) and human visual QC (I-A4:
PASS, no clustering/imbalance found; see `docs/decision_log.md` for
accepted findings) and was byte-copy-promoted (I-A5) to the canonical
path **`config/stage1_baseline_splits_v001/`** (10 artifacts;
`development_train`/`validation`/`temporal_test` 2307 each,
`spatial_holdout_nonca` 250, `california_finetune_train` 176,
`california_holdout` 19). **The split design is now frozen; do not
reopen it absent a concrete scientific or correctness problem.** Next
work: baseline NH package-builder implementation (remaining 2K-G-I
checklist items below).

**2K-G-H Scientific Baseline Policy Sign-off COMPLETE (2026-07-12) —
docs-only.** Converts the 2K-G-G Phase B evidence (committed at `0d0e6aa`)
into binding Stage 1 decisions in `docs/stage1_scientific_baseline_design.md`.
No new evidence gathered in this patch; no code, config, Slurm script, or NH
package changed. Seven decisions recorded (full detail and rationale in the
design doc's "Binding decisions — Milestone 2K-G-H sign-off" section):
1. **Target scaling (§5):** area-normalized discharge, internal unit mm/h
   equivalent runoff depth, computed by the package builder at
   package-build time; package target column e.g. `qobs_mm_per_h_leadXX`.
   NH's native scaler inversion only returns to mm/h; official evaluation
   requires an additional Flash-NH-side mm/h→`m^3/s` conversion using basin
   area. NH loss/validation curves are training diagnostics in transformed
   space; official benchmark metrics are always Flash-NH-computed raw-space
   `m^3/s` after full inverse conversion.
2. **Target inversion/audit requirements (§5a, new):** deterministic
   `m^3/s -> mm/h -> m^3/s` round-trip unit tests; a package audit
   requirement (`qobs_mm_per_h_leadXX` at `t` == `qobs_m3s` at `t+XXh`
   converted to mm/h, on random basin/time samples); an evaluation audit
   requirement (raw-space metric scripts verify units, basin area, lead
   alignment, NaN masking, and conversion back to `m^3/s`).
3. **Lead-time implementation (§9b):** package-build-time target shifting
   (no native NH `lead_time` config, per Q9 evidence). All four lead times
   — 1/3/6/12 h — included in the first package/config/sweep design (not
   just 6 h/12 h); primary benchmark lead 6 h, secondary 12 h, 1 h/3 h
   diagnostics included now for low incremental cost. `seq_length` and lead
   time remain separate axes.
4. **Forcing-gap policy (§6):** scientific baseline hard-excludes training
   windows intersecting MRMS archive-gap hours (Policy B), accepted because
   corrected real-gap window loss is modest (~1.3% at `seq_length=12` to
   ~5.6% at `seq_length=72`). RTMA (2 gap hours vs. MRMS's 136) may be
   folded into the same exclusion mask if that's free, but MRMS drives the
   policy. `nan_handling_method` (Policy A) remains a fallback/ablation path
   only, not the baseline; unset/default `None` remains forbidden in any
   run per Q6 evidence.
5. **Static attributes (§3) — HISTORICAL, SUPERSEDED (see 2026-07-20 state at
   top of this document).** At the time of this 2K-G-H sign-off
   (2026-07-12), canonical `stage1_static_attributes_v001`
   (2,843 × 531 cols, 496 `model_input`, h2o canonical PASS 2026-07-08) was
   accepted as the Stage 1 baseline static matrix, replacing the earlier
   48-column merge. Numeric attributes pass through NH's standard
   static-attribute pathway; no categorical embeddings in this first
   baseline. `STATE`/`HUC02` remain split-support/diagnostics only;
   `LAT_GAGE`/`LNG_GAGE` remain diagnostic only, deferred to a later
   ablation. **This v001 matrix was superseded on 2026-07-20 by the accepted
   `stage1_static_attributes_v002` (2,843 × 523 cols, 473 `model_input`) —
   see the acceptance record at the top of this document and
   `docs/decision_log.md` for the current binding static-attribute state.**
6. **Spatial split and leakage (§8b):** reproducible seeded stratified
   non-CA spatial holdout (mechanism unchanged), stratifying on at least
   HUC02/geography, basin area, and hydroclimatic/aridity attributes from
   `stage1_static_attributes_v001`. California excluded from Stages 1–3
   (unchanged, §8c). Explicit basin-list artifacts required for
   development-training/validation/temporal-test/non-CA-spatial-holdout/
   California-Stage-4 splits — none exist yet, spatial leakage prevention
   remains a Flash-NH basin-list responsibility (Q4 evidence).
7. **Next milestone defined, not started:** `2K-G-I — Baseline Package
   Builder + Split Config Implementation` — a checklist (target conversion,
   lead-time shifting, raw-`m^3/s` audit, MRMS-gap exclusion, basin-list
   artifacts, `stage1_static_attributes_v001` adoption, baseline NH
   YAML/config, package audit updates), not code, not executed in this
   patch.

No scientific/methodological item remains open pending evidence in
`docs/stage1_scientific_baseline_design.md`; what remains is 2K-G-I's
implementation work.

**2K-G-G Phase B evidence-gathering COMPLETE (2026-07-12) — Target
Scaling + Gap Policy + Lead-Time Feasibility Report.** All 9 NH-mechanics
questions (Q1-Q9) and the window-feasibility questions (Q10-Q11) are now
answered from authoritative Moriah NH 1.13.0 evidence; zero items remain
`REQUIRES TARGETED SOURCE INSPECTION`. Sequence across two follow-up
rounds this date:
- **Part 1 (Moriah SSH still broken from this session):** Closed Q10/Q11
  (window/sample-loss numbers) using the real `fullperiod_gap_inventory.csv`
  (from the 2026-06-24 full-period forcing postrun audit) — no Moriah run
  needed, since `scripts/analyze_stage1_window_feasibility.py` imports no
  NeuralHydrology. Either-gap window loss ranges from ~1.3%
  (`seq_length=12`) to ~5.6% (`seq_length=72`) across the full 12/24/48/72 h
  x 1/3/6/12 h design space; MRMS-gap loss dominates RTMA-gap loss by ~2
  orders of magnitude (136 vs. 2 archive-gap hours). Also found and fixed
  a real timezone-handling bug in that script (real gap-inventory
  timestamps are `Z`-suffixed/tz-aware, the internal hourly index was
  tz-naive, so the first real-gap run silently reported 0% gap-loss
  everywhere) via a `_to_naive_utc()` helper, regression-tested clean.
  Refined the Q4 leakage finding to explicitly distinguish temporal
  leakage (NH's `is_train`/passed-`scaler` contract protects this
  automatically) from spatial leakage (California/spatial-holdout basins —
  NH provides zero automatic protection; Flash-NH's basin-list
  construction upstream of NH is solely responsible). Added a gap-policy
  decision framework (Policy A: NaN + `nan_handling_method`, vs. Policy B:
  hard window exclusion) informed by the real loss numbers, without
  selecting between them. The 3 remaining NH-mechanics items were blocked
  this part because this working session had no SSH/network path to
  Moriah.
- **Part 2 (Moriah SSH access restored):** the user fixed Moriah SSH
  access from local Windows/VS Code (`ssh moriah "hostname"` ->
  `moriah-gw-01`; note default `scp`/SFTP is still broken on Moriah, plain
  SSH command execution works — legacy `scp -O` needed for any future file
  transfer, not used this round since only inline `sed`/`grep` output was
  needed). All 3 remaining items were closed by inspecting the Moriah
  1.13.0 source directly: (1) **Q2 confirmed** — `tester.py:247-259`'s
  exact inverse-scaling arithmetic is `raw = scaled * feature_scale +
  feature_center` for both predictions and observations, inline, no
  public `inverse_transform` API exists; (2) **Q5 confirmed** —
  `training/loss.py` masks target NaNs per-element in every one of 6
  `Masked*Loss` classes (`MaskedMSELoss`, `MaskedRMSELoss`,
  `MaskedNSELoss`, `MaskedGMMLoss`, `MaskedCMALLoss`, `MaskedUMALLoss`) via
  `~torch.isnan(ground_truth['y'])`-style masking before the loss
  reduction — a target NaN cannot silently contaminate training through
  any NH-provided loss class; (3) **Q6/Q7 confirmed, and the default is
  dangerous** — `nan_handling_method` defaults to `None` when unset
  (`utils/config.py:610-613`), and the unset case falls through to a final
  `else` branch in `modelzoo/inputlayer.py` that performs **no NaN
  handling at all**, passing raw (possibly NaN) dynamic inputs straight
  into an unprotected `nn.Linear` embedding — explicit configuration
  (`masked_mean`, `attention`, or `input_replacing`) is mandatory, not
  optional, for Flash-NH's gap-policy Policy A to be safe. Raw command
  output saved to
  `tmp/nh13_targeted_inspection_moriah_20260712T120839Z/` (gitignored, not
  committed).

No target-scaling, gap-policy, or lead-time implementation decision has
been made final; no NH package generated; no training run; no package
builder/config/Slurm template modified.

**2K-G-F-B COMPLETE — canonical h2o PASS (2026-07-08) — static attribute
source mirror + derived matrix builder/auditor.** Implements
the 2K-G-F plan (`docs/stage1_static_attribute_matrix_plan.md`) in code:
- `scripts/build_stage1_static_attribute_matrix.py` — merges the 29-file
  GAGES-II/HydroATLAS/NLDAS-2 source mirror into
  `stage1_static_attributes_v001.parquet` for the 2,843-basin Stage 1
  universe, applying the conservative column-classification policy (admin/
  duplicate/binary-flag/categorical-deferred/split-support/diagnostic-lat-lon
  handling, per-year-series reduction, dynamic near-constant/high-missingness
  exclusion) and the mandatory HydroATLAS 5-basin-gap gate (fail loud unless
  the observed gap exactly matches the known 5 non-standard-ID basins).
- `scripts/audit_stage1_static_attribute_matrix.py` — independently verifies
  the output (coverage, duplicates, missingness, ranges, constant/duplicate
  columns, categorical/ID-name leakage, `STATE`/`HUC02`/lat-lon exclusion,
  HydroATLAS gap handling, checksum).
- **Local dry-run PASS** against `C:\PhD\Python\neuralhydrology\US_data\attributes`
  into repo `tmp/` (gitignored, not committed): build exit 0 (2,843 rows ×
  531 cols, 496 `model_input`), audit exit 0 (0 errors, 0 warnings, 20 OK
  checks). This validated the build/audit *logic* only.
- **Canonical h2o build/audit: PASS (2026-07-08).** Run by the user directly
  on h2o (no network path exists from this environment to h2o). Source mirror
  verified (30 files = 29 source files + checksum file, all 29 `sha256sum -c`
  OK). Canonical build + audit: 0 errors, 0 warnings, 20 OK checks, matrix
  2,843 rows × 531 columns / 496 `model_input`, HydroATLAS 5-basin gap matched
  exactly, checksum verified. Canonical artifact:
  `/data42/omrip/Flash-NH/data/static_attributes/stage1_static_attributes_v001/stage1_static_attributes_v001.parquet`,
  sha256 `eb17aaa07c786a25291ceaf69e770bd54bda4bc22fbd1216a81734fa6882f464`.
  Full detail in `docs/stage1_static_attribute_matrix_plan.md` §11.6.
- Minor correction carried over from 2K-G-F: the source mirror has **26**
  `attributes_gageii_*.csv` files, not 27 as previously stated (29 total
  files is unaffected: 26 + HydroATLAS + NLDAS-2 + workbook).

No NH package was regenerated from this matrix; no training was run; no NH
config/Slurm scripts were modified — all explicitly out of scope for this
milestone.

**2K-G-F DONE (2026-07-06) — static attribute matrix recovery + audit
plan.** Inventoried the full local source directory
(`C:\PhD\Python\neuralhydrology\US_data\attributes`: 29 CSVs + 1 variable
description workbook, all keyed on `STAID`, all 9,008 rows) and cross-checked
it against the real Stage 1 basin manifest (`config/stage1_initial_training_basin_manifest.csv`,
2,843 basins). Key findings, recorded in the new
`docs/stage1_static_attribute_matrix_plan.md`:
- **100% GAGES-II source coverage** of the Stage 1 basin set once `STAID` is
  zero-padded to 8 characters, including all 6 non-standard-length USGS IDs
  (five 15-char, one 9-char coordinate-based station numbers).
- **HydroATLAS covers 99.8%** (2,838/2,843) after zero-padding — the 5-basin
  gap is exactly the 15-char non-standard IDs (HydroATLAS's own `STAID` export
  is not zero-padded, unlike the GAGES-II CSVs). **Clarified as a mandatory
  build/audit gate** (same-day follow-up review): the builder/auditor must
  detect these 5 basins and either resolve/match them, retain them under a
  documented missing-value policy, or fail the build — no silent partial
  HydroATLAS merge is allowed.
- **Confirmed the existing canonical 48-column parquet stores `STAID` as
  `int64`** (leading zeros stripped) — already handled by the builder's
  `_norm_staid()`, but any new merge/audit script must reimplement 8-char
  zero-padding independently; do not assume any source/intermediate file
  preserves it.
- **The existing 48-column merge draws from only 3 of the 27 GAGES-II source
  files** — no topography, geology, land cover/vegetation, or snow fraction.
  The richer sources (Topo, Geology, 5× land-cover buffers, Soils, Climate,
  HydroATLAS, NLDAS-2) are cataloged and ready to merge; **snow fraction is
  only available via HydroATLAS** (`snw_pc_*`), not any GAGES-II file.
- Full audit of all 780 non-ID source columns restricted to the Stage 1
  basins: 758 numeric-like / 22 non-numeric (classified into
  drop/binary-flag/categorical groups); only 6 columns >20% missing; 20
  near-constant columns; one duplicate column (`DRAIN_SQKM`).
- Proposed canonical paths (h2o source mirror, Moriah source mirror, derived
  matrix path — see plan doc §7) and a merge/audit policy (§8–9). h2o/Moriah
  mirror status **not checked from this session** (no network path from this
  environment) — explicit user-side check/transfer commands documented in
  the plan doc §6 instead.
- **Filtering philosophy decided (same-day follow-up review): conservative by
  default.** Ambiguous/borderline variables (problematic, non-physical,
  administrative, weakly useful, leakage-prone, near-constant, high-missingness,
  hard to interpret) are excluded from `v001-core` by default, not kept on
  the chance the model learns something — a defensible small first matrix is
  preferred over a maximal one. Under this policy, `STATE`/`HUC02` are
  excluded outright from `v001-core` model inputs (kept only for split
  construction/diagnostics/reporting); lat/lon are held out of `v001-core`
  by default and deferred to a dedicated ablation on spatial generalization.

**No final static-attribute matrix was built.** No code, config, package,
Slurm script, or training changed; no h2o/Moriah transfer performed. The
per-column audit CSV produced during inspection is a local scratch artifact
only, outside the repo.

**2K-G-E REVISED (2026-07-06) — scientific baseline design aligned to
user-approved decisions; two new gating mini-milestones defined.**

The first 2K-G-E proposal (2026-07-03) was never committed; user review
changed several key decisions before commit, so `docs/stage1_scientific_baseline_design.md`
was revised in place rather than amended. 14 binding decisions are now
recorded there ("Binding decisions" section). Highlights of what changed from
the 2026-07-03 draft:
- **Static attributes reopened:** the draft ~16-column sign-off candidate is
  **withdrawn**. The 48-column GAGES-II screening merge remains a valid,
  checksum-verified provenance artifact but is likely insufficient as the
  final modeling matrix — richer source material exists locally
  (`US_data/attributes`, ~28 files, ~350-variable description workbook) and
  is not yet mirrored to h2o/Moriah. Gated on new **Milestone 2K-G-F**.
- **Target normalization:** log-transform **rejected** (poorly aligned with
  flash-flood/high-flow emphasis). Leading candidate is now area-normalized/
  specific discharge, pending feasibility. Gated on new **Milestone 2K-G-G**.
- **`seq_length`:** narrowed and made **binding** — Stage 1 candidates are
  only 12/24/48/72 h; 168/336 h explicitly belong to Stage 2, not Stage 1
  (withdraws the draft's 336 h literature-based proposal).
- **Lead time:** new design axis added — primary 6 h, secondary 12 h, 1/3 h
  diagnostic-only; explicitly separate from `seq_length`.
- **Temporal split dates revised:** train 2020-10-14→2023-12-31, validation
  2024, test 2025 (was train ≤2022-12-31 / val 2023 / test 2024–2025).
- **Spatial split added:** California excluded entirely from Stages 1–3;
  ~10% non-CA spatial holdout, test-only, evaluated on the 2025 test period.
- **California transfer learning (Stage 4) added:** ~90/10 CA split,
  CA-only normalization-refit exception for fine-tuning, compare
  original-vs-fine-tuned on CA holdout.
- **Leakage-prevention rules made explicit:** all Stage 1–3 scalers fit only
  on development-training data/period; Stage 4 CA scalers fit only on the CA
  fine-tuning subset.
- **Loss vs. metrics separated:** training loss still open (depends on target
  scaling); evaluation always in raw `m^3/s`, raw-space NSE primary.
- **Hyperparameters reframed:** the conventional table is now an *initial
  seed config* only — the official benchmark requires a W&B sweep, not yet
  run.
- **W&B policy expanded:** loss/validation curves, LR, epoch timing, run
  duration, GPU type, resource telemetry, in addition to config/provenance.
- **Slurm policy:** stays flexible/parameterized, not hard-pinned; resources
  may be increased later based on telemetry.

A "Before full 2,752-basin NH package generation" checklist was updated to
include the two new mini-milestones. **No code was changed** — this remains
documentation-only; no config written, no package generated, no training run,
no Moriah/California data transfer.

**2K-G-D-A COMPLETE (2026-07-03) — canonical attribute artifact promoted off `tmp`;
h2o checksum verification PASS.**

2K-G-D (same day) identified the static attribute file as an external,
checksum-pinned artifact (per `docs/repo_policy.md` generated-artifact policy — a
generated data product is not committed regardless of its small size) but left it
resident under `/data42/omrip/Flash-NH/tmp/`, and left the h2o-copy checksum
unverified pending h2o shell access. 2K-G-D-A closes both:
- **Promoted** the canonical h2o-resident copy from
  `/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet` (now historical/staged only)
  to the stable project data path
  `/data42/omrip/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet`.
- **Verified** (user-run on h2o): sha256 of both the `tmp/` copy and the newly
  promoted stable-path copy is
  `06a9eeda9e94261d0b1bb9f2c2f42cb6bf11b4c02745d7ed5867ef0e0c0ad0b1` (`ls -lh`: 2.9M
  both) — identical, matching the local repo-fixture checksum recorded at 2K-G-D.
  Full evidence: `docs/stage1_attribute_provenance.md`.
- The parquet itself is still **not committed to git** — only the checksum,
  path, and provenance are documented. `attributes_sha256` continues to be
  written into every package's `run_provenance.json`
  (`scripts/build_stage1_nh_package.py`).
- Remaining open item (non-blocking): the Moriah mirror path
  (`/sci/labs/efratmorin/omripo/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet`)
  is documented but not yet populated or verified.

A design-gate scaffold for the first scientific baseline is now at
`docs/stage1_scientific_baseline_design.md`: purpose/non-goals, dynamic-input set,
static-attribute subset, target cleaning/normalization, forcing-gap policy, loss/metrics,
train/val/test protocol, W&B policy, Slurm partition/GRES parameterization, and evidence
bundle conventions. Most items are explicitly marked **OPEN** — this is a decision
scaffold, not a locked spec. **Correction to prior framing:** earlier entries below
described "lookback-expansion tests (seq_length 72/168/336)" as the next milestone —
`seq_length` is one hyperparameter decided inside the design gate (§9), not the
milestone driver.

**Smoke 1 PASS (2026-07-02) — meteorology ingestion confirmed (retained for reference).**

**This is a technical meteorology-ingestion PASS, not a scientific baseline.**
6 RTMA vars + MRMS QPE + 2 gap flags, `seq_length=24` (same as Smoke 0 — isolates input
expansion from lookback change), 5 basins, 3 epochs, loss NSE.
Purpose: confirm RTMA meteorology loads, normalizes, and trains without error.

**Smoke 1 facts (Slurm job 45370873, 2026-07-02):**
- Node: `catfish-04` (NVIDIA L4, `catfish` partition); wall time: 00:01:41; exit 0:0
- MaxRSS: 1,380,944 KB (~1.35 GB batch step)
- Same package as Smoke 0 (h2o audit 2026-07-02T11:44:43Z — PASS, 0 errors)
- Config: `seq_length: 24`, `epochs: 3`, `loss: NSE`, 8 dynamic inputs — all source-built
- `rtma_2t_K`, `rtma_2d_K`, `rtma_2sh_kgkg`, `rtma_10u_ms`, `rtma_10v_ms` all non-null ✓
- `rtma_2d_K` non-null confirms 2K-F-C-B dewpoint fix carried through correctly
- Epoch 1: 0.00422 (finite ✓); Epoch 2: 0.00360 (finite ✓); Epoch 3: 0.00335 (finite ✓)
- All 3 epochs show monotonically decreasing loss; validation completed each epoch
- Run dir: `/sci/labs/efratmorin/omripo/Flash-NH/runs/flashnh_stage1_smoke1_0207_164941`
- Artefacts: `model_epoch001/002/003.pt` (~83 KB each), optimizer states, TensorBoard events

**[Historical — this "Next"/"Remaining gates" block predates Milestones
2K-G-F-B, 2K-G-G, and 2K-G-H and is superseded by them; see the 2K-G-H
block at the top of this file. Retained for reference only, not current
guidance.]**

**Next: close out attribute-policy sign-off (2K-G-F/2K-G-F-B close-out) now
that the canonical h2o build/audit has PASSed. In parallel, run Milestone
2K-G-G (target scaling + gap policy +
lead-time feasibility report — requires actual NH 1.13 code inspection on
Moriah), then close the remaining sign-off items in
`docs/stage1_scientific_baseline_design.md`, select the non-CA
spatial-holdout basin list, encode the resolved policy into
`config/stage1_scientific_baseline_v001.yaml` + NH YAML, run the W&B
hyperparameter sweep, then generate the full 2,752-basin NH package.**

**Remaining gates before full 2,752-basin NH package + scientific baseline:**
- ~~Attribute provenance / checksum verification~~ — **CLOSED 2K-G-D-A (2026-07-03)**.
  Canonical path promoted off `tmp`; h2o checksum verified PASS (48-column
  screening merge only — see next item for the modeling-matrix gate).
- **Milestone 2K-G-F (Static Attribute Matrix Recovery + Audit): plan done
  2026-07-06**; **2K-G-F-B (builder/auditor + local dry-run + canonical h2o
  build/audit) COMPLETE 2026-07-08** (`docs/stage1_static_attribute_matrix_plan.md`
  §11) — source inventory, coverage cross-check, column-classification
  policy, builder/auditor scripts, local dry-run, and canonical h2o
  build/audit (PASS) are all complete. **Not done:** Moriah mirror of the
  source attributes and derived matrix, attribute-policy final sign-off.
- **NEW — Milestone 2K-G-G (Target Scaling + Gap Policy + Lead-Time
  Feasibility Report):** not started. Requires reading actual NH 1.13 code
  on Moriah (not docs/assumptions) to resolve target-normalization
  feasibility (§5) and forcing-gap-policy feasibility (§6), and to quantify
  sample/window loss across `seq_length`×lead-time combinations.
- Scientific-baseline design gate: **REVISED into 14 binding decisions
  2K-G-E (2026-07-06)** — see `docs/stage1_scientific_baseline_design.md` →
  "Binding decisions." Still open pending 2K-G-F/2K-G-G: target
  normalization, forcing-gap policy, static-attribute column list. Also
  still open: non-CA spatial-holdout basin selection (~10%), California
  basin identification for Stage 4, `seq_length`/lead-time final selection
  (via W&B sweep, not yet run).
- Slurm templates (smoke0/1 sbatch) are hard-pinned to `catfish/L4`. Policy
  is to keep this parameterized/flexible (§11) — sbatch edit itself still
  deferred to when the baseline config is assembled.
- Moriah mirror of the attribute file (documented path, not yet populated/verified) —
  only needed if a Moriah-side build reads the attribute file directly.
- Revised temporal split dates (§8) and California exclusion are **not yet**
  encoded in `scripts/build_stage1_nh_package.py`'s split constants — that is
  a code change, out of scope for documentation-only milestones.

---

**Smoke 0 PASS (2026-07-02) — technical plumbing confirmed (retained for reference).**

Rain-only (`mrms_qpe_1h_mm` + `mrms_qpe_1h_mm_gap`), `seq_length=24`, 5 basins, 2 epochs.

**Smoke 0 facts (Slurm job 45370683, 2026-07-02):**
- Node: `catfish-05` (NVIDIA L4, `catfish` partition); wall time: 00:01:55; exit 0:0
- Package regenerated on h2o (2026-07-02T11:43:53Z) with patched builder; h2o audit PASS
- Config: `dataset: generic`, DD/MM/YYYY dates, `epochs: 2`, `head: regression`,
  `output_activation: linear` — all from source (not manual edits)
- `attributes/attributes.csv: OK` (new canonical layout)
- Epoch 1 avg loss: 0.00577 (finite ✓); Epoch 2 avg loss: 0.00556 (finite ✓); validation completed
- Run dir: `/sci/labs/efratmorin/omripo/Flash-NH/runs/flashnh_stage1_smoke0_0207_153320`
- Artefacts: `model_epoch001.pt`, `model_epoch002.pt` (~77 KB each), optimizer states, TensorBoard events

---

**NH 1.13 compatibility patch applied 2026-07-02 (commits 5e8a334 + 60fce38).**

Manual Smoke 0 diagnostic attempts revealed NH 1.13 config/layout incompatibilities in
the original builder. Source corrected; regenerated package passed h2o audit and Moriah Smoke 0:
- `dataset: generic` (was `GenericDataset`)
- All `_date` fields: `DD/MM/YYYY` (was ISO `YYYY-MM-DD`)
- `epochs` key (was `num_epochs`; rejected by NH 1.13)
- `head: regression`, `output_activation: linear` (were absent)
- `shuffle`, `log_n_basins` removed (rejected by NH 1.13)
- `attributes/attributes.csv` canonical layout (was root-level `attributes.csv`)
- Package-internal `slurm/` no longer generated; repo-level sbatch is the Slurm entry point

---

Pre-conditions completed 2026-07-01:
- Moriah `flashnh-moriah` env installed (Slurm job `45365952` PASS)
- Corrected full-period curated forcing v001 built on h2o (PASS — see below)

---

**Moriah env install PASS (2026-07-01): Slurm job `45365952`.**

- Env prefix: `/sci/labs/efratmorin/omripo/Flash-NH/envs/flashnh-moriah`
- `torch==2.7.0+cu128` installed; `nh-run` present at `envs/flashnh-moriah/bin/nh-run`
- `nh-run --help` confirmed: valid modes `train`, `continue_training`, `finetune`, `evaluate`
- `neuralhydrology` import OK (no `__version__` attribute — expected)
- Log ended with `=== done ===`

**Module fixes applied to both Moriah sbatch scripts** (initial non-interactive shell failure resolved):
1. Source module-system init file if `module` not in PATH
2. `module load spack/all` before any other module
3. Exact module name `miniconda3/24.3.0-gcc-iqeknet` (not `miniconda3/24.3.0`)

**Pilot package transfer to Moriah PASS (2026-07-01):**
- Path: `/sci/labs/efratmorin/omripo/Flash-NH/data/stage1_pilot_v001`
- Verified: 5 NC files, `run_provenance.json`, `configs/stage1_smoke0_nh.yml`,
  `attributes.csv` — all present; size 19 MB.

---

**Corrected full-period curated forcing v001 PASS (2026-07-01): 2,752 basins × 45,720 h.**

Build facts (evidence bundle: `tmp/stage1_curated_forcing_v001_corrected_fullperiod_evidence/`):
- h2o path: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/stage1_basin_hourly_forcings_v001`
- 63/63 months; 2,752/2,752 basins; 45,720 rows/basin; 0 failures
- MRMS gap-hours: 374,272 (= 136/basin × 2,752 — exact); RTMA gap-hours: 5,504 (= 2/basin × 2,752 — exact)
- Wall time: 14.43 h (2026-06-30T10:09Z → 2026-07-01T00:34Z); repo commit at run: `5f07d4b`

Audit (full-period mode): **PASS** — 2,752/2,752 basins checked; all row/gap counts exact.
Sample20 diagnostic: **ALL PASS** — `rtma_2d_K` populated ✓; `rtma_weasd_kgm2` absent ✓.
Generated evidence not committed (local: `tmp/stage1_curated_forcing_v001_corrected_fullperiod_evidence/`).

This closes the 2K-F-C-B corrected-rebuild loop. Full 2,752-basin NH package generation
is unblocked from the forcing side; remaining gates: Smoke 0 PASS + attribute-source cleanup.

---

**Milestone 2K-G-C-A COMPLETE (2026-06-30): Moriah GPU/Conda/Slurm preflight documented.**

Facts confirmed via `ssh`/`srun` reconnaissance on 2026-06-30:
- Login `moriah-gw-01`; project root `/sci/labs/efratmorin/omripo/Flash-NH`
- Partitions: `catfish` (L4, `gpu:l4:8`, 7-day) — chosen for Smoke 0; `salmon` (L40S);
  `goldfish` (H200); `dogfish` (A100, drained); `glacier` (CPU default)
- GPU node `catfish-05`: NVIDIA L4, 23034 MiB; driver 580.95.05 / CUDA 13.0;
  toolkit `cuda/12.8.1` (`nvcc` → 12.8.93)
- Conda module-gated; prefix env pattern under Flash-NH project root confirmed
- Two Slurm templates prepared (`setup_flashnh_moriah_env.sbatch`, `run_stage1_smoke0_moriah.sbatch`)

Full detail: `docs/stage1_neuralhydrology_preflight.md` §10.6.

---

**Milestone 2K-G-B COMPLETE (2026-06-30): NeuralHydrology pilot package built and audited on h2o.**

h2o audit result: **PASS** — 0 errors, 5 warnings, 217 OK checks.
Build time: 4.2 s. Audit timestamp: 2026-06-30T12:38:40Z.
Package: `/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001/`
Evidence: `tmp/stage1_nh_pilot_v001_evidence/` (not committed)

**5-basin audit summary (all pass):**

| Basin | Rows | MRMS gap | RTMA gap | qobs NaN | qobs coverage |
|---|---|---|---|---|---|
| 01019000 | 45,720 | 136 | 2 | 515 | 98.87% |
| 01022500 | 45,720 | 136 | 2 | 6,751 | 85.23% |
| 01033000 | 45,720 | 136 | 2 | 12,088 | 73.56% |
| 01038000 | 45,720 | 136 | 2 | 3,035 | 93.36% |
| 01049500 | 45,720 | 136 | 2 | 6 | 99.99% |

**5 warnings (all expected):** one per basin — qobs NaN counts logged (normal; NH loss-masks missing targets).
No forcing NaN warnings. All forcing variables non-null after gap-fill.

**Key checks confirmed:**
- All 14 variables present per NC (11 forcing + 2 gap flags + qobs_m3s)
- `rtma_weasd_kgm2` absent (forbidden — confirmed)
- `rtma_2d_K` non-null == 45,720 (confirms 2K-F-C-B dewpoint mapping fix carried through)
- `mrms_qpe_1h_mm_gap sum == 136` per basin; `rtma_gap sum == 2` per basin
- Gap fill: MRMS 136 NaN → 0.0 mm/basin; RTMA 2 NaN → linear interp per variable/basin

**Static attribute caveat (cleanup required before full-scale package) — RESOLVED 2K-G-D-A
(2026-07-03), see top of this document and `docs/stage1_attribute_provenance.md`:**
`reports/flashnh_basin_screening_v001/all_basins_merged.parquet` is **not tracked in git**
(verified with `git ls-files` on h2o). The h2o builder used a manually staged copy at
`/data42/omrip/Flash-NH/tmp/all_basins_merged.parquet` (this path is now historical/staged
only — promoted to `/data42/omrip/Flash-NH/data/static_attributes/gagesii_v001/all_basins_merged.parquet`,
checksum-verified, at 2K-G-D-A).
The 5-basin pilot PASS is valid. Before full 2,752-basin NH package generation, this file
must be made canonical: committed to the repo or documented as a stable h2o-resident input
with explicit provenance. This is a cleanup gate, not a blocker for Moriah transfer.

**Package structure (on h2o):**
```
/data42/omrip/Flash-NH/tmp/stage1_nh_pilot_v001/
  time_series/{STAID}.nc     # 5 NCs; 14 vars; 45,720 rows; float32; _FillValue=-9999.0
  attributes.csv             # 5 basins × 47 cols
  basins/smoke{0,1}_{train,val,test}.txt
  configs/stage1_smoke{0,1}_nh.yml
  slurm/smoke{0,1}.sh        # Moriah Slurm job templates
  manifests/                 # dataset_manifest.json + variable_schema.csv + gap_fill_report.csv + per_basin_summary.csv
  run_provenance.json + README.md + audit_summary.md
```

**Next: 2K-G-C — Moriah transfer + environment preflight + Smoke 0.**
Transfer pilot package (`scp`), confirm NH conda env on GPU node, run Smoke 0 (seq_length=24, 2 epochs).
No NH training has run yet. Full 2,752-basin NH package generation waits for:
(1) corrected full forcing rebuild PASS on h2o; (2) attribute-source cleanup
(**resolved 2K-G-D-A, 2026-07-03** — see top of document).

---

**Milestone 2K-G-A COMPLETE (2026-06-30): NeuralHydrology pilot package preflight design + corrections.**

Design frozen in `docs/stage1_neuralhydrology_preflight.md` (Part I), with corrections applied
after initial commit `fa6754b`:
- NH package format: GenericDataset single-NC-per-basin, `date` coord, float32, `_FillValue=-9999.0`
- Smoke 0: rain-only (mrms_qpe_1h_mm + gap flag, 5 basins, 1–2 epochs); `seq_length: 24`, `predict_last_n: 1`
- Smoke 1: minimal meteorology (6 forcings: mrms + rtma_{2t,2d,2sh,10u,10v}); `seq_length: 24`
  (same as Smoke 0 — isolate input expansion from lookback change; 72/168 h are later separate tests)
- Gap-fill policy (Smoke 0/1 pilot policy only): MRMS gaps → 0.0 mm; RTMA gaps → linear interp; gap flags retained
- Final training gap policy: window-exclusion preferred over silent fill; to be decided after Smoke 1
- Moriah layout: `/sci/labs/efratmorin/omripo/Flash-NH/{repos,envs,data,runs,logs,slurm,evidence}`
- NH setup: clean upstream `neuralhydrology` clone; no fork until specific limitation demonstrated

---

**Milestone 2K-F-C-B COMPLETE (2026-06-30): Curated forcing schema/mapping correction.**

Full-period build structurally PASS on h2o (2026-06-30, 2,752 basins, 45,720 h, 14.49 h wall),
but post-build non-null check found two all-NaN variables. Build is **schema-superseded**;
corrected rebuild required before final certification.

**Schema issues found and corrected in code:**
- `rtma_2d_K` (dewpoint): all-NaN because builder mapped source `d2m` → `rtma_2d_K`, but
  actual source variable is `2d`. Fixed: `"2d" → "rtma_2d_K"` in both builders.
- `rtma_weasd_kgm2`: all-NaN because `weasd` is absent from all 63 monthly source chunks.
  RTMA precipitation (`ACPC01`) is not present. Removed from schema entirely.
- `rtma_2d_K` is **retained** (source `2d` confirmed present in all sampled months with
  `variable_standard_name=dewpoint_temperature_2m`).

**Corrected v001 schema:** 1 MRMS variable + 10 RTMA variables + 2 gap flags = 13 columns.

**Full-period structural build evidence (schema-superseded, not committed):**
- Period: 2020-10-14T00Z – 2025-12-31T23Z
- 63/63 months, 2,752 basins, 45,720 rows/basin, 374,272 MRMS gap-hrs, 5,504 RTMA gap-hrs
- Full-period audit: PASS (structural); wall time 14.49 h; commit at run `addfdd2`
- Note: accidental second launch was stopped early; post-interruption audit PASS confirmed
  product not corrupted. `build.log` may contain aborted-rerun lines after first PASS.
- Evidence under `tmp/stage1_curated_forcing_v001_schema_issue_evidence/` (not committed)

**Corrected full-period rebuild:** PASS (2026-07-01) — see current milestone block above.
**Design doc:** `docs/stage1_curated_forcing_product_v001_design.md`

---

**Milestone 2K-F-B COMPLETE (2026-06-29): Curated forcing product v001 builder + smoke test — PASS.**

Builder (`build_stage1_curated_forcing_basin_parquets.py`), auditor
(`audit_stage1_curated_forcing_basin_parquets.py`), and h2o launcher implemented and committed
(`6f4de49`). 5-basin / 2020-11 smoke test run on h2o: all 9 acceptance criteria PASS.
- 5/5 basins (`01440000`, `03021350`, `08155541`, `09484000`, `01019000`); 720 h each
- 0 MRMS gap-hours; 10 RTMA gap-hours (2/basin) at 2020-11-12T09Z/T10Z
- Coverage 0.9972; `rtma_gap=True` confirmed at both known timestamps; MRMS not falsely flagged
- Auditor exit 0; SHA-256 checksums verified; commit at run `6f4de498`
- Note: `02231000` attempted but absent from 2020-11 source; builder correctly halted; not a failure
- h2o output: `/data42/omrip/Flash-NH/tmp/stage1_curated_forcing_smoke_20260629T132757Z`

---

**Milestone 2K-E COMPLETE (2026-06-24): Full-period forcing extraction audit — PASS_WITH_CAVEATS.**

Full-period MRMS+RTMA basin-average forcing extraction (63 months, 2020-10 → 2025-12,
2,752 basins) is complete on h2o. Post-run audit finished locally.

**Audit result summary:**
- 63/63 months `all_pass=True`, 0 failures
- 1,509,422,464 combined rows (125,447,168 MRMS + 1,383,975,296 RTMA); 0 row-count mismatches
- 11 RTMA variables, uniform; `rtma_10wdir_absent` and `rtma_orog_absent` confirmed all months
- 138 missing hour-products across 20 months (136 MRMS + 2 RTMA), all `not_in_s3`
- MRMS 24h window impact: 949 / 45,697 windows (2.08%); RTMA: 25 / 45,697 (0.05%)
- 0 basin×product pairs incomplete across all months
- 0 unexpected warnings
- Caveat: two-commit provenance (2020-10 → `194a489`; 2020-11 → 2025-12 → `7e43760`); documentation only
- **No rerun required**

**Full audit result:** `docs/stage1_forcing_fullperiod_audit.md`  
**Audit plan:** `docs/stage1_forcing_fullperiod_postrun_audit_plan.md`  
**Generated audit tables (not committed):** `tmp/stage1_forcing_fullperiod_postrun_audit_20260624T060504Z/`

**Next step:** Milestone 2K-F-B — curated forcing product v001 builder + 5-basin smoke test on h2o.
Design frozen in `docs/stage1_curated_forcing_product_v001_design.md`. Not model training yet.

**Pilot visual QC PASS (2026-06-25/28):**
- Basin-timeseries pilot: 6/6 cases OK (VQC-001, -004, -007, -009, -012, -020).
  Time-series rendering, gap labeling, VQC-001 boundary clip, and qobs alignment all pass.
  h2o output: `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod_visual_qc_pilot_20260625T123337Z`
- Spatial MRMS smoke (VQC-012, VQC-009): basin=Y, gauge=Y. Raster placement consistent
  with observed qobs responses. No extraction or alignment failures detected.
  h2o output (VQC-012): `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod_spatial_mrms_qc_smoke_20260625T142012Z`
- This is a technical/rendering PASS and scientific QC evidence improvement.
  It is **not a final full forcing certification** — 15 of 21 cases not yet animated.
- Generated outputs (PNG/GIF/CSV/summary) remain under `tmp/` and are not committed.
- See `docs/stage1_forcing_fullperiod_visual_qc_animation_plan.md` for full evidence.

---

Stage 1 full 2,843-basin USGS IV target acquisition structurally complete (2026-06-13).
Target policy configured (`config/stage1_target_policy.yaml`, 2026-06-15).
h2o preprocessing environment installed and smoke-tested (`flashnh-stage1`, 2026-06-15).
Target package builder + auditor implemented, smoke-tested, and h2o policy-smoke PASS (2026-06-15).
**v001 target package (2,752 basins) built and audited on h2o (2026-06-16): PASS — 0 errors, 0 warnings.**
**Milestone 2K-A COMPLETE (2026-06-18): v001 basin-weight tables built on h2o — 2,752/2,752 basins, PASS.**
**Milestone 2K-B COMPLETE (2026-06-18): forcing extraction smoke test — PASS. RTMA 48/48 h; MRMS 27/48 h (21 `not_in_s3`, expected early archive gap).**
**Milestone 2K-C COMPLETE (2026-06-18): October 2020 one-month run — PASS.
432h, 2,752 basins, 396/432 MRMS, 432/432 RTMA, 14,167,296 rows, 15h 05m wall.
Full-period extraction PAUSED — 66.5-day projected wall time requires 2K-D optimization.**
**Milestone 2K-D COMPLETE (2026-06-20): D1 serial optimization → 24.7× speedup
(91.9 s → 2.17 s/hr, commit `3ff4965`). Outer-parallelism x3×dw6 → 3.04 days projected
(commit `a275296`). D2 deferred. x4 not recommended.
Decision: full-period launch — 3 concurrent chunks × 6 download workers.**
**Milestone 2K-E pre-launch patch COMPLETE (2026-06-20): `GROUP_ID=A/B/C` and `DRY_RUN=1`
added to fullperiod launcher; path safety guard and per-group logs; reporter updated.
Dry-run validation pending on h2o. Full-period extraction NOT yet launched.**

See `docs/stage1_hpc_transition_preflight.md` for the full audit summary and
`docs/stage1_target_policy.md` for target-policy rationale.

### Quick summary

- 2,843 canonical hourly NetCDF files on h2o at `/data42/omrip/Flash-NH/tmp/stage1_full_2843/`
- Coverage 0.9652 overall; 2,754 basins with `historical_training_utility_flag=True`
- 89 basins with late-period gaps (`TARGET_OPERATIONAL_REVIEW`) — hold out of first package
- 18 basins with negative qobs in the acquisition audit — set to NaN during package build
  (2 heavily-negative special-review basins excluded from v001; 16 basins cleaned, 235 values neg→NaN)
- `TARGET_QUALITY_REVIEW` (1,375 basins): eligible for training; spike flag is advisory only
- No systematic offset issues (0 basins)

### h2o / Moriah operating plan (as of 2026-06-15)

Key policy clarifications from PI:
- h2o is **storage, downloads, preprocessing, and assembly** — not training
- h2o has **no usable GPU** (`nvidia-smi` not found; PI confirms)
- No scheduler by design; `screen` is the agreed background job manager
- CPU compute allowed with etiquette: ≤50–60% CPU; start 16–32 workers; notify before long jobs
- `/data42/omrip` is not auto-deleted; `/data42` is not backed up
- `/data42/hydrolab/Data/Flash-NH_data/` subfolders allowed with reproducibility provenance
- **NeuralHydrology training → Moriah cluster** (`/sci/labs/efratmorin/omripo/PhD`)

See `docs/stage1_h2o_operations_preflight.md` for full gate status.

### h2o environment status (as of 2026-06-18)

- **Prefix:** `/data42/omrip/Flash-NH/envs/flashnh-stage1`
- **Python:** `3.11.15` | **Size:** `7.0 G`
- **Smoke test:** ALL PASS — core, geospatial, dask, cfgrib/eccodes, NetCDF, Parquet, neuralhydrology
- **Log:** `/data42/omrip/Flash-NH/tmp/env_smoke_20260615T120918Z/env_smoke.log`
- **Activation on h2o:** `source /opt/conda/etc/profile.d/conda.sh && conda activate /data42/omrip/Flash-NH/envs/flashnh-stage1`
- **Activation caveat:** The shell prompt may show `(flashnh-stage1)` while `which python` still
  points to `/opt/conda/envs/iacpy3_2025/bin/python`. Always run the explicit `source` + `conda activate`
  sequence and verify with `which python` before running any job. Observed during 2K-A (2026-06-18);
  clean reactivation resolved it.
- **py7zr added (2026-06-18):** Installed `py7zr` into `flashnh-stage1` using the standard h2o workaround:
  `CONDA_PKGS_DIRS=/home/omrip/.conda/pkgs conda install --solver classic py7zr`.
- **Caveat:** `neuralhydrology` pip-pulled CUDA torch (2.12.0+cu130); env is 7.0 G vs lean CPU intent.
  `cuda_available=False` on h2o — functionally harmless. Future spec revision to use `--no-deps` or CPU torch.
- **h2o is not for NeuralHydrology training.** Training remains designated for Moriah cluster.

See `docs/stage1_environment.md` for full install notes, workaround, and CUDA caveat details.

### Target package builder status (as of 2026-06-16)

Milestone 2J-B: **COMPLETE** — scripts implemented, smoke-tested locally and on h2o, full v001 build PASS.

- **Builder:** `scripts/build_stage1_target_package.py`
- **Auditor:** `scripts/audit_stage1_target_package.py`
- **Launcher:** `scripts/run_stage1_target_package_v001_h2o.sh` (commit `3ac51ff`)
- **Doc:** `docs/stage1_target_package_builder.md`
- **Local smoke result (2026-06-15):** 5/5 PASS — 0 errors, 0 warnings
- **h2o policy smoke (2026-06-15):** PASS — 4 basins, 01135300 excluded (hist_util=False),
  08010000 cleaned 95 neg→NaN; audit 0 errors/0 warnings; 02299472 halt confirmed (EXIT 1)
  - `canonical_merged` confirmed: 2,843 flat NCs, 2,843 unique STAIDs, 0 recursive duplicates
- **Full h2o v001 build (2026-06-16): PASS — 0 errors, 0 warnings**
  - Input: 2,843 NCs from `canonical_merged`
  - Excluded: 2 (`--exclude-staids`) + 89 (policy: `hist_util=False`) = 91 total excluded
  - Built: **2,752 basins**, 0 failed
  - Cleaned: 235 neg→NaN across 16 basins; NaN 3,880,507 → 3,880,742; valid hours 121,940,698
  - Audit: 2,752/2,752 checksums OK; 89 held-out absent; SR basins absent; 1,373 TQR advisory
  - Audit runtime: 18.8 s
  - policy_sha256: `449165686d033b9cdbd395ad70e64a3bfa82d01757021e62059f254a2a30d691`
  - Evidence bundle: `tmp/stage1_target_package_v001_evidence/` (not committed)
  - Full result: `docs/stage1_target_package_v001_result.md`
- **Special-review 02299472/04073468:** excluded from v001; disposition open for future v002

See `docs/stage1_target_package_builder.md` for full commands and acceptance criteria.

### Stage 1 forcing — Milestone 2K-A (completed 2026-06-18)

Input preflight and v001 basin-weight table build on h2o. **PASS — 2,752/2,752 basins.**

**Input preflight (`verify_stage1_forcing_inputs_h2o.sh`):** 10/10 PASS, 0 WARN, 0 FAIL.

**Key input locations on h2o:**

| Item | Path | Notes |
|---|---|---|
| v001 basin list CSV | `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/v001_basin_list.csv` | 2,752 rows excl. header |
| CAMELSH shapefile | `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/02_basin_geometries/camelsh/shapefiles/CAMELSH_shapefile.shp` | 2,752 polygons; no `.prj`, EPSG:4326 |
| MRMS grid def | `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/grid_definitions/mrms_grid_definition.json` | v001 flat layout (not pilot path) |
| RTMA grid def | `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/grid_definitions/rtma_grid_definition.json` | same |

**Weight Parquets (output):**

| File | Size | Basins |
|---|---|---|
| `02_basin_geometries/weights/mrms/v001_2752_mrms_weights.parquet` | 37 MB | 2,752/2,752 |
| `02_basin_geometries/weights/rtma/v001_2752_rtma_weights.parquet` | 12 MB | 2,752/2,752 |

All paths relative to `/data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/`.

**Clean build command:**

```bash
python scripts/build_stage1_basin_weights.py \
    --config configs/stage1_forcing_fullperiod.yaml \
    --data-root /data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod \
    --basin-list /data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/v001_basin_list.csv \
    --out-tag v001_2752 \
    --grid-def-dir /data42/omrip/Flash-NH/tmp/stage1_forcing_fullperiod/grid_definitions \
    --skip-qc-plots
```

Fatal validation: all PASS. `--skip-qc-plots` used because the h2o CAMELSH shapefile lacks
`LNG_GAGE`, `LAT_GAGE`, `DRAIN_SQKM` columns (schema: `LAYER, MAP_NAME, AREA, PERIMETER, GAGE_ID, geometry`).
QC plotting is advisory; the fix is in commit `026c363`.

**Operational lessons from 2K-A:**

- **Activation caveat:** Shell prompt can show `(flashnh-stage1)` while `which python` points to
  the wrong env. Always verify with `which python` after activation.
- **py7zr:** Added to `flashnh-stage1` on h2o using `CONDA_PKGS_DIRS` + `--solver classic` workaround.
- **PS1 helper broken:** `scripts/prepare_stage1_forcing_inputs_h2o.ps1` fails to parse on
  Windows PowerShell 5.1 (8 AST parse errors). It is not needed for 2K-B (grid JSONs and
  CAMELSH shapefile are already in place). Fix in a separate commit before relying on it again.
- **Stale verifier message:** `verify_stage1_forcing_inputs_h2o.sh` still prints
  "Ready to proceed to Milestone 2K-A" even after weights are built. Minor stale message;
  not a blocker. Clean up in a later small commit.
- **Grid-def path:** `build_stage1_basin_weights.py` now supports `--grid-def-dir` with 3-level
  auto-discovery (explicit → v001 flat → pilot legacy). Pass it explicitly to avoid ambiguity.

### Stage 1 forcing — Milestone 2K-B (completed 2026-06-18)

Forcing extraction smoke test on h2o. **PASS — all 12 validation checks passed.**

**Evidence:** Compact evidence bundle inspected locally from `tmp/stage1_forcing_smoke_evidence/`
(not committed). Evidence files: `smoke_manifest.json`, `smoke_summary.md`,
`smoke_live_run.log`, `smoke_hourly_runtime_and_volume.csv`, `smoke_missing_files.csv`.

**Original smoke was run via direct extractor invocation.** The launcher (`scripts/run_stage1_forcing_smoke_h2o.sh`)
raised `CondaError: Run 'conda init' before 'conda activate'` when invoked as `bash script.sh`
in a non-interactive shell, even after the PATH-prepend patch in `43af035`. The launcher
activation block was subsequently patched (commit `ccb2631`) to source `conda.sh` unconditionally
and make `conda activate` non-fatal.

**Launcher activation fix verified on h2o (2026-06-18):** After pulling `ccb2631`,
`bash scripts/run_stage1_forcing_smoke_h2o.sh` completed end-to-end via the launcher
wrapper. Python resolved correctly to `/data42/omrip/Flash-NH/envs/flashnh-stage1/bin/python (Python 3.11.15)`.
This was a cached/resume rerun (0.0 B downloaded, ~1m 12s elapsed); output row counts and
PASS status matched the original uncached run. **The launcher activation bug is resolved.**
Download and runtime estimates for 2K-C should be taken from the original uncached run (10m 13s, ~3.2 GB), not this verification rerun.

**Smoke results:**

| Metric | Value |
|---|---|
| Period | 2020-10-14T00:00:00Z – 2020-10-15T23:00:00Z |
| Basins | 10 |
| MRMS hours extracted | 27/48 |
| MRMS missing | 21 (`not_in_s3`, 2020-10-14T00Z–20Z — see note below) |
| RTMA hours extracted | 48/48 |
| RTMA missing | 0 |
| `mrms_smoke.parquet` rows | 270 (27 h × 10 basins) |
| `rtma_smoke.parquet` rows | 5,280 (48 h × 10 basins × 11 vars) |
| `combined_smoke.parquet` rows | 5,550 |
| Wall clock | 10m 13s |
| Downloaded | ~3.2 GB (RTMA `selected_messages`, 4 workers) |
| `all_pass` (manifest) | `true` |
| Git commit at run time | `43af035d` |

**MRMS 21-hour early archive gap (expected):** `noaa-mrms-pds` QPE 1h Pass1 coverage for
2020-10-14 begins at 21:00Z, not midnight. The first 21 hours (00Z–20Z) are genuinely
absent from S3 — this is a permanent upstream archive gap, not a pipeline error.
The full-period first chunk (`2020-10`) will carry the same 21-hour gap in its
`missing_files.csv`. All subsequent months have complete MRMS coverage.

**Validation checks (all PASS):**
`mrms_extracted_hours_gt_zero` · `mrms_N_basins_per_ok_hour` · `mrms_no_all_null_weighted_mean`
· `mrms_valid_weight_fraction_ok` · `mrms_parquet_written` · `rtma_extracted_hours_gt_zero`
· `rtma_10wdir_absent` · `rtma_orog_absent` · `rtma_at_least_8_variables`
· `rtma_no_all_null_weighted_mean` · `rtma_parquet_written` · `combined_parquet_written`

**Performance notes:**
- RTMA `selected_messages` download: median ~42 s/file at 4 workers → ~33–40 h total at 16 workers.
- MRMS download: ~0.3–1.3 s/file (cfgrib cold start on first file only). Negligible vs RTMA.
- Estimated full-period RTMA raw: ~3.2 TB (`selected_messages`); MRMS raw: ~0.5 TB.

### Stage 1 forcing — Milestone 2K-C (completed 2026-06-18)

October 2020 one-month forcing extraction on h2o. **PASS — all 12 extractor validation checks passed.**

**Evidence:** Compact bundle in `tmp/stage1_evidence_exports/2020-10/` (not committed).

| Metric | Value |
|---|---|
| Period | 2020-10-14T00Z – 2020-10-31T23Z |
| Scheduled hours | 432 |
| Basins | 2,752 |
| MRMS extracted | 396/432 |
| MRMS not_in_s3 | 36 (3 clusters — see below) |
| RTMA extracted | 432/432 |
| RTMA variables | 11 (incl. diagnostic `ceil`, `vis`; `10wdir`/`orog` absent, confirmed) |
| Combined rows | 14,167,296 (1,089,792 MRMS + 13,077,504 RTMA) |
| MRMS raw | 207 MB |
| RTMA raw | 30.7 GB |
| Wall clock | 15h 04m 57s (`download_workers=8`) |
| `all_pass` | `true` |
| Git commit at run | `194a489` |

**MRMS 36-hour gap (permanent S3 gaps — not pipeline errors):**

| Cluster | Hours | Timestamps |
|---|---|---|
| Archive-start | 21 h | 2020-10-14T00Z–20Z |
| Oct 25–26 outage | 14 h | 2020-10-25T23Z; 2020-10-26T00Z–11Z, 15Z |
| Oct 29 spot | 1 h | 2020-10-29T23Z |

**Throughput and full-period projection:**

- Actual throughput: 125.7 s/hr (serial, extraction-dominated)
- Full-period projection at current serial code: **66.5 days** (45,720 h × 125.7 s / 86400)
- Primary bottleneck: `extract_basin_statistics` in `src/pipeline/extraction.py:396`
  — `weights_df.loc[weights_df["STAID"] == staid]` O(N) scan, 30,272 calls per RTMA hour
- The 20.2-day figure from `scaling_estimates.json` was computed from RTMA download time only
  (download is pipelined/prefetched and is NOT on the serial critical path)

**Full-period extraction was PAUSED at 2K-C completion.** 2K-D is now COMPLETE — see section below.

### Stage 1 forcing — Milestone 2K-D (completed 2026-06-20)

Extraction optimization and outer-parallelism throughput benchmark.
**COMPLETE — effective full-period projection 3.04 days (3 concurrent chunks × 6 download workers).**

#### D1: Serial extraction optimization (commit `3ff4965`)

Two targeted changes to `src/pipeline/extraction.py` and `scripts/extract_stage1_forcing_chunk.py`:

1. **Pre-grouped weight lookup** — `_build_basin_cells()` pre-groups the weight DataFrame by
   STAID into a `{STAID: (row_idx, col_idx, norm_w)}` dict at startup. Each per-basin-hour call
   becomes an O(1) dict lookup instead of an O(N) boolean scan over the 2,752-row weight table
   (90,816 scans/RTMA-hour eliminated).
2. **Batched percentile computation** — 7 sequential `np.percentile` calls replaced with one
   batched call, eliminating 635,712 redundant sort passes per RTMA-hour.

**Measured result:** `extraction_median_s` 91.976 s → 2.17 s/hr (**24.7× speedup**).
Bottleneck fully shifted from extraction CPU to S3 download. D2 process-workers not needed.

#### Download-worker sensitivity benchmark (48h RTMA-only, 2,752 basins)

Commit `3ff4965`; RTMA `selected_messages`; Oct 2020 period; all runs `all_pass=True`.

| Workers | Wall (s) | Proj. days | dl_median (s) | ext_median (s) |
|---|---|---|---|---|
| 2  | 1157.7 | 12.76 | 31.3 | 2.21 |
| 4  | 804.8  | 8.87  | 31.3 | 2.19 |
| 8  | 642.9  | 7.09  | 35.9 | 2.18 |
| 16 | 570.5  | **6.29** | 44.9 | 2.17 |

Individual download time increases with worker count (S3 bandwidth sharing) but wall-clock improves
via prefetch concurrency. dw16 projects 6.29 days. D2 process-workers deferred; outer parallelism
is the lever for sub-4-day throughput.

#### Outer-parallelism benchmarks (RTMA-only, 48h per chunk, 2,752 basins)

All chunks `all_pass=True`, `successful_hours=48/48`, `actual_rows=1,453,056`.

**x2 — 2 chunks × dw8 (16 total S3 connections):**
Commits `cf8db74`; evidence `tmp/stage1_2kd_evidence/outer_parallel_rtma_48h_dw8_x2/`.

| Chunk | Chunk wall (s) | dl_median (s) | ext_median (s) |
|---|---|---|---|
| outer-x2-a | 735.4 | 47.2 | 2.195 |
| outer-x2-b | 720.0 | 43.1 | 2.291 |
| **Parent wall** | **736 s** | | |

Projection: 45720 × 736 / (2 × 48) / 86400 = **4.057 days — YELLOW (partial scaling).**

**x3 — 3 chunks × dw6 (18 total S3 connections):**
Commit `a275296`; evidence `tmp/stage1_2kd_evidence/outer_parallel_rtma_48h_dw6_x3/`.

| Chunk | Chunk wall (s) | dl_median (s) | ext_median (s) |
|---|---|---|---|
| outer-x3-a | 825.9 | 45.9 | 2.233 |
| outer-x3-b | 801.1 | 43.9 | 2.206 |
| outer-x3-c | 801.2 | 42.5 | 2.204 |
| **Parent wall** | **826 s** | | |

Projection: 45720 × 826 / (3 × 48) / 86400 = **3.035 days — USEFUL GREEN.**

#### Decisions (all binding)

- **Stop performance optimization.** 3.04 days projected is within the acceptable range.
- **D2 process-workers: deferred indefinitely.** Extraction is 2.17 s/hr; download (43–46 s/file)
  dominates. Process parallelism within a single chunk would not improve end-to-end throughput.
- **x4 outer-parallelism: not recommended.** x3 achieves 3.04 days; x4 would push total S3
  concurrency to 24 workers, increasing contention and operational risk for marginal gain.
  RTMA-only benchmark may understate MRMS+RTMA mixed-product overhead.
- **Full-period launch recommendation:** 3 concurrent chunk processes × 6 download workers each.
  All outputs under `/data42/omrip/Flash-NH/`. Mechanism: 3 independent screen sessions covering
  non-overlapping month groups (~21 months each), or a new parallel launcher.
  See updated `docs/stage1_forcing_fullperiod_launch_plan.md` for Phase 2 outer-parallel details.

### Immediate next steps

The v001 target package is **streamflow-only**. Full NeuralHydrology training requires
forcing data and package assembly on h2o before any Moriah transfer.

1. ~~**Push 2K-E pre-launch patch and pull on h2o**~~ — **COMPLETE (2026-06-20).**
2. ~~**Stage 1 forcing acquisition plan + weight build (2K-A)**~~ — **COMPLETE (2026-06-18).**
3. ~~**Milestone 2K-B — forcing extraction smoke test**~~ — **COMPLETE (2026-06-18): PASS.**
4. ~~**Milestone 2K-C — October 2020 one-month run**~~ — **COMPLETE (2026-06-18): PASS.**
4b. ~~**Milestone 2K-D — extraction optimization + h2o CPU-parallel benchmark**~~ — **COMPLETE (2026-06-20): PASS.**
4c. ~~**Milestone 2K-E — full-period forcing extraction**~~ — **COMPLETE and AUDITED (2026-06-24): PASS_WITH_CAVEATS.**
    63/63 months, 1.51B rows, 0 failures. See `docs/stage1_forcing_fullperiod_audit.md`.
5. ~~**Visual / event QC case selection + pilot animation + spatial MRMS QC**~~ — **PILOT VISUAL QC PASS (2026-06-25/28).**
   21 cases generated (seed=42). Basin-timeseries pilot 6/6 OK. Spatial MRMS smoke VQC-009/VQC-012 PASS (basin=Y, gauge=Y).
   Case selection: `docs/stage1_forcing_fullperiod_visual_qc_selection.md`.
   Animation plan and evidence: `docs/stage1_forcing_fullperiod_visual_qc_animation_plan.md`.
   Outputs under `tmp/` (not committed). 15 remaining cases not yet animated — not a final certification.
6. ~~**Curated forcing product v001 design (Milestone 2K-F-A)**~~ — **COMPLETE (2026-06-29).**
   Product contract frozen: wide-format per-basin Parquet, gap-flag columns, manifest, provenance.
   Design doc: `docs/stage1_curated_forcing_product_v001_design.md`.
7. ~~**Curated forcing product v001 — builder + smoke test (Milestone 2K-F-B)**~~ — **COMPLETE (2026-06-29): PASS.**
   5/5 basins, 720 h, 0 MRMS gaps, 10 RTMA gap-hours (coverage 0.9972). Scripts: commit `6f4de49`.
   h2o output: `/data42/omrip/Flash-NH/tmp/stage1_curated_forcing_smoke_20260629T132757Z/`.
8. **Curated forcing product v001 — corrected schema build (Milestone 2K-F-C)** — schema
   corrected in 2K-F-C-B (2026-06-30): dewpoint mapping fixed, `rtma_weasd_kgm2` removed.
   Next: corrected 5-basin full-period pilot on h2o (`--max-basins 5 --overwrite`), then
   full 2,752-basin rebuild authorization. Full rebuild NOT yet authorized.
9. **Milestone 2K-G-B — NH pilot package builder** — implement `scripts/build_stage1_nh_package.py`
   on h2o: merge corrected forcing Parquets + target NCs into 5-basin GenericDataset NCs,
   apply gap-fill policy (MRMS→0.0, RTMA→interp), write `attributes.csv` and basin lists.
   Transfer pilot package (~25 MB) to Moriah.
9a. **Milestone 2K-G-C — Moriah environment + Smoke 0** — install `flashnh-moriah` conda env
    (PyTorch+CUDA, NH), run Smoke 0 Slurm job (5 basins, 2 epochs, mrms_qpe_1h_mm only),
    confirm finite loss and checkpoint.
9b. **Milestone 2K-G-D — Smoke 1** — add RTMA meteorology, confirm `rtma_2d_K` non-null.
    Preflight design: `docs/stage1_neuralhydrology_preflight.md`.
10. **Moriah transfer layout and checksum-verified transfer** — define directory structure
    and `rsync`/`scp` transfer procedure; verify checksums on arrival before training.
11. **Moriah training environment and config** — only after the assembled package passes
    audit on Moriah. NeuralHydrology training remains designated for Moriah cluster.

#### 2K-C pre-launch checklist and caution

Before any 2K-C run, confirm all of the following:

**Launcher verification (new requirement):**
- Pull latest commits on h2o: `git pull --ff-only`
- Run a dry activation test: `bash scripts/run_stage1_forcing_smoke_h2o.sh --help` or check that
  the launcher reaches the Python version line without error.
- The launcher activation bug (CondaError in non-interactive shells) is patched in the current commit.
  **Verify the fix is working on h2o before launching 2K-C.**

**One-month dry run before full 63-month launch:**
- Run 2020-10 alone first (`screen -S flashnh-2020-10 bash scripts/run_stage1_forcing_fullperiod_h2o.sh`
  with the month list reduced to a single entry, or via direct extractor for 2020-10-14T21Z – 2020-10-31T23Z).
- Confirm the 2020-10 chunk manifest is written, `missing_files.csv` contains exactly 21 MRMS
  `not_in_s3` entries for 2020-10-14T00Z–20Z, and Parquet row counts are consistent.
- Pull the 2020-10 evidence bundle locally before enabling the full loop.

**Expected 2020-10 MRMS 21-hour gap:**
- 2020-10-14T00Z–20Z will appear as `not_in_s3` in `missing_files.csv` for the first chunk.
- This is a documented upstream archive gap, not a pipeline error. Do not treat as a blocker.
- All hours from 2020-10-14T21Z onward and all subsequent months have complete MRMS coverage.

**PI notification:**
- Notify PI/machine owner before starting the full 63-month extraction loop.
- Check `uptime` before launch; hold if 1-min load > 0.7 × nproc.
- Target ≤ 50–60% CPU; start with 16 workers; increase only after monitoring a full chunk.

**Storage and raw GRIB2 deletion policy:**
- Raw MRMS + RTMA GRIB2 cache accumulates to ~3.7 TB over the full period.
- After each quarter's monthly chunk Parquets are written and checksummed, delete the
  corresponding raw GRIB2 cache to free space. Do not delete until Parquets are verified.
- Monthly chunk Parquets + per-basin forcing NCs are the curated products; raw GRIB2 is reproducible.
- Do not exceed ~20 TB total across all Flash-NH data on `/data42`.

**Evidence-bundle pull policy:**
- After every quarter (roughly every 3 months of chunks), transfer compact evidence bundles
  locally: chunk manifests (`*_manifest.json`) and missing-file CSVs (`*_missing_files.csv`).
- Do not transfer raw GRIB2, staging Parquets, or combined chunk Parquets unless needed for debugging.
- Document each quarterly bundle in `docs/FLASHNH_CURRENT_STATE.md` before proceeding.

**Progress monitoring:**
- Attach to the screen session with `screen -r flashnh-fullperiod` to check live log output.
- Each monthly chunk writes a progress log to `{FORCING_ROOT}/manifests/{chunk_label}_live_run.log`.
- Check `uptime` and `df -h /data42` periodically (once per few hours).
- A per-month completion summary will be logged; each month's manifest is the checkpoint.

**Stop and resume procedure:**
- To stop cleanly: `Ctrl-C` inside the screen session; the current hour's staging Parquet may be incomplete.
- To resume: re-run the launcher with `--resume`; already-written staging Parquets for completed hours
  are skipped automatically.
- Each completed monthly chunk is independent; re-running a month re-uses cached raw files and
  skips already-extracted hours.

**Special-review disposition (02299472/04073468)** — open for future v002, not a blocker
for steps 3–8 above. 02299472: 2,605 neg; 04073468: 2,054 neg.

The following require additional confirmation before proceeding:

- Promotion of curated data to shared lab storage — gate G4 CONDITIONALLY UNBLOCKED
  (confirm write access to `/data42/hydrolab/Data/Flash-NH_data/` before first promotion).
- NeuralHydrology training — gate G3 NOT PLANNED ON h2o; blocked on Moriah scheduler
  confirmation and env setup.

**Do not run TB-scale spatial downloads without smoke-test sign-off under etiquette rules.**

---

## Milestone 2G — NeuralHydrology NetCDF builder + preflight auditor (completed 2026-06-09)

NeuralHydrology-compatible January 2023 pilot package built and audited.
Full documentation: `docs/stage1_neuralhydrology_preflight.md`

**Scripts:**
- `scripts/build_stage1_neuralhydrology_january_pilot.py` — builder (~8s)
- `scripts/audit_stage1_neuralhydrology_january_pilot.py` — auditor (~20s)

**Package:** `tmp/stage1_pilot_dryrun/12_neuralhydrology_january_pilot_dataset/package/` (gitignored)

**Audit result:** PASS — 0 errors, 1 warning

**Package summary:**
- 50 per-basin NetCDF files; `date` coordinate; 744 hourly UTC steps; January 2023
- 11 variables per basin (10 dynamic forcings + `qobs_m3s` target)
- Smoke dynamic inputs: `mrms_qpe_1h_mm`, `rtma_2t_K`, `rtma_2d_K`, `rtma_2sh_kgkg`, `rtma_10u_ms`, `rtma_10v_ms`
- `attributes_full.csv`: 50 rows × 238 cols (237 attribute cols + `gauge_id`)
  - Manifest records 237, counting only attribute cols; both are correct
- Full HydroATLAS integration: 50/50 pilot match; 193 new columns
- Streamflow: 20 full, 8 partial, 22 all-NaN (CAMELSH files missing locally)
- Audit warning (expected, S2): nulls in `max_abs_hourly_jump_over_Q50` (1), `q95_q50_ratio` (1), `wet_cl_smj` (14) — NaN preserved, no imputation

**No model training run. No generated files committed.**

---

## Milestone 2F — NeuralHydrology package design (completed 2026-06-08)

Design and decision documentation for the NeuralHydrology package.
Full documentation: `tmp/stage1_pilot_dryrun/12_neuralhydrology_january_pilot_dataset/design/`

Key decisions: V1 (both rtma_2d_K and rtma_2sh_kgkg in smoke), V2 (rtma_sp_Pa in wide only),
V3 (rtma_tcc_pct in wide only), S1 (22 missing CAMELSH → all-NaN qobs_m3s, 2H blocker),
S2 (preserve NaN, no imputation), S3 (full HydroATLAS 50/50), S4 (seed=42, streamflow-only split).

---

## Milestone 2E — Event animation pipeline (completed 2026-06-07)

Pilot animations (R02, R06, R09, R11) generated and approved in v2.1-stable design.
Pipeline cleanup completed.

**Stable scripts:**
- `scripts/generate_january_event_animations.py` — main animation generator
- `scripts/audit_rtma_spatial_alignment.py` — RTMA spatial audit gate
- `scripts/audit_january_event_animation_sync.py` — MRMS sync audit gate

**Audits confirmed:**
- RTMA spatial audit: 8/8 PASS, 0.0000% diff (2t, 10u, 10v)
- MRMS sync audit: 10/10 PASS, 0.0000% diff

**Key v2.1 design notes:**
- MRMS lat DECREASES with row (row 0 = 54.995 N)
- RTMA lat INCREASES with row (row 0 = 19.229 N)
- RTMA 10m wind quiver is qualitative context only — not storm-steering validation

**All-12 command** (not yet executed; run after explicit approval):
```bash
python scripts/audit_rtma_spatial_alignment.py
python scripts/audit_january_event_animation_sync.py
python scripts/generate_january_event_animations.py --all
```
Output: `tmp/stage1_pilot_dryrun/10_animations/stage1_pilot/pilot/`
Estimated runtime: ~27 min (local, GIF mode).

---

## RTMA/URMA-family precipitation diagnostic (completed 2026-06-08)

Diagnostic-only follow-up to Milestone 2E. Confirmed RTMA/URMA grid, weight,
and timestamp consistency against MRMS. **Did not modify Stage 1 model inputs.**

Full documentation: `docs/stage1_rtma_urma_mrms_diagnostic.md`

**Key findings:**

- Regular RTMA Stage 1 files have no precipitation field.
- URMA QPE `pcp_01h.wexp.grb2` contains `tp` (Total Precipitation, kg m**-2 = mm).
- URMA and RTMA share the same 1597 x 2345 LCC 2.5 km CONUS grid exactly.
- Existing `pilot_rtma_weights.parquet` reused without modification. No new weights.
- Timestamp convention A confirmed (filename HH = end of accumulation):
  r = 0.961 on R02; shifted alternatives much worse; peak at Jan 29 08Z for both.

**Pilot metrics (Convention A):**

| Candidate | r | RMSE (mm) | Note |
|---|---|---|---|
| R02 (AR, STRONG_WET) | 0.963 | 1.12 | URMA smooths peak vs MRMS |
| R06 (MN, MOD_COLD) | 0.913 | 0.70 | URMA higher; snow/mixed-precip context |
| R11 (MA, OFFSET) | 0.944 | 0.39 | Strong agreement |

**Scripts (committed):**
- `scripts/discover_rtma_urma_precip_january2023.py`
- `scripts/urma_mrms_timestamp_and_pilot.py`

**Diagnostic outputs (untracked):**
`tmp/stage1_pilot_dryrun/11_rtma_urma_mrms_diagnostics/`

---

## Completed extraction state

January 2023 pilot extraction for 50 basins:
- MRMS: 744/744 hours, 37,200 rows
- RTMA: 744/744 hours, 409,200 rows
- Combined: 446,400 rows
- valid_weight_fraction = 1.0

Streamflow: CAMELSH hourly NetCDF, 28/50 pilot basins have January 2023 data.

Refined event candidates: R01–R12 (R03 usable-with-gap).
Pilot animations: R02, R06, R09, R11 — reviewed and approved.

---

## Standing cautions

- Do not generate all 12 animations until explicitly instructed.
- Do not start model training yet.
- Do not commit generated MP4/GIF/PNG/Parquet/GRIB/NetCDF/log outputs.
- Keep local-to-HPC transition in mind.
- RTMA 10m wind vectors are qualitative context only — not storm-steering validation.
- URMA precipitation is diagnostic-only — do not add to Stage 1 model inputs.

---

## Historical note: Milestone 2H — Streamflow recovery for 22 missing CAMELSH basins

> This section is superseded for full-period target-package construction, which is now
> complete (v001, 2026-06-16). The recovery work below applied to the January 2023 pilot
> package (Milestone 2G) and is retained for reference. The current top-level next step
> is Moriah transfer layout design (see Immediate next steps above).

Recovery was needed because the January 2023 pilot package built from CAMELSH files
had 22 basins with all-NaN `qobs_m3s`. Those basins were recovered from USGS IV
(Milestones 2H–2H-D) and are fully represented in the full-period v001 package.

Recovery plan (historical): `tmp/stage1_pilot_dryrun/12_neuralhydrology_january_pilot_dataset/design/streamflow_recovery_plan.md`

**Original pending tasks (now completed or superseded):**

1. Milestone 2H: CAMELSH streamflow recovery for 22 missing basins.
2. Decide on all-12 animation run (2E follow-up).
3. Event QC conclusions: finalize which of R01–R12 are included in Stage 1 training.
4. HPC transfer planning.
5. Stage 1 model configuration and first training run.
