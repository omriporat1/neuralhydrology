# Daily log (newest first)

Format: date, 3-5 lines (did / output links / tomorrow). Written by `/eod`.

## 2026-12-29 (Tue)
- Brief for the Dec 30 meeting with Efrat drafted by the scheduled run: [meetings/2026-12-30.md](meetings/2026-12-30.md).
- **Why floods are caught, late or missed** (step 0 of the lead-time experiment, 6-hour forecasts, familiar basins, 2021-25): of 5,832 missed floods, late rain is a likely reason for 31 % and not a good explanation for 44 %; main numbers recomputed by a separate agent. `.scratch_local/flood_rain_groups_20261229/RESULT.md`. Omri: rain window 24 h with 48 h as a check; "in time" = at least 1 h of warning.
- **Stage-1 page ready for Efrat** after Omri's comments (sample sizes, false-alarm curves, exact number of models, late-rain figure): https://claude.ai/artifact/PD62gykeYA7LA9F1STZ2FP; offline copy `.scratch_local/stage1_summary_20261227/index.html`. Omri accepted the measures proposed for every lead time.
- **Lead-time pilot launched** (1, 3, 12 h; test year 2023; jobs 47728353, 47728740; commit 15a5785); all three running at 18:06. Scoring code written and reviewed (cf07a98, d67bb71, 8a7ea0b), not pushed. Omri approved scoring and then 12 further runs, both with conditions; uncertainty from resampling basins only, no storms; main number = share of floods with an alarm in time. University internet unstable. Groundwater classes: none reported.
- **Decision log:** rain window, flood groups (both 12-29) and the lasting literature-review decisions (12-24) added with Omri's approval.
- **Waiting:** Efrat's comments on the IGS abstract, then submission and its decision-log entry; three lead-time drafts for the decision log.
- Tomorrow (Wed 30): new control session; read `.scratch_local/control_20261229/HANDOVER_20261230.md`; bring the Dec 30 brief up to date (it still says the pilot has not started); show Efrat the stage-1 page and the stage-2 plan; submit the IGS abstract (deadline Thu 31). Scheduled: seminar 11:00-12:00, Efrat 13:30-14:30, webinar 16:00-18:00, busy 19:00-21:00; Thu 31 away 08:00-17:00, busy 18:30-21:30.

## 2026-12-28 (Mon) (reconstructed)
- **IGS abstract** written with Omri through v008 and sent by Omri to Efrat (`.scratch_local/igs_abstract_20261227/IGS_2027_abstract_for_Efrat.docx`).
- **Lead-time experiment approved** and added to the decision log (2026-12-28). First timing results: 2,292 of 8,124 floods detected (28 %), 1,706 (21 %) with at least 1 h of warning (`.scratch_local/control_20261228/tolerance/RESULT.md`).
- **Stage-1 page:** message 2 reworded by Omri; timing shown as full distributions. **Lab talk v009:** flood count and detection rule corrected; the talk is now on Jan 13.

## 2026-12-27 (Sun) (reconstructed)
- **Decision log:** the stage-1 messages of 12-23 added with Omri's approval.
- **First drafts:** IGS abstract (`.scratch_local/igs_abstract_20261227/`) and the stage-1 summary page (`.scratch_local/stage1_summary_20261227/`).
- **Lab talk:** 65 comments from Omri worked into v007-v008 (`.scratch_local/lab_talk_litrev_20261220/v007_review/`); lead-time experiment outlined.

## 2026-12-24 (Thu) (reconstructed; includes Dec 25-26)
- 12-23 closed (7eca87a). IGS 2027 membership and conference registration went through (confirmation emails).
- **Lab talk:** Omri agreed the slide order and gave the go to build; the four stage-2 versions confirmed, with the equal pair at 14 days. Away from 13:30 until Fri 18:00.
- **Dec 25-26:** slides v002-v006 built and the claims checked against the papers (`.scratch_local/lab_talk_litrev_20261220/LITERATURE_CHECK_20261226.md`, `HANDOVER_20261226.md`).

## 2026-12-23 (Wed) (closed 2026-12-24)
- **Stage-1 messages settled with Omri:** three approved (unseen basins; shared misses; agreement as trust, 2026 only), and "one basin in one year tells us little" kept as a working assumption. Draft: `.scratch_local/holdout_page_20261220/DECISION_LOG_DRAFT_holdout_page.md`.
- **Where the false alarms are** (exploratory, parked): 12 of 250 unseen basins make about 70 % of them; groundwater-fed and snowy basins stand out. Figures in `.scratch_local/holdout_reading_20261220/remote_check_20261223/`. Three comparison habits adopted.
- **Lab talk:** gap claims checked against the main papers, outline choices ready (`.scratch_local/lab_talk_litrev_20261220/OUTLINE_CHOICES_20261223.md`); Omri added all papers to Zotero. Groundwater classes: none reported.
- **Waiting:** the three outline choices; on Sun 27, the decision-log drafts and IGS registration.
- Tomorrow (Thu 24): lab talk only, then hand over the Dec 24-26 work (full reading, slide text, IGS abstract draft). Scheduled: away from 13:30 until Fri 18:00; the 12:00 meeting moved to Sun 27, 14:00-15:00.

## 2026-12-22 (Tue)
- **Literature first (Omri):** no additions to stage 1 for now (warned-before-the-rise split, "flow stays as it is now" reference); reopen after the wide scan. IGS abstract moved to a draft on Dec 27, to Efrat Dec 28; week plan updated.
- **Lab talk:** 42 papers added to Zotero; reading map, must-read notes, KIT/Potsdam note and talk skeleton v002 done and gone over by Omri (`.scratch_local/lab_talk_litrev_20261220/TALK_SKELETON.md`); session now searching three holes (floods all models miss, snow, peak timing).
- **IMS copy to h2o finished** 13:29, all sizes match; 523 rain-archive files refused by IMS (readme in the copy folder). Groundwater classes: none reported.
- **Waiting:** pass over the four stage-1 messages before Thu 24; OK on the lab-talk drafts; IGS registration by Dec 31.
- Tomorrow (Wed 23): review the three hole searches, then the 15-minute pass over the messages; agree what Claude does alone Dec 24-26. Scheduled: seminar 11:00-12:00, busy 19:00-22:00.

## 2026-12-21 (Mon)
- **Held-out reading finished with Omri; rebuild v002 done** (`.scratch_local/holdout_reading_20261220/results_v002/`, catfish job 47508679): frozen per-cycle 30-flood rule (14 held-out cells counts only), side notes A/B, new gallery rules, hourly ensemble (held-out median NSE +0.14) and alarm vote at all five levels. Omri: the additions "enrich our results, leaving space for further discussion". Page updated: https://claude.ai/artifact/DtkT2QqfAx4gSDoaASVMd5.
- **Decision log:** rebuild v002 (12-21), IMS copy method (12-20), F1 reading layer (12-17), all record only. WY2026 development page dryness labels fixed (low = driest). Operational ideas #7-8 filled. Liron message sent. 12-20 closed (2d244b3).
- **Lab talk:** discussion started with Omri, fruitful; purpose and process in `.scratch_local/lab_talk_litrev_20261220/DECISION_LOG_DRAFT_lab_talk.md`; session reading Yang et al. 2026 and Quintero 2026. IMS copy to h2o still running.
- Tomorrow (Tue 22): check the IMS copy status; review the lab-talk paper insights (morning); agree the stage-1 messages and draft the IGS abstract (to Efrat by Wed 23).
- Scheduled: evening event 19:30-20:30.

## 2026-12-20 (Sun) (closed 2026-12-21)
- **Held-out opening, stage 1 done:** event scores both exit 0 at f6f996f (rotation years 47462667, WY2026 47463059); reading outputs built on Moriah, job 47463397, results in `.scratch_local/holdout_reading_20261220/results/` (option b, Omri confirmed). Decision-log 2026-12-20 (record only).
- **Held-out results page** (private): https://claude.ai/artifact/DtkT2QqfAx4gSDoaASVMd5; reading it with Omri started, not finished. Lab talk materials inventory `.scratch_local/lab_talk_litrev_20261220/MATERIALS_INVENTORY.md`; talk discussion not started. Israeli data codes package + draft for Liron in `.scratch_local/liron_israeli_codes_20261220/`.
- **IMS folder copy to h2o** planned (`.scratch_local/ims_copy_plan_20261220/PLAN.md`) and running (~2.5 days; CLM is 1.89 TB).
- **Waiting:** the rest of the held-out page (incl. counts-only rule: pooled vs per-model); drafts F1, held-out page, IMS choices; Liron message (Omri sends); IGS abstract to Efrat by Dec 23.
- Tomorrow (Mon 21): finish the held-out results page with Omri, then start the lab-talk literature review. Scheduled: running practice 18:30-20:00 (leave ~18:00).

## 2026-12-17 (Thu)
- **Held-out questions 1-14 answered** one at a time; analysis plan frozen as `docs/holdout_analysis_plan_v001.md`; standing rule: area/tolerance edge cases follow Claude's recommendation. Operational-ideas list started (`docs/operational_ideas.md`). Decision-log 2026-12-17 (also the WY2026 outcomes entry of 12-15).
- **Commits (all pushed, origin = 43f946e):** e6201ee F1 reading layer; 15f3375 + d746b74 held-out claim/finalise code (175 tests, review PASS); 1dfe0f7, 43f946e decision log + plan. v003 tarballs deleted on h2o and Moriah; four old sessions archived.
- **Held-out opening launched** on Omri's go (~15:20), session holdout-open-1217, `.scratch_local/holdout_opening_20261217/`: threshold build → claim at 43f946e → cycle array → finalise → events freeze, all jobs exit 0 by ~18:05 (ledger f6f996f, lift share 0.40 %, cycle-5 rule not fired); stopped at the flood counts, no score computed.
- **Waiting:** Omri's held-out flood-count acknowledgement (per slot); F1 decision draft (`.scratch_local/f1_event_score_20261217/DECISION_LOG_DRAFT_f1.md`).
- Tomorrow (Fri 18): acknowledge the held-out counts (both slots), then held-out event scores. Scheduled: away until 15:00.

## 2026-12-16 (Wed)
- Brief for today's 15:00 meeting drafted by the one-time scheduled run (WY2026 section marked "[edit] draft", to go through with Omri first): [meetings/2026-12-16.md](meetings/2026-12-16.md); page copies in [meetings/2026-12-16_artifacts/](meetings/2026-12-16_artifacts/README.md).
- **Meeting with Efrat held** (15:00): outcome and the Dec 17-30 plan in [meetings/2026-12-16.md](meetings/2026-12-16.md). Stage 1 closes after the held-out opening, with a summary and plan review on Dec 30; the Dec 30 lab talk is a literature review (slides). Flood rule kept; F1 added as a standard event score (Omri, 12-17). Decision-log 2026-12-16.
- Overnight 15/16, used in the meeting: WY2026 development results page (https://claude.ai/artifact/3jRCjdf8JQmLHBcmDy3Dar; recheck job 47374173, 0 mismatches; `.scratch_local/wy2026_results_figures_20261216/`). Held-out prep re-based on 33aa02a, 149 tests pass, review PASS WITH FIXES; 14 questions wait on Omri (`.scratch_local/holdout_opening_prep_20261214/QUESTIONS_FOR_OMRI.md`). Nothing opened or committed.
- Tomorrow (Thu 17): F1 as a standard event score + operational-ideas list; start the held-out questions one at a time. Scheduled: lab meeting 08:00-09:15, meeting 12:00-13:00, away from 15:00 (about half a day).

## 2026-12-15 (Tue)
- **WY2026 finalise fix:** the night finalise stopped on float noise in an exact-equality check. Omri decided tolerance 1e-4, one cut-off from all basins, fix in non-frozen code plus an amendment record (frozen record unchanged). Reviewed, committed and pushed 33aa02a. Decision-log 2026-12-15.
- **WY2026 development opening completed:** finalise 47368002, events-freeze 47368130 (1,164 two-year floods), Omri's flood-count acknowledgement, event scores 47368345. First reading: same direction as WY2021-25 (arm 2 −0.050 CSI at the flood pick; flood pick +0.022). `.scratch_local/wy2026_results_reading_20261215/`.
- **Results frame (Omri):** replication of WY2021-25 skills, and diversity of the five models on the same floods, via event metrics; method comparisons secondary; 15-20 hydrographs. Figures and page building overnight (`.scratch_local/wy2026_results_figures_20261216/`); held-out prep advancing (no opening).
- **Brief moved** to Wed 08:00 (one-time); weekly Tuesday brief re-enabled. Groundwater classes 3-4: not reported.
- **Waiting:** outcomes decision-log draft; held-out questions O1-O5, F3.
- Tomorrow: discuss the WY2026 figures, then the brief and the 15:00 meeting with Efrat; held-out questions one at a time.
- Scheduled: seminar 11:00-12:00; visit 12:00-16:00 (overlaps the meeting); meeting 15:00-16:00; evening event 20:30-21:30.

## 2026-12-14 (Mon)
- **Package v003 (v002 + WY2026) built and checked:** policy table 20506ab, stitch fixes 02fffe8/b2c36b5. Audit 0 errors; identical to v002 up to 2025-12-31 in all 2,307 development basins. Copied to Moriah (ALL_OK, manifest e493a5d3…). `.scratch_local/v003_builder_20261214/`.
- **Sealed-context page for Wednesday:** held-out basins vs development basins, and WY2026 vs WY2021-25 (development basins only); Omri's five choices settled. Event-score walk-through finished. `.scratch_local/sealed_context_20261214/`.
- **WY2026 development opening launched** after Omri's go: readiness 47342661 READY, frozen record 6bf0bd60… locked, pre-opening records committed e68c8e4 (out-of-range held-out basins; distance-vs-skill plan), claim 47346501, ledger b02f254, cycle jobs 47347035 and finalise 47347040 running. The held-out opening is prepared, not run; its claim-step fix is being written. Decision-log 2026-12-14.
- **Waiting:** Omri reads the observed WY2026 flood counts before event scoring; held-out timing and choices O1-O5; deleting the two v003 tarballs. The held-out runner fix stays uncommitted until the WY2026 event scores are done.
- Tomorrow: WY2026 results (flood counts, then event scores) and the held-out decision; /brief at 15:00 with the page bottom lines and any WY2026 results.
- Scheduled: busy 18:00-20:45.

## 2026-12-13 (Sun)
- **Development event scores WY2021-25 done** at floors 0.02/0.01/0.05 (jobs 47311574-79, after fix 9abc5c7). Arm 2 loses CSI against the baseline (−0.043, 5/5 years); the flood pick beats the NSE pick (+0.030); arm 2's extra false alarms sit in about 100 dry basins. Report: artifact "Event scores WY2021-25"; evidence `.scratch_local/wy_rotation_event_scores_v001/`.
- **Event-CSI checkpoint pick (sensitivity):** validation-year scoring 47314819, test-year check 47319228/29. Picked by CSI, arm 2 ties the baseline; the adopted pick is unchanged. Walk-through of the report: sections 1-8 done, the rest tomorrow. `.scratch_local/event_scores_discussion_20261213/`.
- **Sealed event-score entry:** reviewed, replayed onto 9abc5c7 with fixes and pushed (d92a28d), then the finalised read mode and six follow-ups pushed (63ebd57). Omri answered all open points (slope bins, held-out 3 % check and acceptance record, held-out basin table). Decision-log entries 2026-12-10 to 12-13. Liron: cover text drafted; Omri sends the process note himself.
- **Waiting:** the rest of the walk-through; before any held-out opening, the Slurm scripts and the held-out tables.
- Tomorrow: finish the report walk-through and settle the bottom lines for Wednesday's meeting with Efrat (event definition first); groundwater class 2 if time allows.
- Scheduled: busy 20:00-21:15.

## 2026-12-12 (Sat) (reconstructed)
- Sealed event-score entry written (4 local commits, reviewed and kept on 12-13). Omri's go for the development event-score launches and the small-cell acknowledgement. First score jobs stopped on the observation check (a float32 rounding gap); the tolerance fix was built that night. `.scratch_local/wy_rotation_event_scores_v001/STATUS.md`.

## 2026-12-10 (Thu) (reconstructed)
- Closed 2026-12-09 (8090743). Development flow download finished on h2o; flood-threshold build PASS: 2,306 of 2,307 stations with a threshold, floor 0.02 lifts 0.61 %. `.scratch_local/threshold_build_20261210/MEMO.md`. The held-out download started afterwards (not read).

## 2026-12-09 (Wed)
- **Event-score reader on the tiered table:**
  - the review of 32389fb led to the questions Q1-Q7 and S1, which Omri answered one by one;
  - reader v002 and the basin_meta builder: 020affa;
  - review `.scratch_local/review_packets/20261209_reader_v002/`: pass with fixes;
  - fixes and the Q5 amendment (a regional row with no HUC02 is excluded with a reason): a5bf0e9. 118 tests pass;
  - the seven regions are kept;
  - decision-log entry 2026-12-09.
- **Long-context literature review discussed:**
  - 8 key papers checked against their full text;
  - adopted: a four-arm ablation (120 h, 336 h, 120 h + 9 d daily, 120 h + 360 d daily) and an analysis of which events and basins gain;
  - the architecture is deferred;
  - draft: `.scratch_local/lit_review_long_context_20261203/DECISION_LOG_DRAFT_lit_review.md`.
- **Other work:**
  - **IMS radar (Liron's INCA handover):**
    - checked on h2o: a 1 km ITM grid, 10-min rain depth, the hourly-file conventions, and the disagr files are ICON forecasts;
    - process note for Liron and a Hebrew email draft to the IMS in `Experiments/Calculate_mean_basin_rain_from_gauges/IMS_2026_handover/`; Omri will revise the email himself.
  - **Groundwater course:** classes 2 onward are pending; the course session will convert class 2 right after class 3.
  - **h2o** `/home` showed a "full" warning.
- **Standing go:** the 3 % floor check runs as soon as the development download lands, without new approval.
- **Waiting on Omri:**
  - pushing 32389fb, 020affa and a5bf0e9;
  - the go to build the sealed event-score entry;
  - the four-arm design for Efrat (meeting 12-16);
  - the IMS email;
  - deleting the literature-review leftovers.
- **Tomorrow (Thu 12-10):**
  - when the development download finishes (about 15:00-18:00 local), run the full threshold build and the 3 % floor-lift check;
  - groundwater class 2.
- **Scheduled:** personal 13:00-13:30; personal 14:00-16:00. The IGS abstract (due 12-31) waits for the event scores.
## 2026-12-08 (Tue)
- **Flood thresholds re-decided and rebuilt.**
  - The rules: a year is usable at 80 % valid hours; tiers standard (15+), lower confidence (10-14) and regional estimate (<10, flagged); floor 0.02 mm/h; held-out stations use the frozen development fit; plus five build rules.
  - Build code e56e470. TEST on 942 stations: 888/32/22 per tier, 5 flagged, floor lifts 1.06 %. Review: pass, no must-fix.
  - The event-score reader cannot read the tiers yet; the `reader-tiers` session started tonight.
- **Sealed event-score design:** all six choices decided; no code yet.
- **Step-runner:**
  - review fixes 69c527d;
  - O1 (one cut-off per WY2026 slot) and O6 (training-flow check) in e5ca57e;
  - re-check passed.
- **Event-score area and year-start fixes:** c9cb6ed, 51bdb7a, 7d8a3bd. The shared-area review passed. Decision-log entry 2026-12-08.
- **Development download restarted** at 09:50 UTC, faster: 8 streams and a pre-record skip. Development is due Thu 12-10 afternoon, held-out Fri 12-11 morning.
- **Usage-window ping** set up in claude.ai (07:00, 12:10, 17:20). Lesson: avoid long sessions that carry across days.
- **Waiting on Omri:**
  - the go to build the sealed event-score entry;
  - the `reader-tiers` review gate;
  - the 3 % floor check once the full set is in.
- **Tomorrow (Wed 12-09):**
  - check the usage reset (about 12:00);
  - take the `reader-tiers` result to its review gate;
  - decide whether to start the sealed-entry build;
  - check the h2o download;
  - book time this week to go through the long-vs-short-context literature review with Omri (`.scratch_local/lit_review_long_context_20261203/READING_LIST.md` + `DECISION_LOG_DRAFT_lit_review.md`), in a fresh session; Omri wants it soon.
- **Scheduled:**
  - personal 08:45-09:00;
  - lab meeting 09:30-10:45;
  - Liron/Omri/Efrat 11:00-12:00 (Liron's project; no action items for Omri);
  - busy from 17:00.

## 2026-12-07 (Mon) (closed Tue morning)
- Sealed-set opening code reviewed (fresh reviewer) and fixed: must-fix 1 + five optional items (bbe97c1…2473698); area, masking, eligibility and split files now frozen; step-runner gets its own gate before 17 Dec. Pushed origin/master 95a789a..2473698 (27 commits); Moriah not updated. Opening digest confirmed by Omri.
- Held-out basin area from the pre-2026 record: shared area function e24837b (local, review not yet run). Event-score re-review passed; O3 = e42e839 (local); O1 turned into a question (the year-start gap ends at 20 Oct 02:00, index 458, not 437).
- Held-out flow download approved; a waiter on h2o launches it after the development download (dev_main 786/2,089, dev_early 141/218 on 12-08 morning; done ~11 Dec). Design note not sent to Efrat: covered at the 12-16 meeting. Decision-log entry 2026-12-07.
- Waiting on Omri: where the year-start hours end (O1); the design of the sealed event-score step.
- Tomorrow (Tue 12-08): answer O1 and the sealed event-score design, one at a time; review of e24837b; start the step-runner session. Scheduled: errand 17:00-17:30.

## 2026-12-06 (Sun)
- Sealed sets decided: WY2026 (2,307 development basins) and the 250 held-out basins are each opened once per stage with one frozen procedure, never pooled; California stays sealed. Two-tier freeze: tier 1 locked before opening (scoring commit + five-file list, threshold, metrics, event rule with lags, C1-C4, headline tables); tier 2 extras allowed later, labelled. Openings recorded in a receipt and `docs/sealed_openings_ledger.tsv`. Code: 865124b, 98db944, 11d4caa, b4f0a37, 90329f7, c3788eb, 053f3f5 (reader fix).
- Event scores: peak lag (headline) and crossing lag added, censoring shown; common-hit comparison for both lags (bootstrap, k-of-5, 30-hit minimum); area official, slope/flashiness for interpretation; six open choices accepted; review fixes F1-F5. Code: 606b45f, d168ea5, 454489c, 6e440a1, cb6d84c, ae9aefb, 1ed1607, f73cfac.
- Threshold: development-site fetch running on h2o since 08:21 UTC (bf777be, free API key, ~900 requests/h, done ~11-12 Dec); held-out fetch ready (b4913fd), not launched; RBI definition approved. Flood-scoring page updated. Decision-log entries 2026-12-06 (three). All commits local, not pushed.
- Waiting on Omri: the two reviews (sealed opening mode; event-score F1/F3), the design of the sealed event-score entry, the go for the held-out fetch.
- Tomorrow (Mon 12-07): the two reviews, then the sealed event-score entry design; check the h2o fetch. Scheduled: errand 17:00-17:30, busy from 18:30.

## 2026-12-03 (Thu)
- Flood threshold for event scores decided: each basin's own 2-year flood (main) and 5-year flood (secondary) from its hourly USGS record, at least 15 usable years, one observed threshold for observed and predicted flow, dry-basin floor set after the fetch. Addendum: the old USGS service is slowed (≈60 s per station-year), so a new reader for the new API is used, on condition the outcome is identical (checks 2a/2b running on h2o, nothing fetched yet). Work: `.scratch_local/threshold_calibration_20261203/`.
- Event-score design decided, question by question (Q1-Q10; Q11, sending the note to Efrat, open until 12-16): `.scratch_local/event_score_design_20261203/DESIGN_NOTE_event_scores.md`. Read-only Moriah listing: all 39 kept stage-C result files present (18.6 GB), so scoring is ~2 h CPU with no GPU rerun. Decision-log entries 2026-12-03 (threshold + addendum, event scores).
- Configuration lineage reviewed and committed (402543b). Literature review on long vs short context done by its session (`.scratch_local/lit_review_long_context_20261203/`), waiting for Omri to read it. Bayesian-search paragraphs sent to Efrat.
- Tomorrow (Fri 12-04): read the h2o check results (2a/2b) and, if they pass, record them and start the dev-site fetch; then the floor value once the data are in.
- Scheduled: Fri 12-04 busy 08:00-09:00, personal 12:00-15:00. Sun 12-06: email the lab-meeting reminder.

## 2026-12-02 (Wed)
- Brief for today's meeting updated (12-01 walkthrough added; weaker λ dropped as already settled 11-26; event scores added as a decision and a goal): [meetings/2026-12-02.md](meetings/2026-12-02.md).
- Meeting with Efrat held: event scores (full scope) first, then WY2026 opened once, then the longer-context LSTM (literature review first; Claude may start it). The 5% threshold was arbitrary: calibrate the envelope fraction on existing USGS return-period information, 2-year equivalent primary and 5-year secondary if it works. Peak-timing statistics after WY2026. Decision-log entry 2026-12-02 (approved). Outcome and two-week plan: [meetings/2026-12-02.md](meetings/2026-12-02.md); pages shown: [meetings/2026-12-02_artifacts/](meetings/2026-12-02_artifacts/README.md).
- Bayesian-search paragraphs for Ayana (via Efrat) drafted, Omri to edit and send: `.scratch_local/control_20261202/bayesian_search_summary_for_ayana.md`. EYAL (IAWR) 2027 conference noted: 31 Mar-1 Apr 2027, abstracts open early January.
- Tomorrow (Thu 12-03): threshold calibration (find the return-period information for our USGS sites); send the Bayesian note to Efrat. Sun 12-06: email the lab-meeting reminder.
- Scheduled: Thu 12-03 early morning busy.

## 2026-12-01 (Tue) (written Wed 12-02 morning)
- Late, about 3 h. 11-30 closed (4829e60). Walkthrough: result 4 (year by year) and result 5 (maps and groups) accepted. Omri's take-away: a clear, consistent trade-off between flood gain and normal-flow / quiet-hour accuracy, whichever year is held out. Notes: `.scratch_local/control_20261201/CONTROL_NOTES.md`.
- Item 4 (gain-vs-cost scatter) accepted after two rounds: new P90 view with named corners and a flashiness ramp, `.scratch_local/wy_rotation_assessment_v001/results_figures/item4_scatter_C1_zoom90.png`; `RESULTS_C1_C4.md` regenerated. Bounded NSE checked (signs unchanged), not adopted as a view. Decision-log entry 2026-12-01 (approved 12-02).
- Omri considers model-side event scores (recall, precision, CSI) required; a design note (9 open points) and a decision come before any compute. Only the appendix is left in the walkthrough. Brief for 12-02 drafted by the scheduled run: [meetings/2026-12-02.md](meetings/2026-12-02.md).
- Tomorrow (Wed 12-02): finish the brief and meet Efrat, then /debrief.
- Scheduled: seminar 11:00-12:00 (skipped), institute event 11:45-12:45, meeting with Efrat 13:30-14:30.

## 2026-11-30 (Mon) (written Tue 12-01)
- Walkthrough: Omri accepted the readings of result 2 (paired differences; the extreme NSE tail almost vanishes without the lowest-variance tenth) and result 3 (weighting strength: smooth trade-off, no free point; λ < 0.5 untested; interpolated sweet spot λ ≈0.4-0.7, interpolation only). Result 4 (year by year) offered, no answer yet. Notes: `.scratch_local/control_20261130/CONTROL_NOTES.md`.
- Hydrograph figures v2 built in three review rounds and accepted as final: rain bars (read-only job 46977054), per-row longer window, picks shown by marker, gap hours explained (one missing rain hour blanks the next 5 days). Output: `.scratch_local/wy_rotation_assessment_v001/results_figures/hydrographs_v002/`. Decision-log entries for this and the stage-C comparison added on 12-01.
- Thu 12-03 meeting with Liron and Efrat cancelled this week. The day was not closed at the time (closed 12-01).
- Tomorrow (Tue 12-01): walkthrough result 4 onward; finish the 12-02 meeting brief.
- Scheduled: personal from 20:30.

## 2026-11-29 (Sun)
- Stage-C cycle job 46935449 found finished: all five cycles COMPLETED, slower than estimated (6-10 h per cycle; NeuralHydrology reloads every basin per checkpoint in the test period). All evidence checks passed (38/38 per cycle; score-blind recheck 46965202). Evidence: `.scratch_local/wy_rotation_assessment_v001/evidence_job46935449/`.
- Comparison C1-C4 done (job 46965448) and checked; results laid out per the presentation list with all designed figures, zoom copies, hydrographs and the interactive page (`.scratch_local/wy_rotation_assessment_v001/RESULTS_C1_C4.md`; https://claude.ai/artifact/Vn3z1KKYtnTETBBiZVurE6). Safety copy local + Moriah. Headline C1 (flood pick): flood gain +0.077, ΔNSE −0.180, quiet-hours −37.5 pp, all 5/5 cycles. Walkthrough with Omri started; paused after result 1 (level curves), not yet discussed.
- Thursday closed today: decision-log entry for the stage-C design answers, launch and checks; current state brought up to date. Old control sessions archived.
- The HUJI calendar is now read by /plan-day and the Tuesday brief (work meetings arrive there). The Efrat meeting is 13:30; a second meeting with Liron and Efrat on Thu 12-03 12:00 (RSVP by Omri; the connector is read-only).
- Waiting on Omri: the four open items in `DECISION_LOG_DRAFT_stage_c_comparison.md` (not yet in the decision log); RSVP for Thu 12-03.
- Tomorrow (Mon 11-30): continue the results walkthrough from result 1 (level curves); read `docs/configuration_lineage.md`.
- Scheduled: personal item 10:00-11:00.

## 2026-11-26 (Thu) (written Sun 11-29)
- Decided: presentation list v001 fixed; 12 epochs and λ {0.5, 2, 8} kept with their flags. Both recorded in the decision log the same day (e899c6e).
- Stage C: Omri answered the design questions; review fixes applied; committed and pushed as 7648426 (36 new tests; 505 WY-rotation tests pass). Cycle job 46935449 launched on Moriah (5 cycles).
- The two-week plan from 11-18 is done, and its stretch goal (start stage C) too.
- Scheduled: personal event Thu-Fri.

## 2026-11-25 (Wed) (written Thu morning)
- Short slots only. Arm-2 checkpoint picks done (job 46908620, all 5 tasks COMPLETED) and accepted by Omri: NSE picks all at λ 0.5, flood picks at λ 8 in 4 of 5 cycles, as expected; "possibly budget-limited" now on 3 of 4 rules. Evidence: `.scratch_local/wy_rotation_arm2_picks_v002/PICKS.md`; decision-log entry 2026-11-25.
- Assessment-year scoring (stage C) built and tested on synthetic data only: 30 new tests, all 499 WY-rotation tests pass. Not committed, Moriah job not submitted, no real assessment-year value read. Review packet: `.scratch_local/review_packets/20261125_wy_rotation_stage_c/`.
- Waiting on Omri: epoch budget and λ range (keep and report, or new compute); presentation-list rows R1-R3; stage-C questions Q1-Q14 after a `/review-packet`; reading `docs/configuration_lineage.md`. W&B checkpoint-year upload proposed, not built. The day was not closed at the time.
- Tomorrow (Thu 11-26): budget/λ decision, presentation list, then the stage-C review gate and launch.
- Scheduled: all-day personal event Thu-Fri (marked free); a few focused hours available Thu.

## 2026-11-24 (Tue)
- Eligibility table rebuilt (v002): it now counts only the hours NeuralHydrology actually evaluates (no data gap in the 120 h input window), and the scorer's check against it now requires the same basins. The rebuild was reviewed by a fresh Claude (PASS after fixes). Committed and pushed as 4242c7c. Check job 46897633 passed in all five cycles. Evidence: `.scratch_local/wy_rotation_eligibility_v002/`.
- Baseline checkpoint picks redone for all five cycles (job 46898940): NSE picks at epochs 10/2/1/11/11 and flood picks at 4/7/8/6/5. The NSE pick reaches the budget edge in 2 of 5 cycles, so it carries the "possibly budget-limited" label. The held-out loss on the same footing is flat over the 12 epochs (report: https://claude.ai/artifact/LPdDv27aQXzgkqsJQeuczL). Evidence: `.scratch_local/wy_rotation_baseline_picks_v002/PICKS.md`.
- Running: arm-2 checkpoint picks (Omri's go), `.scratch_local/wy_rotation_arm2_picks_v002/`. Waiting on Omri: the presentation-list rows R1-R3, the budget-label decision, and reading `docs/configuration_lineage.md`. Less focused day than hoped.
- Tomorrow (Wed 11-25): not a work day (schedule changed); at most short slots. If there is one, read the arm-2 picks report. The presentation-list walkthrough moves to the next work day and is now the first task before the Efrat meeting on Wed 12-02.
- Scheduled: seminar 11:00-12:00; busy from 20:00.

## 2026-11-23 (Mon) (reconstructed)
- Score-blind diagnostic of the 14 basins the scorer refused (job 46883162). Cause: table v001 counted hours that NeuralHydrology skips because of data gaps. Omri chose to rebuild the table (option c). Report: `.scratch_local/wy_rotation_baseline_picks_v001/ROUND_E_DIAGNOSTIC.md`.
- Arm-2 score-blind post-run checks passed (G4 job 46882208). The 11-22 close was committed (3d5f91c).
- Went over the presentation list; an unfocused day.

## 2026-11-22 (Sun) (written Mon morning)
- Eligibility table done (46799971); C5 decided (option C); reference panel committed and frozen (44a9ecd, d50abae). Decision C implemented and hardened (39c478b, d43e9b6). Arm 2 passed gate 4 (a1bc3f8, dd782cf); canary 46867564 passed; campaign 46869978 launched. All pushed through dd782cf. Three entries added to the decision log.
- Overnight: arm 2 15/15 runs COMPLETED; score-blind checks passed on every row (receipts, weight constants, G4 job 46882208). Evidence `.scratch_local/wy_rotation_arm2_v001/`.
- Baseline checkpoint-year picks (46870524): cycles 3-4 picked; cycles 1, 2, 5 refused by round E (14 basins with a different flood-eligible label). Omri chose a score-blind diagnostic first (11-23). `.scratch_local/wy_rotation_baseline_picks_v001/PICKS.md`.
- Waiting on Omri: presentation-list choices (synthetic illustration https://claude.ai/artifact/MrPPmBQYPg6eUSutyLvcHT); reading `docs/configuration_lineage.md` (uncommitted); flights in the trip session.
- Tomorrow (Mon 11-23): round-E diagnostic; presentation-list choices. Scheduled: study day 09:00-13:00, training 19:00-20:30.

## 2026-11-19 (Thu)
- Pushed 9c9f346..19b4f28. The gate-4 scorer passed its review after two fix rounds (357 tests) and is committed and pushed as 4cd6449. Packet: `.scratch_local/review_packets/20261119_wy_rotation_scorer/`.
- The reference panel passed its review; 12 Ref basins are provisional, not frozen. Decided C1, C3, C4, Q1-Q3 and A-D. Event threshold decided: E5 primary, E2 and L_train secondary, nine counting parameters confirmed. Event-count job 46791118 completed. Both entries are in the decision log.
- Running: score-blind eligibility table, job 46799971 (Moriah, 4cd6449). Config-lineage table drafted: `.scratch_local/config_lineage_v001/CONFIG_LINEAGE.md`.
- Waiting: C5 (needs the table), the panel D1 text fix, the scorer's decision-C flag.
- Next work day (Sun 22 Nov): check 46799971, reconcile it, decide C5, then commit and freeze the panel. Then the arm-2 loss code. Scheduled: nothing blocked (Fri/Sat off).

## 2026-11-18 (Wed)
- Meeting with Efrat held: [meetings/2026-11-18.md](meetings/2026-11-18.md) (outcome and a two-week plan; meetings are now every two weeks, next Wed 2 Dec). Recording transcribed locally.
- Baseline cycles 2-5 (job 46774453, commit 9c9f346) all COMPLETED with 12 epochs; with cycle 1, all 5 baseline runs are trained. No scores or picks yet. Slurm re-queue switched off.
- Decided and added to the decision log: no re-queue / resume across a code change / W&B metadata; rotation reporting (descriptive, no pass/fail verdict), WY2026 opened once after both arms, rule-based non-regulated panel, event threshold without our own return periods.
- Runner fixes F1-F7 committed as d8dfa5c after an independent delta review ("ready with minor fixes", nothing blocking; 227 tests pass); decision log committed as 19b4f28. Not pushed. Small follow-up before any resume is used: say which archive to restore in the refusal hint (S1), make lock release robust to a malformed owner file (N3); open questions: carry the training commit forward in resume chains, treat PermissionError as an environment fault. Tuesday brief now skips weeks with no meeting.
- Tomorrow (Thu 11-19): morning busy, INCA meeting with Liron; then freeze the hydrograph panel and start the scoring step.

## 2026-11-17 (Tue)
- Brief for Wed 11-18 drafted (scheduled run): [meetings/2026-11-18.md](meetings/2026-11-18.md); cycle-1 and talk markers filled in the evening, the other [edit] markers need Omri.
- Committed and pushed the G1 erratum + W&B stage A (ec16ec4), the WY2026 legacy clip (5db8e38) and the W&B config-upload fix (3b5fc61). Lab talk given ([meetings/2026-11-17_lab_meeting_talk.md](meetings/2026-11-17_lab_meeting_talk.md)).
- Baseline cycle 1 trained: job 46762920 COMPLETED in 4 h 40 min; 2,289 basins + 18 explained missing, score-blind check passed, W&B loss = log for all 12 epochs, no scores. Evidence `.scratch_local/wy_rotation_runs_v001/cycle1_evidence_46762920/`. No picks yet: they need the scorer seam (gate 4).
- Decided: parallel sessions in one shared checkout with a daily control session (decision log 11-17, `agent_handoff_rules.md` §3.4, skills /plan-day and /close-day).
- Tomorrow (Wed 11-18): supervisor meeting (brief ready; review the [edit] markers before it), then /debrief; afterwards start the deferred runner fixes. Scheduled: seminar 11:00-12:00, supervisor meeting.

## 2026-11-16 (Mon) (reconstructed Tue morning)
- Task 4 done, gate 1 passed: rotation metric, flood-aware checkpoint rule and the magnitude-weighted arm-2 spec frozen (commit d63497d, not pushed). The cycle-1 canary (job 46731318, Sun) failed only its key-count check (2,289 of 2,307 basins: 18 with no usable target in WY2022). The verifier now accepts explained-missing basins (commit 80a8d99), and the CPU re-verify passed (job 46748201). Evidence: `.scratch_local/wy_rotation_runs_v001/canary_evidence/CANARY_RESULT.md`.
- W&B stage-A tracking written and reviewed, all fixes applied, 148 tests pass, not committed (packet `.scratch_local/review_packets/20261116_wy_rotation_wandb_stage_a/`). WY2026 legacy audit now clips at 2025-09-30, reviewed as "ready with fixes", not committed (packet `.scratch_local/review_packets/20261116_wy2026_q1_legacy_clip/`). Lab-talk deck built (`.scratch_local/lab_talk_20261117/`).
- Waiting on decisions: the G1 erratum, because the frozen spec says "all 2,307 basins", which fails every cycle-1 run (draft `.scratch_local/wy_rotation_metric_spec_v001/ERRATUM_G1_DRAFT.md`); W&B decision-log draft + commit + CPU smoke; WY2026 clip fixes + Q-a/Q-b.
- Tomorrow (Tue 11-17): clear the three decisions and commit; shorten the talk to about 7 min and update its status slide; after the talk, launch the W&B smoke, then cycle 1.
- Scheduled: lab meeting 14:00.

## 2026-11-15 (Sun) (written Mon morning)
- Loader sealing finished and through its review gate (3 independent reviews, fixes applied): under a rotation cycle the loader and raw-space scorer read observations only inside that cycle's windows and write sealing receipts. Commit 6f7310b; packet `.scratch_local/review_packets/20261112_loader_sealing_v001/`; decision-log entry 2026-11-15. All three pre-launch gates now passed.
- Rotation run plumbing, score-blind: 5 cycle configs from P19 120 h, per-epoch checkpoint-year evaluation on all 2,307 basins, a runner with receipts, 41 tests (commit f5a186f). No rotation job launched yet.
- WY2026 data: forcing done; on h2o the curated build (2,752/2,752 basins, auditor PASS, Oct-Dec 2025 identical to v001) and the USGS structural-only audit (2,843/2,843 NCs on the hourly grid) passed. Code committed Mon 08:27 as a17002e (not pushed; earlier commits are pushed).
- Waiting: week-plan task 4 (metric/checkpoint rule + weighted-loss arm spec) must be approved before the canary. `docs/FLASHNH_CURRENT_STATE.md` edits uncommitted and partly stale (says 6f7310b unpushed, run builder not done).
- Tomorrow (Mon 11-16): prepare the lab-meeting status talk (Tue 14:00); start the task-4 spec. Scheduled: busy 15:30-17:30 and 18:30-20:00.

## 2026-11-12 (Thu)
- Task 2 done, gate 2 passed: rotation split contract v001 frozen (`src/baseline/wy_rotation_split.py`, checksum 125b071b…), decision log entries on boundary convention and single-year blanking. Commit dec4f03 (not pushed yet).
- Task 3 done and launched: WY2026 plan `docs/wy2026_data_plan.md` + `--wy-chunks derived`, forcing wrapper, status reporter (commit 8629428, running on h2o). USGS fetch finished: 2,843 NCs, all 4 shards return code 0 (`/data42/omrip/Flash-NH/tmp/stage1_usgs_iv_wy2026_v001`; 33 WY requests with no data, 429 monthly-fallback failures). Forcing: 6/9 months PASS (Jan, Feb, Apr, May, Jul, Aug); Mar, Jun, Sep running (about 4 h each, expected done overnight).
- Started (stretch): loader sealing for rotation runs in `nh_dataset.py`, `nh_raw_space_evaluation.py`, `nh_seed_evaluation.py`, `nh_register.py` + `tests/test_nh_split_sealing.py`. Uncommitted, not reviewed.
- Waiting: the WY2026 post-download steps (USGS flat copy L3, curated builder C1, structural-only auditor C3) wait for the forcing to finish.
- Tomorrow (Sun 11-15, next work day): check that all forcing months PASS, then L3 copy; finish and test the loader sealing and send it to review. Task 4 (weighted-loss + metric spec) not started.
- Scheduled: Fri busy 09:30-12:30 (non-work day); Sun working remotely 09:00-17:00.

## 2026-11-11 (Wed)
- Meeting with Efrat held: [meetings/2026-11-11.md](meetings/2026-11-11.md) (outcome and week plan).
- Task 1 done: water-year rotation recorded in `docs/decision_log.md` (uncommitted). IGS 2027 abstract deadline (Dec 31) added to the week plan.
- Task 2, first half: training-leak fix in `src/baseline/nh_dataset.py`. Training targets that point into excluded years are now blanked and those samples dropped; tests in `tests/test_nh_dataset_multislice.py`; 126 tests pass. Uncommitted.
- Open: keep the blanking for single-year training too (the scaler moves by about 6 hours' worth; old runs no longer reproduce bit-for-bit)? Recommended yes.
- Tomorrow: task 2, second half: rotation split code, then the review packet for the split-design gate.
- Scheduled: busy 08:00-11:00; evening 17:30-18:30.

## 2026-11-10 (Tue)
- Back after the poster and time off. Reviewed the state of the project from the docs and git.
- Set up this journal (`journal/`) and the `/eod`, `/brief`, `/debrief` commands.
- Tomorrow: meeting with Efrat, using brief `meetings/2026-11-11.md`.
