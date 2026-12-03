# Flash-NH configuration lineage

Updated 2026-12-03 after Omri's review (first written 2026-11-22 for the
2 Dec 2026 supervisor meeting). Also background for conference abstracts
(IGS 2027, EYAL/IAWR 2027).

**Purpose.** This table is the basis for planning the next stage, a model
that combines a long-context and a short-context LSTM. It records how each
part of the current configuration was built, tuned and calibrated, so that
the new model can be built and optimised in a matching way and its
comparison with the existing model is fair.

This file traces the Stage-1 model configuration from the first
full-population run to the current water-year-rotation setup: the P19 120 h
baseline (arm 1) and the magnitude-weighted NSE loss (arm 2), up to the
2 Dec 2026 meeting. It is a map of decisions, not a results report. Each row
points to the `docs/decision_log.md` entry (date and title as written in the
log) and/or the commit that carried the change. Numbers appear only where the
log itself gives them as the reason for a choice, or where they identify a
choice (such as a picked epoch).

Fixed throughout, unless a row says otherwise: NeuralHydrology `cudalstm`,
target `qobs_mm_per_h_lead06` (discharge 6 h ahead, hourly), seed A
`967139`, Adam optimizer, development population of 2,307 non-California
basins, official metric raw-space per-basin NSE (median across basins).

## Current configuration (for reference)

Checked on 2026-12-03 against the derived cycle-1 run config
(`.scratch_local/wy_rotation_arm2_v001/pt_runs/campaign0/flashnh_wy_rotation_baseline_v001__cycle1__L120__seedA967139__mf12x50000__attempt001/config.yaml`).
Its model keys are the frozen P19 bytes, `P19_CONFIG_SHA256 = f0d7fab7…d426fc`
in `src/baseline/wy_rotation_runs.py:92`. Arm-2 constants are from
`src/baseline/nh_magnitude_weighted_loss.py`.

| Setting | Value |
|---|---|
| Dynamic inputs | `mrms_qpe_1h_mm` (hourly radar precipitation), `rtma_2t_K` (2 m air temperature); family "PT" |
| Static inputs | 473 attributes through a learned fully connected embedding `[128, 32]`, tanh, dropout 0.139 |
| Sequence length | 120 h |
| Hidden size | 256 |
| Learning rate | 2.61e-4 |
| Batch size | 256 |
| Output dropout | 0.329 |
| Budget | 12 epochs x 50,000 updates per epoch (`mf12x50000`) |
| Loss | arm 1: NSE. arm 2: `flashnh_magnitude_weighted_nse`, strength λ in {0.5, 2, 8}, weight cap 5 |
| Split | water-year rotation, five cycles over WY2021-WY2025 (contract `flashnh_wy_rotation_split_v001`); WY2026 protected test year, still closed |
| Checkpoint pick | two picks per run, each on all 2,307 development basins in the cycle's checkpoint-choice year: a flood-aware pick and a plain NSE pick. Hours counted by eligibility table v002 (only hours whose 120 h input window has no data gap) |

## Lineage table

| # | Stage | Date(s) | Setting family | What changed | Why | Evidence | Resulting configuration |
|---|---|---|---|---|---|---|---|
| 1 | Seed training profile | 2026-07-25 to 07-26 | Baseline (all) | First full-population run: 473 raw static attributes concatenated (no embedding); seq 24 h; hidden 128; lr 1e-3; batch 256; output dropout 0.25; NSE loss; 40-epoch plan. Dynamic inputs: six forcing variables (hourly radar precipitation; 2 m temperature, dewpoint and specific humidity; 10 m u and v wind) plus two gap-flag channels (note a). | Prove the pipeline end to end on the full population. Job 45640243 was cancelled by the user at the epoch-11 checkpoint because memory was nearly exhausted (about 223 of 224 GiB); all 11 checkpoints were evaluated on 2024. The run was closed as a pipeline proof, not a model choice. | Log: "2026-07-25 Stage 1 — Milestone: initial full-population seed training profile"; "2026-07-26 — Stage 1 full-population seed-run closure decisions" (Decision 6); inputs: `config/stage1_scientific_baseline_v001.yaml:185` | `_INITIAL_SEED_TRAINING_PROFILE` in `src/baseline/nh_config_generation.py` |
| 2 | Metric and screening population | 2026-07-26 | Evaluation / population | Median per-basin raw-space NSE becomes the primary metric. A fixed 400-basin screening subset (seed 42) is used for screening instead of all 2,307. | A cheaper screen that ranks configurations like the full population (Spearman 0.90, Kendall 0.82 against the full population, per the log). | Log: "2026-07-26 — Stage 1 full-population seed-run closure decisions" (Decision 7); "2026-07-26 — Stage 1 validation and optimization foundation — Parts A-K decisions" | Screening subset sha `d4395d93…a3baa372` |
| 3 | Lead-6 pilot: learned static embedding | 2026-07-27 to 08-03 | Statics | Six pilot runs were designed: raw statics vs fc embeddings `[128,64]`, `[64]`, `[128]`, seeds A and B, seq 24, hidden 128. They were reviewed one at a time, and only two ran at full length: `emb128x64_seedA` (`[128,64]`, tanh, dropout 0.1; continued to epoch 15) and `raw_seedA` (uncapped, through epoch 9). No record was found of the other four (`emb64_seedA`, `emb128_seedA`, `emb128x64_seedB`, `raw_seedB`) running. Seed B appears later only in capped runs (row 4). | 473 raw statics are fed to the LSTM at every time step; an embedding compresses them. | Log: "2026-07-27 — Stage 1 lead-6 optimization pilot — implementation decisions"; "2026-07-30 — Stage 1 lead-6 pilot — `emb128x64_seedA` candidate complete: continuation adopted, epochs 12 and 15 screened (job 45722908)"; "2026-08-02 — Stage 1 lead-6 pilot — post-`emb128x64_seedA` roadmap: …"; "2026-08-03 — Stage 1 — `max_updates_per_epoch` capped-update screening support …" (`raw_seedA` through epoch 9) | `emb128x64_seedA` (`docs/stage1_lead06_pilot_v001.md`) |
| 4 | Capped-update fidelity | 2026-08-03 to 08-04 | Training budget / statics | `max_updates_per_epoch` added. Screening workflow: 25k cap, then 50k, then uncapped (an uncapped epoch is 237,298 updates). A matched 50k raw vs `[128,64]` comparison left the embedding question "explicitly not resolved"; the embedding was reframed as a family of shapes, and a 25k batch of one-layer `[64]` and `[128]` was approved but not started. | Full epochs were too slow for screening many candidates. | Commit `ac98f6b`; log: "2026-08-04 — Stage 1 — capped-update calibration complete: mechanism qualified, provisional fidelity workflow adopted, static embedding reopened, …" | 25k / 50k caps (profiles such as `cap25k_cal`, `cap50k_closure`) |
| 5 | Embedding shape, 25k screen | 2026-08-05 | Statics | Instead of the approved one-layer batch, two-layer shapes `[64,32]`, `[128,32]`, `[256,64]` were screened against `[128,64]` (note e). Epoch-6 median NSE: `[128,32]` 0.253, `[64,32]` 0.253, `[128,64]` 0.248, `[256,64]` 0.245. `[128,64]` and `[128,32]` carried forward; `[256,64]` provisionally rejected; `[64,32]` not carried forward (not formally rejected). Raw statics no longer appear. Sequence length set aside as its own axis. | Pick the embedding shape before tuning anything else. | Commit `5aba586`; log: "2026-08-05 — Stage 1 — embedding-shape neighborhood screening (25k) closed: …" | Survivors `[128,64]`, `[128,32]` |
| 6 | Embedding shape, 50k comparison | 2026-08-06 | Statics | `[128,32]` adopted as working default. | Comparable to `[128,64]` with fewer parameters; small paired edge at epochs 3-9. | Commit `a4c5456`; log: "2026-08-06 — Stage 1 — 50k Seed-A embedding-shape comparison closed: `[128,32]` adopted as working default, …" | Embedding `[128,32]` |
| 7 | Learning rate (LR-A) | 2026-08-08 to 08-09 | Learning rate | lr 1e-3 → 3e-4. Range 1e-4 to 1e-3 carried forward. | Epoch-6 median NSE: 3e-4 0.268, 1e-4 0.259, 1e-3 0.253, 3e-3 0.178, 1e-2 0.021. | Commits `f300cb9` (design), `bc8f253` (implementation); log: "2026-08-09 — Stage 1 — LR-A (bounded learning-rate range characterization) closed: … `3e-4` adopted as provisional Phase-A working anchor, …" | lr 3e-4 anchor |
| 8 | Hidden size | 2026-08-10 | Hidden size | {64, 128, 256, 512} tested. Hidden 128 kept; 64 a live alternative. | Not sharply sensitive (median NSE about 0.255-0.278). | Log: "2026-08-10 — Stage 1 — Hidden-size range characterization (Phase-A) closed; …" | Hidden 128 anchor |
| 9 | Embedding dropout | 2026-08-11 to 08-13 | Statics regularisation | 0.00-0.40 tested; 0.10 kept. | Weak sensitivity across the range. | Commit `25ec47d`; log: "2026-08-13 — Stage 1 — Embedding-Dropout-A closed: weak sensitivity over `0.00`–`0.40`, `drop10` retained as provisional anchor, …" | `drop10` |
| 10 | Sequence length (Seq-Length-A) | 2026-08-15 | Sequence length | 24 h → 72 h. | Order 72 > 48 > 24 > 12; not saturated at 72. | Commit `dda254b`; log: "2026-08-15 — Stage 1 — Sequence-Length-A closed: `seq_length=72` adopted as provisional working anchor, …" | seq 72 anchor |
| 11 | Dynamic-input family | 2026-08-16 | Inputs | Gap-flag channels removed from model inputs. Families P / PT / PTM / PTMW compared; PT (precipitation + 2 m temperature) adopted. Specific humidity chosen over dewpoint for PTM/PTMW. | Gap flags are always zero in admitted windows (dead inputs). PT beat P in 63-71% of basins; PTM/PTMW not better. | Commits `a3bf512` (design), `205ce64` (closure); log: "2026-08-16 — Stage 1 — Dynamic-Input-Family-A design frozen: …"; "2026-08-16 — Stage 1 — Dynamic-Input-Family-A CLOSED: `PT` … adopted …" | Inputs `mrms_qpe_1h_mm` + `rtma_2t_K` |
| 12 | Evaluation framework v1 / Phase-B design | 2026-08-19 | Split / evaluation | Training 2020-10-14 to 2023-12-31; development validation 2024. Joint search planned: Bayesian arm plus random-control arm. PT, seq 72, `[128,32]` fixed. | Move from one-axis-at-a-time to a joint search. | Log: "2026-08-19 — Stage 1 — Evaluation Framework v1 + Phase-B Bayesian HPO Design: documentation-only transition handoff" | Phase-B base |
| 13 | Sweep v1 (five axes) | 2026-08-20 to 08-26 | HPO search space / budget | Searched lr, hidden size, embedding dropout, output dropout, batch size {128, 256, 512}. Fidelity fixed at 12 epochs x 50k updates; objective = best median NSE up to epoch 12. | Joint tuning at a fixed, affordable budget. | Commit `c03fdb3`; log: "2026-08-20 — Phase-B Task-A decisions and `output_dropout` / `batch_size` plumbing increment"; "2026-08-22 — Phase-B Sweep-v1 launch contract frozen"; "2026-08-26 — Sweep-v1 attempt005 (Proposal 1, generation 5) adjudicated VALID …" | `mf12x50000` fidelity |
| 14 | Sweep v2 (six axes) + Common-120 support | 2026-08-26 to 08-28 | HPO search space / sequence length | Sequence length added as a search axis (48-120 h, step 12), replacing a categorical option proposed in the earlier design. lr log-uniform 1e-4 to 1e-3; hidden {64, 128, 256}; both dropouts 0-0.4; batch {128, 256, 512}. A fixed Common-120 window set so all lengths are scored on the same samples. | Explicit decision by Omri and Efrat, 2026-08-26. Sequence length was first treated as a user choice, not a tuned hyperparameter; Seq-Length-A showed it has a large effect, so it was moved into the search because it may interact with the other tuned settings (note b). | Commits `21e7491`, `a73ebca`, `3bf8eb7`; docstring of `src/baseline/sweep_v2_six_axis_campaign.py` ("explicit user mandate"); log: "2026-08-28 — V2 Common-120 artifact identity recording CLOSED; …" | Domain `six_axis_q12_48_120_v001` |
| 15 | v2 12+12 campaign | 2026-09-01 to 09-10 | HPO execution | Bayesian proposals P1-P12 plus frozen random-control R1-R12. The Bayesian arm settled on 120 h, the top of the range, in 4 of P1-P8 and 7 of P1-P12. | Search under a fixed budget, with a random arm as a control. | Commits `45b7a83` (random manifest), `5a09bce` (launcher state the last runs used); log: "2026-09-01 — V2 production Proposal 1 adjudicated VALID …"; "2026-09-10 — Stage-1 v2 six-axis 12+12 campaign EXECUTION/EVIDENCE CLOSURE: …" | Configs `sweep_v2_cfg_*` |
| 16 | Screening adequacy check | 2026-09-07 | Population | Screening-400 kept for HPO screening, but not for final ordering or promotion. | Good enough to screen; not reliable for the exact order at the top. | Log: "2026-09-07 — `[SHARED-A5]`: development-population Common-120 screening-adequacy audit CLOSED; screening-400 retained …" | Screening-400 (HPO only) |
| 17 | Continuation P13-P24 and evidence closure | 2026-09-14 to 10-13 | HPO evidence | Continuation trials scored at basin level; P17-P19 recovered. P19 = `sweep_v2_cfg_bfcf674895deb7f57f88`, best epoch 7, objective 0.436, median KGE 0.511 (the highest in the table). P18 led on median NSE (0.454 at epoch 5) but was weak on floods and not robust. | Close the search with basin-level evidence, not one number. | Commits `e03e957`, `8397fdc`; `docs/rd1_p1p24_r1r12_evidence_stage_closure.md` (P19 row, line 99); log: "2026-10-07 — RD1 P13-P24 basin-level evidence extended to 8 of 12 continuation trials …"; "2026-10-08 — P17/P18/P19 basin-level recovery independently validated …"; "2026-10-13 — RD1 P1-P24 / R1-R12 development-screening evidence stage CLOSED: …" (note c) | P19 at 120 h |
| 18 | Longer context screen (Common-336) | 2026-10-16 to 10-21 | Sequence length | 15-run screen, L72-L336 x seeds A/B/C on the 400 screening basins and a common window set; then L120 / L240 / L336 (nine checkpoints) compared on all 2,307 basins. | Test whether context beyond the 120 h search bound (where the v2 Bayesian arm kept landing) helps. Pooled median paired ΔNSE: L120→L240 +0.060, L240→L336 +0.018. | Commits `6d1efc6`, `e8b9278`, `6264d2e`; log: "2026-10-22 — Stop HPO and sequence-length exploration; …; Common-336 length evidence recorded with its disclosed deviation; …" | L120 / L240 / L336 (screen only) |
| 19 | P19 at 120 h becomes the baseline | 2026-10-22 | Freeze | HPO and sequence-length exploration stop. P19 at 120 h is the working baseline (values in the table above). | User decision: move from tuning to evaluation design. Longer lengths were not adopted (see dead ends). | Log: "2026-10-22 — Stop HPO and sequence-length exploration; P19 at 120 h is the working Stage-1 baseline; …" | P19 config, sha `f0d7fab7…d426fc` |
| 20 | Water-year rotation adopted | 2026-11-11 | Split | Single calendar-year test replaced by water-year rotation; WY2026 becomes the protected test year. A training-target leak across multiple periods fixed in `FlashNHDataset`. Arm 2 agreed in principle. | Proposed 2026-10-22: five cycles over WY2021-WY2025, each with three training years, one checkpoint-choice year and one assessment year, so each year is assessed once. Discussed with the supervisor on 2026-11-11. (The log records the design, not a one-line motive.) | Commit `3dad779`; log: "2026-11-11 — Water-year rotation ADOPTED; protection boundary revised (WY2026 = protected test year); magnitude-weighted loss arm agreed in principle — record only" | Rotation design |
| 21 | Split contract v001 | 2026-11-12 | Split | Boundary-hour rule and single-year target blanking fixed; contract frozen (gate 2). | Exact, checkable split membership before any training. | Commit `dec4f03`; log: "2026-11-12 — Rotation split: boundary-hour convention and single-year target blanking — record only"; "2026-11-12 — Rotation split contract v001 FROZEN (gate 2 passed) — record only" | `flashnh_wy_rotation_split_v001` |
| 22 | Sealed loader, metric and checkpoint spec | 2026-11-15 to 11-16 | Evaluation | Loader and scorer sealed to the contract. Checkpoint chosen by a flood-aware rule on all 2,307 development basins (was 400). Arm-2 loss spec frozen (gate 1). | Choose the checkpoint on the full population and with floods in view, before seeing any score. | Commits `6f7310b`, `f5a186f`, `d63497d`, `80a8d99`; log: "2026-11-15 — Loader sealing for split contract v001: …"; "2026-11-16 — Water-year rotation: metric, checkpoint and arm-2 spec v001 FROZEN (gate 1 passed) — record only" | `docs/wy_rotation_metric_spec_v001.md` |
| 23 | Rotation baseline (arm 1) | 2026-11-17 to 11-19 | Split (runs) | Five cycle configs derived from the frozen P19 config; only periods, validation list, names and run dir may differ. Cycle 1 job 46762920_0, cycles 2-5 job 46774453. Gate-4 scorer added. | Same model recipe, assessed on five water years. (Later scores on WY2026 are five model variants on one test year, not five test years.) | Commits `ec16ec4`, `9c9f346`, `d8dfa5c`, `4cd6449`; log: "2026-11-18 — Rotation runner: refuse repeated runs, narrow resume, W&B system metadata off — record only"; "2026-11-19 — Reference panel and rotation scorer: choices left open by the gate reviews — record only" | `flashnh_wy_rotation_baseline_v001__cycle{1-5}__L120__seedA967139__mf12x50000__attempt001` |
| 24 | Magnitude-weighted NSE loss (arm 2) | 2026-11-22 to 11-23 | Loss | NSE → `flashnh_magnitude_weighted_nse`, λ in {0.5, 2, 8}, weight cap 5. Everything else equals the baseline cycle config. 15 runs (5 cycles x 3 λ values): canary job 46867564, campaign array 46869978, 15/15 completed with 12 epochs each; about 70 GPU-h in total. | Weight large flows more in training, aimed at flood skill. | Commits `a1bc3f8`, `dd782cf`; log: "2026-11-11 — Water-year rotation ADOPTED; … magnitude-weighted loss arm agreed in principle …"; "2026-11-16 — Water-year rotation: metric, checkpoint and arm-2 spec v001 FROZEN …"; "2026-11-22 — WY-rotation arm 2 v001: magnitude-weighted NSE loss implemented, gate 4 passed, campaign run — record only" | Campaign `flashnh_wy_rotation_arm2_v001` |
| 25 | Eligibility table v002 and baseline re-pick | 2026-11-24 | Checkpoint pick | The eligibility table now counts only "history-valid" hours: hours whose 120 h input window contains no data gap. This ties the table to seq 120. Scorer v002. Baseline checkpoints re-picked for all five cycles. Picked epochs, cycles 1-5: NSE pick 10, 2, 1, 11, 11; flood pick 4, 7, 8, 6, 5. | NeuralHydrology scores only history-valid hours, so v001 counted hours that are never scored. | Commit `4242c7c`; jobs 46897633, 46898940; log: "2026-11-24 — WY-rotation eligibility table v002: counts only history-valid hours; round E checks the same basins; scorer v002 — record only"; "2026-11-24 — WY-rotation baseline checkpoint picks redone for all five cycles with eligibility table v002 — record only" | Eligibility v002; baseline picks v002 |
| 26 | Arm-2 checkpoint picks | 2026-11-25 | Checkpoint pick | The same two picks, made over the epochs and λ values of arm 2. NSE pick: λ 0.5 in all five cycles. Flood pick: λ 8 in cycles 1, 2, 3 and 5; λ 2 in cycle 4. | Same rule as the baseline, so the arms are compared like for like. | Job 46908620; log: "2026-11-25 — WY-rotation arm-2 checkpoint picks (magnitude-weighted NSE loss), all five cycles — record only" | Arm-2 picks |
| 27 | Budget and λ grid kept | 2026-11-26 | Training budget / loss | No change: 12 epochs and λ {0.5, 2, 8} kept, no new runs. Picks at the edge of the budget or of the λ grid are reported with a flag. Presentation list v001 (the order and content of the results) fixed before any assessment-year score existed. | On checkpoint-year scores, the curves stop rising after epoch 2-3 and only wiggle; a larger λ costs general skill for little flood gain. Caveat in the log: one seed only. | Log: "2026-11-26 — WY-rotation: keep the 12-epoch budget and λ ∈ {0.5, 2, 8}; report the edge flags"; "2026-11-26 — WY-rotation presentation list v001 fixed before any assessment-year score — record only" | Unchanged |
| 28 | Stage C: assessment-year scoring and comparisons | 2026-11-26 to 11-29 | Evaluation (no config change) | Only the picked epochs are scored, on each cycle's assessment year. Comparisons: C1 arm 2 vs baseline, flood pick; C2 arm 2 vs baseline, NSE pick; C3 baseline, flood pick vs NSE pick; C4 each λ vs baseline, flood pick. Numbers only, no verdict. | Score the frozen picks on years they never saw, in a fixed order. | Commit `7648426`; arrays 46935449, 46965448; log: "2026-11-26 — WY-rotation stage C: assessment-year scoring built to Omri's answers, …"; "2026-11-29 — WY-rotation stage-C comparison C1-C4 collected, checked and laid out; …"; results `.scratch_local/wy_rotation_assessment_v001/RESULTS_C1_C4.md` | No change |
| 29 | Supervisor meeting: order of next work | 2026-12-02 | Evaluation / next stage (no config change yet) | Event scores (hit rate, precision, CSI) on WY2021-25 first; then WY2026 opened once for all current models and picks; then a longer-context LSTM, after a literature review. The flood threshold (a fraction of the national envelope curve, 5% so far) is to be calibrated on return periods: 2-year equivalent primary, 5-year secondary. Peak-timing analysis after WY2026. | The 5% fraction was arbitrary; the target is floods of about 2-5-year return period. | Log: "2026-12-02 — Supervisor meeting: event scores (full scope) first, then WY2026 opened once; …"; `journal/meetings/2026-12-02.md` | Pending |

Notes:

- a. Row 1 dynamic inputs: confirmed from the policy file
  `config/stage1_scientific_baseline_v001.yaml:185`, which lists the six
  forcing variables and the two gap flags. The config generator refuses any
  other list (`validate_dynamic_inputs` in `src/baseline/nh_config_generation.py`).
  The seed run's own saved config was not read.
- b. Row 14: adding sequence length to the v2 search was an explicit
  decision by Omri and Efrat on 2026-08-26 (the campaign code calls it an
  "explicit user mandate"; the decision log refers to "the 2026-08-26
  six-axis scientific design mandate"). The reason is from Omri, 2026-12-03,
  in review of this doc: length was at first a user choice rather than a
  tuned hyperparameter (the 2026-08-19 design still fixed seq 72); after
  Seq-Length-A showed a significant effect, it was tuned jointly because it
  may interact with the other tuned settings. Recorded in the decision log
  entry of 2026-12-03.
- c. Row 17: no separate decision-log heading for launching P13-P24 was
  found; the row cites the 10-07, 10-08 and 10-13 entries. P19's identity
  and scores are in `docs/rd1_p1p24_r1r12_evidence_stage_closure.md`.
- d. The 2026-08-04 entry says raw vs embedded statics stayed unresolved
  (the embedding had a "modest, epoch-varying directional edge"). No later
  entry closes it; from 08-05 on, only embedded shapes were compared.
  Omri's view (2026-12-03, in review of this doc): settled in practice,
  because the embedding gave slightly better results with fewer learned
  parameters. Recorded as Omri's reading in the decision log entry of
  2026-12-03, not as a new comparison.
- e. Rows 4-5: the one-layer `[64]` and `[128]` embeddings were approved on
  2026-08-04 but no record was found of them running. The 08-05 screen used
  two-layer shapes instead. Reason: not recorded (Omri, 2026-12-03;
  decision log entry of 2026-12-03).

## Flow of stages

```mermaid
flowchart TD
    A["1 Seed profile<br/>raw statics, seq 24, H128, lr 1e-3"] --> B["2 Median raw NSE metric<br/>+ 400-basin screen"]
    B --> C["3 Pilot: static embedding [128,64]<br/>(2 of 6 planned runs at full length)"]
    C --> D["4 Capped updates 25k/50k"]
    D --> E["5-6 Embedding [128,32]"]
    E --> F["7 lr 3e-4"]
    F --> G["8 H128 kept"]
    G --> H["9 Emb. dropout 0.10"]
    H --> I["10 seq 72"]
    I --> J["11 Inputs PT, gap flags removed"]
    J --> K["12 Eval framework v1<br/>train 2020-23, validate 2024"]
    K --> L["13 Sweep v1: 5 axes, 12x50k"]
    L --> M["14 Sweep v2: 6 axes incl. seq 48-120<br/>Common-120 support"]
    M --> N["15-17 12+12 campaign, P13-P24<br/>P19 selected"]
    N --> O["18 Common-336 length screen"]
    O --> P["19 P19 @120 h baseline"]
    P --> Q["20-22 WY rotation, split contract,<br/>sealed loader, checkpoint spec"]
    Q --> R1["23 Arm 1: P19 baseline, NSE"]
    Q --> R2["24 Arm 2: magnitude-weighted NSE<br/>λ 0.5 / 2 / 8"]
    R1 --> S["25-27 Picks with eligibility v002<br/>budget and λ grid kept"]
    R2 --> S
    S --> T["28 Stage C: assessment-year scores<br/>C1-C4, no verdict"]
    T --> U["29 Next: event scores, then WY2026 once,<br/>then long-context LSTM"]
```

## Superseded / dead ends

Not adopted. Reasons are the ones the log gives.

- **Raw static concatenation (473 attributes, no embedding).** Embedding
  showed a modest edge and has fewer parameters; settled in practice, not
  formally closed (note d).
- **Embedding shapes `[128,64]`, `[256,64]`, `[64,32]`.** `[256,64]`
  weakest at 25k; `[64,32]` not carried forward; `[128,64]` matched by the
  smaller `[128,32]`.
- **One-layer embeddings `[64]` and `[128]`.** Planned (pilot, then the
  08-04 batch) but no record of being run (note e). Not a tested dead end.
- **Learning rates 1e-3, 3e-3, 1e-2.** Lower NSE at epoch 6; 3e-3 and 1e-2
  clearly worse.
- **Hidden sizes 64 and 512 at the Phase-A stage.** Not clearly better;
  later the v2 search chose 256 for P19.
- **Sequence lengths 12, 24, 48 h.** Below 72 in Seq-Length-A.
- **Input families P, PTM, PTMW.** P weaker than PT; adding moisture and wind
  did not help.
- **Dewpoint.** Nearly redundant with specific humidity (Pearson about 0.95).
- **Gap-flag input channels.** Always zero in admitted windows.
- **Sweep v1 (five axes, seq fixed at 72).** Replaced by the six-axis v2
  search, which added sequence length.
- **Performance-based early stopping (designed 2026-07-26).** Not used in
  the v2 campaign: fixed 12 x 50k budget, best epoch picked afterwards
  ("no early stopping", 2026-09-08 post-P8 entry).
- **P18.** Highest median NSE but weak on floods and not robust.
- **240 h and 336 h context.** Better NSE than 120 h on 2024 development
  data, but not adopted. The 10-22 entry: neither is settled as optimal for
  floods, flood context separates L120 from the longer windows but not L240
  from L336, and L336's selected epochs sit at or near the 12-epoch limit.
  The evidence is recorded with a disclosed deviation. Longer context returns
  as the next stage (row 29).
- **Single calendar-year temporal test.** Replaced by water-year rotation
  with WY2026 as the protected test year.
- **Checkpoint choice on the 400-basin screen.** Replaced by the flood-aware
  pick on all 2,307 development basins.
- **Eligibility table v001.** Counted hours NeuralHydrology never scores;
  replaced by v002 (row 25).
- **Longer training budget and λ beyond {0.5, 2, 8}.** Considered on
  2026-11-26 and not pursued (row 27).
- **Flood threshold at 5% of the envelope curve.** To be replaced by a
  return-period calibration (row 29).

## Recommendation (separate from the record)

Recommendation: before using this table in an abstract, add one line each
to the decision log for notes b, d and e: why sequence length joined the
v2 search, that raw statics were dropped after 08-04, and why the one-layer
`[64]`/`[128]` batch was replaced by the two-layer screen. These are the
places where the story rests on inference rather than a recorded decision.
Note a no longer needs a log line; the policy file settles it.

Status: Omri accepted this recommendation on 2026-12-03, and the three
lines are now in the decision log (entry of 2026-12-03, "Configuration
lineage: three historical points recorded after the fact …").

Strongest argument against: these are historical gaps that do not change any
current setting, and back-filling the log now could look like rewriting
history. Marking them as open here may be enough for an abstract, which will
not go into this level of detail.
