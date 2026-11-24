# Lab meeting 2026-11-17 (Tue 14:00): status talk, ~10 min

*The deck is in `G:\My Drive\PhD\Group_meetings\2026_11_17_Status_update\`. Its speaker notes hold the talking points. Build script: `.scratch_local/lab_talk_20261117/build_deck.py`. The last lab talk was around Jan/Feb 2026, so this one covers Feb to Nov. All skill numbers are for 2024, the same year used for tuning.*

**Message in one line:** the US baseline works in humid basins and weakens towards drier, flashier ones. Before moving to California and Israel, I am fixing how we evaluate, so that the next results are an honest test.

## Slides (12 slides, about 50 s each)

1. **Title (0:20).**
2. **The question (0:45).** Can an hourly LSTM trained on many wetter US basins forecast flash floods in much drier regions?
   - Stage 1: a US baseline.
   - Stage 2: adapting it to dry basins (California, then Israel).
   - Figure: map of basins by aridity.
3. **Since February (0:45).** Six steps:
   - data download and audit (Feb-May);
   - packaging (Jun-Jul);
   - one-at-a-time screening (Jul-Aug);
   - Bayesian search (Aug-Oct);
   - input-window length and the poster (Oct-Nov);
   - evaluation redesign (Nov).
4. **The setup (0:45).** The model:
   - 2,843 USGS gauges; 2,307 development basins; 250 sealed as a spatial holdout;
   - inputs: MRMS rain, RTMA temperature and static attributes;
   - an LSTM forecasting discharge 6 h ahead, scored in m³/s.
5. **Hyperparameter search (1:00).** 36 configurations on 400 screening basins.
   - The results are flat at the top.
   - P18 has the best median NSE but is weak on peaks.
   - P19 has the best KGE and is the most robust, so it becomes the baseline.
   - Chart: median NSE against median KGE.
6. **Longer input windows (0:45).** Median NSE is 0.43 at 120 h, 0.50 at 240 h and 0.53 at 336 h.
   - About 70% of basins improve.
   - For floods, 240 h and 336 h are not clearly different.
7. **Wet to dry (1:00).** Median NSE by aridity class goes from 0.54 to −0.29.
   - The share of basins with NSE below 0 goes from 8% to 63%.
   - The peak ratio goes from 0.55 to 0.20.
   - Israel lies outside the US range: 33 Israeli basins have PET/P above 5, against 2 US ones.
8. **What the floods look like (0:45).** Hydrograph gallery: humid against semi-arid.
9. **One year for everything, so the rotation (1:15).** Everything above is judged on 2024, the tuning year.
   - Rotate through WY2021-2025: train on 3, choose the checkpoint on 1, assess on 1.
   - WY2026 stays protected as the final test year.
10. **Where it stands (0:45).** Done:
    - leak fix;
    - split contract;
    - loader sealing, through review;
    - run code;
    - WY2026 data.

    Next: metric spec, then a one-cycle test, then 5 cycles (about 180 GPU-h).
11. **Future directions and aims (1:30), no dates.**
    - Close Stage 1 honestly: the rotation baseline plus a magnitude-weighted loss arm and a flood-aware checkpoint choice, each scored once on WY2026.
    - Evaluate floods as events: event isolation with Liron, and peak timing and magnitude.
    - Stage 2: transfer to dry regions, California then Israel.
    - Share the work: an IGS 2027 poster, then a paper on wet-to-dry transfer.
12. **Questions for the group (0:20).**
    - Which flood metrics would convince you?
    - Has anyone worked with loss weighting or predicting uncertainty (Raphael)?
    - What would make Israel a fair test?

## How it went (recorded the same afternoon)

- The talk went well. It was mostly an update meeting, with few comments.
- The one question raised: separate the **loss** (what training minimises) from the **objective / selection rule** (how an epoch or λ is picked on the checkpoint year). Say what each one is in each configuration, and what changes in the flood-oriented arm.
- The magnitude-weighted loss was not clear to the audience. Next time, show it with a picture: the weight against q/Q98, the cap at 5 × Q98 and the per-basin mean of 1.
- Explanation drafted in the control session on 2026-11-17. Its frozen source is `docs/wy_rotation_metric_spec_v001.md`.
