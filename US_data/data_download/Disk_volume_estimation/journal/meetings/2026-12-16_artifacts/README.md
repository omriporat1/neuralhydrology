# Artifacts for the 2026-12-16 meeting

Brief: [`../2026-12-16.md`](../2026-12-16.md).

## wy2026_results/

WY2026 development results (exploratory reading of the frozen scores; development basins only). Two questions: does each model's skill on its own test year carry over to WY2026, and how different are the five models on the same floods; plus 19 rule-based hydrographs with rain bars.

- Live page: https://claude.ai/artifact/3jRCjdf8JQmLHBcmDy3Dar (version 1797413296-ac3b, the version shown in the meeting). The local copy matches it; it has the in-page figure viewer and the corrected captions from the pre-meeting walk-through.
- Local copy: open `wy2026_results/index.html` in a browser.
- Source folder: `.scratch_local/wy2026_results_figures_20261216/` (`REPORT.md`, `tables/`, `HYDROGRAPH_RULE.md`).
- Sections: Q1, carry-over (national, typical year, groups, maps, basin persistence); Q2, five-model diversity (caught by how many, spread among the models, false alarms, spread map); hydrographs.

## sealed_context/

Where the sealed data sits: held-out basins vs development basins (basin descriptions only), and WY2026 vs WY2021-25 rain and temperature (development basins only).

- Live page: https://claude.ai/artifact/UeaxsBnxwjopgqCGiL9Jhe (version 1797253553-cc96 or later).
- Local copy: `sealed_context/preview.html` (offline, built-in data); `index.html` reads `data.json`.
- Source folder: `.scratch_local/sealed_context_20261214/` (`REPORT.md`, `sealed_context_page_handover_20261214.md`).

The PNGs are covered by the project's `*.png` ignore rule, so Git tracks only the HTML, `data.json` and this README. The PNGs stay on this PC.

## event_scores/

Event scores WY2021-25: caught / missed / false alarms and CSI for the five rotation cycles, baseline vs the flood-weighted loss and the two checkpoint picks. Shown under agenda item 1.

- Live page: https://claude.ai/artifact/4YMbi7B2jau7iTWAmvvTxy
- Local copy: `event_scores/index.html` (figures in `event_scores/fig/`).
- Source folder: `.scratch_local/wy_rotation_event_scores_v001/` (`STATUS.md`, `page/`).

## Flood-scoring explainer (link only)

How a flood, a catch and a false alarm are defined, with synthetic examples only. Shown under agenda item 1.

- Live page: https://claude.ai/artifact/MjpKnAaaNSyyU6Xko9sXAz (version 1796570649-595c, unchanged since 2026-12-06). There is no local copy here.
