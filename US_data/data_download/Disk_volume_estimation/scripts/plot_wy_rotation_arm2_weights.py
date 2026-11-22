"""Score-blind figures for water-year rotation arm 2 (magnitude-weighted NSE loss).

Spec: ``docs/wy_rotation_metric_spec_v001.md`` §3a-3d.

Figure 1 (always): the unnormalised weight ``1 + lambda * min(q / Q98, c)``
against ``q / Q98`` for the three frozen lambdas (0.5, 2, 8) and c = 5. It is
drawn from the module's own weight function, so it shows the code, not a copy
of the formula. (The trained weight divides this by the basin's ``M_b``.)

Figure 2 (with ``--constants``): the per-basin fraction of finite training
hours with ``q / Q98 > c``, read from one or more training constants files
(``<run>/train_data/flashnh_magnitude_weights.json``, written by the training
dataset). The capped fraction does not depend on lambda, so one file per cycle
is enough. These files hold training-window constants only: no prediction, no
score, no checkpoint- or assessment-year observation.

Usage::

    python scripts/plot_wy_rotation_arm2_weights.py --out-dir .scratch_local/wy_rotation_arm2_v001
    python scripts/plot_wy_rotation_arm2_weights.py --out-dir ... --constants cycle1=<path> cycle2=<path>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.baseline import nh_magnitude_weighted_loss as mwl  # noqa: E402

LAMBDAS = (0.5, 2.0, 8.0)  # D11 (option S3)
# One hue, light -> dark, because lambda is an ordered magnitude (blue ramp steps 300 / 450 / 650).
LAMBDA_COLORS = {0.5: "#6da7ec", 2.0: "#2a78d6", 8.0: "#104281"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_weight_curves(out_path: Path) -> dict:
    import matplotlib.pyplot as plt

    ratio = np.linspace(0.0, 8.0, 801)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    _style(ax)
    table = {}
    for lam in LAMBDAS:
        w = mwl.unnormalised_weights(ratio, 1.0, lam)  # q98 = 1, so q = q / Q98
        ax.plot(ratio, w, color=LAMBDA_COLORS[lam], linewidth=2)
        ax.annotate(f"λ = {lam:g}  (max {w.max():g})", xy=(8.0, w[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
        table[f"{lam:g}"] = {"w_at_q98": float(mwl.unnormalised_weights([1.0], 1.0, lam)[0]),
                             "w_at_cap_and_above": float(w.max())}
    ax.axvline(mwl.WEIGHT_CAP, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(mwl.WEIGHT_CAP, ax.get_ylim()[1], f" cap c = {mwl.WEIGHT_CAP:g}", va="top", fontsize=9, color=INK_2)
    ax.axvline(1.0, color=INK_2, linewidth=0.8, linestyle=":", zorder=1)
    ax.text(1.0, ax.get_ylim()[1] * 0.6, " q = Q98", fontsize=9, color=INK_2)
    ax.set_xlim(0, 8)
    ax.set_xlabel("q / Q98 (basin's training Q98)", color=INK, fontsize=10)
    ax.set_ylabel("unnormalised weight 1 + λ·min(q/Q98, c)", color=INK, fontsize=10)
    ax.set_title("Arm 2 loss weight before per-basin normalisation (÷ M_b)", color=INK, fontsize=11, loc="left")
    fig.subplots_adjust(right=0.78)
    fig.savefig(out_path)
    plt.close(fig)
    return table


def _load_constants(spec: str) -> tuple:
    label, _, path = spec.partition("=")
    if not path:
        label, path = Path(spec).parent.parent.name, spec
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != mwl.CONSTANTS_SCHEMA or data.get("period") != "train":
        raise SystemExit(f"{path}: not a training magnitude-weight constants file")
    return label, data


def plot_capped_fraction(constants: list, out_path: Path) -> dict:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    _style(ax)
    summary = {}
    ramp = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
    for i, (label, data) in enumerate(constants):
        fr = np.sort([e["capped_fraction"] for e in data["basins"].values() if e["status"] == "weighted"])
        ecdf = np.arange(1, fr.size + 1) / fr.size
        color = ramp[i % len(ramp)] if len(constants) > 1 else "#2a78d6"
        ax.step(fr * 100, ecdf, where="post", color=color, linewidth=2, label=label)
        summary[label] = {
            "n_weighted_basins": int(fr.size), "n_dry_basins": data["n_dry_basins"],
            "n_no_finite_target_basins": data["n_no_finite_target_basins"],
            "pooled_capped_fraction": data["pooled_capped_fraction"],
            "per_basin_capped_fraction_quantiles": {str(p): float(np.quantile(fr, p))
                                                    for p in (0.0, 0.5, 0.9, 0.99, 1.0)},
            "n_basins_with_any_capped_hour": int((fr > 0).sum()),
            "rotation_cycle": data["rotation_cycle"],
        }
    ax.set_xlabel("training hours with q / Q98 > 5, per basin (%)", color=INK, fontsize=10)
    ax.set_ylabel("fraction of basins (ECDF)", color=INK, fontsize=10)
    ax.set_title("Arm 2: share of capped training hours per basin", color=INK, fontsize=11, loc="left")
    if len(constants) > 1:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--constants", nargs="*", default=[],
                        help="label=path to a training flashnh_magnitude_weights.json (one per cycle)")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve()
    if REPO_ROOT not in out_dir.parents:
        raise SystemExit(f"--out-dir must lie under the project root {REPO_ROOT}")
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")

    record = {"spec": "docs/wy_rotation_metric_spec_v001.md §3a-3d", "lambdas": list(LAMBDAS),
              "cap": mwl.WEIGHT_CAP, "score_blind": True,
              "weight_curve": plot_weight_curves(out_dir / "arm2_weight_vs_q_over_q98.png")}
    if args.constants:
        record["capped_fraction"] = plot_capped_fraction([_load_constants(s) for s in args.constants],
                                                         out_dir / "arm2_capped_fraction_per_basin.png")
    else:
        record["capped_fraction"] = ("not drawn: needs training constants files (written by the training "
                                     "dataset, e.g. the canary's train_data/flashnh_magnitude_weights.json)")
    (out_dir / "arm2_weight_figures.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
