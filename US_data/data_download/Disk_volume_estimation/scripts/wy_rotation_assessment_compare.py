"""Stage C comparison across the rotation cycles: the C1-C4 tables (metric
spec §4c/§4e) and the 2026-11-18 headline (pooled median plus the five
per-cycle medians with their min and max), from the per-cycle
``assessment_scores.json`` files written by ``wy_rotation_assessment_cycle.py``.

Descriptive only: no verdict, no winner, no threshold decision. CPU only; it
reads score files and never opens NH output.

Usage (from the project root):
    python scripts/wy_rotation_assessment_compare.py [--out DIR] [--allow-partial]
        [--scores PATH ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import wy_rotation_assessment as wa  # noqa: E402

OUT_ROOT = PROJECT_ROOT / ".scratch_local/wy_rotation_assessment_v001/out"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=Path, nargs="+",
                   default=[OUT_ROOT / f"cycle{k}" / "scores" / wa.ASSESS_SCORES_NAME for k in range(1, 6)])
    p.add_argument("--out", type=Path, default=OUT_ROOT / "comparison")
    p.add_argument("--allow-partial", action="store_true",
                   help="compare fewer than all five cycles (marked partial in every output)")
    args = p.parse_args(argv)
    missing = [str(s) for s in args.scores if not s.is_file()]
    if missing:
        raise SystemExit(f"REFUSE: score file(s) missing: {missing}")
    result = wa.compare_assessment(args.scores, args.out, require_all_cycles=not args.allow_partial)
    print(f"COMPARED cycles={result.get('cycles')} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
