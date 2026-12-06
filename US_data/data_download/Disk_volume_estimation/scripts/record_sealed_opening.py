"""Add one sealed-set opening to the tracked ledger ``docs/sealed_openings_ledger.tsv``.

Omri, 2026-12-06 (Q4 = both): right after each launch, copy the receipt the
claim wrote on Moriah (``.scratch_local/sealed_openings/<stage>/<scope>/
SEALED_SCOPE_OPENED.json``; it holds identities and checksums only, no sealed
value) to this checkout, run this script on the copy, and commit the ledger.

    python scripts/record_sealed_opening.py <copy of SEALED_SCOPE_OPENED.json>

Refuses if the copy is not the claim's own bytes, if the receipt is already
recorded, or if the ledger already shows this set opened in this stage or with
the same checkpoint manifest (a technical retry that supersedes that line
excepted). Writes only the one appended line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import sealed_scope_opening as sealed  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipt", type=Path, help="a byte-exact copy of the opening receipt")
    a = ap.parse_args(argv)
    try:
        line = sealed.append_ledger_entry(a.receipt)
    except sealed.SealedScopeOpeningError as exc:
        print(f"REFUSE: {exc}")
        return 2
    print(f"appended to {sealed.LEDGER_REL}:\n  {line}")
    print(f"now commit it: git add -- {sealed.LEDGER_REL} && git commit (by explicit path)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
