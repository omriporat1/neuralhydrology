"""The slot layout module split out of the WY2026 opening module (review 2026-12-13, F1).

Only the small layout module is frozen in the scoring procedure; the opening
runner module re-exports every moved name, so its callers are unchanged.
"""
from __future__ import annotations

import ast
from pathlib import Path

from src.baseline import sealed_scope_opening as sealed
from src.baseline import sealed_slot_layout as lay
from src.baseline import wy2026_opening as w

PROJECT = Path(__file__).resolve().parents[1]
MOVED = ("SCOPE_ID", "WY2026", "OPENING_NH_PERIOD", "HOLDOUT_SCOPE_ID", "HOLDOUT_LIST_NAME", "EVALUATION_SLOTS",
         "EVENT_SCORES_DIR", "EVENT_SCORES_RECORD_NAME", "EVENT_SCORES_TEMP_SUFFIX", "Wy2026OpeningError",
         "SLOT_DIRS", "run_folder_name", "runs_from_manifest", "event_scores_slot_dir", "event_score_inputs")


def _project_imports(rel: str) -> set[str]:
    tree = ast.parse((PROJECT / rel).read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            out |= {node.module} if node.module else {a.name for a in node.names}
    return out


def test_the_opening_module_re_exports_the_same_objects():
    for name in MOVED:
        assert getattr(w, name) is getattr(lay, name), name


def test_a_refusal_from_the_layout_is_the_opening_error_callers_already_catch():
    assert issubclass(lay.Wy2026OpeningError, RuntimeError)
    try:
        lay.event_scores_slot_dir("stage1", "no_such_slot")
    except w.Wy2026OpeningError:
        pass
    else:  # pragma: no cover
        raise AssertionError("an unknown slot was accepted")


def test_only_the_layout_module_is_frozen_not_the_opening_module():
    assert "src/baseline/sealed_slot_layout.py" in sealed.MIN_SCORING_FILES
    assert "src/baseline/wy2026_opening.py" not in sealed.MIN_SCORING_FILES


def test_the_frozen_scoring_code_does_not_import_the_opening_module():
    for rel in ("src/baseline/sealed_event_scores.py", "src/baseline/sealed_opening_hour_scores.py",
                "src/baseline/sealed_slot_layout.py"):
        assert "wy2026_opening" not in _project_imports(rel), rel


def test_the_layout_module_imports_only_the_scope_rules_and_the_split():
    assert _project_imports("src/baseline/sealed_slot_layout.py") == {"sealed_scope_opening", "wy_rotation_split"}
