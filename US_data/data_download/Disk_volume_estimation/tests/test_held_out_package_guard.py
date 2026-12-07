"""Review 2026-12-07, item 7: a package build or audit that includes spatial
held-out basins refuses unless every one of them is listed as sealed.

Reads the held-out list's basin ids only (metadata); no held-out value is
read. The command lines are stopped right after the check by a stand-in for
their next step."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

from src.baseline import sealed_scope_opening as sealed
from src.baseline import spatial_holdout_opening as holdout

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAKE = "99999999"  # not a held-out id


def _held_out_ids(n: int) -> list[str]:
    text = (PROJECT_ROOT / sealed.HELD_OUT_LIST_REL).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()][:n]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_guard_{name}", PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ids_file(path: Path, ids) -> Path:
    path.write_text("".join(f"{b}\n" for b in ids), encoding="utf-8")
    return path


class _NextStep(Exception):
    """Raised by the stand-in for the step after the held-out check."""


def test_only_unsealed_held_out_basins_are_listed():
    a, b, c = _held_out_ids(3)
    assert sealed.held_out_basins_not_sealed([FAKE, c, a, b], None) == sorted([a, b, c])
    assert sealed.held_out_basins_not_sealed([FAKE, a, b], [a]) == [b]
    assert sealed.held_out_basins_not_sealed([FAKE, a, b], [a, b]) == []
    assert sealed.held_out_basins_not_sealed([FAKE], None) == []


def test_the_constants_have_one_definition():
    assert holdout.HOLDOUT_LIST_PATH == sealed.HELD_OUT_LIST_REL
    assert holdout.HOLDOUT_COUNT == sealed.HELD_OUT_COUNT
    assert holdout.HOLDOUT_MEMBERSHIP_SHA256 == sealed.HELD_OUT_MEMBERSHIP_SHA256


def test_a_held_out_list_that_is_not_the_promoted_one_refuses(tmp_path):
    target = tmp_path / sealed.HELD_OUT_LIST_REL
    target.parent.mkdir(parents=True)
    with pytest.raises(sealed.SealedScopeOpeningError, match="cannot read the held-out list"):
        sealed.held_out_basins_not_sealed([FAKE], None, tmp_path)
    shutil.copyfile(PROJECT_ROOT / sealed.HELD_OUT_LIST_REL, target)
    assert sealed.held_out_basins_not_sealed([FAKE], None, tmp_path) == []
    _ids_file(target, _held_out_ids(249))
    with pytest.raises(sealed.SealedScopeOpeningError, match="not the promoted held-out list"):
        sealed.held_out_basins_not_sealed([FAKE], None, tmp_path)


def _builder_argv(tmp_path, basins, sealed_file=None):
    mod = _script("build_stage1_baseline_nh_package")
    argv = ["--policy-yaml", "p.yml", "--package-schema", mod._REGISTERED_PACKAGE_SCHEMA_NAMES[0],
            "--basin-ids-file", str(basins), "--static-attributes-parquet", "s.parquet",
            "--static-column-manifest", "m.json", "--area-csv", "a.csv", "--forcing-root", "f",
            "--qobs-root", "q", "--gap-inventory-csv", "g.csv", "--output-package-root", str(tmp_path / "out")]
    if sealed_file is not None:
        argv += ["--sealed-basin-ids-file", str(sealed_file)]
    return mod, argv


def test_the_package_builder_refuses_unsealed_held_out_basins(tmp_path, monkeypatch):
    a, b = _held_out_ids(2)
    basins = _ids_file(tmp_path / "basins.txt", [FAKE, a, b])
    for sealed_ids in (None, [a]):
        sealed_file = None if sealed_ids is None else _ids_file(tmp_path / "sealed.txt", sealed_ids)
        mod, argv = _builder_argv(tmp_path, basins, sealed_file)
        with pytest.raises(SystemExit, match="spatial held-out basin\\(s\\) in --basin-ids-file are not in"):
            mod.main(argv)
    mod, argv = _builder_argv(tmp_path, basins, _ids_file(tmp_path / "sealed.txt", [a, b]))
    monkeypatch.setattr(mod, "resolve_package_netcdf_schema", lambda name: (_ for _ in ()).throw(_NextStep()))
    with pytest.raises(_NextStep):
        mod.main(argv)
    mod, argv = _builder_argv(tmp_path, _ids_file(tmp_path / "dev.txt", [FAKE]))
    monkeypatch.setattr(mod, "resolve_package_netcdf_schema", lambda name: (_ for _ in ()).throw(_NextStep()))
    with pytest.raises(_NextStep):
        mod.main(argv)


def test_the_package_audit_refuses_unsealed_held_out_basins(tmp_path, monkeypatch, capsys):
    mod = _script("audit_stage1_compact_scientific_package")
    a, b = _held_out_ids(2)
    basins = _ids_file(tmp_path / "basins.txt", [FAKE, a, b])

    def argv(sealed_ids):
        out = ["--mode", "full", "--package-root", "pkg", "--output-dir", str(tmp_path / "audit"),
               "--policy-yaml", "p.yml"]
        for name in mod._FULL_MODE_REQUIRED:
            out += [f"--{name.replace('_', '-')}", str(basins) if name == "basin_selection_file" else "x"]
        if sealed_ids is not None:
            out += ["--sealed-basin-ids-file", str(_ids_file(tmp_path / "sealed.txt", sealed_ids))]
        return out

    for sealed_ids in (None, [a]):
        assert mod.main(argv(sealed_ids)) == 2
        assert "spatial held-out basin(s) in --basin-selection-file are not in" in capsys.readouterr().err
    monkeypatch.setattr(mod, "load_stage1_baseline_policy", lambda path: (_ for _ in ()).throw(_NextStep("next")))
    assert mod.main(argv([a, b])) == 2
    err = capsys.readouterr().err
    assert "failed to load/validate --policy-yaml: next" in err and "held-out" not in err
    assert not (tmp_path / "audit").exists()
