"""Sealed basins in the package builder and the Gate 4 audit (Omri, 2026-12-06).

Approved fixes for building a package that contains held-out basins:

- (A) the builder writes no QC CSV copy of a sealed basin's values, and a
  failure on a sealed basin is reported without the underlying message;
- (A2) the audit runs the same checks on a sealed basin but keeps only
  pass/fail and per-basin sha256: no differences, counts or values.

Synthetic data and basin ids only.
"""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest

from src.baseline import package_audit
from src.baseline.package_audit import (
    SEALED_DETAILS_WITHHELD,
    AuditReport,
    PackageAuditError,
    sha256_file,
    write_audit_outputs,
)
from src.baseline.package_builder import PackageBuilderError

import tests.test_package_audit as audit_helpers
import tests.test_package_builder as builder_helpers

REPO_ROOT = Path(__file__).resolve().parents[1]

B_IDS = builder_helpers.BASIN_IDS
B_SEALED = B_IDS[1]
A_IDS = audit_helpers.BASIN_IDS
A_SEALED = A_IDS[1]


def _sealed_records(report, basin_id):
    return [r for r in report.records if f"[{basin_id}]" in r.check_id]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_test_sealed_{name}", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Builder (A)
# ---------------------------------------------------------------------------


def test_builder_writes_no_qc_csv_for_sealed_basin(tmp_path):
    result = builder_helpers._build(tmp_path, write_qc_csv=True, sealed_basin_ids=[B_SEALED])
    csv_names = sorted(p.name for p in (result.evidence_root / "csv_inspection").glob("*.csv"))
    assert csv_names == sorted(f"{b}.csv" for b in B_IDS if b != B_SEALED)
    # the sealed basin is still a full package member
    assert result.basin_ids == B_IDS
    assert (result.package_root / "time_series" / f"{B_SEALED}.nc").is_file()

    csv_manifest = json.loads((result.evidence_root / "csv_manifest.json").read_text())
    assert csv_manifest["sealed_basin_ids_without_qc_csv"] == [B_SEALED]
    assert csv_manifest["sealed_basin_count"] == 1
    assert B_SEALED not in csv_manifest["files"]
    assert csv_manifest["basin_count"] == len(B_IDS) - 1
    build_summary = json.loads((result.evidence_root / "build_summary.json").read_text())
    assert build_summary["sealed_basin_count_without_qc_csv"] == 1


def test_builder_sealed_package_files_identical_to_unsealed_build(tmp_path):
    sealed = builder_helpers._build(tmp_path / "a", write_qc_csv=True, sealed_basin_ids=[B_SEALED])
    plain = builder_helpers._build(tmp_path / "b", write_qc_csv=True)
    for basin_id in B_IDS:
        rel = Path("time_series") / f"{basin_id}.nc"
        assert sha256_file(sealed.package_root / rel) == sha256_file(plain.package_root / rel)
    sealed_manifest = json.loads((sealed.package_root / "manifests" / "package_manifest.json").read_text())
    plain_manifest = json.loads((plain.package_root / "manifests" / "package_manifest.json").read_text())
    # the authoritative package manifest carries no sealed-basin field
    assert set(sealed_manifest) == set(plain_manifest)


def test_builder_default_has_no_sealed_fields(tmp_path):
    result = builder_helpers._build(tmp_path, write_qc_csv=True)
    csv_manifest = json.loads((result.evidence_root / "csv_manifest.json").read_text())
    assert "sealed_basin_ids_without_qc_csv" not in csv_manifest
    assert len(list((result.evidence_root / "csv_inspection").glob("*.csv"))) == len(B_IDS)


def test_builder_sealed_without_qc_csv_writes_no_evidence(tmp_path):
    result = builder_helpers._build(tmp_path, write_qc_csv=False, sealed_basin_ids=[B_SEALED])
    assert result.evidence_root is None
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize(
    "bad",
    [
        ["99999999"],  # not a package member
        [B_SEALED, B_SEALED],  # duplicate
        B_SEALED,  # a bare string, not a list
        [" " + B_SEALED],  # not canonical
    ],
)
def test_builder_rejects_bad_sealed_ids(tmp_path, bad):
    with pytest.raises(PackageBuilderError):
        builder_helpers._build(tmp_path, write_qc_csv=True, sealed_basin_ids=bad)
    assert not (tmp_path / "package").exists()
    assert not (tmp_path / "evidence").exists()


def test_builder_sealed_failure_withholds_details(tmp_path):
    with pytest.raises(PackageBuilderError) as excinfo:
        builder_helpers._build(
            tmp_path, write_qc_csv=True, sealed_basin_ids=[B_SEALED], loader=builder_helpers._loader(fail_for=B_SEALED)
        )
    message = str(excinfo.value)
    assert "details withheld" in message
    assert "RuntimeError" in message
    assert "synthetic failure" not in message
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    assert not (tmp_path / "package").exists()
    assert not (tmp_path / "evidence").exists()


def test_builder_unsealed_failure_keeps_details(tmp_path):
    with pytest.raises(PackageBuilderError, match="synthetic failure"):
        builder_helpers._build(
            tmp_path, write_qc_csv=True, sealed_basin_ids=[B_SEALED], loader=builder_helpers._loader(fail_for=B_IDS[0])
        )


def test_builder_cli_passes_sealed_ids(tmp_path, monkeypatch):
    module = _load_script("build_stage1_baseline_nh_package")
    sealed_file = tmp_path / "sealed.txt"
    sealed_file.write_text(B_SEALED + "\n", encoding="utf-8")
    basins_file = tmp_path / "basins.txt"
    basins_file.write_text("\n".join(B_IDS) + "\n", encoding="utf-8")

    monkeypatch.setattr(module, "load_stage1_baseline_policy", lambda path: {
        "static_attributes": {"matrix_name": "m", "sha256": "z" * 64}, "dynamic_inputs": ["a"],
    })
    monkeypatch.setattr(module, "validate_stage1_baseline_policy", lambda data: data)
    monkeypatch.setattr(module, "derive_expected_index_from_policy", lambda policy: builder_helpers._hourly_index(3))
    monkeypatch.setattr(
        module,
        "load_static_matrix",
        lambda parquet, manifest: (
            builder_helpers._static_attributes(),
            builder_helpers.STATIC_COLUMNS,
            builder_helpers._static_column_manifest(),
        ),
    )
    monkeypatch.setattr(module, "read_area_csv", lambda path, basin_ids: {b: 3.6 for b in basin_ids})
    monkeypatch.setattr(module, "resolve_gap_product_scope", lambda policy: ())
    monkeypatch.setattr(module, "load_missing_hour_products", lambda path: object())
    monkeypatch.setattr(module, "select_gap_timestamps", lambda df, products: [])
    monkeypatch.setattr(module, "default_local_basin_source_loader", lambda *a, **k: (lambda basin_id: None))
    monkeypatch.setattr(module, "sha256_of", lambda path: "0" * 64)
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(dry_run=True, basin_ids=B_IDS, package_root=tmp_path / "p", evidence_root=None)

    monkeypatch.setattr(module, "build_compact_scientific_package", fake_build)
    argv = [
        "--policy-yaml", "p.yaml", "--package-schema", "stage1_compact_scientific_package_v001",
        "--basin-ids-file", str(basins_file), "--static-attributes-parquet", "s.parquet",
        "--static-column-manifest", "m.json", "--area-csv", "a.csv", "--forcing-root", "f",
        "--qobs-root", "q", "--gap-inventory-csv", "g.csv", "--output-package-root", str(tmp_path / "p"),
    ]
    assert module.main(argv + ["--sealed-basin-ids-file", str(sealed_file)]) == 0
    assert list(captured["sealed_basin_ids"]) == [B_SEALED]

    captured.clear()
    assert module.main(argv) == 0
    assert list(captured["sealed_basin_ids"]) == []

    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        module.main(argv + ["--sealed-basin-ids-file", str(empty)])


# ---------------------------------------------------------------------------
# Audit (A2)
# ---------------------------------------------------------------------------


def _sealed_fixture(tmp_path):
    return audit_helpers._build_package(tmp_path, write_qc_csv=True, sealed_basin_ids=[A_SEALED])


def _strict_run(fixture, **overrides):
    return audit_helpers._run(fixture, dev_allow_missing_evidence=False, **overrides)


def _assert_no_sealed_detail(report, diagnostics, basin_id):
    records = _sealed_records(report, basin_id)
    assert records, "the sealed basin must still be audited"
    assert all(r.message == SEALED_DETAILS_WITHHELD for r in records)
    sealed_numeric = [d for d in diagnostics["numeric_results"] if f"[{basin_id}]" in d["check_id"]]
    assert sealed_numeric
    for entry in sealed_numeric:
        assert entry["sealed"] is True
        for key in ("compared_count", "nan_mismatch_count", "finite_mismatch_count", "max_abs_diff", "max_rel_diff"):
            assert entry[key] is None


def test_audit_sealed_package_passes_with_pass_fail_only(tmp_path):
    fixture = _sealed_fixture(tmp_path)
    report, diagnostics = _strict_run(fixture, sealed_basin_ids=[A_SEALED])
    assert report.status == "PASS", report.failed_messages()
    _assert_no_sealed_detail(report, diagnostics, A_SEALED)

    # an unsealed basin keeps its full detail
    unsealed_numeric = [d for d in diagnostics["numeric_results"] if f"[{A_IDS[0]}]" in d["check_id"]]
    assert unsealed_numeric and all(d["compared_count"] is not None for d in unsealed_numeric)
    assert any("compared=" in r.message for r in _sealed_records(report, A_IDS[0]))

    summary = diagnostics["sealed_basins"]
    assert list(summary) == [A_SEALED]
    assert summary[A_SEALED]["passed"] is True
    assert summary[A_SEALED]["netcdf_sha256"] == sha256_file(audit_helpers._nc_path(fixture, A_SEALED))
    assert summary[A_SEALED]["qobs_source_sha256"] == sha256_file(
        fixture["qobs_root"] / "time_series" / f"{A_SEALED}.nc"
    )
    assert summary[A_SEALED]["forcing_source_sha256"] == sha256_file(
        fixture["forcing_root"] / "time_series" / f"{A_SEALED}.parquet"
    )


def test_audit_without_sealed_ids_is_unchanged(tmp_path):
    fixture = audit_helpers._build_package(tmp_path, write_qc_csv=True)
    report, diagnostics = _strict_run(fixture)
    assert report.status == "PASS", report.failed_messages()
    assert "sealed_basins" not in diagnostics
    assert all("sealed" not in d for d in diagnostics["numeric_results"])
    assert not any(r.message == SEALED_DETAILS_WITHHELD for r in report.records)


def test_audit_sealed_value_mismatch_fails_without_differences(tmp_path):
    fixture = _sealed_fixture(tmp_path)
    with netCDF4.Dataset(audit_helpers._nc_path(fixture, A_SEALED), "r+") as ds:
        ds.set_auto_maskandscale(False)
        values = np.array(ds.variables["qobs_m3s"][:], dtype=np.float32)
        values[0] = values[0] + 500.0
        values[1] = np.inf
        ds.variables["qobs_m3s"][:] = values

    report, diagnostics = _strict_run(fixture, sealed_basin_ids=[A_SEALED])
    assert report.status == "FAIL"
    failing = [r for r in _sealed_records(report, A_SEALED) if r.severity == "ERROR"]
    assert any(r.check_id == f"raw_qobs_matches_source[{A_SEALED}]" for r in failing)
    assert any(r.check_id.startswith(f"netcdf_no_infinity[{A_SEALED}]") for r in failing)
    _assert_no_sealed_detail(report, diagnostics, A_SEALED)
    assert diagnostics["sealed_basins"][A_SEALED]["passed"] is False

    written = write_audit_outputs(tmp_path / "out", report, diagnostics)
    results = json.loads(written["audit_results.json"].read_text(encoding="utf-8"))
    assert results["sealed_basins"][A_SEALED]["passed"] is False
    for text in (written["audit_results.json"].read_text(), written["audit_report.md"].read_text()):
        for line in text.splitlines():
            if f"[{A_SEALED}]" in line and ("compared=" in line or "value(s)" in line):
                pytest.fail(f"sealed detail leaked: {line}")


def test_audit_sealed_exception_keeps_type_only(tmp_path, monkeypatch):
    fixture = _sealed_fixture(tmp_path)
    real = package_audit.audit_basin_netcdf

    def boom(report, **kwargs):
        if kwargs["basin_id"] == A_SEALED:
            raise ValueError("secret value 123.456")
        return real(report, **kwargs)

    monkeypatch.setattr(package_audit, "audit_basin_netcdf", boom)
    report, diagnostics = _strict_run(fixture, sealed_basin_ids=[A_SEALED])
    assert report.status == "FAIL"
    assert not any("123.456" in r.message for r in report.records)
    assert diagnostics["sealed_basins"][A_SEALED]["passed"] is False

    # an unsealed basin still raises (historical behaviour)
    def boom_unsealed(report, **kwargs):
        raise ValueError("unsealed failure")

    monkeypatch.setattr(package_audit, "audit_basin_netcdf", boom_unsealed)
    with pytest.raises(ValueError, match="unsealed failure"):
        _strict_run(fixture, sealed_basin_ids=[A_SEALED])


def test_audit_sealed_qc_csv_present_is_error_and_never_opened(tmp_path, monkeypatch):
    fixture = _sealed_fixture(tmp_path)
    planted = fixture["evidence_root"] / "csv_inspection" / f"{A_SEALED}.csv"
    planted.write_text("time,qobs_m3s\n2023-01-01T00:00:00Z,1.0\n", encoding="utf-8")
    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        assert A_SEALED not in str(path), "a sealed QC CSV was opened"
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(package_audit.pd, "read_csv", guarded_read_csv)
    report, diagnostics = _strict_run(fixture, sealed_basin_ids=[A_SEALED])
    assert report.status == "FAIL"
    assert any(r.check_id == "qc_csv_absent_for_sealed_basins" and r.severity == "ERROR" for r in report.records)
    assert diagnostics["sealed_basins"][A_SEALED]["passed"] is False


def test_audit_sealed_ids_must_match_evidence_manifest(tmp_path):
    # built without sealing, audited as sealed: the sealed CSV exists and the
    # evidence manifest does not declare the sealed set
    plain = audit_helpers._build_package(tmp_path / "plain", write_qc_csv=True)
    report, _ = _strict_run(plain, sealed_basin_ids=[A_SEALED])
    errors = {r.check_id for r in report.records if r.severity == "ERROR"}
    assert {"qc_csv_absent_for_sealed_basins", "qc_csv_manifest_declares_sealed_basins"} <= errors

    # built sealed, audited without sealing: the manifest declares a sealed set
    sealed = _sealed_fixture(tmp_path / "sealed")
    report, _ = _strict_run(sealed)
    errors = {r.check_id for r in report.records if r.severity == "ERROR"}
    assert "qc_csv_manifest_declares_sealed_basins" in errors
    assert "qc_csv_exact_file_membership" in errors


@pytest.mark.parametrize("bad", [["99999999"], [A_SEALED, A_SEALED], A_SEALED, [" " + A_SEALED]])
def test_audit_rejects_bad_sealed_ids(tmp_path, bad):
    fixture = _sealed_fixture(tmp_path)
    with pytest.raises(PackageAuditError):
        _strict_run(fixture, sealed_basin_ids=bad)


def test_fold_sealed_basin_report_drops_messages_and_numbers():
    scratch = AuditReport()
    scratch.error("x[1]", "3 value(s) differ, first 12.5")
    scratch.numeric(package_audit.compare_float_arrays("y[1]", np.array([1.0]), np.array([2.0]), rtol=0.0))
    target = AuditReport()
    assert package_audit.fold_sealed_basin_report(target, scratch) is False
    assert [r.message for r in target.records] == [SEALED_DETAILS_WITHHELD] * 2
    assert target.numeric_results[0].as_dict()["max_abs_diff"] is None


def test_audit_cli_passes_sealed_ids(tmp_path, monkeypatch, capsys):
    module = _load_script("audit_stage1_compact_scientific_package")
    sealed_file = tmp_path / "sealed.txt"
    sealed_file.write_text(A_SEALED + "\n", encoding="utf-8")
    monkeypatch.setattr(module, "load_stage1_baseline_policy", lambda path: {})
    monkeypatch.setattr(module, "validate_stage1_baseline_policy", lambda data: data)
    captured = {}

    def fake_run_audit(**kwargs):
        captured.update(kwargs)
        diagnostics = {
            "numeric_results": [],
            "audit_manifest": {},
            "sealed_basins": {A_SEALED: {"passed": True, "netcdf_sha256": "0" * 64}},
        }
        return AuditReport(), diagnostics

    monkeypatch.setattr(module, "run_audit", fake_run_audit)
    # the audit now reads the basin selection before the policy (review 2026-12-07, item 7)
    selection_file = tmp_path / "selection.txt"
    selection_file.write_text("".join(f"{b}\n" for b in A_IDS), encoding="utf-8")
    argv = ["--mode", "full", "--package-root", "p", "--output-dir", str(tmp_path / "out"), "--policy-yaml", "x",
            "--basin-selection-file", str(selection_file)]
    for flag in (
        "--prepared-static-parquet", "--static-column-manifest", "--imputation-manifest",
        "--imputed-value-mask", "--forcing-root", "--qobs-root", "--area-csv", "--gap-inventory-csv",
        "--qc-evidence-root", "--build-git-commit",
    ):
        argv += [flag, "unused"]
    assert module.main(argv + ["--sealed-basin-ids-file", str(sealed_file)]) == 0
    assert captured["sealed_basin_ids"] == [A_SEALED]
    assert "Sealed basins: 1/1 passed" in capsys.readouterr().out

    captured.clear()
    assert module.main(argv + ["--overwrite"]) == 0
    assert captured["sealed_basin_ids"] is None
