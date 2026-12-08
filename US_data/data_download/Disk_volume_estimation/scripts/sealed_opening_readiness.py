"""Readiness check before a sealed-scope approval (W7: DESIGN_WY2026.md B7 steps 1, 3, 5, 6).

Names, sizes, checksums, counts, NetCDF dimensions and each file's first and
last time stamp; and, with ``--training-package`` only, the observed flows of
the training windows (not sealed; review O6). Opens no WY2026 flow, no
forcing and no prediction value; writes nothing; claims nothing.

1. (step 1 and 6) runs the opening preflight: the held-out list's count and
   membership sha256, both scope contracts, the checkpoint manifest; with
   ``--scoring-procedure`` the frozen record against this checkout, and with
   ``--open-scope`` the earlier-opening check ("identical" against an earlier
   receipt of the stage).
2. (step 3, with ``--wy2026-package``) the WY2026 package: one NetCDF per
   development basin under ``time_series/``, the package manifest's sha256,
   and per file the hourly time dimension: its length equals the hours from
   its first to its last time stamp, and that span covers every cycle's
   training windows (each run's basin area comes from its training years in
   the package its slot reads: ``nh_raw_space_evaluation.rotation_basin_area``,
   Omri 2026-12-07 "Pre-2026 record") through WY2026's readable window. With
   ``--holdout-in-wy2026`` the same for every held-out basin.
3. (step 2, with ``--holdout-package``) the package the held-out slots read
   (package v002): the same listing for every held-out basin, the span
   covering every cycle's training windows and, unless
   ``--holdout-package-span training``, WY2026 too (shared-area review
   2026-12-07, item O5). Only the time coordinate is read.
4. (step 5, with ``--static-table``) the static attribute table has a row for
   every held-out id (the id column only is returned).
5. (review O6, with ``--wy2026-package`` and ``--training-package``; Omri
   2026-12-08 "Fine, add the check") for every development basin, the
   observed flow (``qobs_m3s``) of every hour of every cycle's training
   windows in the WY2026 package equals the training package's exactly, NaN
   positions included; no tolerance. Only those hours are read (each window
   is read as its own index range); no WY2026 hour. A difference refuses and
   lists the basins with the number of differing hours and the largest
   difference.

The training span comes from the frozen split contract (checksum pinned): its
earliest training window starts at the package's first hour, its latest ends
at the frozen observation bound. Step 4 of B7 (the sealed held-out download)
is not here: that listing does not exist yet.

    python scripts/sealed_opening_readiness.py [--stage-id stage1]
        [--scoring-procedure <record .json>] [--open-scope wy2026_development [--approval <.json>]]
        [--wy2026-package <dir> [--holdout-in-wy2026]]
        [--holdout-package <dir> [--holdout-package-span training|training+wy2026]]
        [--static-table <csv> --id-column STAID] [--training-package <dir>]

Exit code 0 only if every check run passes.
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.baseline import sealed_scope_opening as sealed  # noqa: E402
from src.baseline import wy2026_opening as w  # noqa: E402
from src.baseline import wy_rotation_runs as rot  # noqa: E402
from src.baseline import wy_rotation_split as split  # noqa: E402
from src.baseline.nh_raw_space_evaluation import FROZEN_SPLIT_CONTRACT_CHECKSUMS  # noqa: E402
from src.baseline.atomic_shard_store import sha256_path  # noqa: E402

import wy2026_opening_preflight as preflight  # noqa: E402

TIME_DIMS = ("date", "time")
PACKAGE_MANIFEST_REL = Path("manifests") / "package_manifest.json"
OBSERVED_FLOW_VARIABLE = "qobs_m3s"  # the raw observed flow; the lead target would reach 6 h past a window


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(timezone.utc).replace(tzinfo=None)


def training_span() -> tuple[datetime, datetime]:
    """First and last hour of every cycle's training windows together, from
    the frozen split contract: the start clipped to the package's first hour,
    the end to the frozen observation bound (what the area derivation reads,
    ``RotationSealing.area_observation_windows``)."""
    contract = split.build_split_contract()
    if contract["checksum_sha256"] != FROZEN_SPLIT_CONTRACT_CHECKSUMS.get(split.CONTRACT_ID):
        raise ValueError("the rebuilt split contract is not the frozen one")
    windows = [win for c in split.ROTATION_TABLE_V001 for win in split.readable_observation_windows(c, "train")]
    first = max(min(win.first for win in windows), split.PACKAGE_FIRST_HOUR)
    last = min(max(win.last for win in windows), split.OBSERVATION_UPPER_BOUND)
    return first.to_pydatetime(), last.to_pydatetime()


def training_windows() -> list[tuple[datetime, datetime]]:
    """Every cycle's training windows (frozen split contract), clipped to the
    package's first hour and the frozen observation bound, merged where they
    touch or overlap. Every hour is before WY2026."""
    contract = split.build_split_contract()
    if contract["checksum_sha256"] != FROZEN_SPLIT_CONTRACT_CHECKSUMS.get(split.CONTRACT_ID):
        raise ValueError("the rebuilt split contract is not the frozen one")
    spans = sorted((max(win.first, split.PACKAGE_FIRST_HOUR), min(win.last, split.OBSERVATION_UPPER_BOUND))
                   for c in split.ROTATION_TABLE_V001 for win in split.readable_observation_windows(c, "train"))
    merged: list[list] = []
    for first, last in spans:
        if first > last:
            continue
        if merged and first <= merged[-1][1] + timedelta(hours=1):
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    return [(a.to_pydatetime(), b.to_pydatetime()) for a, b in merged]


def window_values(path: Path, windows, variable: str = OBSERVED_FLOW_VARIABLE):
    """``variable`` at every hour of ``windows`` (float64; masked or missing
    values as NaN). Each window is read as one index range, so no other hour
    is read; a window hour absent from the file raises."""
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(path, "r") as ds:
        dims = [d for d in TIME_DIMS if d in ds.dimensions]
        if len(dims) != 1 or dims[0] not in ds.variables or variable not in ds.variables:
            raise ValueError(f"{path.name}: expected one time dimension of {TIME_DIMS} and {variable!r}")
        tv = ds.variables[dims[0]]
        stamps = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"),
                                  only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        times = np.array([s.replace(tzinfo=None) for s in stamps], dtype="datetime64[s]")
        var = ds.variables[variable]
        if var.dimensions != (dims[0],):
            raise ValueError(f"{path.name}: {variable} is not a series over {dims[0]}")
        parts = []
        for first, last in windows:
            i0 = int(np.searchsorted(times, np.datetime64(first, "s")))
            n = int((last - first) / timedelta(hours=1)) + 1
            i1 = i0 + n - 1
            if i1 >= times.size or times[i0] != np.datetime64(first, "s") or times[i1] != np.datetime64(last, "s"):
                raise ValueError(f"{path.name}: hours {first}..{last} are not all in the file")
            parts.append(np.ma.filled(np.ma.asarray(var[i0:i1 + 1], dtype=np.float64), np.nan))
    return np.concatenate(parts) if parts else np.zeros(0)


def compare_training_observations(new_package: Path, training_package: Path, basins, *, windows,
                                  variable: str = OBSERVED_FLOW_VARIABLE, reader=window_values) -> list[str]:
    """Review O6: per basin, the training-window observed flows of the new
    package against the training package; exact, NaN positions included, no
    tolerance. Problems (empty = identical)."""
    import numpy as np

    problems = []
    for b in basins:
        try:
            paths = [rot.package_series_path(pkg, b) for pkg in (new_package, training_package)]
            if None in paths:
                problems.append(f"{b}: no NetCDF in {'the WY2026' if paths[0] is None else 'the training'} package")
                continue
            new, old = (reader(p, windows, variable) for p in paths)
        except (OSError, ValueError, KeyError, AttributeError, rot.WyRotationRunsError) as exc:
            problems.append(f"{b}: unreadable training-window flows: {exc}")
            continue
        same = (new == old) | (np.isnan(new) & np.isnan(old))
        if same.all():
            continue
        both = ~same & np.isfinite(new) & np.isfinite(old)
        nan_only = int((~same).sum() - both.sum())
        largest = float(np.max(np.abs(new[both] - old[both]))) if both.any() else math.nan
        problems.append(f"{b}: {int((~same).sum())} differing hour(s) of {variable} ({nan_only} where only one "
                        f"is NaN); largest difference {largest:g}")
    return problems


def time_listing(path: Path) -> dict:
    """Hourly time dimension of one package NetCDF: its name, length, first and
    last stamp (the time coordinate only; no data variable is read)."""
    import netCDF4  # the package files are NetCDF; netCDF4 reads one coordinate without the variables

    with netCDF4.Dataset(path, "r") as ds:
        dims = [d for d in TIME_DIMS if d in ds.dimensions]
        if len(dims) != 1 or dims[0] not in ds.variables:
            raise ValueError(f"{path.name}: expected one time dimension of {TIME_DIMS}, found {list(ds.dimensions)}")
        var = ds.variables[dims[0]]
        n = len(ds.dimensions[dims[0]])
        if n == 0:
            return {"dim": dims[0], "n": 0, "first": None, "last": None}
        ends = netCDF4.num2date(var[[0, n - 1]], var.units, getattr(var, "calendar", "standard"),
                                only_use_cftime_datetimes=False, only_use_python_datetimes=True)
    return {"dim": dims[0], "n": int(n), "first": ends[0].replace(tzinfo=None), "last": ends[1].replace(tzinfo=None)}


def check_package_listing(package_dir: Path, basins, *, first_needed: datetime, last_needed: datetime,
                          lister=time_listing) -> list[str]:
    """Problems with the package for ``basins`` (empty = ready)."""
    problems = []
    for b in basins:
        try:
            path = rot.package_series_path(package_dir, b)
        except rot.WyRotationRunsError as exc:
            problems.append(str(exc))
            continue
        if path is None:
            problems.append(f"{b}: no NetCDF under {package_dir / 'time_series'}")
            continue
        try:
            t = lister(path)
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            problems.append(f"{b}: unreadable time listing: {exc}")
            continue
        if t["n"] == 0:
            problems.append(f"{b}: empty time dimension")
            continue
        span = int((t["last"] - t["first"]) / timedelta(hours=1)) + 1
        if span != t["n"]:
            problems.append(f"{b}: {t['n']} rows but {span} hours from {t['first']} to {t['last']}")
        if t["first"] > first_needed or t["last"] < last_needed:
            problems.append(f"{b}: {t['first']}..{t['last']} does not cover {first_needed}..{last_needed}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage-id", default="stage1", choices=list(sealed.STAGE_IDS))
    ap.add_argument("--manifest", type=Path, default=preflight.DEFAULT_MANIFEST)
    ap.add_argument("--scoring-procedure", type=Path)
    ap.add_argument("--open-scope", choices=list(sealed.SEALED_SCOPES))
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--wy2026-package", type=Path)
    ap.add_argument("--holdout-in-wy2026", action="store_true", help="also list the held-out basins (B-Q1)")
    ap.add_argument("--holdout-package", type=Path, help="the package the held-out slots read (v002)")
    ap.add_argument("--holdout-package-span", choices=("training+wy2026", "training"), default="training+wy2026")
    ap.add_argument("--static-table", type=Path)
    ap.add_argument("--id-column", default="STAID")
    ap.add_argument("--training-package", type=Path,
                    help="the package the development runs were trained on (review O6: training-window flows)")
    a = ap.parse_args(argv)
    if a.holdout_in_wy2026 and a.wy2026_package is None:
        ap.error("--holdout-in-wy2026 needs --wy2026-package")
    if a.training_package is not None and a.wy2026_package is None:
        ap.error("--training-package needs --wy2026-package")

    print("=== steps 1 and 6: opening preflight")
    pre = ["--stage-id", a.stage_id, "--manifest", str(a.manifest)]
    for flag, value in (("--scoring-procedure", a.scoring_procedure), ("--open-scope", a.open_scope),
                        ("--approval", a.approval)):
        if value is not None:
            pre += [flag, str(value)]
    ok = preflight.main(pre) == 0

    contract = w.verify_opening_contract(w.build_opening_contract())
    held_out = w._basin_list(PROJECT_ROOT / sealed.HELD_OUT_LIST_REL)
    window = contract["test_period"]["readable_observation_windows"]
    wy2026_last = _utc(window[-1]["last_utc"])
    train_first, train_last = training_span()
    checks = []
    if a.wy2026_package is not None:
        groups = [("development", w._basin_list(PROJECT_ROOT / contract["basin_population"]["path"]))]
        if a.holdout_in_wy2026:
            groups.append(("held-out", held_out))
        checks.append(("step 3: WY2026 package", a.wy2026_package, groups, wy2026_last))
    if a.holdout_package is not None:
        end = wy2026_last if a.holdout_package_span == "training+wy2026" else train_last
        checks.append(("step 2: held-out package", a.holdout_package, [("held-out", held_out)], end))
    for title, package, groups, last in checks:
        print(f"=== {title} {package}")
        mpath = package / PACKAGE_MANIFEST_REL
        if mpath.is_file():
            print(f"  package manifest sha256 {sha256_path(mpath)}")
        else:
            print(f"  REFUSE: no package manifest at {mpath}")
            ok = False
        for name, basins in groups:
            problems = check_package_listing(package, basins, first_needed=train_first, last_needed=last)
            print(f"  {name}: {len(basins)} basins, {len(problems)} problem(s); needed {train_first}..{last} "
                  f"(training windows of every cycle through {last})")
            for p in problems[:20]:
                print(f"    {p}")
            ok = ok and not problems
    if a.training_package is not None:
        print(f"=== review O6: training-window observed flows, {a.wy2026_package} against {a.training_package}")
        mpath = a.training_package / PACKAGE_MANIFEST_REL
        print(f"  training package manifest sha256 {sha256_path(mpath)}" if mpath.is_file()
              else f"  (no package manifest at {mpath})")
        dev = w._basin_list(PROJECT_ROOT / contract["basin_population"]["path"])
        wins = training_windows()
        problems = compare_training_observations(a.wy2026_package, a.training_package, dev, windows=wins)
        print(f"  development: {len(dev)} basins, {len(wins)} window(s) {wins[0][0]}..{wins[-1][1]}, "
              f"{len(problems)} basin(s) differ (exact, NaN positions included)")
        for p in problems[:50]:
            print(f"    {p}")
        ok = ok and not problems
    if a.static_table is not None:
        print(f"=== step 5: static table {a.static_table} (column {a.id_column} only)")
        try:
            ids = set(sealed._table_ids(a.static_table.read_bytes(), a.id_column, str(a.static_table)))
            missing = sorted(set(held_out) - ids)
            print(f"  {len(ids)} ids; held-out ids without a row: {len(missing)} {missing[:10]}")
            ok = ok and not missing
        except (OSError, sealed.SealedScopeOpeningError) as exc:
            print(f"  REFUSE: {exc}")
            ok = False
    print("READY" if ok else "NOT READY")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
