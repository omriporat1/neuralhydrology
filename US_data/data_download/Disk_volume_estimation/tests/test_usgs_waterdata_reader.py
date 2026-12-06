"""Tests for the USGS Water Data API reader (--source waterdata) of the IV recovery script.

Network-free. The reader must hand the unchanged cache / snap path the same raw
frame the legacy NWIS IV reader produced: same columns, UTC times, ft3/s values,
sentinels -> NaN, duplicate timestamps keep the last row, sorted.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rec = _load("recover_usgs_iv_full_period_hourly")
LOG = logging.getLogger("test_waterdata")


def _feat(time, value, approval="Approved", qualifier=None,
          unit="ft^3/s", stat="00011", tsid="ts1"):
    return {"type": "Feature", "properties": {
        "time": time, "value": value, "unit_of_measure": unit,
        "approval_status": approval, "qualifier": qualifier,
        "statistic_id": stat, "time_series_id": tsid,
    }}


def _legacy_payload(values):
    """Legacy NWIS IV JSON with local-offset timestamps (EST, -05:00)."""
    return {"value": {"timeSeries": [{
        "variable": {"unit": {"unitCode": "ft3/s"}},
        "values": [{"value": [
            {"dateTime": dt, "value": v, "qualifiers": q} for dt, v, q in values
        ]}],
    }]}}


class _Clock:
    """Fake monotonic clock; a slow response advances it while streaming."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


CLOCK = _Clock()


@pytest.fixture(autouse=True)
def _fake_page_clock(monkeypatch):
    CLOCK.t = 0.0
    monkeypatch.setattr(rec, "_monotonic", CLOCK)
    monkeypatch.setattr(rec, "_last_request_t", None)
    monkeypatch.setattr(rec, "WATERDATA_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(rec, "LAST_RATE_HEADERS", {})


class _Resp:
    """Fake response: .json() for the legacy reader, streamed body for the new one."""

    def __init__(self, payload, status=200, body_seconds=0.0, headers=None):
        self._payload = payload
        self.status_code = status
        self.body_seconds = body_seconds  # fake time the body takes to arrive
        self.headers = dict(headers or {})

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        body = json.dumps(self._payload).encode()
        half = len(body) // 2
        for piece in (body[:half], body[half:]):
            CLOCK.t += self.body_seconds / 2
            yield piece

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Sess:
    """Returns the queued responses in order and records each call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append((url, params))
        return self.responses.pop(0)


def _page(features, next_href=None):
    links = [{"rel": "self", "href": "x"}]
    if next_href:
        links.append({"rel": "next", "href": next_href})
    return {"type": "FeatureCollection", "features": features, "links": links}


# ---------------------------------------------------------------------------
# Parsing contract
# ---------------------------------------------------------------------------

def test_parse_matches_legacy_raw_frame():
    # The same four instants, as the legacy service (EST offsets) and the new
    # API (UTC) report them; includes a sentinel and an out-of-order row.
    legacy = _legacy_payload([
        ("2015-01-20T00:00:00.000-05:00", "763", ["A"]),
        ("2015-01-20T00:30:00.000-05:00", "-999999", ["A", "Ice"]),
        ("2015-01-20T00:15:00.000-05:00", "769", ["A"]),
        ("2015-01-20T00:45:00.000-05:00", "12.5", ["P", "e"]),
    ])
    new = [
        _feat("2015-01-20T05:00:00+00:00", "763"),
        _feat("2015-01-20T05:30:00+00:00", "-999999", qualifier=["ICE"]),
        _feat("2015-01-20T05:15:00+00:00", "769"),
        _feat("2015-01-20T05:45:00+00:00", "12.5", approval="Provisional",
              qualifier=["ESTIMATED"]),
    ]
    sess = _Sess([_Resp(legacy)])
    df_old, units_old, err_old = rec.fetch_iv_json(sess, "01022500", "a", "b", LOG, "t")
    df_new, problems, sids = rec.parse_waterdata_features(new)
    assert err_old == "" and problems == [] and sids == ["ts1"]
    assert list(df_new.columns) == list(df_old.columns)
    pd.testing.assert_series_equal(df_new["datetime_utc"], df_old["datetime_utc"])
    pd.testing.assert_series_equal(df_new["value_raw"], df_old["value_raw"])
    assert str(df_new["datetime_utc"].dt.tz) == "UTC"
    assert np.isnan(df_new.loc[2, "value_raw"])  # sentinel -> NaN
    assert df_new["qualifiers"].tolist() == ["A", "A", "A,ICE", "P,ESTIMATED"]


def test_parse_null_value_is_nan_and_duplicates_keep_last():
    df, problems, sids = rec.parse_waterdata_features([
        _feat("2020-01-01T00:00:00+00:00", "1", tsid="a"),
        _feat("2020-01-01T00:15:00+00:00", None, tsid="a"),
        _feat("2020-01-01T00:00:00+00:00", "2", tsid="b"),
    ])
    assert problems == [] and sids == ["a", "b"]
    assert len(df) == 2
    assert df.loc[0, "value_raw"] == 2.0
    assert np.isnan(df.loc[1, "value_raw"])


def test_parse_keeps_mixed_timestamp_precisions():
    # Real case (site 09512280, Jan 2019): one response mixes whole-minute,
    # whole-second and microsecond stamps. All must be kept, truncated to the
    # minute as the legacy service reports them.
    df, problems, _ = rec.parse_waterdata_features([
        _feat("2019-01-01T06:45:00+00:00", "1"),
        _feat("2019-01-01T07:30:05.905383+00:00", "2", qualifier=["ESTIMATED"]),
        _feat("2018-05-27T18:15:04+00:00", "3"),
        _feat("2023-02-17T23:19:59+00:00", "4"),
    ])
    assert problems == []
    assert df["datetime_utc"].tolist() == [
        pd.Timestamp("2018-05-27T18:15:00", tz="UTC"),
        pd.Timestamp("2019-01-01T06:45:00", tz="UTC"),
        pd.Timestamp("2019-01-01T07:30:00", tz="UTC"),
        pd.Timestamp("2023-02-17T23:19:00", tz="UTC"),
    ]
    assert df["value_raw"].tolist() == [3.0, 1.0, 2.0, 4.0]


def test_seconds_stamp_stays_inside_snap_window():
    # 18:15:04 is truncated to 18:15:00, which the unchanged hourly step accepts
    # for 18:00 (+/-15 min) when 18:00 itself is missing, exactly as with the
    # legacy service.
    df, _, _ = rec.parse_waterdata_features([_feat("2018-05-27T18:15:04+00:00", "100")])
    idx = pd.date_range("2018-05-27T18:00", periods=1, freq="h")
    hourly, _ = rec.snap_to_hourly_grid(df, idx, "x", LOG)
    assert hourly.iloc[0] == np.float32(100 * rec.FT3S_TO_M3S)


def test_parse_reports_unparseable_timestamp():
    df, problems, _ = rec.parse_waterdata_features([
        _feat("2019-01-01T06:45:00+00:00", "1"),
        _feat("not-a-time", "2"),
    ])
    assert len(df) == 1
    assert problems and "unparseable" in problems[0]


@pytest.mark.parametrize("kw,needle", [
    ({"unit": "m^3/s"}, "unit_of_measure"),
    ({"stat": "00003"}, "statistic_id"),
])
def test_parse_flags_unexpected_unit_or_statistic(kw, needle):
    _, problems, _ = rec.parse_waterdata_features(
        [_feat("2020-01-01T00:00:00+00:00", "1", **kw)]
    )
    assert problems and needle in problems[0]


# ---------------------------------------------------------------------------
# Fetching: pages, errors, empty windows
# ---------------------------------------------------------------------------

def test_fetch_follows_next_links_and_merges_pages():
    sess = _Sess([
        _Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1")], next_href="https://n/2")),
        _Resp(_page([_feat("2020-01-01T00:15:00+00:00", "2")], next_href="https://n/3")),
        _Resp(_page([_feat("2020-01-01T00:30:00+00:00", "3")])),
    ])
    df, units, err = rec.fetch_waterdata_json(
        sess, "01234567", "2019-12-31T23:45:00Z", "2020-01-01T23:59:59Z", LOG, "WY2020"
    )
    assert err == "" and units == "ft3/s"
    assert df["value_raw"].tolist() == [1.0, 2.0, 3.0]
    url0, params0 = sess.calls[0]
    assert url0 == rec.WATERDATA_URL
    assert params0["monitoring_location_id"] == "USGS-01234567"
    assert params0["parameter_code"] == "00060"
    assert params0["time"] == "2019-12-31T23:45:00Z/2020-01-01T23:59:59Z"
    assert int(params0["limit"]) == rec.WATERDATA_PAGE_LIMIT
    assert "api_key" not in params0
    assert sess.calls[1] == ("https://n/2", None)
    assert sess.calls[2] == ("https://n/3", None)


def test_fetch_page_failure_fails_whole_window():
    sess = _Sess([
        _Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1")], next_href="https://n/2")),
        _Resp({}, status=500),
    ])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert df.empty and "page 2" in err


def test_rate_limit_stops_loudly_with_site_and_window():
    sess = _Sess([_Resp({}, status=429, headers={"Retry-After": "2400"})])
    with pytest.raises(rec.ServerWaitStop) as ei:
        rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    msg = str(ei.value)
    assert "429" in msg and "01234567" in msg and "WY2020" in msg and "2400s" in msg
    assert len(sess.calls) == 1  # no retry, no silent wait


def test_long_retry_after_on_503_stops_but_short_one_fails_window():
    long_wait = rec.WATERDATA_MAX_SERVER_WAIT + 1
    sess = _Sess([_Resp({}, status=503, headers={"Retry-After": str(long_wait)})])
    with pytest.raises(rec.ServerWaitStop):
        rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    sess = _Sess([_Resp({}, status=503, headers={"Retry-After": "30"})])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert df.empty and "503" in err  # ordinary failure -> monthly fallback


def test_retry_after_parsing():
    assert rec._retry_after_seconds(None) is None
    assert rec._retry_after_seconds("") is None
    assert rec._retry_after_seconds("120") == 120.0
    assert rec._retry_after_seconds("garbage") is None
    future = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=40)
    http_date = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
    assert 2300 < rec._retry_after_seconds(http_date) <= 2400


def test_server_wait_stop_skips_monthly_fallback(tmp_path):
    sess = _Sess([_Resp({}, status=429)])
    with pytest.raises(rec.ServerWaitStop):
        rec.load_or_fetch_all_chunks(
            "01022500", tmp_path / "raw_cache", sess, force=False, dry_run=False,
            logger=LOG, failed_log=[], active_chunks=_W,
            fetch_fn=rec.fetch_waterdata_json,
        )
    assert len(sess.calls) == 1


def test_rate_headers_are_recorded():
    sess = _Sess([_Resp(_page([]), headers={"X-RateLimit-Limit": "1000",
                                             "X-RateLimit-Remaining": "998"})])
    rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert rec.LAST_RATE_HEADERS == {"X-RateLimit-Limit": "1000",
                                     "X-RateLimit-Remaining": "998"}


def test_pacing_keeps_minimum_interval(monkeypatch):
    slept = []
    monkeypatch.setattr(rec, "_sleep", lambda s: slept.append(s))
    monkeypatch.setattr(rec, "WATERDATA_MIN_INTERVAL", 10.0)
    sess = _Sess([
        _Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1")], next_href="https://n/2")),
        _Resp(_page([_feat("2020-01-01T00:15:00+00:00", "2")])),
    ])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert err == "" and df["value_raw"].tolist() == [1.0, 2.0]
    assert slept == [10.0]  # first request is not delayed; second waits


# ---------------------------------------------------------------------------
# Session: API key and retry policy (real requests/urllib3 objects)
# ---------------------------------------------------------------------------

def _retry_of(sess):
    return sess.get_adapter("https://api.waterdata.usgs.gov/").max_retries


def test_waterdata_session_sends_key_from_env_only_as_header(monkeypatch):
    monkeypatch.setenv(rec.WATERDATA_API_KEY_ENV, "  test-key-123  ")
    sess = rec.make_session("waterdata")
    assert sess.headers[rec.WATERDATA_API_KEY_HEADER] == "test-key-123"
    assert rec.WATERDATA_API_KEY_ENV == "API_USGS_PAT"
    monkeypatch.delenv(rec.WATERDATA_API_KEY_ENV)
    assert rec.WATERDATA_API_KEY_HEADER not in rec.make_session("waterdata").headers
    monkeypatch.setenv(rec.WATERDATA_API_KEY_ENV, "")
    assert rec.WATERDATA_API_KEY_HEADER not in rec.make_session("waterdata").headers


def test_legacy_session_never_gets_the_key(monkeypatch):
    monkeypatch.setenv(rec.WATERDATA_API_KEY_ENV, "test-key-123")
    sess = rec.make_session("legacy")
    assert rec.WATERDATA_API_KEY_HEADER not in sess.headers
    assert 429 in _retry_of(sess).status_forcelist  # legacy behaviour unchanged


def test_waterdata_session_never_waits_out_429_or_retry_after():
    retry = _retry_of(rec.make_session("waterdata"))
    assert 429 not in retry.status_forcelist
    assert retry.respect_retry_after_header is False
    # urllib3 itself would otherwise retry (and sleep) on 429/503 + Retry-After
    assert retry.is_retry("GET", 429, has_retry_after=True) is False
    assert retry.is_retry("GET", 503, has_retry_after=True) is True  # short backoff only
    assert retry.get_retry_after(_FakeUrllib3Resp({"Retry-After": "2400"})) == 2400
    # ...but with respect_retry_after_header False, sleep() never reads it:
    slept = []
    import urllib3.util.retry as ur
    orig = ur.time.sleep
    ur.time.sleep = lambda s: slept.append(s)
    try:
        retry.sleep(_FakeUrllib3Resp({"Retry-After": "2400"}))
    finally:
        ur.time.sleep = orig
    assert all(s < 60 for s in slept)


class _FakeUrllib3Resp:
    def __init__(self, headers):
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def test_slow_page_is_requested_again_and_kept_whole():
    # First attempt trickles past the limit; the second arrives in time. Only
    # the second response's rows are kept, and the next page continues normally.
    sess = _Sess([
        _Resp(_page([_feat("2020-01-01T00:00:00+00:00", "99")], next_href="https://n/2"),
              body_seconds=rec.WATERDATA_PAGE_DEADLINE + 1),
        _Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1")], next_href="https://n/2"),
              body_seconds=5),
        _Resp(_page([_feat("2020-01-01T00:15:00+00:00", "2")])),
    ])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert err == ""
    assert df["value_raw"].tolist() == [1.0, 2.0]
    assert [c[0] for c in sess.calls] == [rec.WATERDATA_URL, rec.WATERDATA_URL, "https://n/2"]
    assert sess.calls[0][1] == sess.calls[1][1]  # same request repeated


def test_page_slow_on_every_attempt_fails_the_window():
    slow = rec.WATERDATA_PAGE_DEADLINE + 1
    sess = _Sess([_Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1")]), body_seconds=slow)
                  for _ in range(rec.WATERDATA_PAGE_ATTEMPTS)])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert df.empty and "slow page" in err
    assert len(sess.calls) == rec.WATERDATA_PAGE_ATTEMPTS


def test_fetch_empty_window_is_not_an_error():
    sess = _Sess([_Resp(_page([]))])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY1950")
    assert df.empty and err == ""
    assert list(df.columns) == ["datetime_utc", "value_raw", "qualifiers"]


def test_fetch_unexpected_unit_fails_window():
    sess = _Sess([_Resp(_page([_feat("2020-01-01T00:00:00+00:00", "1", unit="m^3/s")]))])
    df, _, err = rec.fetch_waterdata_json(sess, "01234567", "a", "b", LOG, "WY2020")
    assert df.empty and "unit_of_measure" in err


# ---------------------------------------------------------------------------
# The unchanged cache + snap path gives identical hourly values for both readers
# ---------------------------------------------------------------------------

def test_cache_and_snap_identical_for_both_readers(tmp_path):
    legacy = _legacy_payload([
        ("2015-01-19T23:45:00.000-05:00", "100", ["A"]),
        ("2015-01-20T00:10:00.000-05:00", "110", ["A"]),   # nearest for 05:00
        ("2015-01-20T01:00:00.000-05:00", "-999999", ["A", "Ice"]),
        ("2015-01-20T02:00:00.000-05:00", "130.25", ["P"]),
    ])
    new = _page([
        _feat("2015-01-20T04:45:00+00:00", "100"),
        _feat("2015-01-20T05:10:00+00:00", "110"),
        _feat("2015-01-20T06:00:00+00:00", "-999999", qualifier=["ICE"]),
        _feat("2015-01-20T07:00:00+00:00", "130.25", approval="Provisional"),
    ])
    chunks = [("WY2015", "2015-01-20T04:45:00Z", "2015-01-20T08:15:00Z")]
    target = pd.date_range("2015-01-20T05:00:00", "2015-01-20T08:00:00", freq="h")
    out = {}
    for name, fn, payload in [("legacy", rec.fetch_iv_json, legacy),
                              ("waterdata", rec.fetch_waterdata_json, new)]:
        raw = rec.load_or_fetch_all_chunks(
            "01022500", tmp_path / name / "raw_cache", _Sess([_Resp(payload)]),
            force=False, dry_run=False, logger=LOG, failed_log=[],
            active_chunks=chunks, fetch_fn=fn,
        )
        cached = pd.read_parquet(tmp_path / name / "raw_cache" / "01022500"
                                 / "01022500_WY2015.parquet")
        assert list(cached.columns) == ["datetime_utc", "value_raw", "qualifiers",
                                        "chunk", "staid"]
        snapped, stats = rec.snap_to_hourly_grid(raw, target, "01022500", LOG)
        out[name] = (snapped, stats)
    s_old, st_old = out["legacy"]
    s_new, st_new = out["waterdata"]
    assert s_new.dtype == np.float32
    np.testing.assert_array_equal(s_new.values, s_old.values)
    assert st_new == st_old
    expected = (np.array([110, np.nan, 130.25, np.nan]) * rec.FT3S_TO_M3S).astype(np.float32)
    np.testing.assert_array_equal(s_new.values, expected)


# ---------------------------------------------------------------------------
# CLI and window lock
# ---------------------------------------------------------------------------

def test_cli_source_default_is_legacy(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--staids", "01234567"])
    assert rec.parse_args().source == "legacy"
    monkeypatch.setattr(sys, "argv", ["x", "--staids", "01234567", "--source", "waterdata"])
    assert rec.parse_args().source == "waterdata"


def test_waterdata_requires_derived_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "--staids", "01234567", "--source", "waterdata",
                                      "--out-dir", str(tmp_path), "--dry-run"])
    with pytest.raises(SystemExit):
        rec.main()


_W = [("WY2021", "2020-09-30T23:45:00Z", "2021-09-30T23:59:59Z")]


def test_window_lock_records_and_enforces_source(tmp_path):
    rec.enforce_derived_window_lock(tmp_path, _W, dry_run=False, source="waterdata")
    rec.enforce_derived_window_lock(tmp_path, _W, dry_run=False, source="waterdata")
    with pytest.raises(SystemExit):
        rec.enforce_derived_window_lock(tmp_path, _W, dry_run=False, source="legacy")


def test_window_lock_without_source_key_means_legacy(tmp_path):
    rec.enforce_derived_window_lock(tmp_path, _W, dry_run=False)  # legacy lock
    with pytest.raises(SystemExit):
        rec.enforce_derived_window_lock(tmp_path, _W, dry_run=False, source="waterdata")


def test_launcher_passes_source(monkeypatch):
    launch = _load("launch_usgs_iv_recovery_shards")
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o"])
    assert launch.parse_args().source == "legacy"
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o", "--source", "waterdata"])
    assert launch.parse_args().source == "waterdata"


def test_launcher_passes_min_request_interval(monkeypatch):
    launch = _load("launch_usgs_iv_recovery_shards")
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o"])
    assert launch.parse_args().min_request_interval == 0.0
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o", "--min-request-interval", "7.5"])
    assert launch.parse_args().min_request_interval == 7.5


def test_main_stops_loudly_records_reason_and_never_writes_key(monkeypatch, tmp_path, capsys):
    key = "test-key-SHOULD-NOT-LEAK"
    monkeypatch.setenv(rec.WATERDATA_API_KEY_ENV, key)
    real_make_session = rec.make_session
    made = {}

    def fake_make_session(source="legacy"):
        made["real"] = real_make_session(source)  # real header logic
        fake = _Sess([_Resp({}, status=429, headers={"Retry-After": "2400"})])
        fake.headers = made["real"].headers
        return fake

    monkeypatch.setattr(rec, "make_session", fake_make_session)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "x", "--staids", "01234567,07654321", "--out-dir", str(out),
        "--start", "2021-01-01T00:00:00Z", "--end", "2021-01-02T00:00:00Z",
        "--wy-chunks", "derived", "--source", "waterdata",
        "--min-request-interval", "2",
    ])
    with pytest.raises(SystemExit) as ei:
        rec.main()
    assert ei.value.code == rec.SERVER_WAIT_EXIT_CODE
    stop = json.loads((out / "manifests" / "STOPPED_SERVER_WAIT.json").read_text())
    assert "429" in stop["reason"] and "01234567" in stop["reason"]
    assert stop["n_sites_finished"] == 0 and stop["n_sites_total"] == 2
    prov = json.loads((out / "provenance" / "run_provenance.json").read_text())
    assert prov["api_key_used"] is True and "429" in prov["stopped_by_server"]
    assert prov["args"]["min_request_interval"] == 2.0
    captured = capsys.readouterr()
    assert "STOPPED" in captured.out and "API key (API_USGS_PAT): set" in captured.out
    for f in out.rglob("*"):
        if f.is_file():
            assert key not in f.read_text(encoding="utf-8", errors="replace"), f
    assert key not in captured.out + captured.err


# ---------------------------------------------------------------------------
# Optional skip of water years before the catalogued record start
# ---------------------------------------------------------------------------

_CH = [("WY1993", "1992-09-30T23:45:00Z", "1993-09-30T23:59:59Z"),
       ("WY1994", "1993-10-01T00:00:00Z", "1994-09-30T23:59:59Z"),
       ("WY1995", "1994-10-01T00:00:00Z", "1995-09-30T23:59:59Z"),
       ("WY1996", "1995-10-01T00:00:00Z", "1996-10-01T00:15:00Z")]


@pytest.mark.parametrize("start, margin, skipped", [
    (None, 1, []),
    ("1995-03-15", 1, ["WY1993"]),            # record in WY1995; keep WY1994 as margin
    ("1995-03-15", 0, ["WY1993", "WY1994"]),
    ("1994-10-01", 0, ["WY1993", "WY1994"]),  # 1 Oct already belongs to WY1995
    ("1994-09-30", 0, ["WY1993"]),
    ("1996-06-01", 2, ["WY1993"]),
    ("1980-01-01", 1, []),                    # record older than the period
    ("2030-01-01", 1, ["WY1993", "WY1994", "WY1995", "WY1996"]),
])
def test_split_chunks_by_record_start(start, margin, skipped):
    rs = None if start is None else pd.Timestamp(start)
    keep, skip = rec.split_chunks_by_record_start(_CH, rs, margin)
    assert skip == skipped
    assert [c[0] for c in keep] == [c[0] for c in _CH if c[0] not in skipped]
    assert all(c in _CH for c in keep)  # windows are not altered


def test_load_record_starts_blank_means_no_skip(tmp_path):
    f = tmp_path / "rs.csv"
    f.write_text("STAID,record_start,note\n1234567,1995-03-15,x\n07654321,,y\n")
    rs = rec.load_record_starts(f)
    assert rs == {"01234567": pd.Timestamp("1995-03-15"), "07654321": None}


@pytest.mark.parametrize("text", [
    "STAID,start\n01234567,1995-03-15\n",                          # wrong column
    "STAID,record_start\n01234567,1995-03-15\n1234567,1996-01-01\n",  # duplicate after zfill
    "STAID,record_start\n01234567,not-a-date\n",
])
def test_load_record_starts_rejects_bad_files(tmp_path, text):
    f = tmp_path / "rs.csv"
    f.write_text(text)
    with pytest.raises(Exception):
        rec.load_record_starts(f)


def test_record_start_file_requires_derived_chunks(monkeypatch, tmp_path):
    f = tmp_path / "rs.csv"
    f.write_text("STAID,record_start\n01234567,1995-03-15\n")
    monkeypatch.setattr(sys, "argv", ["x", "--staids", "01234567", "--out-dir", str(tmp_path / "o"),
                                      "--record-start-file", str(f), "--dry-run"])
    with pytest.raises(SystemExit):
        rec.main()


def test_launcher_passes_record_start(monkeypatch):
    launch = _load("launch_usgs_iv_recovery_shards")
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o"])
    a = launch.parse_args()
    assert a.record_start_file is None and a.record_start_margin_wy == 1
    monkeypatch.setattr(sys, "argv", ["x", "--out-root", "o", "--record-start-file", "r.csv",
                                      "--record-start-margin-wy", "2"])
    a = launch.parse_args()
    assert str(a.record_start_file) == "r.csv" and a.record_start_margin_wy == 2


class _WindowSess:
    """Fake Water Data API: answers each request from a fixed set of 15-min readings
    inside the requested time window; records every window asked for."""

    def __init__(self, readings):
        self.readings = readings  # list of (utc timestamp, value)
        self.windows = []
        self.headers = {}

    def get(self, url, params=None, timeout=None, stream=False):
        s, e = (pd.Timestamp(x) for x in params["time"].split("/"))
        self.windows.append(params["time"])
        feats = [_feat(t.strftime("%Y-%m-%dT%H:%M:%S+00:00"), str(v))
                 for t, v in self.readings if s <= t <= e]
        return _Resp(_page(feats))


def test_main_skip_gives_identical_hourly_values_with_fewer_requests(monkeypatch, tmp_path):
    xr = pytest.importorskip("xarray")
    # Readings only from 1995-11 on; the period starts in WY1993.
    times = pd.date_range("1995-11-01T00:00:00Z", "1996-01-31T23:45:00Z", freq="15min")
    readings = [(t, 10 + (i % 97) * 0.5) for i, t in enumerate(times)]
    rs_file = tmp_path / "rs.csv"
    rs_file.write_text("STAID,record_start\n01234567,1995-11-01\n")
    results = {}
    for name, extra in [("full", []), ("skip", ["--record-start-file", str(rs_file)])]:
        sess = _WindowSess(readings)
        monkeypatch.setattr(rec, "make_session", lambda source="legacy", s=sess: s)
        monkeypatch.setattr(rec.time, "sleep", lambda *_: None)
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", [
            "x", "--staids", "01234567", "--out-dir", str(out),
            "--start", "1992-10-01T00:00:00Z", "--end", "1996-09-30T23:00:00Z",
            "--wy-chunks", "derived", "--source", "waterdata", *extra,
        ])
        rec.main()
        with xr.open_dataset(out / "canonical" / "01234567_hourly.nc") as ds:
            ds.load()
            results[name] = (ds, sess.windows,
                             json.loads((out / "manifests" / "acquisition_manifest.json").read_text()))
    full, skip = results["full"], results["skip"]
    assert len(full[1]) == 4 and len(skip[1]) == 2      # WY1993 and WY1994 not requested
    assert skip[1] == full[1][2:]                         # same windows for the kept years
    np.testing.assert_array_equal(full[0]["time"].values, skip[0]["time"].values)
    np.testing.assert_array_equal(full[0]["streamflow"].values, skip[0]["streamflow"].values)
    assert np.isfinite(skip[0]["streamflow"].values).sum() > 0
    assert "pre_record_skip" not in full[0]["streamflow"].attrs
    assert "1 water year" in skip[0]["streamflow"].attrs["pre_record_skip"]
    st = skip[2]["per_station"][0]
    assert st["n_chunks_skipped_before_record"] == 2 and st["record_start"] == "1995-11-01"
    assert skip[2]["args"]["record_start_margin_wy"] == 1
    assert len(skip[2]["args"]["record_start_file_sha256"]) == 64
