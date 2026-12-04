"""Lead labels on paired samples (feature 003 US1, contracts/lead-label.md).

Pairing re-indexes onto observation times, so the forecast lead of the matched
model record cannot be recovered afterwards: a probe on real GCAFS output
confirmed the loaded model carries only valid ``time`` and the paired dataset
carries no lead information at all (research R1). These tests pin the labelling
that fixes that, for GRIB-like arrays AND for plain xarray/NetCDF sources
(FR-014).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mdt.tasks.pairing import _attach_lead_labels, pair_data

LEADS_HOURS = (0, 24, 48)


def _forecast_dataset(reference: str, leads_hours, with_lead_coord=True):
    """Build a tiny gridded forecast with a reference time and given leads.

    The valid times are ``reference + lead``; each record is one sample on the
    ``time`` axis so the same structure works for GRIB-derived and NetCDF data.
    """
    reference_ts = pd.Timestamp(reference)
    valid = [reference_ts + pd.Timedelta(hours=int(h)) for h in leads_hours]
    lat = np.array([40.0, 42.0])
    lon = np.array([-75.0, -72.0])
    data = np.arange(len(valid) * lat.size * lon.size, dtype=float).reshape(len(valid), lat.size, lon.size)
    coords = {"time": pd.DatetimeIndex(valid, name="time"), "lat": lat, "lon": lon}
    ds = xr.Dataset({"temperature": (("time", "lat", "lon"), data)}, coords=coords)
    if with_lead_coord:
        ds = ds.assign_coords(
            lead_time=("time", np.array([np.timedelta64(int(h), "h") for h in leads_hours])),
            forecast_reference_time=("time", np.array([reference_ts.to_datetime64()] * len(valid), dtype="datetime64[ns]")),
        )
    return ds


def _two_cycle_forecast():
    """Two cycles whose valid times overlap at different leads.

    00z cycle: leads 0/24/48 -> valid 00z, +24h, +48h
    12z cycle: leads 0/24     -> valid 12z, +36h
    The 12z+D1 forecast (valid +36h) and the 00z+D2 forecast (valid +48h) do not
    collide, but 00z+D1 (valid 05-02 00z) is distinct from 12z+D0 (05-01 12z), so
    each observation time selects exactly one record; the test asserts the label
    follows the record the matcher chose.
    """
    a = _forecast_dataset("2026-05-01 00:00", LEADS_HOURS)
    b = _forecast_dataset("2026-05-01 12:00", (0, 24))
    return xr.concat([a, b], dim="time").sortby("time")


def _points_obs(times, lat=41.0, lon=-73.5):
    """Point observation set on the given times."""
    n = len(times)
    return xr.Dataset(
        {"temperature": (("time", "node"), np.full((n, 1), 280.0))},
        coords={
            "time": pd.DatetimeIndex(times, name="time"),
            "node": [0],
            "lat": ("node", [lat]),
            "lon": ("node", [lon]),
        },
    )


@pytest.fixture(autouse=True)
def _no_esmf(monkeypatch):
    """Pair with a trivial nearest-neighbour stand-in (no regridder dependency)."""

    def fake_pair(source, target, method="nearest", **kwargs):
        # Regridded model values are irrelevant here; keep the time axis intact
        # so the real pairing post-processing runs on genuine structure.
        out = source.drop_vars([v for v in ("lat", "lon") if v in source.coords], errors="ignore")
        return out

    import monet.util.combinetool as combinetool

    monkeypatch.setattr(combinetool, "pair", fake_pair)


def test_lead_labels_follow_matched_record():
    """Each paired sample carries the lead of the model record it matched."""
    model = _two_cycle_forecast()
    obs = _points_obs(model["time"].values)
    paired = pair_data("lead_test", "nearest", model, obs, {"materialize": False})

    assert "lead_hours" in paired.coords, "lead_hours missing from paired data-model.md §1"
    assert "lead_day" in paired.coords, "lead_day missing from paired data-model.md §1"
    assert "forecast_reference_time" in paired.coords

    got_hours = np.asarray(paired["lead_hours"].values, dtype=float)
    expected_hours = np.asarray(model["lead_time"].values / np.timedelta64(1, "h"), dtype=float)
    np.testing.assert_allclose(got_hours, expected_hours)

    # lead_day is the round-half-up whole-day bin of lead_hours.
    assert np.array_equal(np.asarray(paired["lead_day"].values), np.floor(expected_hours / 24 + 0.5).astype(int))

    # The reference time is the cycle the matched record belongs to.
    np.testing.assert_array_equal(
        np.asarray(paired["forecast_reference_time"].values),
        np.asarray(model["forecast_reference_time"].values),
    )


def test_lead_labels_attach_when_obs_and_model_counts_differ():
    """Many observation times map onto few forecast records — labels still attach.

    ``matched_index`` indexes the SOURCE time axis, not the paired sample axis: a
    multi-hour station record legitimately matches a handful of model files. A
    length guard that compared the lead coordinate against the sample count
    dropped the labels on every such run, so `lead_day` was missing downstream
    and lead-time scorecards were refused as degenerate.
    """
    model = _two_cycle_forecast()
    model_times = pd.DatetimeIndex(model["time"].values)
    # Observations on a finer grid than the model, so several distinct
    # observation times match ONE model record: the source axis and the paired
    # sample axis genuinely differ in length.
    obs_times = pd.date_range(model_times.min(), model_times.max(), freq="6h")
    assert obs_times.size > model_times.size

    # `_attach_lead_labels` receives the nearest-neighbour positions into the
    # SOURCE axis; that is exactly the many-observations-to-few-records case.
    nearest = np.abs(model_times.values[:, None] - obs_times.values[None, :]).argmin(axis=0)
    paired = xr.Dataset(
        {"obs": ("time", np.zeros(obs_times.size)), "mod": ("time", np.zeros(obs_times.size))},
        coords={"time": pd.DatetimeIndex(obs_times, name="time")},
    )

    labelled = _attach_lead_labels(paired, model, nearest, "async_counts")

    assert "lead_hours" in labelled.coords, "lead labels were dropped when counts differ"
    assert "lead_day" in labelled.coords
    leads = np.asarray(model["lead_time"].values / np.timedelta64(1, "h"), dtype=float)
    np.testing.assert_allclose(np.asarray(labelled["lead_hours"].values, dtype=float), leads[nearest])


def test_lead_labels_absent_without_forecast_metadata():
    """No forecast metadata -> pairing succeeds, no fabricated labels, provenance set."""
    plain = _forecast_dataset("2026-05-01 00:00", LEADS_HOURS, with_lead_coord=False)
    obs = _points_obs(plain["time"].values)
    paired = pair_data("plain_test", "nearest", plain, obs, {"materialize": False})

    assert "lead_hours" not in paired.coords
    assert "lead_day" not in paired.coords
    assert "lead_labels" in paired.attrs.get("mdt_pairing", ""), paired.attrs.get("mdt_pairing")


def test_lead_labels_from_netcdf_with_step(tmp_path):
    """A NetCDF source using ``time`` + ``step`` gets identical labels (FR-014).

    This is the explicit non-GRIB case: nothing here knows about GRIB. The
    canonicalisation that makes it work is format-agnostic by construction.
    """
    pytest.importorskip("netCDF4")
    from mdt.tasks.data import load_data

    reference = pd.Timestamp("2026-05-01 00:00")
    leads = [0, 24, 48]
    valid = [reference + pd.Timedelta(hours=h) for h in leads]
    lat = np.array([40.0, 42.0])
    lon = np.array([-75.0, -72.0])
    values = np.arange(len(valid) * lat.size * lon.size, dtype=float).reshape(len(valid), lat.size, lon.size)
    ds = xr.Dataset(
        {"temperature": (("time", "lat", "lon"), values)},
        coords={
            "time": pd.DatetimeIndex(valid, name="time"),
            "step": ("time", np.array([np.timedelta64(h, "h") for h in leads])),
            "forecast_reference_time": ("time", np.array([reference.to_datetime64()] * len(valid), dtype="datetime64[ns]")),
            "lat": lat,
            "lon": lon,
        },
    )
    path = tmp_path / "forecast.nc"
    ds.to_netcdf(path)

    loaded = load_data("netcdf_model", "ceres_local", {"files": str(path), "variables": ["temperature"]})
    # The loader canonicalises forecast roles; the exact coordinate names come
    # from that pipeline, so re-write the source with canonical names for pairing.
    obs = _points_obs(ds["time"].values)
    paired = pair_data("netcdf_test", "nearest", loaded, obs, {"materialize": False})
    assert "lead_hours" in paired.coords, "NetCDF source did not receive lead labels (FR-014)"
    np.testing.assert_allclose(
        np.asarray(paired["lead_hours"].values, dtype=float),
        np.asarray(leads, dtype=float),
    )


def test_lead_day_bin_is_round_half_up():
    """The documented day-bin rule is round-half-up (data-model.md §1)."""
    from mdt.tasks.grouped_stats import format_lead_day_label

    assert format_lead_day_label(0) == "D00"
    assert format_lead_day_label(2) == "D02"
    assert format_lead_day_label(10) == "D10"

    from mdt.tasks.pairing import _lead_day_from_hours

    assert _lead_day_from_hours(0) == 0
    assert _lead_day_from_hours(11) == 0
    assert _lead_day_from_hours(12) == 1  # half rounds up
    assert _lead_day_from_hours(36) == 2  # 1.5 -> 2
    assert _lead_day_from_hours(24) == 1


def test_pairing_lead_subset_selects_requested_hours():
    """A pairing-level lead_time subset keeps only the requested forecast leads.

    Gridded reference pairings expand to every observation time for every lead;
    sampling fewer leads bounds that memory without re-preparing the source.
    """
    from mdt.tasks.pairing import _subset_source_leads

    leads = np.array([0, 3, 6, 24, 48], dtype="timedelta64[h]")
    ds = xr.Dataset(
        {"temperature": ("time", np.arange(5, dtype=float))},
        coords={"time": np.arange(5), "lead_time": ("time", leads)},
    )
    out = _subset_source_leads(ds, [0, 24, 48])
    kept = out["lead_time"].values / np.timedelta64(1, "h")
    assert set(kept.tolist()) == {0.0, 24.0, 48.0}
    assert out.sizes["time"] == 3
    # A source without a lead axis passes through unchanged.
    plain = xr.Dataset({"x": ("time", [1.0, 2.0])}, coords={"time": [0, 1]})
    assert _subset_source_leads(plain, [0]) is plain


def test_pairing_obs_time_step_strides_observation_axis():
    """obs_time_step keeps every Nth observation time to bound pairing memory."""
    from mdt.tasks.pairing import _stride_obs_time

    obs = xr.Dataset(
        {"temperature": ("time", np.arange(12, dtype=float))},
        coords={"time": pd.date_range("2026-05-01", periods=12, freq="h")},
    )
    out = _stride_obs_time(obs, 3)
    assert out.sizes["time"] == 4
    np.testing.assert_array_equal(out["temperature"].values, [0.0, 3.0, 6.0, 9.0])
    # A stride of 1 (or larger than the axis) leaves the data unchanged.
    assert _stride_obs_time(obs, 1) is obs


def test_pairing_obs_station_step_strides_station_axis():
    """obs_station_step spatially subsamples the prepared network at pairing."""
    from mdt.tasks.pairing import _stride_obs_station

    ids = [f"S{i:03d}" for i in range(16)]
    obs = xr.Dataset(
        {"temperature": (("time", "node"), np.zeros((3, 16)))},
        coords={"time": [0, 1, 2], "node": np.arange(16), "siteid": ("node", ids)},
    )
    out = _stride_obs_station(obs, 8)
    assert out.sizes["node"] == 2
    assert _stride_obs_station(obs, 1) is obs
    # Explicitly kept sites survive the stride even if not on the stride grid.
    kept = _stride_obs_station(obs, 8, ["S005", "S011"])
    assert set(kept["siteid"].values) >= {"S005", "S011"}
    assert kept.sizes["node"] == 4


def test_model_centric_sampling_keeps_only_valid_time_matches():
    """time_sampling=model collapses obs-centric rows to model valid times."""
    from mdt.tasks.pairing import _select_model_valid_times

    obs_times = pd.date_range("2026-05-01", periods=24, freq="h")
    paired = xr.Dataset(
        {"temperature": (("time", "node"), np.zeros((24, 3)))},
        coords={"time": obs_times, "node": [0, 1, 2]},
    )
    model = xr.Dataset(
        {"temperature": ("time", [1.0, 2.0])},
        coords={"time": pd.to_datetime(["2026-05-01T06:00", "2026-05-01T18:00"])},
    )
    out = _select_model_valid_times(paired, model, "3h")
    assert out.sizes["time"] == 2
    assert list(out["time"].values) == list(model["time"].values)
    # A model valid time with no obs within tolerance is dropped.
    far = xr.Dataset(
        {"temperature": ("time", [1.0])},
        coords={"time": pd.to_datetime(["2026-06-01T00:00"])},
    )
    assert _select_model_valid_times(paired, far, "3h").sizes["time"] == 0
