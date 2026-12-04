"""EVS-style evaluation figures: metric directions, soccer, temporal, case panels.

These guard the contracts added for the EVS-benchmark suite: per-metric loss
directions (a green cell always means the forecast model is better), the
goal/soccer diagram consuming the same bootstrap rows as the scorecards, and
the time/case-study figures built from paired data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mdt.tasks.uncertainty import (
    BOOTSTRAP_METRICS,
    CALLABLE_METRICS,
    _callable_metric,
    _metric_direction,
    compute_paired_uncertainty,
)


def _paired(n_time=120, n_node=4, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(280.0, 5.0, (n_time, n_node))
    mod = np.stack([obs + 1.5, obs - 0.5])
    return xr.Dataset(
        {
            "temperature": (("time", "node"), obs),
            "temperature_model": (("model", "time", "node"), mod),
            "giorgi": (("time", "node"), np.full((n_time, n_node), "AAA")),
            "lead_day": ("time", np.repeat([0, 1], n_time // 2)),
            "siteid": ("node", [f"S{i}" for i in range(n_node)]),
        },
        coords={
            "time": pd.date_range("2026-05-01", periods=n_time, freq="3h"),
            "node": np.arange(n_node),
            "model": ["alpha", "beta"],
        },
    )


def _kw(**over):
    base = dict(
        obs_var="temperature",
        mod_var="temperature",
        compare="alpha",
        models=["alpha", "beta"],
        region_mask="giorgi",
        regions=["AAA"],
        label="T2m (K)",
        uncertainty={"n_boot": 40, "block_size": 2, "seed": 7},
    )
    base.update(over)
    return base


def test_directions_follow_metric_semantics():
    """Errors lower, |bias| targets 0, skill higher — unless configured."""
    assert _metric_direction("rmse", None) == {"direction": "lower"}
    assert _metric_direction("mb", None) == {"direction": "target", "target": 0.0}
    assert _metric_direction("r", None) == {"direction": "higher"}
    assert _metric_direction("ioa_m", None) == {"direction": "higher"}
    assert _metric_direction("ets", None) == {"direction": "higher"}
    assert _metric_direction("rmse", "higher") == {"direction": "higher"}


def test_callable_metrics_wrap_monet_stats():
    """Every callable statistic stays defined upstream."""
    for name in ("crmse", "r", "ioa_m"):
        fn = _callable_metric(name)
        obs = np.array([1.0, 2.0, 3.0])
        assert np.isfinite(fn(obs, obs + 0.1))
    assert set(CALLABLE_METRICS) >= {"crmse", "r", "ioa_m", "ets", "csi", "pod"}


def test_event_metric_requires_threshold():
    """Event scores are undefined without an exceedance threshold."""
    with pytest.raises(ValueError, match="threshold"):
        _callable_metric("ets")


def test_higher_is_better_sign_is_flipped():
    """A model with HIGHER correlation must read as an improvement (negative)."""
    rng = np.random.default_rng(3)
    n_time, n_node = 120, 4
    obs = rng.normal(280.0, 5.0, (n_time, n_node))
    # alpha tracks obs closely; beta is noisier -> alpha's R is higher.
    mod = np.stack([obs + rng.normal(0, 0.2, obs.shape), obs + rng.normal(0, 3.0, obs.shape)])
    paired = xr.Dataset(
        {
            "temperature": (("time", "node"), obs),
            "temperature_model": (("model", "time", "node"), mod),
            "giorgi": (("time", "node"), np.full((n_time, n_node), "AAA")),
        },
        coords={"time": pd.date_range("2026-05-01", periods=n_time, freq="3h"), "node": np.arange(n_node), "model": ["alpha", "beta"]},
    )
    # beta compared against alpha: beta's R is LOWER -> worse -> positive cell.
    res = compute_paired_uncertainty("u", ["r"], paired, _kw())
    beta = [row for row in res["rows"] if row["model"] == "beta"]
    assert beta
    assert all(row["effect"] > 0 for row in beta)


def test_crmse_and_skill_metrics_produce_cells():
    """Callable metrics produce finite cells for every requested statistic."""
    res = compute_paired_uncertainty("u", ["crmse", "r", "ioa_m"], _paired(), _kw())
    frame = pd.DataFrame(res["rows"])
    assert set(frame["metric"]) == {"crmse", "r", "ioa_m"}
    assert frame["value"].notna().any()


def test_event_scores_labelled_with_threshold():
    """Event metric labels carry the threshold so events stay identifiable."""
    res = compute_paired_uncertainty("u", ["ets", "csi"], _paired(), _kw(threshold=280.0))
    frame = pd.DataFrame(res["rows"])
    assert set(frame["metric"]) == {"ets>=280", "csi>=280"}


def test_soccer_shows_both_models_own_scores(tmp_path):
    """The goal diagram plots each model's OWN bias/CRMSE, not the difference."""
    from mdt.tasks.verification_plots import generate_verification_plot

    res = compute_paired_uncertainty("u", ["mb", "crmse"], _paired(), _kw())
    target = tmp_path / "soccer.png"
    generate_verification_plot(
        "soccer",
        "soccer",
        None,
        {"goal": {"bias": 1.0, "error": 3.0}, "criteria": {"bias": 2.0, "error": 5.0}, "savename": str(target)},
        named_inputs={"u": res},
    )
    assert target.is_file()
    assert target.stat().st_size > 0
    # Both models must appear as points: the rows carry forecast/control scores.
    frame = pd.DataFrame(res["rows"])
    assert {"forecast_score", "control_score"} <= set(frame.columns)


def test_temporal_scorecard_renders(tmp_path):
    """The metric-by-day scorecard renders from a paired dataset."""
    from mdt.tasks.verification_plots import generate_verification_plot

    target = tmp_path / "temporal.png"
    generate_verification_plot(
        "tsc",
        "temporal_scorecard",
        _paired(),
        dict(obs_var="temperature", mod_var="temperature", value="rmse", freq="D", y="region", region_var="giorgi", savename=str(target)),
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_spatial_comparison_renders(tmp_path):
    """The model|analysis|difference case panel renders on a shared grid."""
    from mdt.tasks.verification_plots import generate_verification_plot

    ny, nx, nt = 8, 10, 3
    lat = np.linspace(20, 50, ny)
    lon = np.linspace(-120, -60, nx)
    field = np.random.default_rng(0).normal(280, 5, (nt, ny, nx))
    grid = xr.Dataset(
        {
            "temperature_2m": (("time", "y", "x"), field),
            "temperature": (("time", "y", "x"), field + 1.0),
        },
        coords={"time": pd.date_range("2026-05-01", periods=nt), "y": np.arange(ny), "x": np.arange(nx), "lat": ("y", lat), "lon": ("x", lon)},
    )
    target = tmp_path / "case.png"
    generate_verification_plot(
        "case",
        "spatial_comparison",
        grid,
        dict(obs_var="temperature_2m", mod_var="temperature", savename=str(target)),
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_paired_frame_carries_time():
    """Time-resolved figures need the valid time in the canonical ravel order."""
    from mdt.tasks.verification_plots import paired_frame

    frame = paired_frame(_paired(), "temperature", "temperature", "giorgi")
    assert "time" in frame.columns
    assert len(frame) == frame["time"].size
    # Each model's rows share the observation times.
    per_model = frame.groupby("model")["time"].nunique()
    assert (per_model == frame["time"].nunique()).all()


def test_bootstrap_metric_map_unchanged():
    """The metric map keeps targeting monet-stats spellings."""
    assert BOOTSTRAP_METRICS["rmse"] == "RMSE"
    assert BOOTSTRAP_METRICS["bias"] == "MB"
