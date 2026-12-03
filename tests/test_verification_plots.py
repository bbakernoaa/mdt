"""Aggregate verification figures (scorecard, ridgeline, radar, performance, statsmap)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mdt.tasks.verification_plots import (
    VERIFICATION_PLOT_TYPES,
    build_statistics_table,
    contingency_table,
    generate_verification_plot,
    model_delta_table,
    paired_frame,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


def _paired_ds(n_side=40, regions=("AAA", "BBB"), nan_pair=True):
    """Synthetic paired point data with a region label (two halves)."""
    rng = np.random.default_rng(3)
    n = n_side * len(regions)
    obs = rng.normal(280.0, 8.0, n)
    mod = obs + rng.normal(1.0, 2.0, n)
    if nan_pair:
        mod[0] = np.nan
    labels = np.repeat(list(regions), n_side)
    ds = xr.Dataset(
        {"temperature": ("time", obs), "TMP": ("time", mod)},
        coords={"time": pd.date_range("2026-05-01", periods=n, freq="3h")},
    )
    ds["region"] = ("time", labels)
    return ds


def _multi_model_ds(n_side=30, regions=("AAA", "BBB"), models=("gcafs", "gefs")):
    """Two models paired against one observation set (model dimension present)."""
    rng = np.random.default_rng(11)
    n = n_side * len(regions)
    obs = rng.normal(280.0, 8.0, n)
    labels = np.repeat(list(regions), n_side)
    mod = np.stack([obs + rng.normal(offset, 2.0, n) for offset in (-1.0, 1.5)])
    ds = xr.Dataset(
        {"temperature": (("time",), obs), "TMP": (("model", "time"), mod)},
        coords={"time": pd.date_range("2026-05-01", periods=n, freq="3h"), "model": list(models)},
    )
    ds["region"] = ("time", labels)
    return ds


def test_paired_frame_adds_model_column():
    """A model dimension is broadcast into a column so figures can compare models."""
    frame = paired_frame(_multi_model_ds(), "temperature", "TMP", "region")
    assert "model" in frame
    assert set(frame["model"]) == {"gcafs", "gefs"}
    assert len(frame) == 2 * 60


def test_paired_frame_reads_model_side_when_names_collide():
    """Same name for obs and model must resolve to ``<name>_model``, not obs.

    Pairing stores observations under their original name and model values under
    ``<name>_model``. Configs naturally write ``obs_var: temperature`` /
    ``mod_var: temperature``; reading the literal name would flatten the
    observation against itself, making every error zero and every figure report
    perfect skill for every model (zero Taylor RMSD, correlation 1).
    """
    rng = np.random.default_rng(7)
    n = 40
    obs = rng.normal(280.0, 5.0, n)
    mod = np.stack([obs + 2.0, obs - 1.0])
    ds = xr.Dataset(
        {
            "temperature": ("time", obs),
            "temperature_model": (("model", "time"), mod),
        },
        coords={"time": pd.date_range("2026-05-01", periods=n, freq="3h"), "model": ["gcafs", "gefs"]},
    )

    frame = paired_frame(ds, "temperature", "temperature")

    assert set(frame["model"]) == {"gcafs", "gefs"}
    assert np.isfinite(frame["error"]).all()
    # Each model must keep its own bias sign; identical columns mean obs-vs-obs.
    means = frame.groupby("model")["error"].mean()
    assert means["gcafs"] > 0.5
    assert means["gefs"] < -0.5


def test_paired_frame_refuses_self_comparison_without_model_field():
    """With no model-indexed field the figure must fail loudly, not report zeros."""
    ds = xr.Dataset({"temperature": ("time", np.arange(5.0))}, coords={"time": np.arange(5)})
    with pytest.raises(ValueError, match="against itself"):
        paired_frame(ds, "temperature", "temperature")


def test_paired_frame_subsamples_per_model():
    """Per-model subsampling keeps every model represented."""
    frame = paired_frame(_multi_model_ds(), "temperature", "TMP", "region", max_points=20)
    assert set(frame["model"]) == {"gcafs", "gefs"}
    assert len(frame) == 20


def test_build_statistics_table_flattens_model_nesting():
    """{model: {region: {metric: value}}} becomes per-model series rows."""
    named = {
        "stats_temp": {
            "gcafs": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 3.0}},
            "gefs": {"AAA": {"rmse": 1.5}, "BBB": {"rmse": 2.5}},
        }
    }
    table = build_statistics_table(named, {"stats_temp": "T2m"})
    assert set(table["variable"]) == {"T2m [gcafs]", "T2m [gefs]"}
    assert set(table["region"]) == {"AAA", "BBB"}
    assert len(table) == 4


def test_build_statistics_table_flattens_model_without_regions():
    """{model: {metric: value}} is only read as models when told so.

    Two-level nesting is shape-identical to per-region output, so the caller
    must name the models; without them the keys stay regions (the behaviour
    every single-model configuration depends on).
    """
    named = {"stats_temp": {"gcafs": {"rmse": 2.0, "mb": -0.5}, "gefs": {"rmse": 1.5, "mb": 0.1}}}
    table = build_statistics_table(named, {"stats_temp": "T2m"}, models=["gcafs", "gefs"])
    assert set(table["variable"]) == {"T2m [gcafs]", "T2m [gefs]"}
    assert set(table["region"]) == {"global"}
    assert len(table) == 4

    # Default reading (no `models`): the same shape is per-region.
    default_table = build_statistics_table(named, {"stats_temp": "T2m"})
    assert set(default_table["variable"]) == {"T2m"}
    assert set(default_table["region"]) == {"gcafs", "gefs"}


def test_ridgeline_renders_both_models(tmp_path):
    """A multi-model ridgeline carries one ridge per model per region."""
    target = tmp_path / "ridge_multi.png"
    generate_verification_plot("ridge", "ridgeline", _multi_model_ds(), {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"})
    assert target.is_file()


def test_radar_renders_one_chart_with_both_models(tmp_path):
    """Multi-model radar puts every model on a single polar axis."""
    target = tmp_path / "radar_multi.png"
    saved = generate_verification_plot(
        "radar",
        "radar",
        _multi_model_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"},
    )
    assert saved == [str(target)]
    assert target.is_file()


def test_performance_labels_each_model(tmp_path):
    """Multi-model performance diagrams distinguish models in the legend."""
    target = tmp_path / "perf_multi.png"
    generate_verification_plot(
        "perf",
        "performance",
        _multi_model_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "thresholds": [278.0, 285.0]},
    )
    assert target.is_file()


def test_scorecard_renders_per_model_series(tmp_path):
    """A multi-model statistics task yields one scorecard row set per model."""
    target = tmp_path / "sc_multi.png"
    named = {
        "stats_temp": {
            "gcafs": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 3.0}},
            "gefs": {"AAA": {"rmse": 1.5}, "BBB": {"rmse": 2.5}},
        }
    }
    generate_verification_plot("sc", "scorecard", None, {"savename": str(target)}, named_inputs=named)
    assert target.is_file()


def test_paired_frame_adds_error_and_region():
    """The tidy frame carries obs, mod, error and the region label."""
    frame = paired_frame(_paired_ds(), "temperature", "TMP", "region")
    assert list(frame.columns) == ["obs", "mod", "region", "time", "error"]
    assert {"AAA", "BBB"} == set(frame["region"])
    finite = frame.dropna()
    assert np.allclose(finite["error"], finite["mod"] - finite["obs"])


def test_paired_frame_subsamples_deterministically():
    """max_points keeps the draw reproducible across reruns."""
    ds = _paired_ds()
    first = paired_frame(ds, "temperature", "TMP", max_points=10)
    second = paired_frame(ds, "temperature", "TMP", max_points=10)
    assert len(first) == 10
    pd.testing.assert_frame_equal(first, second)


def test_paired_frame_reports_missing_variable():
    """A misspelled variable names the available ones instead of raising KeyError."""
    with pytest.raises(ValueError, match="available"):
        paired_frame(_paired_ds(), "temperature", "nope")


def test_contingency_table_counts_are_exhaustive():
    """Hits + misses + false alarms + correct negatives cover every pair."""
    frame = pd.DataFrame({"obs": [0.0, 2.0, 0.0, 5.0], "mod": [1.0, 3.0, 0.0, 1.0]})
    table = contingency_table(frame, [1.0])
    row = table.iloc[0]
    assert row["hits"] == 2  # obs>=1 and mod>=1 at indices 1 and 3
    assert row["misses"] == 0
    assert row["false_alarms"] == 1  # index 0
    assert row["correct_negatives"] == 1  # index 2
    assert row[["hits", "misses", "false_alarms", "correct_negatives"]].sum() == 4


def test_contingency_table_needs_a_threshold():
    """An event diagram without an event definition is a config error."""
    with pytest.raises(ValueError, match="threshold"):
        contingency_table(pd.DataFrame({"obs": [1.0], "mod": [1.0]}), [])


def test_build_statistics_table_flattens_regions():
    """Nested per-region statistics become one row per region and metric."""
    table = build_statistics_table({"s1": {"AAA": {"rmse": 1.0, "mb": -0.5}, "BBB": {"rmse": 2.0, "mb": 0.1}}})
    assert len(table) == 4
    assert set(table["region"]) == {"AAA", "BBB"}
    assert set(table["metric"]) == {"rmse", "mb"}


def test_build_statistics_table_labels_variables():
    """Explicit labels name the series; they default to the task name."""
    table = build_statistics_table({"stats_temp": {"rmse": 1.0}, "stats_wind": {"rmse": 2.0}}, {"stats_temp": "T"})
    assert set(table["variable"]) == {"T", "stats_wind"}
    assert set(table["region"]) == {"global"}


def test_build_statistics_table_skips_non_finite():
    """NaN and vector statistics are dropped rather than colouring a cell."""
    table = build_statistics_table({"s": {"rmse": np.nan, "mb": 1.0, "field": np.arange(3)}})
    assert set(table["metric"]) == {"mb"}


def test_ridgeline_writes_a_figure(tmp_path):
    """Ridgeline renders from paired data, grouped by region."""
    target = tmp_path / "ridge.png"
    generate_verification_plot(
        "ridge",
        "ridgeline",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP"},
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_radar_writes_one_figure_per_region(tmp_path):
    """Radar honours the {region} placeholder, one chart per region."""
    target = tmp_path / "radar_{region}.png"
    saved = generate_verification_plot(
        "radar",
        "radar",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "regions": ["AAA", "BBB"]},
    )
    assert len(saved) == 2
    assert (tmp_path / "radar_AAA.png").is_file()
    assert (tmp_path / "radar_BBB.png").is_file()


def test_performance_writes_a_figure(tmp_path):
    """Performance diagram plots one point per threshold."""
    target = tmp_path / "perf.png"
    saved = generate_verification_plot(
        "perf",
        "performance",
        _paired_ds(),
        {"savename": str(target), "obs_var": "temperature", "mod_var": "TMP", "thresholds": [278.0, 285.0]},
    )
    assert saved == [str(target)]
    assert target.is_file()
    assert target.stat().st_size > 0


def test_performance_requires_thresholds():
    """Without an event definition the figure cannot be built."""
    with pytest.raises(ValueError, match="thresholds"):
        generate_verification_plot("perf", "performance", _paired_ds(), {"obs_var": "temperature", "mod_var": "TMP"})


def test_scorecard_writes_a_figure(tmp_path):
    """Scorecard renders a region x variable grid from statistics results."""
    target = tmp_path / "scorecard.png"
    named = {
        "stats_temp": {"AAA": {"rmse": 1.0}, "BBB": {"rmse": 3.0}},
        "stats_wind": {"AAA": {"rmse": 2.0}, "BBB": {"rmse": 1.5}},
    }
    generate_verification_plot("sc", "scorecard", None, {"savename": str(target), "value": "rmse"}, named_inputs=named)
    assert target.is_file()
    assert target.stat().st_size > 0


def test_scorecard_defaults_to_region_by_metric_for_one_task(tmp_path):
    """A single statistics task yields a region x metric grid, not one column."""
    target = tmp_path / "scorecard_single.png"
    named = {"stats_temp": {"AAA": {"rmse": 1.0, "mb": -0.5}, "BBB": {"rmse": 3.0, "mb": 0.2}}}
    generate_verification_plot("sc1", "scorecard", None, {"savename": str(target)}, named_inputs=named)
    assert target.is_file()
    assert target.stat().st_size > 0


def test_scorecard_unknown_metric_lists_available():
    """A misspelled metric reports what the run actually produced."""
    with pytest.raises(ValueError, match="available"):
        generate_verification_plot("sc", "scorecard", None, {"value": "nope"}, named_inputs={"s": {"AAA": {"rmse": 1.0}}})


def test_statsmap_routes_fields_to_the_spatial_renderer(tmp_path):
    """A statistics field (per-cell RMSE) is mapped through the spatial path."""
    field = xr.DataArray(
        np.linspace(0, 3, 12).reshape(3, 4),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
        name="rmse",
    )
    target = tmp_path / "statmap.png"
    generate_verification_plot("sm", "statsmap", {"rmse": field}, {"savename": str(target)})
    assert target.is_file()
    assert target.stat().st_size > 0


def test_verification_plot_types_are_registered():
    """The dispatch set and the builders stay in sync (spelling-normalized)."""
    from mdt.tasks.verification_plots import _BUILDERS

    def norm(names):
        return {str(n).lower().replace("_", "").replace("-", "") for n in names}

    assert norm(_BUILDERS) == norm(VERIFICATION_PLOT_TYPES)


def test_statsmap_drops_two_dimensional_coordinate_aliases(tmp_path):
    """Gridded statistics keep several coordinate aliases; the map must render.

    A regridded pairing leaves 1-D ``lat``/``lon`` next to the model's 2-D
    ``latitude``/``longitude`` and the ``x``/``y`` dimension coords, and all of
    them can claim geographic ``units``. The spatial renderer resolves
    coordinates by CF metadata, finds several equally valid candidates and
    refuses to draw ("Could not identify a unique longitude coordinate").
    `statsmap` reaches that renderer too, so MDT names the pair explicitly.
    """
    ny, nx = 6, 8
    lat = np.linspace(10.0, 60.0, ny)
    lon = np.linspace(-100.0, 0.0, nx)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    field = xr.DataArray(
        np.linspace(0, 3, ny * nx).reshape(ny, nx),
        dims=("y", "x"),
        coords={
            "y": np.arange(ny),
            "x": np.arange(nx),
            "lat": ("y", lat),
            "lon": ("x", lon),
            "latitude": (("y", "x"), lat2d),
            "longitude": (("y", "x"), lon2d),
        },
        name="rmse",
    )
    for coordinate, units in (
        ("lat", "degrees_north"),
        ("latitude", "degrees_north"),
        ("lon", "degrees_east"),
        ("longitude", "degrees_east"),
        ("x", "degrees_east"),
        ("y", "degrees_north"),
    ):
        field[coordinate].attrs["units"] = units

    target = tmp_path / "aliased_statmap.png"
    generate_verification_plot("sm_alias", "statsmap", {"rmse": field}, {"savename": str(target)})
    assert target.is_file()
    assert target.stat().st_size > 0


def test_unknown_verification_type_names_the_valid_set():
    """An unknown type lists the supported figures."""
    with pytest.raises(ValueError, match="expected one of"):
        generate_verification_plot("x", "nope", None, {})


def test_concurrent_plot_class_lookup_does_not_deadlock():
    """Worker threads resolving plot classes at once must not deadlock.

    Regression: unguarded dynamic imports of ``monet_plots.plots.*`` from
    several threads raised
    ``_DeadlockError('monet_plots.plots.performance_diagram')`` on the global
    verification run, which also left modules unregistered so later lookups
    failed with "Could not find a plot class".
    """
    import threading

    from mdt.tasks.plotting import _find_plot_class

    results: dict[str, str] = {}
    errors: list[tuple[str, Exception]] = []

    def resolve(plot_type: str) -> None:
        try:
            results[plot_type] = _find_plot_class(plot_type).__name__
        except Exception as exc:
            errors.append((plot_type, exc))

    plot_types = ["taylor", "performance", "scorecard", "ridgeline", "radar", "timeseriesstat", "spatial"]
    threads = [threading.Thread(target=resolve, args=(plot_type,)) for plot_type in plot_types]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert not errors
    assert results["taylor"] == "TaylorDiagramPlot"
    assert results["performance"] == "PerformanceDiagramPlot"
    assert len(results) == len(plot_types)


def test_overlay_pivot_reads_model_side_when_names_collide():
    """Taylor/timeseriesstat pivots must not copy the observation per model.

    ``var1``/``var2`` name the same quantity in every multi-model example. The
    pivot built its model columns from ``data[var2]``, which after pairing is the
    *observation* (paired model values live under ``<name>_model``), so each
    column equalled obs and Taylor diagrams reported zero RMSD and R = 1 for
    every model.
    """
    from mdt.tasks.plotting import _pivot_model_columns

    rng = np.random.default_rng(3)
    n = 30
    obs = rng.normal(280.0, 5.0, n)
    mod = np.stack([obs + 2.0, obs - 1.0])
    ds = xr.Dataset(
        {"temperature": ("time", obs), "temperature_model": (("model", "time"), mod)},
        coords={"time": np.arange(n), "model": ["alpha", "beta"]},
    )

    pivoted, plot_kwargs = _pivot_model_columns(ds, "model", {"var1": "temperature", "var2": "temperature"})

    columns = plot_kwargs["var2"]
    assert len(columns) == 2
    for column in columns:
        # A copy of the observation would give a bias of exactly 0.0.
        bias = float((pivoted[column] - pivoted["temperature"]).mean())
        assert abs(bias) > 0.5, f"{column} equals the observation (bias {bias})"
    assert float((pivoted[columns[0]] - pivoted["temperature"]).mean()) > 0
    assert float((pivoted[columns[1]] - pivoted["temperature"]).mean()) < 0


# ---------------------------------------------------------------------------
# Model-vs-model comparison: the reference model is a CONFIGURATION choice.
# These tests deliberately use arbitrary model names (alpha/beta/gamma) so a
# regression that hardcodes a particular pair (e.g. GCAFS vs GEFS) would fail.
# ---------------------------------------------------------------------------


def _multi_model_stats(models=("alpha", "beta"), regions=("AAA", "BBB"), days=("D00", "D01")):
    """Statistics results shaped {model: {region: {day: {metric: value}}}}."""
    offsets = {name: 1.0 + index for index, name in enumerate(models)}
    results = {}
    for model, offset in offsets.items():
        results[model] = {region: {day: {"rmse": offset + (0.5 if day == "D01" else 0.0), "n": 100.0} for day in days} for region in regions}
    return results


def test_split_models_emits_a_model_column():
    """split_models separates the model tier from the variable label."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    assert "model" in table
    assert set(table["model"]) == {"alpha", "beta"}
    # The variable label stays clean so it can share a row block.
    assert set(table["variable"]) == {"T2m"}


def test_default_folds_model_into_label_for_backward_compatibility():
    """Without split_models the historical label shape is preserved."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"])
    assert set(table["variable"]) == {"T2m [alpha]", "T2m [beta]"}
    assert set(table["model"]) == {"all"}


def test_model_delta_uses_the_configured_reference():
    """Any model can be the reference; the difference is value - reference."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    vs_alpha = model_delta_table(table, "alpha")
    vs_beta = model_delta_table(table, "beta")

    # alpha is the reference in the first call, beta in the second: the
    # surviving model differs, and each delta is against its own reference.
    assert set(vs_alpha["model"]) == {"beta"}
    assert set(vs_beta["model"]) == {"alpha"}
    for _, row in vs_alpha.iterrows():
        assert row["value"] == pytest.approx(row["value"])  # finite
    assert vs_alpha["value"].iloc[0] != vs_beta["value"].iloc[0]


def test_model_delta_is_antisymmetric():
    """A - B equals -(B - A) for the same cell, from one table."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    keys = ["region", "lead_day", "variable", "metric"]
    beta_vs_alpha = model_delta_table(table, "alpha").set_index(keys)["value"]
    alpha_vs_beta = model_delta_table(table, "beta").set_index(keys)["value"]

    # 2 regions x 2 days x 1 metric ("n" is lifted out of the metric set).
    assert len(beta_vs_alpha) == len(alpha_vs_beta) == 4
    for key in beta_vs_alpha.index:
        assert beta_vs_alpha.loc[key] == pytest.approx(-alpha_vs_beta.loc[key])


def test_model_delta_rejects_unknown_reference_and_names_models():
    """A bad reference fails with the available model names."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    with pytest.raises(ValueError, match="alpha"):
        model_delta_table(table, "gamma")


def test_model_delta_requires_split_models():
    """Comparing needs the model column, so the error explains how to get it."""
    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"])
    with pytest.raises(ValueError, match="split_models"):
        model_delta_table(table, "alpha")


def test_model_delta_carries_the_weaker_sample_count():
    """A difference is only as well sampled as its weaker side."""
    results = _multi_model_stats()
    results["alpha"]["AAA"]["D00"]["n"] = 5.0  # sparse reference cell
    table = build_statistics_table({"stats_temp": results}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    delta = model_delta_table(table, "alpha")
    cell = delta[(delta["region"] == "AAA") & (delta["lead_day"] == "D00")]
    assert float(cell["n"].iloc[0]) == 5.0


def test_head_to_head_scorecard_renders(tmp_path):
    """A `compare` configuration produces a difference figure."""
    target = tmp_path / "head_to_head.png"
    named = {"stats_temp": _multi_model_stats(days=("D00", "D01", "D02"))}
    generate_verification_plot(
        "h2h",
        "scorecard",
        None,
        {
            "savename": str(target),
            "labels": {"stats_temp": "T2m (K)"},
            "models": ["alpha", "beta"],
            "compare": "alpha",
        },
        named_inputs=named,
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_head_to_head_defaults_to_hierarchical_layout():
    """Without explicit tiers, a comparison picks row=metric, col=region."""
    from mdt.tasks.verification_plots import _prepare_hierarchical_table

    table = build_statistics_table({"stats_temp": _multi_model_stats()}, {"stats_temp": "T2m"}, models=["alpha", "beta"], split_models=True)
    delta = model_delta_table(table, "alpha")
    # The delta frame is what the hierarchical path consumes; confirm the
    # required tiers exist so the default layout cannot silently break.
    prepared = _prepare_hierarchical_table("h2h", delta, x_col="lead_day", y_col="variable", row_groups=["metric"], col_groups=["region"])
    assert {"metric", "variable", "region", "lead_day", "value"} <= set(prepared.columns)
