"""Multi-key grouped statistics (feature 003 US2, contracts/multikey-grouping.md).

Region x forecast-day scorecards need per-cell metrics for every combination in
one pass. Per-combination passes would multiply work by the group count
(FR-005/SC-004), so the keys are joined into one composite label and reduced by
a single flox-accelerated groupby.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.grouped_stats import COMPOSITE_SEPARATOR, build_composite_label, split_composite_label
from mdt.tasks.statistics import compute_statistics

REGIONS = ("WNA", "MED")
DAYS = (0, 2, 5)
DAY_LABELS = ("D00", "D02", "D05")  # data-model.md §2 zero-padded labels


def _region_day_ds():
    """Paired data with known per-(region, day) errors and n=0 for one cell.

    Layout: ``node`` indexes stations, each tagged with a region label; ``time``
    indexes samples, each tagged with a forecast day. The (WNA, D05)
    combination has no valid model values so the zero-pair path is exercised.
    """
    region_of_node = ["WNA", "WNA", "WNA", "MED", "MED", "MED"]
    day_of_time = [0, 0, 2, 2, 5, 5]
    nt, nn = len(day_of_time), len(region_of_node)

    # Bias per (region, day): WNA=+1/+2/NaN, MED=+3/+4/+5
    bias = {
        ("WNA", 0): 1.0,
        ("WNA", 2): 2.0,
        ("MED", 0): 3.0,
        ("MED", 2): 4.0,
        ("MED", 5): 5.0,
    }
    obs = np.full((nt, nn), 280.0)
    mod = np.full((nt, nn), np.nan)
    for ti, day in enumerate(day_of_time):
        for ni, region in enumerate(region_of_node):
            if (region, day) in bias:
                mod[ti, ni] = obs[ti, ni] + bias[(region, day)]

    ds = xr.Dataset(
        {"obs": (("time", "node"), obs), "mod": (("time", "node"), mod)},
        coords={"time": np.arange(nt), "node": np.arange(nn)},
    )
    ds["region"] = ("node", np.array(region_of_node))
    ds["lead_day"] = ("time", np.array(day_of_time, dtype=int))
    return ds


def test_composite_label_round_trip():
    """A composite label splits back into exactly its parts."""
    region = xr.DataArray(["WNA", "MED"], dims=("x",), name="region")
    day = xr.DataArray([0, 5], dims=("x",), name="lead_day")
    label = build_composite_label(region, day)
    assert label.dims == ("x",)
    assert split_composite_label(label.values[0]) == ["WNA", "0"]
    assert len(split_composite_label(label.values[1])) == 2


def test_composite_label_separator_cannot_collide():
    """The separator is a control character so region/day names cannot contain it."""
    assert COMPOSITE_SEPARATOR == "\x1f"
    region = xr.DataArray(["AAA\x1fBBB"], dims=("x",))  # pathological name
    day = xr.DataArray([1], dims=("x",))
    parts = split_composite_label(build_composite_label(region, day).values[0])
    # Splitting is ambiguous only if a caller smuggles the separator into a name;
    # the day part is still the last element, which is what the splitter relies on.
    assert parts[-1] == "1"


def test_multikey_cells_equal_direct_subsets():
    """Every (region, day) cell equals the metric computed on that subset alone."""
    ds = _region_day_ds()
    results = compute_statistics(
        "region_day",
        ["mb", "rmse", "n"],
        ds,
        {"obs_var": "obs", "mod_var": "mod", "group_by": ["region", "lead_day"]},
    )

    for region in REGIONS:
        for day in DAYS:
            subset = ds.where((ds["region"] == region) & (ds["lead_day"] == day), drop=True)
            valid = subset["obs"].notnull() & subset["mod"].notnull()
            n_expected = int(valid.sum())
            cell = results[region][f"D{day:02d}"]
            assert int(cell["n"]) == n_expected, f"{region}/D{day:02d} n"
            if n_expected == 0:
                # Zero-pair cell: metrics are NaN, never zero-filled (data-model §2).
                assert np.isnan(float(cell["mb"]))
                continue
            obs = subset["obs"].where(valid)
            mod = subset["mod"].where(valid)
            assert float(cell["mb"]) == pytest.approx(float((mod - obs).mean()), rel=1e-12), f"{region}/D{day:02d} mb"
            expected_rmse = float(np.sqrt(((mod - obs) ** 2).mean()))
            assert float(cell["rmse"]) == pytest.approx(expected_rmse, rel=1e-12), f"{region}/D{day:02d} rmse"


def test_multikey_reports_zero_pair_cells():
    """A combination with no valid pairs is present with n=0, not omitted."""
    results = compute_statistics(
        "region_day",
        ["mb", "n"],
        _region_day_ds(),
        {"obs_var": "obs", "mod_var": "mod", "group_by": ["region", "lead_day"]},
    )
    # Every combination is reported, even one with no valid pairs.
    assert "D05" in results["WNA"], "the WNA/D05 cell must appear even though all pairs are missing"
    assert int(results["WNA"]["D05"]["n"]) == 0
    assert np.isnan(float(results["WNA"]["D05"]["mb"]))
    # A populated cell reports its true count (3 stations x 2 times).
    assert int(results["MED"]["D05"]["n"]) == 6
    assert {"D00", "D02", "D05"} <= set(results["WNA"])


def test_multikey_single_key_output_unchanged():
    """Single-key grouping keeps its existing flat output shape (FR-006)."""
    ds = _region_day_ds()
    single = compute_statistics("single", ["mb"], ds, {"obs_var": "obs", "mod_var": "mod", "group_by": "region"})
    assert set(single) == {"region=MED", "region=WNA"}
    assert "mb" in single["region=WNA"]


def test_multikey_missing_lead_labels_names_the_contract():
    """Requesting a lead grouping without labels fails, naming the contract."""
    ds = _region_day_ds().drop_vars("lead_day")
    with pytest.raises(ValueError, match="lead_day"):
        compute_statistics("no_leads", ["mb"], ds, {"obs_var": "obs", "mod_var": "mod", "group_by": ["region", "lead_day"]})


def test_multikey_unknown_key_lists_available():
    """An unknown grouping key reports the available dims/coords."""
    with pytest.raises(ValueError, match="Available dims/coords"):
        compute_statistics("bad", ["mb"], _region_day_ds(), {"obs_var": "obs", "mod_var": "mod", "group_by": ["region", "nope"]})


def test_multikey_table_has_one_column_per_cell(tmp_path):
    """The combined table carries a column per (region, day) combination."""
    savename = str(tmp_path / "region_day.md")
    compute_statistics(
        "region_day",
        ["mb"],
        _region_day_ds(),
        {"obs_var": "obs", "mod_var": "mod", "group_by": ["region", "lead_day"], "savename": savename},
    )
    text = (tmp_path / "region_day.md").read_text()
    assert "WNA" in text
    assert "MED" in text
    assert "D00" in text
    assert "D05" in text


# ---------------------------------------------------------------------------
# Role resolution: multi-model pairing renames the model side to <name>_model,
# so naming the same quantity for both roles must not compare obs with itself.
# ---------------------------------------------------------------------------


def _multi_model_pair_ds():
    """Two models vs one observation set, shaped like monet's paired output."""
    obs = np.array([280.0, 282.0, 284.0, 286.0])
    mod = np.stack([obs + 0.5, obs + 2.0])
    return xr.Dataset(
        {
            "temperature": ("time", obs),
            "temperature_model": (("model", "time"), mod),
            "region": ("time", ["WNA"] * 4),
        },
        coords={"time": [0, 1, 2, 3], "model": ["alpha", "beta"]},
    )


def test_mod_var_resolves_to_model_field_not_observations():
    """obs_var and mod_var naming the same quantity must not score obs vs obs.

    Regression: ``obs_var: temperature`` / ``mod_var: temperature`` with a
    multi-model paired dataset silently used the observation field for both
    roles, producing zero error, and a head-to-head scorecard showed every
    difference as 0.0.
    """
    from mdt.tasks.statistics import _resolve_role_variables

    data = _multi_model_pair_ds()
    resolved = _resolve_role_variables({"obs_var": "temperature", "mod_var": "temperature"}, data, "model")
    assert resolved["obs_var"] == "temperature"
    assert resolved["mod_var"] == "temperature_model"


def test_mod_var_resolution_leaves_single_model_data_alone():
    """Without a model field the requested names are preserved verbatim."""
    from mdt.tasks.statistics import _resolve_role_variables

    data = xr.Dataset({"obs": ("time", [1.0, 2.0]), "mod": ("time", [1.0, 3.0])})
    resolved = _resolve_role_variables({"obs_var": "obs", "mod_var": "mod"}, data, "model")
    assert resolved == {"obs_var": "obs", "mod_var": "mod"}


def test_multi_model_statistics_are_model_specific():
    """Both models get distinct statistics, proving the roles resolved."""
    from mdt.tasks.statistics import compute_statistics

    results = compute_statistics("temp", ["mb"], _multi_model_pair_ds(), {"obs_var": "temperature", "mod_var": "temperature"})
    assert set(results) == {"alpha", "beta"}
    alpha_mb = float(results["alpha"]["mb"])
    beta_mb = float(results["beta"]["mb"])
    # alpha has a +0.5 constant offset, beta +2.0: no zero-error aliasing.
    assert alpha_mb == pytest.approx(0.5)
    assert beta_mb == pytest.approx(2.0)
    assert alpha_mb != beta_mb
