"""Hierarchical lead scorecard (feature 003 US3, contracts/hierarchical-scorecard.md).

Columns are grouped region ▸ forecast day; rows statistic ▸ variable. The
rendering primitives live in monet-plots (``row_groups``/``col_groups``); MDT
supplies a long-format table and the hierarchy names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from mdt.tasks.verification_plots import build_statistics_table, generate_verification_plot  # noqa: E402


def _region_day_results(low_n_day="D05"):
    """Statistics-shaped results: {region: {day: {metric: value}}}.

    Two regions x three days; Day 5 rests on very few samples so the low-sample
    marker can be exercised.
    """
    out = {}
    for region, base in (("WNA", 2.0), ("MED", 3.0)):
        per_day = {}
        for index, day in enumerate(("D00", "D02", low_n_day)):
            n = 4000 if day != low_n_day else 3
            per_day[day] = {
                "rmse": base + index,
                "mb": base / 2 + index,
                "n": n,
            }
        out[region] = per_day
    return out


def test_build_statistics_table_adds_lead_day_and_n():
    """The long table carries one row per (region, day, metric) with n."""
    named = {"temp_stats": _region_day_results()}
    table = build_statistics_table(named, {"temp_stats": "T2m (K)"})
    assert set(table.columns) >= {"region", "lead_day", "variable", "metric", "value", "n"}
    assert set(table["lead_day"]) == {"D00", "D02", "D05"}
    assert set(table["region"]) == {"WNA", "MED"}
    # n rides along as its own column rather than being emitted as a metric row.
    assert "n" not in set(table["metric"])
    row = table[(table["region"] == "WNA") & (table["lead_day"] == "D05") & (table["metric"] == "rmse")].iloc[0]
    assert int(row["n"]) == 3
    assert row["value"] == pytest.approx(4.0)


def test_build_statistics_table_defaults_lead_day_for_flat_results():
    """Results without a day tier get lead_day='all' (no hierarchy invented)."""
    named = {"plain_stats": {"WNA": {"rmse": 1.0}, "MED": {"rmse": 2.0}}}
    table = build_statistics_table(named, {"plain_stats": "T2m (K)"})
    assert set(table["lead_day"]) == {"all"}


def test_hierarchical_scorecard_renders(tmp_path):
    """A two-tier column hierarchy (region ▸ day) and row hierarchy renders."""
    target = tmp_path / "lead_scorecard.png"
    named = {
        "temp_stats": _region_day_results(),
        "wind_stats": _region_day_results(),
    }
    labels = {"temp_stats": "T2m (K)", "wind_stats": "WSPD (m/s)"}
    generate_verification_plot(
        "lead_scorecard",
        "scorecard",
        None,
        {
            "savename": str(target),
            "row_groups": ["metric"],
            "y": "variable",
            "col_groups": ["region"],
            "x": "lead_day",
            "labels": labels,
        },
        named_inputs=named,
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_day_columns_ordered_numerically(tmp_path):
    """Day columns sort D02 < D10, not lexically (D10 < D2)."""
    results = {
        "WNA": {
            "D02": {"rmse": 2.0, "n": 100},
            "D10": {"rmse": 5.0, "n": 100},
            "D01": {"rmse": 1.0, "n": 100},
        }
    }
    table = build_statistics_table({"stats": results}, {"stats": "T2m (K)"})
    ordered = list(dict.fromkeys(table["lead_day"]))
    assert ordered == sorted(ordered), f"day ordering not stable/numeric: {ordered}"

    target = tmp_path / "ordered.png"
    generate_verification_plot(
        "ordered",
        "scorecard",
        None,
        {"savename": str(target), "row_groups": ["metric"], "y": "variable", "x": "lead_day"},
        named_inputs={"stats": results},
    )
    assert target.is_file()


def test_degenerate_single_day_axis_is_rejected(tmp_path):
    """A lead axis with one distinct day is a diagnostic, not a figure (FR-012)."""
    single = {"WNA": {"D00": {"rmse": 2.0, "n": 500}}, "MED": {"D00": {"rmse": 3.0, "n": 500}}}
    target = tmp_path / "degenerate.png"
    with pytest.raises(ValueError, match="single forecast day|degenerate"):
        generate_verification_plot(
            "degenerate",
            "scorecard",
            None,
            {"savename": str(target), "x": "lead_day", "col_groups": ["region"]},
            named_inputs={"stats": single},
        )
    assert not target.exists()


def test_low_sample_cells_are_flagged(tmp_path):
    """Cells below min_n get a low-sample marker while others do not."""
    from mdt.tasks.verification_plots import scorecard_low_sample_mask

    named = {"temp_stats": _region_day_results()}
    table = build_statistics_table(named, {"temp_stats": "T2m (K)"})
    mask = scorecard_low_sample_mask(table, min_n=100)
    assert mask[table["lead_day"] == "D05"].all(), "D05 rests on 3 samples and must be flagged"
    assert not mask[table["lead_day"] == "D00"].any(), "D00 rests on 4000 samples and must not be flagged"


def test_row_block_scaling_keeps_units_comparable():
    """Mixed-unit rows are scaled per (metric, variable) block, values preserved."""
    from mdt.tasks.verification_plots import scale_rows_for_display

    frame = pd.DataFrame(
        {
            "region": ["WNA", "MED", "WNA", "MED"],
            "lead_day": ["D00", "D00", "D00", "D00"],
            "variable": ["T2m (K)", "T2m (K)", "Psta (Pa)", "Psta (Pa)"],
            "metric": ["rmse"] * 4,
            "value": [2.0, 4.0, 100000.0, 100200.0],
        }
    )
    scaled, raw = scale_rows_for_display(frame, group_cols=["metric", "variable"])
    # Each block spans [0, 1] independently, so neither is flattened by the other.
    t_block = scaled[frame["variable"] == "T2m (K)"]
    p_block = scaled[frame["variable"] == "Psta (Pa)"]
    assert (t_block.min(), t_block.max()) == (0.0, 1.0)
    assert (p_block.min(), p_block.max()) == (0.0, 1.0)
    # Original values remain available for annotation.
    assert list(raw) == [2.0, 4.0, 100000.0, 100200.0]


def test_single_tier_scorecard_still_works(tmp_path):
    """Existing single-tier scorecards are unchanged (SC-005)."""
    target = tmp_path / "flat.png"
    named = {"temp_stats": {"WNA": {"rmse": 2.0}, "MED": {"rmse": 3.0}}}
    generate_verification_plot("flat", "scorecard", None, {"savename": str(target), "value": "rmse"}, named_inputs=named)
    assert target.is_file()