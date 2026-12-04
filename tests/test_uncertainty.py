"""Paired bootstrap uncertainty for significance-scored verification.

The bootstrap itself is monet-stats; these tests cover MDT's orchestration:
which cells get computed, how the reference is represented, and the contract the
METviewer renderer consumes.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.statistics import compute_statistics
from mdt.tasks.uncertainty import BOOTSTRAP_METRICS, compute_paired_uncertainty


def _paired(models=("alpha", "beta"), reference_offset=0.0, n_time=200, n_node=4, seed=0):
    """Paired dataset shaped exactly as pairing produces it.

    Observations live under ``temperature``; models under ``temperature_model``
    with a model dimension. Each model gets a distinct systematic error so a
    correct comparison has a non-zero, signed difference.
    """
    rng = np.random.default_rng(seed)
    obs = rng.normal(280.0, 5.0, (n_time, n_node))
    offsets = {name: reference_offset + index * 2.0 for index, name in enumerate(models)}
    mod = np.stack([obs + offsets[name] for name in models])
    return xr.Dataset(
        {
            "temperature": (("time", "node"), obs),
            "temperature_model": (("model", "time", "node"), mod),
            "region": (("time", "node"), np.repeat(["AAA", "BBB"], n_node // 2)[None, :].repeat(n_time, axis=0)),
            "lead_day": ("time", np.repeat([0, 1], n_time // 2)),
        },
        coords={"time": np.arange(n_time), "node": np.arange(n_node), "model": list(models)},
    )


def _kwargs(**overrides):
    base = {
        "obs_var": "temperature",
        "mod_var": "temperature",
        "compare": "alpha",
        "models": ["alpha", "beta"],
        "regions": ["AAA"],
        "region_mask_name": "region",
        "group_by": ["region"],
        "label": "T2m (K)",
        "uncertainty": {"n_boot": 40, "block_size": 2, "seed": 7},
    }
    base.update(overrides)
    return base


def test_difference_has_the_right_sign():
    """The non-reference model is 2 K warmer, so its RMSE must be worse.

    The cell VALUE is the paired difference itself (METviewer DIFF), not the
    model's own score: positive = the forecast model is worse than the reference.
    """
    results = compute_paired_uncertainty("unc", ["rmse"], _paired(), _kwargs())
    beta = [row for row in results["rows"] if row["model"] == "beta"]
    assert beta, "the non-reference model must be reported"
    for row in beta:
        assert row["effect"] > 0, f"beta should be worse than alpha on RMSE, got {row['effect']}"
        assert row["value"] == pytest.approx(row["effect"]), "cell value must BE the difference"
        assert row["lower"] <= row["effect"] <= row["upper"]


def test_one_row_per_pair_not_per_model():
    """METviewer rows are statistic x variable for the PAIR; no baseline rows.

    A reference-model row would print a second score-vs-obs table, which is a
    different figure: the cell must be the model-vs-model difference only.
    """
    results = compute_paired_uncertainty("unc", ["rmse", "mb"], _paired(), _kwargs())
    rows = results["rows"]
    assert all(row["model"] != "alpha" for row in rows), "reference rows must not be emitted"
    keys = [(row["metric"], row["region"], row["lead_day"]) for row in rows]
    assert len(keys) == len(set(keys)), "one cell per (metric, region, lead) for the pair"


def test_bias_compares_magnitudes_not_signed_values():
    """|bias| improvement: a small negative bias beats a large positive one.

    alpha has bias +1.0 K, beta -0.4 K. Signed, beta is 'more negative'; by
    magnitude beta is CLOSER to the observations, so the mb difference must be
    negative (beta better). This is the METviewer bias-improvement question:
    is |GCAFS-obs| smaller than |GEFS-obs|?
    """
    rng = np.random.default_rng(1)
    n_time, n_node = 200, 4
    obs = rng.normal(280.0, 5.0, (n_time, n_node))
    mod = np.stack([obs + 1.0, obs - 0.4])
    paired = xr.Dataset(
        {
            "temperature": (("time", "node"), obs),
            "temperature_model": (("model", "time", "node"), mod),
            "region": (("time", "node"), np.full((n_time, n_node), "AAA")),
        },
        coords={"time": np.arange(n_time), "node": np.arange(n_node), "model": ["alpha", "beta"]},
    )
    results = compute_paired_uncertainty("unc", ["mb"], paired, _kwargs())
    beta = [row for row in results["rows"] if row["model"] == "beta"]
    assert beta
    for row in beta:
        # |-0.4| - |1.0| = -0.6: beta's bias magnitude is smaller.
        assert row["effect"] < 0, f"smaller |bias| must read as improvement, got {row['effect']}"
        assert row["effect"] == pytest.approx(-0.6, abs=0.05)


def test_observations_are_not_scored_against_themselves():
    """Same obs_var/mod_var must read the model side, not the observation.

    Reading the bare name would compare the observation with itself, giving an
    effect of exactly zero for every model — the signature of this bug.
    """
    results = compute_paired_uncertainty("unc", ["rmse"], _paired(), _kwargs())
    effects = [row["effect"] for row in results["rows"] if row["model"] != "alpha"]
    assert effects, "expected at least one comparison cell"
    assert any(abs(value) > 1e-6 for value in effects), "every difference was zero: obs-vs-obs"


def test_reference_missing_is_an_error():
    """A comparison needs a baseline."""
    with pytest.raises(ValueError, match="not present"):
        compute_paired_uncertainty("unc", ["rmse"], _paired(), _kwargs(compare="nope"))


def test_only_one_model_is_an_error():
    """Nothing to compare when only the reference exists."""
    paired = _paired(models=("alpha",))
    with pytest.raises(ValueError, match="nothing to compare"):
        compute_paired_uncertainty("unc", ["rmse"], paired, _kwargs(models=["alpha"]))


def test_unsupported_metric_is_reported():
    """Metrics the bootstrap cannot intervalize are named in the error."""
    with pytest.raises(ValueError, match="not supported"):
        compute_paired_uncertainty("unc", ["fac2"], _paired(), _kwargs())


def test_partial_metric_selection_uses_the_supported_ones():
    """A supported metric alongside an unsupported one still produces results."""
    results = compute_paired_uncertainty("unc", ["rmse", "fac2"], _paired(), _kwargs())
    assert {row["metric"] for row in results["rows"]} == {"rmse"}


def test_lead_day_tier_is_emitted_when_grouped():
    """Grouping by lead_day yields one cell per day."""
    results = compute_paired_uncertainty("unc", ["rmse", "mae"], _paired(), _kwargs(group_by=["region", "lead_day"]))
    days = {row["lead_day"] for row in results["rows"]}
    assert days == {"D00", "D01"}


def test_columns_cover_the_renderer_contract():
    """The reported columns are exactly what a significance scorecard needs."""
    results = compute_paired_uncertainty("unc", ["rmse"], _paired(), _kwargs())
    for required in ("value", "effect", "lower", "upper", "status", "significance_strength", "n"):
        assert required in results["columns"]
    for row in results["rows"]:
        assert row["status"] in {"available", "insufficient data", "error"} or isinstance(row["status"], str)


def test_statistics_dispatch_recognizes_uncertainty():
    """`compare`/`uncertainty` route to the bootstrap path, not the metric table."""
    outputs = compute_statistics("unc_dispatch", ["rmse"], _paired(), _kwargs())
    assert isinstance(outputs, dict)
    assert "rows" in outputs
    assert outputs["reference"] == "alpha"


def test_bootstrap_metric_map_is_lower_is_better():
    """The map covers the scores MDT reports and targets monet-stats spellings."""
    assert BOOTSTRAP_METRICS["rmse"] == "RMSE"
    assert BOOTSTRAP_METRICS["bias"] == "MB"
    assert set(BOOTSTRAP_METRICS) >= {"rmse", "mae", "mb", "mse"}


def test_metviewer_accepts_single_input_result(tmp_path):
    """A lone `input: unc_temp` hands over the raw result, not a task mapping.

    The builder must wrap it so the frame builder sees one task; otherwise the
    figure reports "no uncertainty cells" even though the bootstrap succeeded.
    """
    from mdt.tasks.verification_plots import generate_verification_plot

    results = compute_paired_uncertainty("unc", ["rmse", "mb"], _paired(), _kwargs())
    target = tmp_path / "single.png"
    generate_verification_plot(
        "single",
        "metviewer",
        results,
        {"x": "region", "y": "variable", "savename": str(target)},
    )
    assert target.is_file()
    assert target.stat().st_size > 0


def test_metviewer_accepts_named_multi_input(tmp_path):
    """The list-input form ({task: result}) still renders."""
    from mdt.tasks.verification_plots import generate_verification_plot

    results = compute_paired_uncertainty("unc", ["rmse"], _paired(), _kwargs())
    target = tmp_path / "multi.png"
    generate_verification_plot(
        "multi",
        "metviewer",
        None,
        {"x": "region", "y": "variable", "savename": str(target)},
        named_inputs={"unc": results},
    )
    assert target.is_file()
    assert target.stat().st_size > 0
