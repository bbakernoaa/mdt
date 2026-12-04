"""Paired bootstrap uncertainty for model-vs-model scorecards (METviewer DIFF).

A METviewer scorecard cell is the **difference between two models' scores** for
one statistic — not either model's score against observations. Per the METviewer
user guide (``<stat>DIFF</stat>``), each row is a statistic x variable for the
model *pair*, each column a region/lead, and the cell colour/symbol says whether
model 1 is significantly better or worse than model 2.

This module therefore emits, per (variable, metric, forecast-model, region,
lead) cell:

* ``value`` / ``effect``     the direction-adjusted paired difference
                             (``loss_difference``): **negative = the forecast
                             model is better** than the reference, whatever the
                             metric's natural direction,
* ``lower`` / ``upper``      bootstrap confidence bounds on that difference,
* ``status``                 whether the interval could be estimated,
* ``significance_strength``  bootstrap directional support (0-1),
* ``forecast_score`` / ``control_score``
                             the two underlying scores, kept as numeric context.

Bias (``mb``) compares **bias magnitudes**: |forecast-obs| vs |reference-obs|,
implemented as the bootstrap's ``direction="target", target=0`` mode, so a
model with a smaller absolute bias reads as an improvement regardless of sign.

The statistics live upstream: :func:`monet_stats.paired_block_bootstrap` performs
the resampling. This module only orchestrates it over MDT's region / lead-day
tiers and shapes the result for the renderer, keeping the separation of concerns
(monet-stats computes, monet-plots renders, MDT orchestrates).

Resampling unit
---------------
Paired verification samples are strongly autocorrelated in time, so the
bootstrap resamples *blocks* of consecutive samples rather than individual
points. Samples are stacked time-major (``time`` outer, station inner) before
resampling, which keeps a block's members temporally adjacent for a given
station.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

#: Metrics monet-stats' paired bootstrap understands natively, keyed by MDT
#: spelling. These run the fast rolling-sum code path.
BOOTSTRAP_METRICS = {
    "rmse": "RMSE",
    "mse": "MSE",
    "mae": "MAE",
    "mb": "MB",
    "bias": "MB",
}

#: Metrics whose *improvement* is a reduction in magnitude rather than in the
#: signed value: a bias of -0.2 K beats +1.0 K. These run the bootstrap in
#: target mode (target 0), i.e. they compare |score - 0| between the models.
_MAGNITUDE_METRICS = {"mb", "bias"}

#: Higher-is-better skill metrics. The bootstrap's ``direction="higher"`` flips
#: the loss sign so a NEGATIVE cell still means the forecast model is better.
_HIGHER_IS_BETTER = {"r", "corr", "ioa", "ioa_m", "ets", "csi", "pod", "hss", "sr", "f1"}


def _callable_metric(metric: str, threshold: Optional[float] = None) -> Any:
    """Wrap a monet-stats metric as a two-vector callable for the bootstrap.

    The paired bootstrap accepts any ``metric(obs, model) -> float`` callable
    (its generic resampling path). This keeps every statistic defined upstream
    in monet-stats — MDT only selects and parameterizes it.

    Thresholded event scores (ETS/CSI/...) binarize both sides at ``threshold``
    via monet-stats' own minval convention, so the contingency table counted
    inside each resample is the upstream definition.
    """
    import monet_stats

    name = {"r": "pearsonr", "corr": "pearsonr", "ioa": "IOA_m", "ioa_m": "IOA_m"}.get(metric, metric.upper())
    func = getattr(monet_stats, name, None)
    if func is None:
        raise ValueError(f"Uncertainty metric '{metric}' has no monet-stats function '{name}'.")
    if metric in {"ets", "csi", "pod", "hss", "sr", "f1"}:
        if threshold is None:
            raise ValueError(f"Uncertainty metric '{metric}' is a thresholded event score; set `threshold:` on the task.")

        def event_score(obs: np.ndarray, mod: np.ndarray) -> float:
            return float(func(obs, mod, minval=float(threshold)))

        event_score.__name__ = f"{name}_ge_{threshold:g}"
        return event_score

    def score(obs: np.ndarray, mod: np.ndarray) -> float:
        return float(func(obs, mod))

    score.__name__ = name
    return score


#: Every metric the uncertainty path can bootstrap: native + callable-based.
CALLABLE_METRICS = ("crmse", "r", "corr", "ioa", "ioa_m", "ets", "csi", "pod", "hss")


def _metric_direction(metric: str, configured: Optional[str]) -> Dict[str, Any]:
    """Per-metric loss direction for the paired bootstrap.

    An explicit ``uncertainty.direction`` wins for every metric; otherwise the
    metric's own semantics decide: magnitudes target 0, skill scores are
    higher-is-better, errors lower-is-better.
    """
    if configured:
        return {"direction": configured}
    if metric in _MAGNITUDE_METRICS:
        return {"direction": "target", "target": 0.0}
    if metric in _HIGHER_IS_BETTER:
        return {"direction": "higher"}
    return {"direction": "lower"}


def _coerce_uncertainty_options(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the ``uncertainty`` block into monet-stats keyword arguments."""
    raw = kwargs.get("uncertainty") or {}
    if not isinstance(raw, dict):
        raise ValueError("statistics.uncertainty must be a mapping (n_boot, block_size, confidence_level, direction).")
    options: Dict[str, Any] = {
        "n_boot": int(raw.get("n_boot", 200)),
        "block_size": int(raw.get("block_size", 1)),
        "confidence_level": float(raw.get("confidence_level", 0.95)),
        "seed": raw.get("seed"),
        "min_pairs": int(raw.get("min_pairs", 2)),
        # Lower-is-better metrics (RMSE/MAE/MB magnitude) are the default.
        "direction": str(raw.get("direction", "lower")),
    }
    if options["seed"] is not None:
        options["seed"] = int(options["seed"])
    return options


def _stack_samples(field: xr.DataArray, keep: tuple[str, ...] = ()) -> xr.DataArray:
    """Flatten the sample dimensions into one time-major ``sample`` axis.

    Delegates to monet-stats: the time-major ordering exists so a resampled
    block stays temporally adjacent, which is a property of the bootstrap rather
    than of this workflow.
    """
    from monet_stats import stack_for_block_bootstrap

    stacked: xr.DataArray = stack_for_block_bootstrap(field, keep)
    return stacked


def compute_paired_uncertainty(
    name: str,
    metrics: List[str],
    input_data: Any,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Paired bootstrap of model-vs-reference differences per region/lead tier.

    Parameters
    ----------
    name
        Statistics task name (used in log messages and errors).
    metrics
        MDT metric names; only those the paired bootstrap supports are used
        (``rmse``, ``mae``, ``mb``, ``mse``).
    input_data
        Paired dataset carrying observations under ``obs_var`` and every model
        under ``mod_var`` with a model dimension.
    kwargs
        Task options: ``obs_var``, ``mod_var``, ``models``, ``compare``,
        ``uncertainty``, optional ``regions``/``region_mask_name`` and
        ``group_by`` (``region`` and/or ``lead_day``).

    Returns
    -------
    dict
        ``{"rows": [...], "columns": [...]}`` where each row is one
        (variable, metric, model, region, lead_day) cell with the score and its
        paired-difference interval. Long form because the renderer needs all
        five quantities side by side.

    Raises
    ------
    ValueError
        If no comparison pair or no supported metric is configured.
    """
    if not isinstance(input_data, xr.Dataset):
        raise ValueError(f"Uncertainty task '{name}' requires an xarray Dataset of paired data.")

    options = _coerce_uncertainty_options(kwargs)
    compare = kwargs.get("compare")
    if not compare:
        raise ValueError(f"Uncertainty task '{name}' needs `compare` (the reference model); a paired difference has no meaning without one.")

    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    model_dim = kwargs.get("model_dim") or input_data.attrs.get("mdt_model_dim", "model")
    if model_dim not in input_data.dims:
        raise ValueError(f"Uncertainty task '{name}' requires a '{model_dim}' dimension on the paired data.")

    available_models = [str(m) for m in input_data[model_dim].values.tolist()]
    reference = str(compare)
    if reference not in available_models:
        raise ValueError(f"Uncertainty task '{name}': reference model '{reference}' not present; available: {available_models}")
    configured = kwargs.get("models")
    models = [str(m) for m in (configured or available_models) if str(m) != reference]
    if not models:
        raise ValueError(f"Uncertainty task '{name}': nothing to compare against '{reference}'.")

    wanted = [str(metric).lower() for metric in metrics]
    threshold = kwargs.get("threshold")
    supported: List[tuple[str, Any]] = []
    skipped: List[str] = []
    for metric in wanted:
        if metric in BOOTSTRAP_METRICS:
            supported.append((metric, BOOTSTRAP_METRICS[metric]))
        elif metric in CALLABLE_METRICS:
            # Wraps the monet-stats function; every statistic stays upstream.
            supported.append((metric, _callable_metric(metric, threshold)))
        else:
            skipped.append(metric)
    if not supported:
        raise ValueError(
            f"Uncertainty task '{name}': metrics {wanted} are not supported by the paired bootstrap; "
            f"choose from {sorted(set(BOOTSTRAP_METRICS) | set(CALLABLE_METRICS))}."
        )
    if skipped:
        logger.info("Uncertainty task '%s': skipping non-bootstrappable metric(s) %s.", name, skipped)
    # The event label keeps thresholded scores distinguishable on a scorecard:
    # two ETS rows at different thresholds are different statistics.
    variable = str(kwargs.get("label") or obs_var)
    grouping = kwargs.get("group_by") or []
    grouping = [grouping] if isinstance(grouping, str) else list(grouping)
    region_var = kwargs.get("region_mask_name") or ("region" if "region" in input_data else None)
    regions = kwargs.get("regions")
    if isinstance(regions, str):
        regions = [regions]
    if region_var is None or regions is None:
        regions = [None]

    subsample = _subsample_options(kwargs)
    # One label policy for every figure: the scorecard path renders forecast days
    # as D00/D01, so uncertainty cells must use the same spelling or a figure
    # that mixes both would show two different names for one lead.
    from mdt.tasks.grouped_stats import format_lead_day_label

    # Build compact cell jobs, then run the bootstraps concurrently.
    #
    # Payload discipline: a job carries ONLY the three stacked sample arrays
    # (obs / forecast / control, float32) — never the region's xr.Dataset.
    # ``client.map`` routes arguments THROUGH THE SCHEDULER; shipping full
    # datasets (~20 variables + coords per cell, hundreds of cells) stalled the
    # scheduler's event loop for ~51 s, worker_client connections timed out and
    # the sub-futures were cancelled (FutureCancelledError). The compact arrays
    # are ~10x smaller and drop everything the bootstrap never reads.
    jobs: List[Dict[str, Any]] = []
    for region in regions:
        subset = input_data if region is None else _filter_region(input_data, str(region_var), str(region))
        if subset is None or subset.sizes.get("time", 0) == 0:
            logger.warning("Uncertainty task '%s': region '%s' has no data, skipping.", name, region)
            continue
        days = _lead_days(subset) if "lead_day" in grouping else [None]
        for day in days:
            cell = subset if day is None else _select_lead_day(subset, day)
            if cell.sizes.get("time", 0) == 0:
                continue
            for model in models:
                # The arrays depend on the model pair, not the metric: extract
                # once and reuse across metrics.
                arrays = _cell_sample_arrays(
                    cell,
                    obs_var=obs_var,
                    mod_var=mod_var,
                    model_dim=model_dim,
                    model=model,
                    reference=reference,
                    subsample=subsample,
                )
                if arrays is None:
                    continue
                for metric, stats_metric in supported:
                    # Direction follows the metric's semantics unless the config
                    # explicitly chose one: |bias| targets 0, skill scores are
                    # higher-is-better, errors lower-is-better. The loss sign is
                    # adjusted so NEGATIVE always means the forecast model wins.
                    metric_options = dict(options)
                    metric_options.update(_metric_direction(metric, (kwargs.get("uncertainty") or {}).get("direction")))
                    jobs.append(
                        {
                            "arrays": arrays,
                            "metric": metric
                            if threshold is None or metric not in {"ets", "csi", "pod", "hss", "sr", "f1"}
                            else f"{metric}>={threshold:g}",
                            "stats_metric": stats_metric,
                            "metric_options": metric_options,
                            "model": model,
                            "region": region if region is not None else "ALL",
                            "lead_day": format_lead_day_label(day) if day is not None else "all",
                        }
                    )

    def _run(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        computed = _bootstrap_cell(
            arrays=job["arrays"],
            metric=job["stats_metric"],
            options=job["metric_options"],
            model=job["model"],
            reference=reference,
        )
        if computed is None:
            return None
        return {
            "variable": variable,
            "metric": job["metric"],
            "model": job["model"],
            "reference": reference,
            "region": job["region"],
            "lead_day": job["lead_day"],
            **computed,
        }

    rows = _run_jobs(name, jobs, _run, kwargs)

    if not rows:
        raise ValueError(
            f"Uncertainty task '{name}': no cell produced a finite interval. "
            "Check that the paired data actually contains both models and overlapping samples."
        )
    logger.info("Uncertainty task '%s': %d difference cell(s) across %d model pair(s).", name, len(rows), len(models))
    return {
        "rows": rows,
        "columns": [
            "variable",
            "metric",
            "model",
            "reference",
            "region",
            "lead_day",
            "value",
            "effect",
            "lower",
            "upper",
            "status",
            "significance_strength",
            "n",
            "forecast_score",
            "control_score",
        ],
        "reference": reference,
        "confidence_level": options["confidence_level"],
    }


def _run_jobs(name: str, jobs: List[Dict[str, Any]], run: Any, kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Execute bootstrap cells, fanning out across the Dask cluster when possible.

    Scaling model
    -------------
    One statistics task is ONE Dask future, so Dask's task-level parallelism
    alone cannot split its ~170 cells. Two mechanisms, in order of preference:

    1. **Cluster fan-out** via ``distributed.worker_client``: each cell becomes
       its own Dask task on ANY worker in the allocation. This is the sanctioned
       way to submit work from inside a task (it secedes the parent's thread
       slot, so no deadlock). Only the small per-cell slices travel — never a
       ``.compute()`` of the upstream graph, which duplicates the full dataset
       per worker and has OOM-killed the scheduler before.
    2. **Thread pool** fallback (local runs, tests, or ``distribute: false``):
       the bootstrap is NumPy-dominated and releases the GIL, so threads scale
       across the worker's own cores.

    ``uncertainty.distribute: false`` forces the thread path;
    ``uncertainty.workers`` caps the thread pool (default: the task's cores).
    """
    options = kwargs.get("uncertainty") or {}
    distribute = bool(options.get("distribute", True))
    if distribute and len(jobs) > 1:
        try:
            from distributed import worker_client

            with worker_client() as client:
                n_workers = len(client.scheduler_info().get("workers", {}))
                logger.info(
                    "Uncertainty task '%s': distributing %d cell(s) across %d cluster worker(s).",
                    name,
                    len(jobs),
                    n_workers,
                )
                futures = client.map(run, jobs, pure=False)
                return [row for row in client.gather(futures) if row is not None]
        except (ImportError, ValueError, OSError) as error:
            # ValueError: not running inside a distributed worker (local/test).
            logger.info("Uncertainty task '%s': no cluster context (%s); using threads.", name, error)

    workers = int(options.get("workers") or min(8, os.cpu_count() or 1))
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ThreadPoolExecutor

        logger.info("Uncertainty task '%s': bootstrapping %d cell(s) on %d threads.", name, len(jobs), workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [row for row in pool.map(run, jobs) if row is not None]
    return [row for row in map(run, jobs) if row is not None]


def _subsample_options(kwargs: Dict[str, Any]) -> Optional[int]:
    """Optional cap on samples per cell, so a 6-month run stays affordable."""
    raw = (kwargs.get("uncertainty") or {}).get("max_samples")
    return int(raw) if raw else None


def _filter_region(data: xr.Dataset, region_var: str, region: str) -> Optional[xr.Dataset]:
    """Keep only samples whose region label matches.

    Region labels come from ``monet``'s ``query_mask`` and are commonly 2-D over
    ``(time, node)`` rather than a single sample axis, so this delegates to the
    same masking helper the figures use instead of assuming a 1-D label.
    """
    if region_var not in data:
        raise ValueError(f"Uncertainty task: region label '{region_var}' is not present in the paired data.")
    from mdt.tasks.plotting import _filter_by_region

    filtered = _filter_by_region(data, region_var, region)
    if filtered.sizes.get("time", 0) == 0:
        return None
    return filtered


def _lead_days(data: xr.Dataset) -> List[int]:
    """Distinct whole-day forecast leads present in the cell."""
    if "lead_day" not in data:
        return []
    values = np.asarray(data["lead_day"].values)
    return sorted(int(day) for day in np.unique(values[np.isfinite(values)]))


def _select_lead_day(data: xr.Dataset, day: int) -> xr.Dataset:
    """Keep the samples whose forecast-day label equals ``day``.

    ``lead_day`` is attached at pairing as a per-sample coordinate, but a region
    filter that broadcasts over the station dimension promotes it to
    ``(time, station)``. Collapsing the mask over everything except ``time``
    keeps the selection well defined in both cases: a forecast day applies to
    every sample sharing that time.
    """
    labels = data["lead_day"]
    if "time" not in labels.dims:
        raise ValueError("Uncertainty task: 'lead_day' must vary along the time axis.")
    mask = np.asarray(labels.values) == day
    while mask.ndim > 1:
        mask = mask.any(axis=-1 if labels.dims[mask.ndim - 1] != "time" else 0)
    if mask.size != data.sizes["time"]:
        raise ValueError("Uncertainty task: 'lead_day' does not align with the time axis.")
    return data.isel(time=np.flatnonzero(mask))


def _cell_sample_arrays(
    paired: xr.Dataset,
    *,
    obs_var: str,
    mod_var: str,
    model_dim: str,
    model: str,
    reference: str,
    subsample: Optional[int],
) -> Optional[Dict[str, np.ndarray]]:
    """Extract one cell's three sample arrays as compact float32 numpy.

    Runs on the parent (cheap slicing/stacking of already-materialized data).
    The result is the ENTIRE payload a bootstrap cell task receives: shipping
    the region's xr.Dataset instead moved ~10x more bytes through the scheduler
    per cell and stalled its event loop (see the job-building comment above).
    """
    missing = [name for name in (obs_var, mod_var) if name not in paired]
    if missing:
        raise ValueError(f"Uncertainty task: paired data is missing {missing}; available: {sorted(map(str, paired.data_vars))}")

    # Resolve the model role before reading anything. Pairing renames the model
    # side to `<name>_model`, so a config that names the same quantity for both
    # roles would otherwise select the observation and score it against itself,
    # reporting a zero difference for every model.
    from mdt.utils import resolve_model_role

    model_var = resolve_model_role(paired, mod_var, model_dim)
    if model_var not in paired:
        raise ValueError(f"Uncertainty task: model-side variable {model_var!r} is absent; available: {sorted(map(str, paired.data_vars))}")
    if model_var == obs_var:
        raise ValueError(f"Uncertainty task: observed and model roles both resolve to {obs_var!r}; nothing to compare.")

    obs = paired[obs_var]
    forecast = paired[model_var].sel({model_dim: model}, drop=True)
    control = paired[model_var].sel({model_dim: reference}, drop=True)

    if subsample:
        obs, forecast, control = (field.isel(time=slice(0, int(subsample))) for field in (obs, forecast, control))

    obs, forecast, control = xr.align(obs, forecast, control, join="inner", copy=False)
    arrays = {}
    for key, field in (("obs", obs), ("forecast", forecast), ("control", control)):
        stacked = _stack_samples(field)
        arrays[key] = np.ascontiguousarray(np.asarray(stacked.values), dtype=np.float32)
    if arrays["obs"].size == 0:
        return None
    return arrays


def _bootstrap_cell(
    *,
    arrays: Dict[str, np.ndarray],
    metric: str,
    options: Dict[str, Any],
    model: str,
    reference: str,
) -> Optional[Dict[str, Any]]:
    """Run one paired bootstrap on the cell's compact sample arrays.

    monet-stats accepts xarray/numpy natively (Aero Protocol); the inputs here
    are numpy-backed, so the computation is eager and self-contained on the
    worker that owns this cell task — no upstream graph, no nested compute.
    """
    from monet_stats import paired_block_bootstrap

    obs, forecast, control = (xr.DataArray(arrays[key], dims="sample") for key in ("obs", "forecast", "control"))
    try:
        result = paired_block_bootstrap(
            obs,
            forecast,
            control,
            metric=metric,
            dim="sample",
            n_boot=int(options["n_boot"]),
            block_size=int(options["block_size"]),
            confidence_level=float(options["confidence_level"]),
            seed=options.get("seed"),
            min_pairs=int(options["min_pairs"]),
            direction=str(options["direction"]),
            target=options.get("target"),
        )
    except ValueError as error:
        logger.warning("Uncertainty bootstrap failed for %s vs %s (%s): %s", model, reference, metric, error)
        return None
    if hasattr(result["loss_difference"].data, "dask"):
        result = result.compute()
    return _cell_row(result)


def _cell_row(result: xr.Dataset) -> Dict[str, Any]:
    """Extract the METviewer DIFF fields from a computed bootstrap result."""

    def _scalar(variable: str) -> Any:
        if variable not in result:
            return np.nan
        value = result[variable]
        try:
            return value.item()
        except (AttributeError, ValueError):
            values = np.asarray(value.values).ravel()
            return float(values[0]) if values.size else np.nan

    # METviewer DIFF semantics: the cell IS the paired difference of the two
    # models' scores, direction-adjusted so NEGATIVE always means the forecast
    # model is better (lower RMSE/MAE, or smaller |bias| in target mode). The
    # renderer's improves/degrades test (upper < 0 / lower > 0) then reads as
    # "significantly better / worse than the reference" for every metric.
    difference = _scalar("loss_difference")
    return {
        "value": float(difference) if np.isfinite(difference) else np.nan,
        "effect": difference,
        "lower": _scalar("loss_lower"),
        "upper": _scalar("loss_upper"),
        "status": str(_scalar("status")) if "status" in result else "available",
        "significance_strength": _scalar("significance_strength"),
        "n": float(_scalar("paired_count")),
        # The two underlying scores vs observations, kept as numeric context
        # (floats are never treated as grouping tiers by the renderer).
        "forecast_score": _scalar("forecast_score"),
        "control_score": _scalar("control_score"),
    }
