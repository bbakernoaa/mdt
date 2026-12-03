import inspect
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, cast

import numpy as np
import pandas as pd
import xarray as xr

from mdt.tasks.plotting import _filter_by_region, _find_region_variable, _is_empty
from mdt.utils import discover_spatial_dims, to_xarray, update_history

logger = logging.getLogger(__name__)


def compute_statistics(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute statistics on paired data using monet-stats with Dask support.

    Adheres to the Aero Protocol by calling metrics directly on Xarray
    objects, allowing the backend (NumPy or Dask) to handle the data
    without forcing re-chunking or memory-intensive operations.

    When a ``regions`` list is present in kwargs, computes metrics separately
    for each region by filtering the input data and substituting ``{region}``
    in the savename. Spaces in region names are replaced with underscores.

    When the input carries a model dimension, metrics are computed per model.
    Without regions, a specified ``savename`` receives one combined table with
    a column per model (labeled by the model coordinate values) instead of
    separate per-model files. With regions, per-model savename suffixes are
    kept so region placeholders remain distinct.

    Parameters
    ----------
    name : str
        The identifier for this statistics task.
    metrics : List[str]
        A list of metric names to compute (e.g., ['rmse', 'bias', 'corr']).
    input_data : xr.Dataset or xr.DataArray
        The paired dataset containing both model and observational data.
    kwargs : Dict[str, Any]
        Additional keyword arguments passed to the monet_stats metric functions.
        Common keys: `obs_var`, `mod_var`, `weights`, `dim`.
        Requested weights are required unless `allow_unweighted_fallback=True`
        explicitly permits an unsupported metric to run unweighted. Missing
        named weight variables always raise an error.

    Returns
    -------
    Dict[str, Any]
        When regions are specified, a dictionary mapping region names to their
        per-region results dictionaries. Otherwise, a dictionary mapping metric
        names to their computed results.

    Raises
    ------
    ImportError
        If monet-stats is not installed.
    ValueError
        If regions are specified but savename does not contain ``{region}``
        placeholder, or if no region label variable is found in the dataset.

    Examples
    --------
    >>> metrics = ['rmse', 'mb']
    >>> kwargs = {'obs_var': 'obs', 'mod_var': 'mod', 'weights': 'w'}
    >>> results = compute_statistics('test_stats', metrics, ds, kwargs)
    """
    kwargs = dict(kwargs)
    input_data = to_xarray(input_data)
    # Separation of concerns: region definitions live in MONET; MDT only
    # resolves an optional `region_mask` name into a region list.
    from mdt.tasks.region_masks import resolve_region_options

    kwargs = resolve_region_options(kwargs)
    regions = kwargs.pop("regions", None)
    # A statistics task may request a different region set than pairing attached
    # (e.g. coarse glb_zonal bands for a lead scorecard). Attach it via MONET so
    # `region_mask` means what it says instead of silently using another label.
    from mdt.tasks.region_masks import ensure_region_labels

    input_data = ensure_region_labels(input_data, kwargs.get("region_mask_name"))

    model_dim = kwargs.pop("model_dim", input_data.attrs.get("mdt_model_dim", "model") if isinstance(input_data, xr.Dataset) else "model")
    # Paired data keeps the observation field under its own name and renames the
    # model side with a suffix (monet's `suffix="_model"`). A config that names
    # the same quantity on both sides (obs_var=mod_var="temperature") would
    # therefore compare observations with themselves and report zero error, so
    # resolve each role to the field that actually plays it.
    if isinstance(input_data, xr.Dataset):
        kwargs = _resolve_role_variables(kwargs, input_data, model_dim)
    # METviewer significance must run BEFORE the per-model recursion below: the
    # paired bootstrap needs every model present at once (it compares each one
    # against the reference), while the recursion slices the model dimension
    # away and would leave nothing to compare against.
    if kwargs.get("uncertainty") or kwargs.get("compare"):
        from mdt.tasks.uncertainty import compute_paired_uncertainty

        return compute_paired_uncertainty(
            name,
            metrics,
            input_data,
            {**kwargs, **({"regions": regions} if regions else {}), "model_dim": model_dim},
        )
    if isinstance(input_data, xr.Dataset) and model_dim in input_data.dims:
        results = {}
        savename = kwargs.get("savename")
        for model in input_data[model_dim].values.tolist():
            model_kwargs = dict(kwargs)
            if regions:
                # Per-region files need distinct names: keep the per-model suffix.
                if model_kwargs.get("savename"):
                    path = Path(model_kwargs["savename"])
                    model_kwargs["savename"] = str(path.with_name(f"{path.stem}_{model}{path.suffix}"))
            else:
                # All models share one output file with per-model columns.
                model_kwargs.pop("savename", None)
            model_data = input_data.sel({model_dim: model})
            results[str(model)] = compute_statistics(
                name=f"{name}_{model}", metrics=metrics, input_data=model_data, kwargs={**model_kwargs, **({"regions": regions} if regions else {})}
            )
        if savename and not regions:
            _save_combined_statistics(name, results, savename)
        return results

    # Feature 002 (FR-010, data-model.md §6): grouped statistics. Each group
    # (e.g. pressure level or band) gets its own column in one combined table,
    # with a mandatory sample-count row 'n' (SC-003).
    group_by = kwargs.pop("group_by", None)
    if group_by:
        return _compute_grouped(name, metrics, input_data, kwargs, group_by)

    if regions:
        if not isinstance(input_data, xr.Dataset):
            raise ValueError("Region filtering requires an xarray Dataset.")
        savename_template = kwargs.get("savename", "")
        # Only a savename that was actually requested must carry the placeholder;
        # per-region results returned for downstream consumers (e.g. a scorecard)
        # need no file at all.
        if savename_template and "{region}" not in savename_template:
            raise ValueError(f"Statistics '{name}': savename must contain '{{region}}' placeholder when regions are specified.")
        region_var = _find_region_variable(input_data, kwargs.get("region_mask_name"))
        # No materialization here. Paired data arrives already materialized
        # from the pairing boundary; calling .compute() inside a Dask worker
        # is a nested-compute hazard that OOM-killed the scheduler on the
        # 6-month global run (workers each duplicated the full dataset).

        # Backend choice: sum-derivable metrics (rmse/mb/mae/r2/corr/ioa_m/nse)
        # are computed for ALL regions in a couple of grouped passes (flox
        # accelerates the reduction) instead of one full pass per region and
        # metric. Metrics needing the raw distribution (fac2, wasserstein, ...)
        # still take the per-region path. `stats_backend: per_region` forces
        # the old behaviour.
        from mdt.tasks.grouped_stats import compute_grouped_metrics, supported_metrics

        backend = str(kwargs.pop("stats_backend", "auto")).lower()
        derivable, unsupported = supported_metrics(metrics)
        obs_var = kwargs.get("obs_var", "obs")
        mod_var = kwargs.get("mod_var", "mod")
        weights = kwargs.get("weights")
        weights_name = weights if isinstance(weights, str) else None
        # The grouped backend returns ONE scalar per region, which is what
        # scorecards and tables need. A caller that passes `dim` wants the
        # reduction to keep every other dimension (a per-grid-cell map, e.g. the
        # gridded ERA5 spatial-statistics figures), and that is inexpressible
        # here: grouping over the region mask would collapse the very grid the
        # map is drawn from. Those requests take the per-region metric path.
        dim_requested = bool(kwargs.get("dim"))
        use_grouped = backend != "per_region" and bool(derivable) and not dim_requested and obs_var in input_data and mod_var in input_data

        all_results: Dict[str, Any] = {}
        if use_grouped:
            grouped = compute_grouped_metrics(
                input_data,
                input_data[region_var],
                [*derivable, "n"],
                obs_var,
                mod_var,
                weights=weights_name,
            )
            labels = list(next(iter(grouped.values()), {}))
            logger.info(
                "Statistics '%s': grouped backend computed %d metric(s) for %d region(s) in one reduction.",
                name,
                len(derivable),
                len(labels),
            )
            for region in labels:
                region_results: dict[str, xr.Dataset | xr.DataArray] = {metric: vals[region] for metric, vals in grouped.items() if region in vals}
                if unsupported:
                    # Raw-distribution metrics for this region only.
                    filtered = _filter_by_region(input_data, region_var, region)
                    if not _is_empty(filtered):
                        raw_kwargs = {k: v for k, v in kwargs.items() if k not in {"savename"}}
                        region_results.update(_compute_single(name, unsupported, filtered, raw_kwargs))
                region_savename = savename_template.replace("{region}", str(region).replace(" ", "_")) if savename_template else None
                if region_savename:
                    _save_statistics(name, region_results, region_savename)
                all_results[str(region)] = region_results
            return all_results

        all_results = {}
        for region in regions:
            filtered = _filter_by_region(input_data, region_var, region)
            if _is_empty(filtered):
                logger.warning("Statistics '%s': region '%s' has no data, skipping.", name, region)
                continue
            region_savename = savename_template.replace("{region}", region.replace(" ", "_")) if savename_template else None
            region_kwargs = {**kwargs, "savename": region_savename} if region_savename else {k: v for k, v in kwargs.items() if k != "savename"}
            region_kwargs.pop("regions", None)
            region_results = _compute_single(name, metrics, filtered, region_kwargs)
            all_results[region] = region_results
        return all_results
    else:
        return _compute_single(name, metrics, input_data, kwargs)


def _compute_single(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
) -> Dict[str, Union[xr.Dataset, xr.DataArray]]:
    """
    Compute statistics for a single dataset (no region filtering).

    Parameters
    ----------
    name : str
        The identifier for this statistics task.
    metrics : List[str]
        A list of metric names to compute.
    input_data : xr.Dataset or xr.DataArray
        The data to compute metrics on.
    kwargs : Dict[str, Any]
        Additional keyword arguments for metric functions.

    Returns
    -------
    Dict[str, Union[xr.Dataset, xr.DataArray]]
        A dictionary mapping metric names to their results.
    """
    logger.info("Computing statistics '%s' for metrics: %s", name, metrics)
    input_data = to_xarray(input_data)

    try:
        import monet_stats

        resolved_metrics = [(metric_name, _find_metric(monet_stats, metric_name)) for metric_name in metrics]
        missing = [metric_name for metric_name, metric_func in resolved_metrics if not metric_func]
        if missing:
            raise ValueError(f"Unknown monet_stats metric(s): {', '.join(missing)}")

        results = {}
        if kwargs.get("include_sample_count") and isinstance(input_data, xr.Dataset):
            obs_name = kwargs.get("obs_var", "obs")
            mod_name = kwargs.get("mod_var", "mod")
            obs, mod = input_data[obs_name], input_data[mod_name]
            valid = np.isfinite(obs) & np.isfinite(mod)
            results["n"] = valid.sum()
            input_data = input_data.assign({obs_name: obs.where(valid), mod_name: mod.where(valid)})
        for metric_name, metric_func in resolved_metrics:
            logger.debug("Processing metric: %s", metric_name)

            try:
                result = _execute_metric(input_data, metric_func, kwargs)
                result = to_xarray(result)

                # Provenance Tracking (Aero Protocol Rule 2.3)
                msg = f"Computed {metric_name} with params: {kwargs}"
                result = update_history(result, msg)

                results[metric_name] = result
            except Exception as e:
                logger.error("Failed to compute %s: %s", metric_name, e)
                raise

        logger.info("Successfully computed statistics '%s'", name)

        # Save results to file if savename is specified
        savename = kwargs.get("savename")
        if savename:
            role = input_data.attrs.get("reference_role") if isinstance(input_data, xr.Dataset) else None
            source = input_data.attrs.get("reference_source") if isinstance(input_data, xr.Dataset) else None
            _save_statistics(name, results, savename, reference_role=role, reference_source=source)

        return results

    except ImportError:
        logger.error("monet-stats is not installed. Please install it to use this task.")
        raise


_GROUP_DIM_ALIASES = {
    "level": ("level", "lev", "z", "pressure", "plev"),
    "band": ("band",),
    "region": ("region",),
    # Forecast lead labels attached at pairing (contracts/lead-label.md). The
    # day bin is what scorecards group by; the exact hours stay available for
    # sub-daily analysis without re-pairing.
    "lead_day": ("lead_day", "forecast_day", "day"),
    "lead_hours": ("lead_hours", "lead_time", "forecast_period", "step"),
}

#: Suffix monet applies to model-side variables when pairing renames them.
_MODEL_SUFFIX = "_model"


def _resolve_role_variables(kwargs: Dict[str, Any], data: xr.Dataset, model_dim: str) -> Dict[str, Any]:
    """Point ``obs_var``/``mod_var`` at the fields that actually play each role.

    Paired data keeps the observation under its original name and renames the
    model side to ``<name>_model``. A configuration that names the same quantity
    for both roles (the natural thing to write, and what the multi-model
    examples do: ``obs_var: temperature`` / ``mod_var: temperature``) would
    therefore compare observations against observations and report zero error.

    For the model role a candidate spanning the model dimension is preferred, so
    a multi-model dataset picks the model-indexed field even when a same-named
    observation field also exists. When no alternative matches, the requested
    names are returned untouched and the existing missing-variable error applies.
    """
    resolved = dict(kwargs)
    for role, suffix in (("obs_var", "_obs"), ("mod_var", _MODEL_SUFFIX)):
        name = resolved.get(role)
        if not isinstance(name, str) or not name:
            continue
        alternative = f"{name}{suffix}"
        if role == "mod_var":
            # Only re-point when the named field is not already model-indexed
            # and a model-indexed alternative exists; that is the obs-vs-obs trap.
            present = name in data
            if present and model_dim in data[name].dims:
                continue
            if alternative in data:
                resolved[role] = alternative
            continue
        if name not in data and alternative in data:
            resolved[role] = alternative
    return resolved


def _region_label_variable(data: xr.Dataset) -> Optional[str]:
    """Return the region label variable present on paired data, if any.

    Region labels arrive as DATA VARIABLES (monet's ``query_mask`` assigns
    ``obj[mask_name] = labels``) and are named after the mask that produced
    them, so the name is not known in advance. Prefer a variable whose name is a
    MONET mask, otherwise the largest non-scalar string variable — a stored mask
    *name* is scalar and must not win.
    """
    known_masks: set[str] = set()
    try:
        from monet.util.mask import GLOBAL_REGION_SETS

        known_masks = {"giorgi", "ipcc_ar6", "glb", *GLOBAL_REGION_SETS}
    except Exception:  # noqa: BLE001 - mask catalogue is optional metadata
        known_masks = {"giorgi", "ipcc_ar6", "glb"}
    string_vars = [
        str(var)
        for var in data.data_vars
        if (data[var].dtype == object or data[var].dtype.kind in ("U", "S")) and data[var].ndim > 0
    ]
    for name in string_vars:
        if name in known_masks:
            return name
    return max(string_vars, key=lambda name: data[name].size) if string_vars else None


def _compute_grouped(
    name: str,
    metrics: List[str],
    input_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
    group_by: Any,
) -> Dict[str, Any]:
    """Per-group statistics with sample counts (feature 002 FR-010/SC-003).

    ``group_by`` names one or more grouping keys (``level``, ``band``,
    ``region``, ``lead_day``); each is resolved through known aliases.

    With a single key the output keeps the original flat shape
    ``{"key=value": {metric: value}}``. With two or more keys the keys are joined
    into ONE composite label and reduced in a single flox pass, so cost tracks
    data size rather than group count (feature 003 FR-005/SC-004); the result is
    nested ``{key1_value: {key2_value: {metric: value, "n": count}}}``.

    ``n`` (valid obs/model pairs) is always reported; a combination with no valid
    pairs appears with ``n = 0`` and NaN metrics rather than being dropped.
    """
    keys = [group_by] if isinstance(group_by, str) else list(group_by)
    if not keys:
        raise ValueError(f"Statistics '{name}': group_by requires at least one key.")
    if not isinstance(input_data, xr.Dataset):
        raise ValueError(f"Statistics '{name}': group_by requires an xarray Dataset.")

    resolved: list[tuple[str, str]] = []
    # Region labels arrive as DATA VARIABLES (monet's query_mask assigns
    # ``obj[name] = labels``), while lead labels are attached as coordinates at
    # pairing. Grouping must therefore resolve against dims, coords AND data
    # variables, or a perfectly valid region column looks absent.
    known = set(input_data.dims) | set(input_data.coords) | set(input_data.data_vars)
    preferred_region = kwargs.get("region_mask_name")
    for key in keys:
        key = str(key)
        if key == "region":
            if preferred_region and str(preferred_region) in known:
                resolved.append((key, str(preferred_region)))
                continue
            # The pairing-stage mask and the statistics-stage `region_mask` may
            # legitimately differ (an AR6 label at pairing, a coarser mask for a
            # figure). Grouping needs a label that actually exists on the data,
            # so fall back to the region label variable that is present.
            present = _region_label_variable(input_data)
            if present is not None:
                resolved.append((key, present))
                continue
        candidates = _GROUP_DIM_ALIASES.get(key, (key,))
        dim = next((c for c in candidates if c in known), None)
        if dim is None:
            available = sorted(known)
            hint = ""
            if key in {"lead_day", "lead_hours"}:
                # The lead labels come from pairing, not from the source data; say so
                # rather than letting the user hunt for a missing coordinate.
                hint = (
                    " Lead labels are attached at pairing from the matched model record's"
                    " forecast lead; see contracts/lead-label.md. If this run predates that"
                    " change, re-run the pairing task."
                )
            raise ValueError(
                f"Statistics '{name}': group_by '{key}' not found (looked for {candidates}). Available dims/coords: {available}.{hint}"
            )
        resolved.append((key, dim))

    savename = kwargs.pop("savename", None)

    if len(resolved) == 1:
        return _compute_grouped_single(name, metrics, input_data, kwargs, resolved[0][0], resolved[0][1], savename)

    return _compute_grouped_multi(name, metrics, input_data, kwargs, resolved, savename)


def _select_group(data: xr.Dataset, dim: str, value: Any) -> xr.Dataset:
    """Subset a dataset to one group value, whatever kind of variable labels it.

    A grouping label may be a dimension coordinate (``level``), a non-dimension
    coordinate (``lead_day`` over time), or a plain data variable (region labels
    from ``monet.util.mask.query_mask``). ``sel`` only handles the first, so the
    others are reduced with a boolean mask — which also drops the now-constant
    label cleanly.
    """
    if dim in data.dims:
        return data.sel({dim: value})
    try:
        mask = data[dim] == value
    except KeyError as exc:  # pragma: no cover - guarded by the resolver upstream
        raise ValueError(f"Cannot subset by '{dim}': not a dimension, coordinate, or data variable.") from exc
    if mask.dims:
        return data.where(mask, drop=True)
    # Scalar label: either the whole dataset matches or none of it does.
    return data if bool(np.asarray(mask.values)) else data.isel({next(iter(data.dims)): slice(0, 0)})


def _grouped_sample_count(subset: xr.Dataset, obs_var: str, mod_var: str) -> xr.DataArray:
    """Count valid obs/model pairs for one group (SC-003)."""
    if obs_var in subset and mod_var in subset:
        valid = subset[obs_var].notnull() & subset[mod_var].notnull()
        total = valid.sum()
        return xr.DataArray(int(total.compute() if hasattr(total, "compute") else total))
    return xr.DataArray(0)


def _compute_grouped_single(
    name: str,
    metrics: List[str],
    input_data: xr.Dataset,
    kwargs: Dict[str, Any],
    key: str,
    dim: str,
    savename: str | None,
) -> Dict[str, Any]:
    """Original single-key grouped behaviour, unchanged (FR-006)."""
    import numpy as np

    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    values = np.unique(input_data[dim].values)
    results: Dict[str, Any] = {}
    for value in values:
        subset = _select_group(input_data, dim, value)
        label = f"{key}={value}"
        group_results = _compute_single(f"{name}_{label}", metrics, subset, dict(kwargs))
        group_results["n"] = _grouped_sample_count(subset, obs_var, mod_var)
        results[label] = group_results
    if savename:
        _save_combined_statistics(name, results, savename)
    return results


def _unique_group_values(values: Any) -> np.ndarray:
    """Distinct non-null group labels, safe for mixed-type object arrays.

    A region label variable is an *object* array that mixes strings with NaN for
    points outside every region. ``np.unique`` sorts, and comparing ``str`` with
    ``float`` raises *'<' not supported between instances of 'float' and 'str'*,
    which killed every lead-time scorecard on real data. Nulls are dropped here
    because an unassigned sample is not a group.
    """
    array = np.asarray(values)
    if array.dtype == object:
        clean = [value for value in array.ravel() if isinstance(value, str) or (value is not None and not (isinstance(value, float) and np.isnan(value)))]
        return np.asarray(sorted(set(clean), key=lambda value: str(value)), dtype=object) if clean else np.asarray([], dtype=object)
    if array.dtype.kind == "f":
        finite = array[np.isfinite(array)]
        return np.unique(finite)
    return np.unique(array)


def _compute_grouped_multi(
    name: str,
    metrics: List[str],
    input_data: xr.Dataset,
    kwargs: Dict[str, Any],
    resolved: list[tuple[str, str]],
    savename: str | None,
) -> Dict[str, Any]:
    """Multi-key grouped statistics in ONE grouped reduction.

    The keys are joined into a composite label so ``compute_grouped_metrics``
    still performs a single flox-accelerated reduction for every combination
    (FR-005/SC-004). Derivable metrics come from that pass; any metric needing
    the raw distribution is computed per combination afterwards, only for the
    combinations that actually exist.
    """
    import numpy as np

    from mdt.tasks.grouped_stats import (
        build_composite_label,
        compute_grouped_metrics,
        format_lead_day_label,
        split_composite_label,
        supported_metrics,
    )

    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    weights = kwargs.get("weights")
    weights_name = weights if isinstance(weights, str) else None

    def _display(key: str, value: Any) -> str:
        """Render a group value the way scorecards need it."""
        if key == "lead_day":
            return format_lead_day_label(value)
        return str(value)

    label = build_composite_label(*(input_data[dim] for _, dim in resolved))
    derivable, unsupported = supported_metrics(metrics)

    nested: Dict[str, Dict[str, Dict[str, Any]]] = {}
    present: Dict[tuple[str, ...], str] = {}
    # The composite label is built from the label variables themselves, so the
    # split values are the ORIGINAL values (before display formatting).
    raw_by_display: Dict[tuple[str, ...], tuple[Any, ...]] = {}

    if derivable and obs_var in input_data and mod_var in input_data:
        grouped = compute_grouped_metrics(input_data, label, [*derivable, "n"], obs_var, mod_var, weights=weights_name)
        # Map each composite label back onto its nested position.
        for composite in next(iter(grouped.values()), {}):
            parts = split_composite_label(composite)
            display = tuple(_display(key, part) for (key, _), part in zip(resolved, parts, strict=False))
            present[display] = str(composite)
            raw_by_display[display] = tuple(parts)
        for display, composite in present.items():
            cell = nested.setdefault(display[0], {}).setdefault(display[1], {})
            for metric, per_group in grouped.items():
                if composite in per_group:
                    cell[metric] = per_group[composite]

    # Every combination that appears in the data must be reported, including
    # those with no valid pairs (n = 0, metrics NaN).
    observed = []
    dim_arrays = [_unique_group_values(input_data[dim].values) for _, dim in resolved]
    for values in _product(dim_arrays):
        display = tuple(_display(key, value) for (key, _), value in zip(resolved, values, strict=False))
        observed.append((display, values))
    for display, values in observed:
        cell = nested.setdefault(display[0], {}).setdefault(display[1], {})
        cell.setdefault("n", xr.DataArray(0))
        for metric in derivable:
            cell.setdefault(metric, xr.DataArray(float("nan")))
        if unsupported:
            subset = input_data
            for (_, dim), value in zip(resolved, raw_by_display.get(display, values), strict=False):
                subset = _select_group(subset, dim, value)
            if obs_var in subset and mod_var in subset:
                pair_valid = subset[obs_var].notnull() & subset[mod_var].notnull()
                if bool(pair_valid.any().compute() if hasattr(pair_valid.any(), "compute") else pair_valid.any()):
                    raw_kwargs = {k: v for k, v in kwargs.items() if k != "savename"}
                    cell.update(_compute_single(f"{name}_{'_'.join(display)}", unsupported, subset, raw_kwargs))
            cell["n"] = _grouped_sample_count(subset, obs_var, mod_var)

    if savename:
        flat = {" / ".join(display): cell for display, _ in observed for cell in [nested[display[0]][display[1]]]}
        _save_combined_statistics(name, flat, savename)
    return nested


def _product(arrays: list[Any]) -> list[tuple[Any, ...]]:
    """Cartesian product of the given 1-D arrays, in stable order."""
    import itertools

    return [tuple(combo) for combo in itertools.product(*arrays)]


def _find_metric(module: Any, metric_name: str) -> Any:
    """
    Robust discovery of metric functions in monet-stats.

    Parameters
    ----------
    module : Any
        The module to search for the metric (usually monet_stats).
    metric_name : str
        The name of the metric to find (case-insensitive).

    Returns
    -------
    Any or None
        The metric function if found, else None.
    """
    # 1. Alias Handling (Aero Protocol Standard)
    aliases = {"BIAS": "mb", "MBIAS": "mb"}
    upper_name = metric_name.upper()
    if upper_name in aliases:
        target_name = aliases[upper_name]
        logger.debug(f"Alias found: mapping '{metric_name}' to '{target_name}'")
    else:
        target_name = metric_name

    # 2. Direct lookup
    if hasattr(module, target_name):
        logger.debug(f"Found metric '{target_name}' via direct lookup.")
        return getattr(module, target_name)

    # 3. Case-insensitive search
    for attr in dir(module):
        if attr.lower() == target_name.lower():
            logger.debug(f"Found metric '{target_name}' via case-insensitive search as '{attr}'.")
            return getattr(module, attr)

    # 4. Search in sub-module
    if hasattr(module, "stats"):
        for attr in dir(module.stats):
            if attr.lower() == target_name.lower():
                logger.debug(f"Found metric '{target_name}' in 'stats' submodule as '{attr}'.")
                return getattr(module.stats, attr)

    try:
        mod_name = module.__name__
    except AttributeError:
        mod_name = str(module)

    logger.warning(f"Metric '{target_name}' could not be found in {mod_name}")
    return None


def _execute_metric(
    data: Union[xr.Dataset, xr.DataArray],
    func: Any,
    kwargs: Dict[str, Any],
) -> Union[xr.Dataset, xr.DataArray]:
    """
    Execute metric from monet-stats with native Xarray/Dask support.

    This function orchestrates the execution by resolving weights and
    dimensions, and checking for native backend support via inspection.

    Parameters
    ----------
    data : xr.Dataset or xr.DataArray
        The data object to process.
    func : Any
        The metric function to execute.
    kwargs : Dict[str, Any]
        Parameters for the metric execution, including obs/mod variable names
        and weighting options.

    Returns
    -------
    xr.Dataset or xr.DataArray
        The computed metric result.

    Notes
    -----
    Aero Protocol: Preserves Dask laziness and ensures backend-agnostic behavior.
    """
    obs_var = kwargs.get("obs_var", "obs")
    mod_var = kwargs.get("mod_var", "mod")
    weights = kwargs.get("weights")
    dim = kwargs.get("dim")
    allow_unweighted_fallback = kwargs.get("allow_unweighted_fallback", False)
    if not isinstance(allow_unweighted_fallback, bool):
        raise ValueError("allow_unweighted_fallback must be a boolean.")

    # Filter out MDT-specific keys for the standard metric call
    # MDT-only keys never reach a monet-stats metric signature.
    _mdt_keys = {
        "obs_var",
        "mod_var",
        "weights",
        "dim",
        "savename",
        "allow_unweighted_fallback",
        "include_sample_count",
        "region_mask_name",
        "regions",
        "group_by",
    }
    call_kwargs = {k: v for k, v in kwargs.items() if k not in _mdt_keys}

    if isinstance(data, (xr.Dataset, xr.DataArray)):
        # 1. Extract Target Data
        if isinstance(data, xr.Dataset):
            target_obs = data[obs_var]
            target_mod = data[mod_var]
        else:
            target_obs = None  # Not used for single DataArray metrics
            target_mod = data

        # 2. Resolve Weights and Dimensions
        w = None
        if weights is not None:
            if isinstance(weights, str):
                if isinstance(data, xr.Dataset) and weights in data:
                    w = data[weights]
                elif isinstance(data, xr.DataArray) and weights in data.coords:
                    w = data.coords[weights]
                else:
                    raise ValueError(f"Requested weight variable '{weights}' was not found in the input data.")
            else:
                w = weights

        # Resolve axis/dim for monet-stats (standardizing on 'axis' for metrics)
        axis = dim
        if axis is None:
            # Try to discover spatial dims if none provided
            lat_dim, lon_dim = discover_spatial_dims(data)
            axis = [d for d in [lat_dim, lon_dim] if d is not None]
            if not axis:
                axis = None

        # Check function signature for native support
        try:
            sig = inspect.signature(func)
            has_weights = "weights" in sig.parameters
            axis_param = "axis" if "axis" in sig.parameters else ("dim" if "dim" in sig.parameters else None)
        except (ValueError, TypeError):
            # Fallback for built-ins or functions without signatures
            has_weights = False
            axis_param = None

        # 3. Weighted Logic (Aero Protocol + monet-stats backend)
        fallback_message = None
        if w is not None:
            if has_weights:
                # Direct call if metric supports weights natively
                if axis_param:
                    call_kwargs[axis_param] = axis
                if target_obs is not None:
                    return cast(Union[xr.Dataset, xr.DataArray], func(target_obs, target_mod, weights=w, **call_kwargs))
                return cast(Union[xr.Dataset, xr.DataArray], func(target_mod, weights=w, **call_kwargs))

            # MDT Architecture Rule: Rely solely on monet-stats for statistical computations.
            # Manual fallbacks have been removed to ensure scientific consistency
            # and to minimize maintenance overhead.
            metric_name = getattr(func, "__name__", "")
            if not allow_unweighted_fallback:
                raise ValueError(
                    f"Metric '{metric_name}' does not support requested weights. "
                    "Choose a weighted metric or explicitly set allow_unweighted_fallback: true."
                )
            fallback_message = (
                f"Metric '{metric_name}' computed unweighted because it does not support requested weights; allow_unweighted_fallback=True."
            )
            logger.warning(fallback_message)

        # 4. Standard Fallback (Unweighted or natively supported axis)
        if axis_param:
            call_kwargs[axis_param] = axis

        if target_obs is not None:
            result = func(target_obs, target_mod, **call_kwargs)
        else:
            result = func(target_mod, **call_kwargs)
        if fallback_message:
            result = update_history(to_xarray(result), fallback_message)
        return cast(Union[xr.Dataset, xr.DataArray], result)

    raise TypeError(f"Statistics require xarray input, got {type(data).__name__}.")


def _scalar_rows(results: Dict[str, Any]) -> Dict[str, Any]:
    """Reduce each metric result to a single scalar value for tabular output."""
    import numpy as np

    rows = {}
    for metric, value in results.items():
        if isinstance(value, xr.Dataset):
            value = value.to_array().mean(skipna=True)
        if isinstance(value, xr.DataArray):
            v = value.mean(skipna=True).compute().item()
        elif hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
            v = value.item()
        elif hasattr(value, "item"):
            v = np.asarray(value).mean().item()
        elif isinstance(value, np.ndarray):
            v = value.mean().item()
        else:
            v = value
        rows[metric] = v
    return rows


def _save_combined_statistics(name: str, results: Dict[str, Dict[str, Any]], savename: str) -> None:
    """Save multi-model statistics as one table with a column per model.

    Parameters
    ----------
    name : str
        The statistics task name.
    results : dict
        Mapping of model labels to their per-metric results dictionaries.
    savename : str
        Output file path. Extension determines format (.csv, .json, else
        Markdown). Metrics are rows; each model label becomes a column.
    """
    rows = {model: _scalar_rows(model_results) for model, model_results in results.items()}
    df = pd.DataFrame(rows)
    df.index.name = "Metric"

    if savename.endswith(".csv"):
        df.to_csv(savename)
        logger.info("Saved combined statistics to %s (CSV, %d models)", savename, len(rows))
    elif savename.endswith(".json"):
        df.to_json(savename, indent=2)
        logger.info("Saved combined statistics to %s (JSON, %d models)", savename, len(rows))
    else:
        md = f"# Statistics: {name}\n\n"
        models = list(rows)
        md += "| Metric | " + " | ".join(models) + " |\n"
        md += "|--------|" + "|".join(["-------"] * len(models)) + "|\n"
        for metric in df.index:
            cells = " | ".join(f"{df.loc[metric, model]:.4f}" for model in models)
            md += f"| {metric} | {cells} |\n"
        with Path(savename).open("w") as f:
            f.write(md)
        logger.info("Saved combined statistics to %s (Markdown, %d models)", savename, len(rows))


def _save_statistics(
    name: str,
    results: Dict[str, Any],
    savename: str,
    reference_role: str | None = None,
    reference_source: str | None = None,
) -> None:
    """Save computed statistics to a file (CSV or Markdown).

    Parameters
    ----------
    name : str
        The statistics task name.
    results : dict
        Mapping of metric names to computed values.
    savename : str
        Output file path. Extension determines format:
        - .csv → CSV file
        - .md → Markdown table
        - .json → JSON file
        - anything else → Markdown table
    reference_role, reference_source : str, optional
        FR-024: when the reference is a substitute (e.g. MERRA-2 radiation
        standing in for CERES), every table states it — never presented as
        the requested observations.
    """
    rows = _scalar_rows(results)

    df = pd.DataFrame([rows], index=[name])
    substitute_note = None
    if reference_role == "substitute":
        substitute_note = f"substitute reference: {reference_source or 'reanalysis'} (not the requested observations)"

    if savename.endswith(".csv"):
        df.to_csv(savename)
        logger.info("Saved statistics to %s (CSV)", savename)
    elif savename.endswith(".json"):
        payload = df.to_dict()
        if reference_role:
            payload["reference_role"] = reference_role
            payload["reference_source"] = reference_source
        import json

        Path(savename).write_text(json.dumps(payload, indent=2, default=str))
        logger.info("Saved statistics to %s (JSON)", savename)
    else:
        # Default: Markdown table
        md = f"# Statistics: {name}\n\n"
        if substitute_note:
            md += f"> **Reference**: {substitute_note}\n\n"
        md += "| Metric | Value |\n|--------|-------|\n"
        for metric, value in rows.items():
            md += f"| {metric} | {value:.4f} |\n"
        with Path(savename).open("w") as f:
            f.write(md)
        logger.info("Saved statistics to %s (Markdown)", savename)
