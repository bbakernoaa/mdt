"""Aggregate verification figures built on paired data and statistics results.

MDT owns the *tables* these figures consume (long-format records with explicit
region, variable, metric and threshold labels); MONET's ``monet_plots`` classes
own the rendering. Nothing in this module re-implements a plotting primitive or
a metric definition that already lives upstream.

Figure families
---------------
``scorecard``
    Region x variable grid of a chosen metric, coloured by that metric. Input is
    one or more *statistics* tasks, so the cells are the numbers the run already
    reported (no second reduction pass).
``ridgeline``
    Distribution of the model-minus-observation error per region (joyplot).
    Input is paired data, so no aggregation is needed at all.
``radar``
    Normalized skill metrics per region on a polar axis
    (``monet_plots.verification_metrics.compute_radar_metrics``).
``performance``
    Roebber performance diagram (POD vs success ratio) for thresholded events,
    with the contingency table counted here and the isolines drawn upstream.
``statsmap``
    Map of a *field* statistic, e.g. the per-grid-cell RMSE left after
    ``statistics: kwargs: dim: [time]``. Input is a statistics task.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, cast

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Plot types routed to this module instead of the generic monet-plots dispatch.
VERIFICATION_PLOT_TYPES = frozenset(
    {"scorecard", "ridgeline", "radar", "performance", "statsmap", "metviewer", "soccer", "temporal_scorecard", "spatial_comparison"}
)

#: Default metric for a scorecard when the config does not name one.
DEFAULT_SCORECARD_METRIC = "rmse"

#: Default normalized skill set for a radar chart.
DEFAULT_RADAR_METRICS = ("R", "NMB", "NME", "RMSE", "MAE", "d1", "E1")

#: Cells resting on fewer samples than this are marked in a scorecard. A lead-5
#: score from a few dozen pairs must not read like a lead-0 score from thousands
#: (feature 003 FR-010); 30 is low enough not to flag ordinary thinning.
DEFAULT_MIN_SAMPLES = 30.0


def _prepare_hierarchical_table(
    name: str,
    table: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    row_groups: Iterable[str] | None,
    col_groups: Iterable[str] | None,
) -> pd.DataFrame:
    """Validate and prune a long-format table for a hierarchical scorecard.

    Two failure modes are worth catching here rather than in the renderer:

    * a requested tier is missing from the table (a config/statistics mismatch);
    * the lead axis spans a single day, which would render as a one-column figure
      that looks like a result while proving nothing (FR-012).
    """
    required = {x_col, y_col, *list(row_groups or []), *list(col_groups or [])}
    missing = sorted(column for column in required if column not in table.columns)
    if missing:
        raise ValueError(
            f"Scorecard '{name}': hierarchical layout needs column(s) {missing}; "
            f"available: {sorted(table.columns)}. Statistics must be grouped by the missing key(s)."
        )

    subset = _drop_empty_groups(table, ["value"])
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': every cell is missing.")
    for column in required:
        subset = _drop_empty_groups(subset, [column])
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': every cell is missing after removing empty groups.")

    if x_col == "lead_day":
        days = [day for day in dict.fromkeys(subset["lead_day"]) if day != "all"]
        if len(days) < 2:
            raise ValueError(
                f"Scorecard '{name}': the lead axis would be degenerate — the table spans a single forecast day "
                f"({days or ['all']}). The lead axis is only meaningful across two or more days; widen the "
                "sampling (more leads/cycles) or omit x: lead_day."
            )
    return subset.reset_index(drop=True)


def _metviewer_tiers(
    table: pd.DataFrame,
    *,
    x_col: str | None,
    y_col: str,
) -> tuple[str, str, list[str], list[str]]:
    """Derive axes and header bands for a METviewer-style scorecard.

    Layout inference lives in monet-plots (:func:`infer_scorecard_axes`); MDT only
    states which axis the configuration asked for.
    """
    from monet_plots.verification_frames import infer_scorecard_axes

    axes: tuple[str, str, list[str], list[str]] = infer_scorecard_axes(table, x=x_col, y=y_col)
    return axes


def _metviewer_style_axes(
    frame: pd.DataFrame,
    *,
    x_col: str | None,
    y_col: str | None,
    row_groups: Iterable[str] | None,
    col_groups: Iterable[str] | None,
) -> tuple[str, str, List[str], List[str]]:
    """Resolve axes for a significance scorecard.

    Same upstream inference as above, with models given their own row band: each
    model is compared against one reference, so two models cannot share a cell.
    """
    from monet_plots.verification_frames import infer_scorecard_axes

    axes: tuple[str, str, List[str], List[str]] = infer_scorecard_axes(
        frame,
        x=x_col,
        y=y_col,
        row_groups=row_groups,
        col_groups=col_groups,
        require_model_tier=True,
    )
    return axes


def _savename(kwargs: Mapping[str, Any], name: str, default_suffix: str = ".png") -> str:
    """Return the configured savename, creating its directory."""
    savename = kwargs.get("savename") or f"{name}{default_suffix}"
    directory = Path(str(savename)).parent
    if str(directory) not in ("", "."):
        directory.mkdir(parents=True, exist_ok=True)
    return str(savename)


def _region_variable(data: Any) -> str | None:
    """Return the region label variable name carried by paired data, if any."""
    from mdt.tasks.plotting import _find_region_variable

    try:
        return _find_region_variable(data)
    except Exception:
        return None


def _as_float(value: Any) -> float | None:
    """Coerce a (possibly xarray-wrapped, possibly lazy) statistic to a float."""
    if value is None:
        return None
    try:
        array = np.asarray(getattr(value, "values", value))
        if array.size != 1:
            return None
        scalar = float(array.ravel()[0])
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def _align_label(label: Any, target: Any) -> Any:
    """Line a label array up with the value grid it describes.

    Labels reach paired data on whatever dimension the mask node or the model
    stack happened to use (a station mask may sit on ``node`` while the paired
    observations sit on ``siteid``). ``xr.broadcast`` across *different* names
    produces the union of dimensions, so the label then ravels to a different
    length than the values — the classic pandas "All arrays must be of the same
    length" failure. When the dimension names already match, broadcast normally;
    when they do not, attach a 1-D label to the single target dimension whose
    size matches.

    The result is always transposed into ``target``'s dimension order. Ravel is
    position-based, so every column must agree on that order: ``xr.broadcast``
    orders dimensions by its *first* argument, and mixing the orders silently
    interleaved models against block-ordered labels (both models then reported
    the average of all models' errors).
    """
    import xarray as xr

    if not isinstance(label, xr.DataArray) or not isinstance(target, xr.DataArray):
        return label
    compatible = all(d in target.dims and label.sizes[d] == target.sizes[d] for d in label.dims)
    if compatible:
        aligned, _ = xr.broadcast(label, target)
        return aligned.transpose(*target.dims)
    if label.ndim == 1:
        size = label.sizes[label.dims[0]]
        matching = [dim for dim in target.dims if target.sizes[dim] == size]
        if matching:
            # Several sample dimensions can share a length (a mask label on
            # `node` next to observations on `siteid`). Any of them indexes the
            # same samples, so prefer a spatial/station dimension over the
            # forecast axes rather than refusing to align.
            preferred = next((dim for dim in matching if str(dim).lower() not in {"time", "model", "lead_time", "lead_day"}), matching[0])
            return xr.DataArray(np.asarray(label.values), dims=(preferred,)).broadcast_like(target).transpose(*target.dims)
    # Nothing safe to do: broadcasting will surface a clear error.
    aligned, _ = xr.broadcast(label, target)
    return aligned.transpose(*target.dims)


def paired_frame(
    data: Any,
    obs: str,
    mod: str,
    region_var: str | None = None,
    *,
    max_points: int | None = None,
    seed: int = 0,
    model_dim: str | None = None,
) -> pd.DataFrame:
    """Flatten paired data into a tidy frame with an ``error`` column.

    Numeric arrays are pulled once with ``.values`` — paired data arrives
    materialized from the pairing boundary, so this is an in-memory copy of the
    columns the figure needs, never a re-execution of the graph.

    Parameters
    ----------
    data
        Paired ``xarray.Dataset`` (or ``DataArray`` when ``obs``/``mod`` are
        ignored and the array itself is the single value column).
    obs, mod
        Variable names held by ``data``.
    region_var
        Optional region label variable; added as a ``region`` column.
    max_points
        Uniform random subsample size for figures whose cost is linear in point
        count (radar, performance). ``None`` keeps every pair.
    seed
        Seed for the subsample, so a rerun draws the same points.
    """
    import xarray as xr

    if isinstance(data, xr.DataArray):
        frame = pd.DataFrame({"obs": np.asarray(data.values).ravel()})
        frame["mod"] = frame["obs"]
        return frame

    if not isinstance(data, xr.Dataset):
        frame = pd.DataFrame(data)
        if {"obs", "mod"} <= set(frame.columns):
            frame["error"] = frame["mod"] - frame["obs"]
        return frame

    missing = [name for name in (obs, mod) if name not in data]
    if missing:
        raise ValueError(f"Paired data is missing variable(s) {missing}; available: {sorted(map(str, data.data_vars))}")

    # `obs_var`/`mod_var` name the SAME quantity in the multi-model examples.
    # Pairing puts the model values under `<name>_model`, so reading `data[mod]`
    # would flatten the observation against itself: every error column becomes
    # exactly zero and each figure reports pristine skill for every model.
    from mdt.utils import resolve_model_role

    resolved_model_dim = model_dim or data.attrs.get("mdt_model_dim", "model")
    if isinstance(resolved_model_dim, str):
        mod = resolve_model_role(data, mod, resolved_model_dim)
    if mod not in data:
        raise ValueError(f"Paired data is missing the model-side variable {mod!r}; available: {sorted(map(str, data.data_vars))}")
    if obs == mod:
        # Nothing model-indexed exists to read: refuse rather than report zeros.
        raise ValueError(
            f"Observed and model roles both resolve to {obs!r}; cannot verify a field against itself. Available: {sorted(map(str, data.data_vars))}"
        )

    # Broadcast both sides onto a common grid first. With multi-model pairing
    # the model variable carries a model dimension that the observation does
    # not, so raveling each side independently produced different lengths
    # (the classic "All arrays must be of the same length" pandas error).
    #
    # `obs_da` is the canonical grid: every column is transposed into its
    # dimension order before raveling. `xr.broadcast` orders dimensions by its
    # first argument, so without this the values would ravel model-interleaved
    # while block-ordered labels would not line up.
    obs_da, mod_da = xr.broadcast(data[obs], data[mod])
    obs_da = obs_da.transpose(*mod_da.dims) if set(obs_da.dims) == set(mod_da.dims) else obs_da
    mod_da = mod_da.transpose(*obs_da.dims)
    grid = obs_da
    columns: Dict[str, np.ndarray] = {
        "obs": np.asarray(obs_da.values, dtype=float).ravel(),
        "mod": np.asarray(mod_da.values, dtype=float).ravel(),
    }
    if region_var and region_var in data:
        # Align the label onto the value grid: a label carried on a subset
        # of dimensions (or a scalar mask name) must not desynchronise the
        # columns. A truly incompatible label raises here instead of producing
        # a length-mismatched frame downstream.
        label = _align_label(data[region_var], grid)
        columns["region"] = np.asarray(label.values).ravel()
    elif region_var:
        logger.warning("Region variable '%s' is not present in the paired data; grouping is unavailable.", region_var)

    # Multi-model pairing stacks models on a dedicated dimension. Broadcast it
    # too, so every model's rows line up with the same observation grid.
    model_dim = resolved_model_dim
    if isinstance(model_dim, str) and model_dim in data.dims:
        labels = _align_label(data[model_dim], grid)
        columns["model"] = np.asarray(labels.values).ravel()

    # Valid time travels with every sample: time-resolved figures (fingerprint,
    # temporal scorecard, diurnal error) group by it, and it must share the
    # canonical ravel order of the value columns.
    if "time" in data.coords:
        times = _align_label(data["time"], grid)
        columns["time"] = np.asarray(times.values).ravel()

    frame = pd.DataFrame(columns)
    frame["error"] = frame["mod"] - frame["obs"]

    if max_points is not None and len(frame) > max_points:
        if "model" in frame:
            # Sample within each model so no model is starved of points. An
            # explicit concat keeps the grouping column and avoids the
            # groupby.apply behaviour of dropping it.
            per_model = max(1, int(max_points) // max(1, frame["model"].nunique()))
            parts = [group.sample(n=min(per_model, len(group)), random_state=seed) for _, group in frame.groupby("model", sort=False)]
            frame = pd.concat(parts, ignore_index=True)
        else:
            frame = frame.sample(n=int(max_points), random_state=seed).reset_index(drop=True)
        logger.info("Subsampled verification frame to %d of %d pairs.", len(frame), max_points)
    return frame


def build_statistics_table(
    named_results: Mapping[str, Any],
    labels: Mapping[str, str] | None = None,
    *,
    default_label: str = "model",
    models: Iterable[str] | None = None,
    split_models: bool = False,
) -> pd.DataFrame:
    """Flatten statistics results into ``model/region/lead_day/variable/metric/value/n`` rows.

    A statistics task returns one of several nesting shapes:

    * ``{metric: value}`` -- single model, no regions;
    * ``{region: {metric: value}}`` -- single model, regions configured;
    * ``{region: {lead_day: {metric: value}}}`` -- multi-key grouping
      (feature 003);
    * ``{model: {region: {metric: value}}}`` -- multi-model pairing.

    ``{model: {metric: value}}`` (multi-model, no regions) is shape-identical to
    the per-region form, so pass ``models`` to say which keys are models.
    Without it, two-level results are read as regions, which is the behaviour
    every single-model configuration relies on.

    Two further disambiguations matter for hierarchical scorecards:

    * a day-tier is recognized when the inner keys look like day labels (``D00``)
      or bare integers, so ``{region: {day: {...}}}`` nests three deep;
    * ``n`` is lifted out of the metric set into its own column, because it is a
      sample count rather than a score.

    ``split_models`` controls how a model dimension is represented, and it is a
    caller choice rather than an assumption:

    * ``False`` (default) folds the model into the variable label
      (``"T2m [gcafs_met]"``), so each model is its own row/column -- the shape
      existing single-model and multi-model configs already rely on;
    * ``True`` keeps ``variable`` clean and emits a separate ``model`` column,
      which lets a figure place ``model`` anywhere in its hierarchy or compute a
      model-vs-model difference.
    """
    labels = labels or {}
    model_set = {str(name) for name in models} if models else None
    records: List[Dict[str, Any]] = []

    def _emit(
        variable: str,
        region: str,
        metric: Any,
        value: Any,
        lead_day: str = "all",
        n: Any = None,
        model: str = "all",
    ) -> None:
        scalar = _as_float(value)
        metric_name = str(metric).lower()
        count = _as_float(n)
        if metric_name == "n":
            # Sample count: recorded via the `n` column, never as a metric row.
            return
        if scalar is None:
            return
        records.append(
            {
                "model": model,
                "region": region,
                "lead_day": lead_day,
                "variable": variable,
                "metric": metric_name,
                "value": scalar,
                "n": count,
            }
        )

    def _model_split(variable: str, key: Any, is_model: bool) -> tuple[str, str]:
        """Return ``(variable_label, model_value)`` for a model-tier key."""
        if not is_model:
            return variable, "all"
        return (variable, str(key)) if split_models else (f"{variable} [{key}]", "all")

    def _looks_like_day(key: Any) -> bool:
        """True when a nesting key is a forecast-day label rather than a region."""
        text = str(key)
        if text.upper().startswith("D") and text[1:].lstrip("-").isdigit():
            return True
        return text.lstrip("-").isdigit()

    def _count_of(container: Mapping[str, Any]) -> Any:
        for key, value in container.items():
            if str(key).lower() == "n":
                return value
        return None

    for task_name, results in named_results.items():
        if not isinstance(results, Mapping):
            logger.debug("Skipping non-mapping statistics output for '%s'.", task_name)
            continue
        variable = labels.get(task_name, default_label if len(named_results) == 1 else str(task_name))
        for outer_key, outer_value in results.items():
            if not isinstance(outer_value, Mapping):
                # Plain {metric: value} shape.
                count = results.get("n", _count_of(results))
                _emit(variable, "global", outer_key, outer_value, "all", count)
                continue
            if any(_as_float(value) is not None for value in outer_value.values()):
                # Two levels: {region|model: {metric}} (a day tier is three deep).
                is_model = model_set is not None and str(outer_key) in model_set
                label, model_name = _model_split(variable, outer_key, is_model)
                region = "global" if is_model else str(outer_key)
                count = _count_of(outer_value)
                for metric, value in outer_value.items():
                    _emit(label, region, metric, value, "all", count, model_name)
                continue
            # Three or more levels.
            day_tier = all(_looks_like_day(key) for key in outer_value) and any(isinstance(v, Mapping) for v in outer_value.values())
            if day_tier and not (model_set is not None and str(outer_key) in model_set):
                # {region: {day: {metric: value}}}
                for day, day_value in outer_value.items():
                    if not isinstance(day_value, Mapping):
                        continue
                    count = _count_of(day_value)
                    for metric, value in day_value.items():
                        _emit(variable, str(outer_key), metric, value, _day_sort_label(day), count)
                continue
            # {model: {region: {metric: value}}} or {model: {region: {day: {metric}}}}
            label, model_name = _model_split(variable, outer_key, True)
            for region, region_results in outer_value.items():
                if not isinstance(region_results, Mapping):
                    continue
                if any(isinstance(v, Mapping) for v in region_results.values()):
                    for day, day_value in region_results.items():
                        if not isinstance(day_value, Mapping):
                            continue
                        count = _count_of(day_value)
                        for metric, value in day_value.items():
                            _emit(label, str(region), metric, value, _day_sort_label(day), count, model_name)
                    continue
                count = _count_of(region_results)
                for metric, value in region_results.items():
                    _emit(label, str(region), metric, value, "all", count, model_name)

    frame = pd.DataFrame.from_records(records, columns=["model", "region", "lead_day", "variable", "metric", "value", "n"])
    if frame.empty:
        return frame
    # Deterministic ordering: the scorecard's header ordering preserves
    # first-appearance order, so sort day labels numerically here (research R3).
    frame["_day_sort"] = frame["lead_day"].map(_day_sort_key)
    frame = frame.sort_values(["metric", "variable", "model", "region", "_day_sort"], kind="stable").drop(columns="_day_sort")
    return frame.reset_index(drop=True)


_DAY_LABEL_RE = None


def _day_sort_label(day: Any) -> str:
    """Normalize a day-tier key to the canonical zero-padded label."""
    from mdt.tasks.grouped_stats import format_lead_day_label

    try:
        return format_lead_day_label(int(str(day).lstrip("Dd")))
    except (TypeError, ValueError):
        return str(day)


def _day_sort_key(label: Any) -> tuple[int, float, str]:
    """Sort key placing day labels in numeric order ahead of non-day labels."""
    text = str(label)
    if text == "all":
        return (0, 0.0, text)
    candidate = text.lstrip("Dd")
    try:
        return (1, float(candidate), text)
    except (TypeError, ValueError):
        return (2, 0.0, text)


def scale_rows_for_display(
    frame: pd.DataFrame,
    *,
    group_cols: Iterable[str],
    value_col: str = "value",
) -> tuple[pd.Series, pd.Series]:
    """Scale values per row block so mixed units stay visually comparable.

    Delegates to monet-plots: mapping cells into ``[0, 1]`` per colour block is a
    rendering decision, not a workflow one. The raw values are returned
    separately so a cell can still show the true number.
    """
    from monet_plots.verification_frames import scale_values_per_group

    scaled: tuple[pd.Series, pd.Series] = scale_values_per_group(frame, list(group_cols), value_col=value_col)
    return scaled


def scorecard_low_sample_mask(frame: pd.DataFrame, min_n: float) -> pd.Series:
    """Boolean mask of cells resting on fewer than ``min_n`` samples.

    DELEGATES to monet-plots, which owns the "a thin sample must be visible"
    rendering rule. Kept as a thin name so existing callers and configs that
    reference it keep working.
    """
    from monet_plots.verification_frames import low_sample_mask

    mask: pd.Series = low_sample_mask(frame, min_n)
    return mask


def model_delta_table(
    frame: pd.DataFrame,
    reference: str,
    *,
    keep_reference: bool = False,
    metrics: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Per-cell difference between every other model and a reference model.

    Head-to-head comparison is a *configuration* choice: the reference is
    whatever model name the caller supplies (it is not tied to any particular
    pair of models). Each cell becomes ``value(model) - value(reference)`` over
    the same (region, lead_day, variable, metric), so the figure answers "is
    this model better than the reference here?" in one glance.

    Parameters
    ----------
    frame
        Long-format table from :func:`build_statistics_table`.
    reference
        Model name to subtract. Must exist in ``frame["model"]``.
    keep_reference
        Include the reference model's own rows (differences of exactly zero) so
        the figure can show it as a flat baseline row/column.
    metrics
        Optional metric subset; all metrics otherwise.

    Returns
    -------
    pandas.DataFrame
        Same columns as the input, with ``value`` replaced by the difference and
        ``reference_value`` / ``reference_n`` added for transparency.
    """
    if "model" not in frame:
        raise ValueError("Model comparison needs a `model` column; build the table with split_models=True.")
    available = sorted(str(name) for name in frame["model"].unique())
    if available == ["all"]:
        raise ValueError(
            "Model comparison needs a `model` column split per model; build the table with split_models=True "
            "(or omit `compare` on single-model data)."
        )
    if reference not in available:
        raise ValueError(f"Reference model '{reference}' is not in the table; available models: {available}")

    keys = [column for column in ("region", "lead_day", "variable", "metric") if column in frame]
    subset = frame if metrics is None else frame[frame["metric"].isin({str(m).lower() for m in metrics})]

    reference_rows = subset[subset["model"] == reference].rename(columns={"value": "reference_value", "n": "reference_n"})
    if reference_rows.empty:
        raise ValueError(f"Reference model '{reference}' has no rows for the requested cells.")
    baseline = reference_rows.set_index(keys)[["reference_value", "reference_n"]]

    others = subset if keep_reference else subset[subset["model"] != reference]
    merged = others.merge(baseline, left_on=keys, right_index=True, how="inner")
    if merged.empty:
        raise ValueError(
            f"No cell is shared between reference '{reference}' and the other model(s); the comparison needs overlapping regions/leads."
        )
    merged["value"] = merged["value"].astype(float) - merged["reference_value"].astype(float)
    # The difference is only as well-sampled as its weaker side.
    merged["n"] = merged[["n", "reference_n"]].astype(float).min(axis=1)
    return merged.reset_index(drop=True)


def contingency_table(
    frame: pd.DataFrame,
    thresholds: Iterable[float],
    *,
    label: str = "variable",
) -> pd.DataFrame:
    """Count hits/misses/false alarms/correct negatives for each threshold.

    The event is "observed at or above the threshold"; the forecast is "model at
    or above the threshold". Rows carry a ``level`` column so the performance
    diagram can group one point per threshold.
    """
    values = list(thresholds)
    if not values:
        raise ValueError("Performance diagrams need at least one threshold.")
    rows = []
    obs = frame["obs"].to_numpy()
    mod = frame["mod"].to_numpy()
    paired = np.isfinite(obs) & np.isfinite(mod)
    obs = obs[paired]
    mod = mod[paired]
    for threshold in values:
        observed = obs >= float(threshold)
        forecast = mod >= float(threshold)
        rows.append(
            {
                label: f">= {float(threshold):g}",
                "threshold": float(threshold),
                "hits": int(np.count_nonzero(observed & forecast)),
                "misses": int(np.count_nonzero(observed & ~forecast)),
                "false_alarms": int(np.count_nonzero(~observed & forecast)),
                "correct_negatives": int(np.count_nonzero(~observed & ~forecast)),
            }
        )
    return pd.DataFrame.from_records(rows)


def _resolve_regions(data: Any, kwargs: Dict[str, Any]) -> tuple[List[str] | None, str | None]:
    """Resolve an optional ``regions`` request into a concrete list of labels."""
    from mdt.tasks.region_masks import resolve_region_options

    resolved = resolve_region_options(dict(kwargs))
    regions = resolved.pop("regions", None)
    resolved.pop("region_mask_name", None)
    region_var = _region_variable(data)
    if regions is None or region_var is None:
        return None, region_var
    if isinstance(regions, str):
        return None, region_var
    return list(regions), region_var


def _auto_figsize(rows: int, cols: int = 1, *, row_inches: float = 0.22, col_inches: float = 1.7) -> tuple[float, float]:
    """Size a figure so per-group labels stay legible.

    Region-wide figures carry up to 58 groups; a default 6x4 inch canvas makes
    every tick label overlap. Height/width grow with the group counts.
    """
    height = max(4.0, 2.2 + row_inches * max(rows, 1))
    width = max(6.0, 3.0 + col_inches * max(cols, 1))
    return (width, height)


def _drop_empty_groups(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Drop groups whose value column is entirely missing.

    Empty groups would otherwise render as blank rows/cells and their labels
    still consume space.
    """
    for column in columns:
        if column in frame:
            frame = frame[frame[column].notna()]
    return frame


def _filter_frame(frame: pd.DataFrame, region: str) -> pd.DataFrame:
    """Subset a tidy frame to one region label."""
    subset = frame[frame["region"].astype(str) == str(region)]
    return subset.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def plot_ridgeline(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Ridgeline (joyplot) of the error distribution for every region."""
    from monet_plots.plots.ridgeline import RidgelinePlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    group_dim = kwargs.pop("group_dim", "region")
    value = kwargs.pop("value", "error")
    savename = _savename(kwargs, name)

    region_var = kwargs.pop("region_var", None) or _region_variable(data)
    frame = paired_frame(data, obs, mod, region_var or group_dim)
    column = "error" if value in ("error", "diff", "bias") else value
    if column not in frame and column in ("obs", "mod"):
        column = column
    elif column not in frame:
        raise ValueError(f"Ridgeline '{name}': unknown value '{value}'; expected 'error', 'obs' or 'mod'.")

    # Multi-model pairing: one ridge per (group, model) so both models appear in
    # the same figure, instead of the model dimension being silently dropped.
    if "model" in frame and group_dim in frame:
        frame = frame.assign(group=frame[group_dim].astype(str) + " [" + frame["model"].astype(str) + "]")
        group_dim = "group"
    elif "model" in frame and group_dim == "model":
        pass  # already grouped by model

    # One ridge per group: legibility needs height proportional to the count.
    n_groups = int(frame[group_dim].nunique()) if group_dim in frame else 1
    kwargs.setdefault("figsize", _auto_figsize(n_groups, row_inches=0.16))

    plot = RidgelinePlot(
        frame,
        group_dim=group_dim,
        x=column,
        x_range=tuple(kwargs.pop("x_range")) if kwargs.get("x_range") else None,
        scale_factor=kwargs.pop("scale_factor", 1.0),
        overlap=kwargs.pop("overlap", 0.5),
        cmap=kwargs.pop("cmap", "viridis"),
        title=kwargs.pop("title", None) or f"{name}: {column} distribution by {group_dim}",
        bw_method=kwargs.pop("bw_method", None),
        alpha=kwargs.pop("alpha", 0.8),
        quantiles=kwargs.pop("quantiles", None),
        **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
    )
    plot.plot(gradient=kwargs.pop("gradient", True), color_by_group=kwargs.pop("color_by_group", False))
    plot.save(savename)
    plot.close()
    logger.info("Saved ridgeline '%s' to %s", name, savename)
    return savename


def plot_radar(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Radar (spider) chart of normalized skill metrics, one chart per region."""
    from monet_plots.plots.radar import RadarPlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    metrics = list(kwargs.pop("metrics", DEFAULT_RADAR_METRICS))
    max_points = kwargs.pop("max_points", 20_000)
    savename_template = _savename(kwargs, name)
    regions, region_var = _resolve_regions(data, kwargs)
    frame = paired_frame(data, obs, mod, region_var, max_points=max_points)

    targets: List[tuple[str | None, pd.DataFrame]] = []
    if regions and "region" in frame:
        for region in regions:
            subset = _filter_frame(frame, region)
            if subset.empty:
                logger.warning("Radar '%s': region '%s' has no data, skipping.", name, region)
                continue
            targets.append((region, subset))
    else:
        targets.append((None, frame))

    saved: List[str] = []
    for label_region, subset in targets:
        if "model" in subset and subset["model"].nunique() > 1:
            # One polar chart with every model as its own series: monet-plots
            # normalizes each model's metrics through compute_radar_metrics.
            import xarray as xr
            from monet_plots.verification_metrics import compute_radar_metrics

            series = []
            for model_name, model_frame in subset.groupby("model"):
                series.append(compute_radar_metrics(model_frame["obs"], model_frame["mod"], metrics=metrics).assign_coords(model=str(model_name)))
            metrics_data = xr.concat(series, dim="model")
            plot = RadarPlot(
                metrics_data=metrics_data,
                metrics=metrics,
                **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
            )
        else:
            plot = RadarPlot(
                data=subset,
                obs_col="obs",
                mod_cols="mod",
                metrics=metrics,
                **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
            )
        plot.plot()
        heading = kwargs.get("title") or name
        if getattr(plot, "ax", None) is not None:
            plot.ax.set_title(f"{heading}{f' - {label_region}' if label_region else ''}")
        target = savename_template.replace("{region}", str(label_region).replace(" ", "_")) if label_region else savename_template
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        plot.save(target)
        plot.close()
        saved.append(target)
        logger.info("Saved radar '%s' to %s", name, target)
    return saved


def plot_performance(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Roebber performance diagram for thresholded events, one panel per region."""
    from monet_plots.plots.performance_diagram import PerformanceDiagramPlot

    kwargs = dict(kwargs)
    obs = kwargs.pop("obs_var", "obs")
    mod = kwargs.pop("mod_var", "mod")
    thresholds = kwargs.pop("thresholds", kwargs.pop("threshold", None))
    if thresholds is None:
        raise ValueError(f"Performance diagram '{name}' requires 'thresholds' (event definition).")
    if np.isscalar(thresholds):
        thresholds = [thresholds]
    label = kwargs.pop("label", "level")
    max_points = kwargs.pop("max_points", 200_000)
    savename_template = _savename(kwargs, name)
    regions, region_var = _resolve_regions(data, kwargs)
    frame = paired_frame(data, obs, mod, region_var, max_points=max_points)

    targets: List[tuple[str | None, pd.DataFrame]] = []
    if regions and "region" in frame:
        for region in regions:
            subset = _filter_frame(frame, region)
            if subset.empty:
                logger.warning("Performance diagram '%s': region '%s' has no data, skipping.", name, region)
                continue
            targets.append((region, subset))
    else:
        targets.append((None, frame))

    saved: List[str] = []
    for label_region, subset in targets:
        if "model" in subset and subset["model"].nunique() > 1:
            # One point per (model, threshold); legend distinguishes models.
            table = pd.concat(
                [
                    contingency_table(model_frame, thresholds, label=label).assign(model=str(model_name))
                    for model_name, model_frame in subset.groupby("model")
                ],
                ignore_index=True,
            )
            plot = PerformanceDiagramPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
            plot.plot(
                table,
                counts_cols=["hits", "misses", "false_alarms", "correct_negatives"],
                label_col="model",
                title=kwargs.get("title") or f"{name}{f' - {label_region}' if label_region else ''}",
            )
        else:
            table = contingency_table(subset, thresholds, label=label)
            plot = PerformanceDiagramPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
            plot.plot(
                table,
                counts_cols=["hits", "misses", "false_alarms", "correct_negatives"],
                label_col=label,
                title=kwargs.get("title") or f"{name}{f' - {label_region}' if label_region else ''}",
            )
        target = savename_template.replace("{region}", str(label_region).replace(" ", "_")) if label_region else savename_template
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        plot.save(target)
        plot.close()
        saved.append(target)
        logger.info("Saved performance diagram '%s' to %s", name, target)
    return saved


def plot_scorecard(name: str, named_results: Mapping[str, Any], kwargs: Dict[str, Any]) -> Any:
    """Scorecard from statistics results, single-tier or hierarchical.

    Single-tier: region x variable (or region x metric) coloured by one metric.

    Hierarchical (feature 003): ``col_groups``/``row_groups`` name the outer
    tiers, e.g. columns region ▸ forecast day and rows statistic ▸ variable. In
    that mode every metric is kept (the metric IS a tier), colour is scaled per
    row block so mixed units stay comparable, and low-sample cells are marked.

    ``layout: metviewer`` selects the METviewer-style table for any scorecard:
    the nested renderer with tiers derived from the data when the config names
    none, a value printed in every cell, and colour scaled per row block. It is
    opt-in because the default single-tier rendering is a documented contract
    (feature 003 SC-005).
    """
    from monet_plots.plots.scorecard import ScorecardPlot

    kwargs = dict(kwargs)
    # `value` in the config means "this scorecard is about ONE statistic"; the
    # metric name itself is also accepted so either spelling works.
    explicit_metric = "value" in kwargs or "metric" in kwargs
    metric = str(kwargs.pop("value", kwargs.pop("metric", DEFAULT_SCORECARD_METRIC))).lower()
    layout = str(kwargs.pop("layout", kwargs.pop("scorecard_style", "default"))).lower()
    metviewer_layout = layout in {"metviewer", "nested", "hierarchical", "auto"}
    # An explicitly configured `y` axis is a layout decision and outranks the
    # defaults/derivation below. Read it before popping the key.
    explicit_y = "y" in kwargs
    x_col = kwargs.pop("x", None)
    y_col = kwargs.pop("y", "region")
    row_groups = kwargs.pop("row_groups", None)
    col_groups = kwargs.pop("col_groups", None)
    labels = kwargs.pop("labels", None)
    models = kwargs.pop("models", None)
    # Head-to-head comparison is configurable: `compare` names the reference
    # model (any model present in the data), and `split_models` exposes the
    # model tier as its own column instead of folding it into the label.
    compare = kwargs.pop("compare", None)
    split_models = bool(kwargs.pop("split_models", compare is not None or "model" in {*(row_groups or []), *(col_groups or [])}))
    keep_reference = bool(kwargs.pop("keep_reference", False))
    compare_metrics = kwargs.pop("compare_metrics", None)
    min_n = float(kwargs.pop("min_n", DEFAULT_MIN_SAMPLES))
    normalize = str(kwargs.pop("normalize", "auto")).lower()
    savename = _savename(kwargs, name)

    table = build_statistics_table(named_results, labels, models=models, split_models=split_models)
    if table.empty:
        raise ValueError(f"Scorecard '{name}': no statistics values were available to plot.")

    compare_note = ""
    if compare is not None:
        table = model_delta_table(table, str(compare), keep_reference=keep_reference, metrics=compare_metrics)
        compare_note = f" - difference vs {compare}"
        if not (row_groups or col_groups):
            # A difference collapses the model tier, so give the figure the
            # hierarchical layout it was designed for unless the config says
            # otherwise. Units differ per variable, hence the metric tier.
            spans_leads = "lead_day" in table and table["lead_day"].nunique() > 1
            row_groups = ["metric"]
            y_col = "variable"
            if spans_leads:
                col_groups = ["region"]
                x_col = x_col or "lead_day"
            else:
                col_groups = None
                x_col = "region"
        # A delta of a lower-is-better score is negative when better.
        kwargs.setdefault("center", 0.0)
        kwargs.setdefault("cmap", "RdBu_r")

    hierarchical = bool(row_groups or col_groups)
    if metviewer_layout:
        # A single-statistic request still has to name the statistic, so filter
        # the table before deriving tiers; otherwise the metric tier would
        # advertise statistics this figure deliberately excluded.
        if explicit_metric and "metric" in table.columns and metric in set(table["metric"]):
            table = table[table["metric"] == metric].reset_index(drop=True)
            if table.empty:
                raise ValueError(f"Scorecard '{name}': metric '{metric}' is not present in the statistics.")
        if not hierarchical:
            # Derive the tiers the config did not spell out. Explicit
            # `row_groups`/`col_groups` always win; anything unnamed is filled
            # from what the table actually carries.
            x_col, y_col, row_groups, col_groups = _metviewer_tiers(table, x_col=x_col, y_col=y_col)
        hierarchical = True

    if hierarchical:
        if x_col is None:
            x_col = "lead_day"
        if y_col == "region" and not explicit_y:
            # Default feature-003 layout: regions become the column tier, so
            # the row axis carries the statistic/variable tiers. An EXPLICIT
            # `y: region` (a region-by-statistic table) must be honoured, or
            # the figure silently loses its region rows.
            y_col = "variable"
        subset = _prepare_hierarchical_table(name, table, x_col=x_col, y_col=y_col, row_groups=row_groups, col_groups=col_groups)
        # `center: null` in YAML (or an explicit None) means "use the layout
        # default"; passing None straight through makes the renderer subtract a
        # NoneType from the cell values.
        center = kwargs.get("center")
        if center is None:
            center = 0.5 if normalize in {"row", "auto"} else 0.0
        annot_cols = None
        if normalize in {"row", "auto"}:
            subset = subset.copy()
            scaled, raw = scale_rows_for_display(subset, group_cols=[*(row_groups or []), y_col])
            subset["value"] = scaled
            subset["raw"] = raw
            annot_cols = ["raw"]
            logger.info("Scorecard '%s': colour scaled per row block to keep mixed units comparable.", name)
        low_sample = scorecard_low_sample_mask(subset, min_n)
        if low_sample.any():
            subset["low_sample"] = low_sample
            logger.info(
                "Scorecard '%s': %d cell(s) rest on fewer than %g samples and are marked.",
                name,
                int(low_sample.sum()),
                min_n,
            )
        kwargs.setdefault(
            "figsize",
            _auto_figsize(
                int(subset[y_col].nunique()) * max(1, len(row_groups or []) or 1),
                int(subset[x_col].nunique()),
                row_inches=0.55,
                col_inches=0.85,
            ),
        )
        plot = ScorecardPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
        tiers = " / ".join([*list(row_groups or []), y_col])
        column_tiers = " / ".join([*list(col_groups or []), x_col])
        plot.plot(
            subset,
            x_col=x_col,
            y_col=y_col,
            val_col="value",
            col_groups=col_groups,
            row_groups=row_groups,
            annot_cols=annot_cols,
            cmap=kwargs.get("cmap", "RdBu_r"),
            center=center,
            title=kwargs.get("title") or f"{name}: {tiers} by {column_tiers}{compare_note}",
            units=None,
            lower_is_better=kwargs.get("lower_is_better"),
        )
        plot.save(savename)
        plot.close()
        logger.info("Saved hierarchical scorecard '%s' to %s", name, savename)
        return savename

    if x_col is None:
        # One statistics task carries a single variable label, so a
        # variable-by-region grid would be one column wide. Default to
        # region x metric there and to variable x region when comparing tasks.
        x_col = "variable" if table["variable"].nunique() > 1 else "metric"
    subset = table[table["metric"] == metric]
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': metric '{metric}' not present; available: {sorted(table['metric'].unique())}")
    if x_col == "metric" and y_col == "region":
        # A region x metric grid colours every cell by metric, so the metric
        # filter would leave one column. Keep every metric but exactly one
        # variable: pivoting (region, metric) with several variables would
        # collide on the index.
        variables = list(table["variable"].unique())
        subset = table[table["variable"] == variables[0]]
        if len(variables) > 1:
            logger.info(
                "Scorecard '%s': region x metric grid uses variable '%s' (of %d); pass `labels` or one statistics input to choose.",
                name,
                variables[0],
                len(variables),
            )

    subset = _drop_empty_groups(subset, ["value"])
    if subset.empty:
        raise ValueError(f"Scorecard '{name}': every cell for metric '{metric}' is missing.")
    subset = _drop_empty_groups(subset, [x_col, y_col])

    # Mixed units (kelvin, pascal, m/s) cannot share one colour scale: 20,000 Pa
    # would flatten 3 K to a single shade. Scaling each column to [0, 1] keeps
    # the colour meaningful per variable while the annotation still shows the
    # real value.
    if normalize == "auto":
        normalize = "column" if x_col == "variable" and subset["variable"].nunique() > 1 else "none"
    annot_cols = kwargs.pop("annot_cols", None)
    center = kwargs.get("center")
    if normalize == "column":
        subset = subset.copy()
        subtitle_scaled, subtitle_raw = scale_rows_for_display(subset, group_cols=[x_col])
        subset["value"] = subtitle_scaled
        subset["raw"] = subtitle_raw
        annot_cols = annot_cols or ["raw"]
        if center is None:
            center = 0.5
        logger.info("Scorecard '%s': colour scaled per %s to keep mixed units comparable.", name, x_col)

    kwargs.setdefault("figsize", _auto_figsize(int(subset[y_col].nunique()), int(subset[x_col].nunique())))

    plot = ScorecardPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
    plot.plot(
        subset,
        x_col=x_col,
        y_col=y_col,
        val_col="value",
        annot_cols=annot_cols,
        cmap=kwargs.get("cmap", "RdBu_r"),
        center=0.0 if center is None else center,
        title=kwargs.get("title") or f"{name}: {metric.upper()} by {y_col} and {x_col}",
        units=kwargs.get("units"),
        lower_is_better=kwargs.get("lower_is_better"),
    )
    plot.save(savename)
    plot.close()
    logger.info("Saved scorecard '%s' to %s", name, savename)
    return savename


def plot_soccer(name: str, named_results: Mapping[str, Any], kwargs: Dict[str, Any]) -> Any:
    """Soccer (goal) diagram from uncertainty results: bias vs centered error.

    The EVS/EMC evaluation staple: each point is one (model, variable, region)
    score pair plotted as normalized bias against centered RMSE, inside goal
    and criteria boxes. Consumes the same ``unc_*`` rows as the METviewer
    scorecards — ``mb`` supplies the bias axis, ``crmse`` the error axis — so
    the diagram and the significance table can never disagree.
    """
    from monet_plots.plots.soccer import SoccerPlot

    kwargs = dict(kwargs)
    labels = kwargs.pop("labels", None) or {}
    savename = _savename(kwargs, name)
    models = kwargs.pop("models", None)
    regions = kwargs.pop("regions", None)
    bias_metric = str(kwargs.pop("bias_metric", "mb"))
    error_metric = str(kwargs.pop("error_metric", "crmse"))

    if isinstance(named_results, Mapping) and "rows" in named_results:
        named_results = {name: named_results}
    frame = build_uncertainty_table(named_results, labels)
    if frame.empty:
        raise ValueError(f"Soccer plot '{name}': no uncertainty cells were available.")
    if models is not None:
        wanted = [str(m) for m in ([models] if isinstance(models, str) else list(models))]
        frame = frame[frame["model"].astype(str).isin(wanted)]
    if regions is not None and "region" in frame:
        wanted = [str(r) for r in ([regions] if isinstance(regions, str) else list(regions))]
        frame = frame[frame["region"].astype(str).isin(wanted)]

    keys = [key for key in ("variable", "region") if key in frame]
    # Each model's OWN scores (not the pair difference): the bootstrap records
    # forecast_score for the compared model and control_score for the reference,
    # so both models appear as points, as in the EVS goal diagrams.
    if {"forecast_score", "control_score"} <= set(frame.columns) and "reference" in frame:
        parts = []
        for who, score_col in (("model", "forecast_score"), ("reference", "control_score")):
            part = frame.pivot_table(index=[who, *keys], columns="metric", values=score_col, aggfunc="first")
            part = part.reset_index().rename(columns={who: "model"})
            parts.append(part)
        wide = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["model", *keys])
        wide = wide.set_index(["model", *keys])
    else:
        wide = frame.pivot_table(index=["model", *keys], columns="metric", values="value", aggfunc="first")
    missing = [metric for metric in (bias_metric, error_metric) if metric not in wide.columns]
    if missing:
        raise ValueError(
            f"Soccer plot '{name}': metrics {missing} not in the uncertainty results; "
            f"available: {sorted(map(str, wide.columns))}. Add them to the task's metrics list."
        )
    points = pd.DataFrame(
        {
            "bias": wide[bias_metric].astype(float),
            "error": wide[error_metric].astype(float),
        }
    ).dropna()
    if points.empty:
        raise ValueError(f"Soccer plot '{name}': no cell carries both {bias_metric} and {error_metric}.")
    points["label"] = [" / ".join(str(part) for part in index) for index in points.index]
    points = points.reset_index(drop=True)

    plot = SoccerPlot(
        points,
        bias_col="bias",
        error_col="error",
        label_col="label",
        goal=kwargs.get("goal"),
        criteria=kwargs.get("criteria"),
        **{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")},
    )
    plot.plot()
    plot.ax.set_xlabel(f"{bias_metric.upper()} (model - obs)")
    plot.ax.set_ylabel(f"{error_metric.upper()} (centered)")
    if kwargs.get("title"):
        plot.ax.set_title(kwargs["title"])
    plot.save(savename)
    plot.close()
    logger.info("Saved soccer plot '%s' to %s", name, savename)
    return savename


def plot_temporal_scorecard(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Scorecard over VALID TIME from paired data: one metric, rows = regions.

    The EVS time-series scorecard: each column is a day (or other period), each
    row a region (or variable), and the cell the chosen statistic for that
    period. Binning/aggregation is monet-stats/monet-plots territory; MDT only
    selects the samples and hands over the long frame.
    """
    from monet_plots.plots.temporal_scorecard import TemporalScorecardPlot

    kwargs = dict(kwargs)
    savename = _savename(kwargs, name)
    obs = kwargs.pop("obs_var", kwargs.pop("var1", "obs"))
    mod = kwargs.pop("mod_var", kwargs.pop("var2", "mod"))
    metric = str(kwargs.pop("value", kwargs.pop("metric", "rmse"))).lower()
    freq = str(kwargs.pop("freq", "D"))
    y_col = str(kwargs.pop("y", "region"))

    frame = paired_frame(data, str(obs), str(mod), kwargs.pop("region_var", None) or y_col)
    if "time" not in frame:
        raise ValueError(f"Temporal scorecard '{name}': paired data carries no valid-time coordinate.")
    frame["time"] = pd.to_datetime(frame["time"]).dt.floor(freq)

    from monet_stats import error_metrics

    func = {"rmse": error_metrics.RMSE, "mae": error_metrics.MAE, "mb": error_metrics.MB, "bias": error_metrics.MB}.get(metric)
    if func is None:
        raise ValueError(f"Temporal scorecard '{name}': metric '{metric}' not supported; choose rmse/mae/mb.")
    rows = []
    for (period, group_key), subset in frame.groupby(["time", y_col], sort=True):
        value = float(func(subset["obs"].to_numpy(), subset["mod"].to_numpy()))
        rows.append({"time": period, y_col: str(group_key), "value": value})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"Temporal scorecard '{name}': no samples to aggregate.")

    plot = TemporalScorecardPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
    plot.plot(
        table,
        time_col="time",
        y_col=y_col,
        val_col="value",
        frequency=freq,
        cmap=kwargs.get("cmap", "YlOrRd"),
        title=kwargs.get("title") or f"{name}: {metric.upper()} by valid time",
        units=kwargs.get("units"),
    )
    plot.save(savename)
    plot.close()
    logger.info("Saved temporal scorecard '%s' to %s", name, savename)
    return savename


def plot_spatial_comparison(name: str, data: Any, kwargs: Dict[str, Any]) -> Any:
    """Side-by-side model | observation | difference maps for one valid time.

    The EVS/EMC case-study panel: a synoptic look at where the model field
    departs from the gridded reference. Consumes a GRIDDED pairing (both sides
    on one grid); ``time`` selects the valid time (default: the middle one).
    """
    import xarray as xr
    from monet_plots.plots.spatial_comparison import SpatialComparisonPlot

    kwargs = dict(kwargs)
    savename = _savename(kwargs, name)
    obs = kwargs.pop("obs_var", kwargs.pop("var1", None))
    mod = kwargs.pop("mod_var", kwargs.pop("var2", None))
    when = kwargs.pop("time", None)
    if not obs or not mod:
        raise ValueError(f"Spatial comparison '{name}' needs obs_var/mod_var.")
    if not isinstance(data, xr.Dataset) or "time" not in data.dims:
        raise ValueError(f"Spatial comparison '{name}' needs a gridded pairing with a time dimension.")
    from mdt.utils import resolve_model_role

    mod = resolve_model_role(data, str(mod))
    if when is None:
        # The middle valid time is the default case-study snapshot, but the
        # reference analysis may cover fewer days than the forecast leads
        # reach (ERA5 two days vs day-5 leads): the middle time can then have
        # an all-NaN observation side. Pick the time nearest the middle where
        # BOTH sides carry finite values.
        other_dims = [d for d in data.dims if d != "time"]
        obs_finite = cast(xr.DataArray, np.isfinite(data[str(obs)])).any(dim=other_dims).values
        mod_finite = cast(xr.DataArray, np.isfinite(data[mod])).any(dim=other_dims).values
        usable = np.flatnonzero(obs_finite & mod_finite)
        if usable.size == 0:
            raise ValueError(
                f"Spatial comparison '{name}': no valid time has finite values on both sides; "
                "check the observation window covers the model valid times."
            )
        middle = data.sizes["time"] // 2
        pick = int(usable[np.argmin(np.abs(usable - middle))])
        snapshot = data.isel(time=pick)
    else:
        snapshot = data.sel(time=when, method="nearest")
    obs_da = snapshot[str(obs)]
    mod_da = snapshot[mod]
    plot = SpatialComparisonPlot(
        obs_da,
        mod_da,
        **{k: v for k, v in kwargs.items() if k in ("kind", "x", "y", "size", "aspect", "style", "projection")},
    )
    plot.plot(
        **{k: v for k, v in kwargs.items() if k in ("cmap", "vmin", "vmax", "bias_limit", "bias_norm", "norm")},
    )
    if kwargs.get("title"):
        plot.fig.suptitle(kwargs["title"])
    plot.save(savename)
    plot.close()
    logger.info("Saved spatial comparison '%s' to %s", name, savename)
    return savename


def plot_metviewer_scorecard(name: str, named_results: Mapping[str, Any], kwargs: Dict[str, Any]) -> Any:
    """METviewer-style scorecard: a bordered table of paired score DIFFERENCES.

    This drives monet-plots' dedicated METviewer renderer (``metviewer_style``).
    Per the METviewer user guide (``<stat>DIFF</stat>``), each cell is the
    difference between two models' scores for one statistic — one row per
    statistic x variable for the model pair — NOT either model's own score
    against observations. Cells are direction-adjusted so a negative value means
    the forecast model is better; fills and markers show whether that difference
    is significant (green = significantly better, pink = significantly worse,
    `?` where the interval could not be estimated).

    Consumes *uncertainty* statistics (see :mod:`mdt.tasks.uncertainty`): the
    renderer needs ``value`` (the difference) alongside ``effect``/``lower``/
    ``upper``/``status`` and ``significance_strength`` for every cell.
    """
    from monet_plots.plots.scorecard import ScorecardPlot

    kwargs = dict(kwargs)
    labels = kwargs.pop("labels", None) or {}
    x_col = kwargs.pop("x", None)
    y_col = kwargs.pop("y", None)
    row_groups = kwargs.pop("row_groups", None)
    col_groups = kwargs.pop("col_groups", None)
    confidence_level = kwargs.pop("confidence_level", None)
    show_significance = bool(kwargs.pop("show_significance", True))
    min_n = kwargs.pop("min_n", None)
    savename = _savename(kwargs, name)

    # A single-input task hands over the raw result ({"rows": [...]}) rather than
    # a {task_name: result} mapping; wrap it so the frame builder sees one task.
    if isinstance(named_results, Mapping) and "rows" in named_results:
        named_results = {name: named_results}

    frame = build_uncertainty_table(named_results, labels)
    if frame.empty:
        raise ValueError(f"METviewer scorecard '{name}': no uncertainty cells were available to plot.")

    # Optional metric selection: the uncertainty task computes several statistics
    # in one pass (one bootstrap each), and a figure may show only some of them.
    wanted = kwargs.pop("metrics", None) or kwargs.pop("value", None)
    if wanted is not None and "metric" in frame:
        wanted = [str(item).lower() for item in ([wanted] if isinstance(wanted, str) else list(wanted))]
        selected = frame[frame["metric"].astype(str).str.lower().isin(wanted)]
        if selected.empty:
            raise ValueError(f"METviewer scorecard '{name}': metrics {wanted} not present; available: {sorted(frame['metric'].unique())}")
        frame = selected.reset_index(drop=True)

    if min_n is not None and "n" in frame:
        # A cell resting on a handful of pairs cannot support a claim either
        # way; mark it unavailable rather than significant.
        thin = frame["n"].astype(float) < float(min_n)
        if thin.any():
            frame.loc[thin, "status"] = "insufficient samples"
            logger.info("METviewer scorecard '%s': %d cell(s) marked insufficient (<%s samples).", name, int(thin.sum()), min_n)

    x_col, y_col, row_groups, col_groups = _metviewer_style_axes(
        frame,
        x_col=x_col,
        y_col=y_col,
        row_groups=row_groups,
        col_groups=col_groups,
    )

    # Numeric axes keep the renderer's pivoting well-defined; day labels are
    # already formatted (D00..) upstream and must not be re-parsed.
    # METviewer DIFF semantics: state the pair and the sign convention on the
    # figure itself, so a reader never has to guess what a cell measures.
    subtitle = kwargs.get("subtitle")
    if subtitle is None and {"model", "reference"} <= set(frame.columns):
        pairs = frame[["model", "reference"]].drop_duplicates()
        if len(pairs) == 1:
            forecast, reference = pairs.iloc[0]
            subtitle = f"cells: {forecast} - {reference} (negative = {forecast} better); mb compares |bias|"
        else:
            subtitle = "cells: model - reference (negative = model better); mb compares |bias|"
    plot = ScorecardPlot(**{k: v for k, v in kwargs.items() if k in ("figsize", "style", "dpi")})
    plot.plot(
        frame,
        x_col=x_col,
        y_col=y_col,
        val_col="value",
        row_groups=row_groups or None,
        col_groups=col_groups or None,
        effect_col="effect",
        lower_col="lower",
        upper_col="upper",
        status_col="status",
        sig_strength_col="significance_strength" if "significance_strength" in frame else None,
        show_significance=show_significance,
        confidence_level=confidence_level,
        metviewer_style=True,
        title=kwargs.get("title") or f"{name}: score difference vs reference",
        subtitle=subtitle,
        date_range=kwargs.get("date_range"),
        units=kwargs.get("units"),
        annot=bool(kwargs.get("annot", True)),
    )
    plot.save(savename)
    plot.close()
    logger.info("Saved METviewer scorecard '%s' to %s", name, savename)
    return savename


def build_uncertainty_table(
    named_results: Mapping[str, Any],
    labels: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Flatten uncertainty results into the long frame the scorecard renderer wants.

    Each uncertainty task returns ``{"rows": [...]}`` with one row per
    (variable, metric, model, region, lead_day) cell carrying the score plus its
    paired-difference interval. The concatenation is a renderer-input concern and
    lives in monet-plots; MDT only supplies the per-task labels.
    """
    from monet_plots.verification_frames import scorecard_frame_from_rows

    frame: pd.DataFrame = scorecard_frame_from_rows(named_results, labels)
    return frame


def plot_statsmap(name: str, results: Any, kwargs: Dict[str, Any]) -> Any:
    """Map a *field* statistic (e.g. per-cell RMSE) produced by a statistics task.

    Region-filtered statistics return a field per region, so a ``{region}``
    placeholder in ``savename`` yields one map per region; otherwise the first
    matching field is mapped once.
    """
    import xarray as xr

    from mdt.tasks.plotting import _generate_static_plot

    kwargs = dict(kwargs)
    metric = str(kwargs.pop("value", kwargs.pop("metric", DEFAULT_SCORECARD_METRIC))).lower()

    def _find(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                if str(key).lower() == metric:
                    return value
            return None
        return obj

    field = _find(results)
    savename = kwargs.get("savename") or f"{name}.png"

    # Region-nested output: {region: {metric: field}}.
    if field is None and isinstance(results, Mapping):
        per_region = {str(region): _find(values) for region, values in results.items() if isinstance(values, Mapping)}
        per_region = {region: value for region, value in per_region.items() if value is not None}
        if per_region and "{region}" in str(savename):
            saved: List[str] = []
            for region, value in per_region.items():
                region_kwargs = {**kwargs, "savename": str(savename).replace("{region}", region.replace(" ", "_"))}
                saved.append(_generate_static_plot(f"{name}_{region}", "spatial", value, region_kwargs))
            return saved
        if per_region:
            field = next(iter(per_region.values()))

    if field is None:
        raise ValueError(f"Statistics map '{name}': metric '{metric}' not found in the statistics output.")
    if not isinstance(field, xr.DataArray):
        raise ValueError(f"Statistics map '{name}': metric '{metric}' is not a field (no spatial dimensions).")

    kwargs.setdefault("title", f"{name}: {metric.upper()}")
    return _generate_static_plot(name, "spatial", field, kwargs)


#: Dispatch table for the figure families this module owns.
_BUILDERS = {
    "ridgeline": plot_ridgeline,
    "radar": plot_radar,
    "performance": plot_performance,
    "scorecard": plot_scorecard,
    "statsmap": plot_statsmap,
    "metviewer": plot_metviewer_scorecard,
    "soccer": plot_soccer,
    "temporalscorecard": plot_temporal_scorecard,
    "spatialcomparison": plot_spatial_comparison,
}

#: Alternative spellings accepted by ``generate_verification_plot``. Kept out of
#: ``_BUILDERS`` so that mapping stays one-to-one with ``VERIFICATION_PLOT_TYPES``.
_PLOT_TYPE_ALIASES = {
    "metviewerscorecard": "metviewer",
    "significance": "metviewer",
}


def generate_verification_plot(
    name: str,
    plot_type: str,
    input_data: Any,
    kwargs: Dict[str, Any] | None = None,
    *,
    named_inputs: Mapping[str, Any] | None = None,
) -> Any:
    """Route an aggregate verification figure to its builder.

    Parameters
    ----------
    name
        Task name used for default filenames and titles.
    plot_type
        One of :data:`VERIFICATION_PLOT_TYPES`.
    input_data
        Paired data (ridgeline, radar, performance) or statistics results
        (scorecard, statsmap).
    kwargs
        Task kwargs; ``savename`` supports a ``{region}`` placeholder.
    named_inputs
        For multi-input scorecards: ``{task_name: results}``. When absent and
        ``input_data`` is a mapping of results, ``input_data`` is used directly.
    """
    key = str(plot_type).lower().replace("_", "").replace("-", "")
    key = _PLOT_TYPE_ALIASES.get(key, key)
    builder = _BUILDERS.get(key)
    if builder is None:
        raise ValueError(f"Unknown verification plot type '{plot_type}'; expected one of {sorted(VERIFICATION_PLOT_TYPES)}.")

    # Import monet_plots once, serialized: worker threads must never trigger a
    # concurrent first import (that raises _DeadlockError and leaves modules
    # unregistered).
    from mdt.tasks.plotting import _load_plot_modules

    _load_plot_modules()

    kwargs = dict(kwargs or {})
    if named_inputs:
        return builder(name, named_inputs, kwargs)
    return builder(name, input_data, kwargs)
