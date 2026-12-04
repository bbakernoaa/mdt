import logging
from typing import Any, Dict, Optional, Union, cast

import numpy as np
import pandas as pd
import xarray as xr

from mdt.utils import to_xarray, update_history

# Monet pairing is usually handled by `monet.models.*` or `monet.obs.*` depending on the object,
# or through `monet.util.interp_util` regridding.

logger = logging.getLogger(__name__)


def _harmonize_spatial_coordinates(
    data: Union[xr.Dataset, xr.DataArray],
) -> Union[xr.Dataset, xr.DataArray]:
    """Normalize spatial coordinate aliases on paired xarray outputs."""
    out: Union[xr.Dataset, xr.DataArray] = data

    has_lat_lon = "lat" in out.coords and "lon" in out.coords
    has_latitude_longitude = "latitude" in out.coords and "longitude" in out.coords

    # Prefer canonical 1D lat/lon axes when available.
    if has_lat_lon and has_latitude_longitude:
        lat = out.coords["lat"]
        lon = out.coords["lon"]
        latitude = out.coords["latitude"]
        longitude = out.coords["longitude"]
        if lat.ndim == 1 and lon.ndim == 1 and latitude.ndim == 2 and longitude.ndim == 2:
            out = out.drop_vars(["latitude", "longitude"])
            return out

    # Provide lat/lon aliases when only latitude/longitude exist as 1D coords.
    if not has_lat_lon and has_latitude_longitude:
        latitude = out.coords["latitude"]
        longitude = out.coords["longitude"]
        if latitude.ndim == 1 and longitude.ndim == 1:
            out = out.assign_coords(lat=latitude, lon=longitude)

    return out


def _drop_duplicate_time_entries(
    data: Union[xr.Dataset, xr.DataArray],
    name: str,
    role: str,
) -> Union[xr.Dataset, xr.DataArray]:
    """Drop duplicate time entries that break xarray alignment during pairing."""
    # Never drop duplicate time entries for point observation datasets (non-gridded)
    if "y" not in data.dims and "x" not in data.dims:
        return data

    if "time" in data.indexes:
        time_index = data.indexes["time"]
        dup_count = int(time_index.duplicated().sum())
        if dup_count > 0:
            if isinstance(data, xr.Dataset) and {"forecast_reference_time", "lead_time"}.issubset(data.coords):
                logger.info(
                    "Dataset '%s' has %d repeated valid times from distinct forecast cycles/leads; preserving all forecast records.",
                    name,
                    dup_count,
                )
                return data
            logger.warning(
                "Dataset '%s' %s contains %d duplicate time values; keeping first occurrence.",
                name,
                role,
                dup_count,
            )
            keep_mask = ~time_index.duplicated(keep="first")
            return data.isel(time=keep_mask)
    return data


def _lead_day_from_hours(hours: float) -> int:
    """Whole-day bin for a forecast lead, using round-half-up (data-model.md §1).

    A 12-hour lead bins to Day 1, a 36-hour lead to Day 2. With daily leads the
    rule is exact; it only matters for sub-daily leads, where stating the rule is
    what keeps reports reproducible.

    Parameters
    ----------
    hours : float
        Forecast lead in hours.

    Returns
    -------
    int
        Whole-day bin.
    """
    return int(np.floor(float(hours) / 24.0 + 0.5))


def _source_lead_coordinate(
    data: Union[xr.Dataset, xr.DataArray],
) -> tuple[str | None, str | None]:
    """Locate canonical lead and reference-time coordinates on a source dataset.

    Format-agnostic by construction (FR-014): MDT's loaders canonicalise forecast
    roles for *any* xarray-readable source (``time_axis`` declaration, CF
    ``standard_name``, or known aliases), so this only looks for the canonical
    names plus the common spellings a reader may leave behind.

    Parameters
    ----------
    data
        Model dataset about to be paired.

    Returns
    -------
    tuple
        ``(lead_name, reference_name)``, each ``None`` when absent.
    """
    if not isinstance(data, xr.Dataset):
        return None, None
    lead_name = next((n for n in ("lead_time", "lead_hours", "forecast_period", "step") if n in data.variables), None)
    reference_name = next((n for n in ("forecast_reference_time", "reference_time") if n in data.variables), None)
    return lead_name, reference_name


def _lead_partitions(
    source: Union[xr.Dataset, xr.DataArray],
) -> Optional[list]:
    """Split a multi-cycle forecast source into per-lead subsets.

    Overlapping cycles produce a *repeating* valid-time axis: with daily leads, a
    24 h lead from one cycle lands on the same valid time as the 0 h lead of the
    next. Monet's pairing resolves the nearest model time with
    ``sel(method="nearest")``, which pandas rejects on a non-unique index.

    Within a single lead the valid times are unique again, so splitting by lead
    keeps every sample (unlike dropping duplicates, which would quietly bias the
    sample towards short leads) and is what the lead-time statistics need anyway.

    Parameters
    ----------
    source
        Model dataset about to be paired.

    Returns
    -------
    list of xarray.Dataset or None
        One dataset per lead value, or ``None`` when the source has a unique
        valid-time index (nothing to split) or carries no lead coordinate.
    """
    if not isinstance(source, xr.Dataset) or "time" not in source.coords:
        return None
    lead_name, _reference_name = _source_lead_coordinate(source)
    if lead_name is None:
        return None
    time_index = source.indexes.get("time")
    if time_index is None or time_index.is_unique:
        return None
    lead = source[lead_name]
    if lead.dims != ("time",) or lead.size != time_index.size:
        return None

    values = np.atleast_1d(lead.values)
    partitions: list = []
    for value in sorted({v for v in values.tolist()}):
        mask = values == value
        if not mask.any():
            continue
        subset = source.isel({"time": mask})
        subset_index = subset.indexes.get("time")
        # A lead group only helps when it actually removes the duplicates.
        if subset_index is not None and subset_index.is_unique:
            partitions.append(subset)
    return partitions if len(partitions) > 1 else None


def _attach_lead_labels(
    paired: Union[xr.Dataset, xr.DataArray],
    source: Union[xr.Dataset, xr.DataArray],
    matched_index: np.ndarray,
    name: str,
) -> Union[xr.Dataset, xr.DataArray]:
    """Attach the matched model record's forecast lead to every paired sample.

    Pairing re-indexes onto observation times, so the lead of the record actually
    used cannot be recovered afterwards (research R1). ``matched_index`` is the
    nearest-match index computed for the time tolerance; it selects the model
    record whose lead describes this sample.

    Adds, on the paired sample axis:

    ``lead_hours``
        Exact lead of the matched record, in hours.
    ``lead_day``
        Whole-day bin (round-half-up, :func:`_lead_day_from_hours`).
    ``forecast_reference_time``
        Cycle the matched record belongs to, when the source provides it.

    When the source carries no lead information nothing is added and the absence
    is recorded in ``attrs['mdt_pairing']`` — labels are never fabricated
    (contracts/lead-label.md).
    """
    import json

    if not isinstance(paired, xr.Dataset) or "time" not in paired.dims:
        return paired

    lead_name, reference_name = _source_lead_coordinate(source)
    if lead_name is None and reference_name is not None and isinstance(source, xr.Dataset):
        # Derive leads from the reference time when the source has one but no
        # explicit lead coordinate.
        if "time" in source.coords and source["time"].dims == ("time",):
            derived = pd.DatetimeIndex(source["time"].values) - pd.DatetimeIndex(source[reference_name].values)
            source = source.assign_coords(lead_time=("time", derived.values))
            lead_name = "lead_time"

    if lead_name is None:
        try:
            meta = json.loads(paired.attrs.get("mdt_pairing", "{}"))
        except (TypeError, ValueError):
            meta = {}
        meta["lead_labels"] = "unavailable"
        paired.attrs["mdt_pairing"] = json.dumps(meta)
        logger.info("Pairing '%s': source carries no forecast lead information; no lead labels attached.", name)
        return paired

    lead_values = np.atleast_1d(np.asarray(source[lead_name].values))
    # ``matched_index`` indexes the SOURCE's own time axis (the caller passes
    # nearest-neighbour positions in that axis), not the paired sample axis:
    # many observation times legitimately map onto one model record. Comparing
    # the lead coordinate against the sample count therefore dropped the labels
    # on every asymmetric run, which is why `lead_day` was missing downstream.
    source_length = source.sizes.get("time") if isinstance(source, xr.Dataset) and "time" in source.sizes else None
    expected = source_length if source_length is not None else matched_index.size
    if lead_values.size > 1 and lead_values.size != expected:
        logger.warning(
            "Pairing '%s': lead coordinate length (%d) does not match the source time axis (%d); skipping lead labels.",
            name,
            lead_values.size,
            expected,
        )
        return paired

    # Normalise to hours whether the source uses timedeltas or plain numbers.
    if np.issubdtype(lead_values.dtype, np.timedelta64):
        hours = lead_values.astype("timedelta64[s]").astype(float) / 3600.0
    else:
        hours = lead_values.astype(float)
    if hours.size == 1:
        hours = np.repeat(hours, matched_index.size)

    selected_hours = hours[matched_index]
    paired = paired.assign_coords(
        lead_hours=("time", selected_hours.astype(float)),
        lead_day=("time", np.array([_lead_day_from_hours(h) for h in selected_hours], dtype=int)),
    )

    if reference_name is not None and reference_name in source:
        reference_values = np.atleast_1d(np.asarray(source[reference_name].values))
        if reference_values.size == 1:
            reference_values = np.repeat(reference_values, matched_index.size)
        if reference_values.size == expected:
            paired = paired.assign_coords(forecast_reference_time=("time", reference_values[matched_index].astype("datetime64[ns]")))

    logger.info(
        "Pairing '%s': attached lead labels from '%s' (leads %s h).",
        name,
        lead_name,
        sorted({float(h) for h in selected_hours}),
    )
    return paired


def _apply_time_tolerance(
    paired: Union[xr.Dataset, xr.DataArray],
    model_times: pd.DatetimeIndex,
    tolerance: Any,
    name: str,
) -> Union[xr.Dataset, xr.DataArray]:
    """Drop paired samples whose matched model valid time is beyond tolerance.

    Feature 002 data-model.md §4: the paired time axis carries observation
    times (monet's point/trajectory index); for each, the matched model time
    is the nearest entry of ``model_times``. Samples beyond ``tolerance``
    (pandas offset string or timedelta) are dropped and counted in
    ``attrs['mdt_pairing']`` so nothing disappears silently (SC-003).
    """
    import json

    tol = pd.Timedelta(tolerance)
    if "time" not in paired.dims or len(model_times) == 0:
        return paired
    obs_times = pd.DatetimeIndex(paired["time"].values)
    model_index = pd.DatetimeIndex(model_times).sort_values()
    idx = model_index.get_indexer(obs_times, method="nearest")
    delta = pd.TimedeltaIndex(np.abs(obs_times.values - model_index.values[idx]))
    keep = delta <= tol
    n_excluded = int((~keep).sum())
    meta = {
        "kind": "point",
        "n_paired": int(keep.sum()),
        "excluded": {"out_of_time_tolerance": n_excluded},
        "policies": {"time_tolerance": str(tol)},
    }
    if n_excluded:
        logger.info("Pairing '%s': excluded %d samples beyond time tolerance %s.", name, n_excluded, tol)
        paired = paired.isel(time=keep)
    if isinstance(paired, xr.Dataset):
        paired.attrs["mdt_pairing"] = json.dumps(meta)
    return paired


def _select_model_valid_times(paired: Any, model_part: Any, tolerance: Any) -> Any:
    """Keep only observation times nearest a model valid time (within tolerance).

    Obs-centric pairing retains every observation time for each lead, most of
    them NaN beyond the time tolerance. Forecast verification scores the model
    at ITS valid times, so collapse to the nearest observation time per model
    valid time; this bounds the paired object to (leads x cycles x stations).
    """
    if "time" not in paired.dims or "time" not in model_part.dims:
        return paired
    obs_times = np.asarray(paired["time"].values)
    model_times = np.asarray(model_part["time"].values)
    if obs_times.size == 0 or model_times.size == 0:
        return paired
    tol = np.timedelta64(pd.Timedelta(tolerance).value, "ns") if tolerance else None
    keep: list[int] = []
    for mt in model_times:
        deltas = np.abs(obs_times - mt)
        idx = int(np.argmin(deltas))
        if tol is None or deltas[idx] <= tol:
            keep.append(idx)
    idx_arr = np.unique(np.asarray(keep, dtype=int))
    if idx_arr.size == obs_times.size:
        return paired
    return paired.isel(time=idx_arr)


def _stride_obs_station(data: Any, step: int, keep: Any = ()) -> Any:
    """Spatially subsample observation stations, always retaining ``keep``.

    Keeps every ``step``-th station plus any explicitly named sites (e.g. the
    case-study meteogram stations), so a fast twin bounds the dense
    (time x station) pairing memory without losing the figures' anchor sites.
    """
    ds = to_xarray(data)
    dim = next((d for d in ("node", "siteid", "station", "sites") if d in ds.dims), None)
    if dim is None:
        return data
    n = ds.sizes[dim]
    idx = np.arange(0, n, max(step, 1)) if step > 1 else np.arange(n)
    keep = list(keep or ())
    if keep:
        ids = ds["siteid"].values if "siteid" in ds.variables else ds[dim].values
        pos = {str(v): i for i, v in enumerate(np.asarray(ids).reshape(-1))}
        extra = [pos[str(k)] for k in keep if str(k) in pos]
        idx = np.union1d(idx, np.asarray(extra, dtype=int))
    if len(idx) == n:
        return data
    return ds.isel({dim: idx})


def _stride_obs_time(data: Any, step: int) -> Any:
    """Keep every ``step``-th observation time (bounds pairing memory)."""
    if step <= 1:
        return data
    ds = to_xarray(data)
    if "time" in ds.dims and ds.sizes["time"] > step:
        return ds.isel(time=slice(None, None, step))
    return data


def _subset_source_leads(data: Any, hours: Any) -> Any:
    """Keep only the requested forecast leads (hours) on a model source.

    ``lead_time`` is a per-record coordinate (usually along ``time``); select
    the records whose lead matches. Sources without a lead axis pass through
    unchanged. Timedelta leads are normalized to hours before comparison.
    """
    ds = to_xarray(data)
    if "lead_time" not in ds.variables:
        return data
    lead = ds["lead_time"]
    values = np.asarray(lead.values)
    if np.issubdtype(values.dtype, np.timedelta64):
        lead_hours = values / np.timedelta64(1, "h")
    else:
        lead_hours = values.astype(float)
    wanted = np.asarray(hours, dtype=float).reshape(-1)
    keep = np.isin(np.asarray(lead_hours, dtype=float).reshape(-1), wanted)
    if lead.ndim == 1 and lead.dims:
        return ds.isel({lead.dims[0]: np.flatnonzero(keep)})
    return ds


def pair_data(
    name: str,
    method: str,
    source_data: Union[xr.Dataset, xr.DataArray, Dict[str, Union[xr.Dataset, xr.DataArray]]],
    target_data: Union[xr.Dataset, xr.DataArray],
    kwargs: Dict[str, Any],
    mask: Optional[Union[str, list]] = None,
) -> Union[xr.Dataset, xr.DataArray]:
    """
    Dynamically pair two datasets using monet.

    Parameters
    ----------
    name : str
        The identifier for this pairing task.
    method : str
        Spatial interpolation method (e.g., 'nearest', 'bilinear', 'conservative').
    source_data : xarray.Dataset or xarray.DataArray
        The source data object (typically a model).
    target_data : xarray.Dataset or xarray.DataArray
        The target data object or grid (typically observations).
    kwargs : dict
        Additional keyword arguments for the pairing function (e.g., 'interp_time', 'suffix').
    mask : str or list of str, optional
        Name(s) of geographic region masks to apply after pairing. Each name is
        passed to ``monet.util.mask.query_mask``, adding one region label
        variable per mask to the paired dataset. Default is None (no masking).

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The resulting paired dataset.

    Raises
    ------
    ImportError
        If required pairing backend is not installed.
    ValueError
        If the mask name is not recognized by ``monet.util.mask.get_mask``.

    Examples
    --------
    >>> paired = pair_data(
    ...     "my_pairing", "bilinear", model_ds, obs_df, {"interp_time": True}
    ... )
    >>> paired_masked = pair_data(
    ...     "my_pairing", "bilinear", model_ds, obs_df, {"interp_time": True}, mask="land"
    ... )
    """
    kwargs = dict(kwargs)
    dim = kwargs.pop("model_dim", "model")
    # Feature 002: paired data is materialized once here by default (see
    # ``_materialize_once``); ``materialize: false`` keeps the graph lazy for
    # memory-constrained runs that never reuse the paired data.
    materialize = bool(kwargs.pop("materialize", True))
    # Feature 002 (FR-006): observation-time tolerance. Monet's nearest-time
    # selection has no cutoff; enforce it here and count exclusions.
    time_tolerance = kwargs.pop("time_tolerance", None)
    # Optional pairing-level forecast-lead subset (hours). A gridded reference
    # pairing expands to every observation time for EVERY lead, so its memory
    # grows as leads x obs_times x grid; consumers that only need a spatial
    # aggregate (statsmaps, a case panel) can sample fewer leads here without
    # re-preparing the source store.
    lead_subset = kwargs.pop("lead_time", None)
    if lead_subset is not None:
        if isinstance(source_data, dict):
            source_data = {model: _subset_source_leads(data, lead_subset) for model, data in source_data.items()}
        else:
            source_data = _subset_source_leads(source_data, lead_subset)
    # Optional observation time-axis stride. A point pairing expands the model
    # to EVERY observation time for EVERY lead, so hourly obs over many days
    # replicated across dozens of leads is the dominant memory cost. Sampling
    # every Nth observation time bounds that without dropping stations or
    # leads (a 3 h stride still resolves the diurnal cycle).
    obs_time_step = int(kwargs.pop("obs_time_step", 1) or 1)
    if obs_time_step > 1:
        target_data = _stride_obs_time(target_data, obs_time_step)
    # Optional observation station stride. The prepared store may hold the full
    # global network; a fast twin can spatially subsample it at pairing time
    # (every Nth station) without re-preparing, bounding the dense
    # (time x station) pairing memory.
    obs_station_step = int(kwargs.pop("obs_station_step", 1) or 1)
    obs_station_keep = kwargs.pop("obs_station_keep", None) or ()
    if obs_station_step > 1 or obs_station_keep:
        target_data = _stride_obs_station(target_data, obs_station_step, obs_station_keep)
    # Forecast-centric sampling: keep only observation times near each lead's
    # model valid times. Obs-centric pairing retains EVERY observation time per
    # lead (mostly NaN beyond tolerance), which for a dense hourly network x
    # dozens of leads is tens of GB replicated per worker.
    time_sampling = str(kwargs.pop("time_sampling", "obs"))
    # FR-024: substitute-reference provenance (never presented as observations).
    reference_role = kwargs.pop("reference_role", None)
    reference_source = kwargs.pop("reference_source", None)
    if isinstance(source_data, dict):
        if not source_data:
            raise ValueError("Multi-model pairing requires at least one source dataset.")
        paired = {
            model: pair_data(
                name, method, data, target_data, {**kwargs, "materialize": materialize, "time_sampling": time_sampling}, mask=mask
            )
            for model, data in source_data.items()
        }
        combined = combine_paired_data(paired, dim=dim)
        # Observation fields are shared across models. Collapse fields whose
        # values are identical for every model; model fields remain model-indexed.
        if isinstance(combined, xr.Dataset):
            combined.attrs["mdt_model_dim"] = dim
            if reference_role:
                combined.attrs["reference_role"] = str(reference_role)
                if reference_source:
                    combined.attrs["reference_source"] = str(reference_source)
            for var in list(combined.data_vars):
                if dim not in combined[var].dims:
                    continue
                first = combined[var].isel({dim: 0}, drop=True)
                if all(combined[var].isel({dim: i}, drop=True).identical(first) for i in range(1, combined.sizes[dim])):
                    combined[var] = first

        def close_models() -> None:
            for data in paired.values():
                data.close()

        if not materialize:
            combined.set_close(close_models)
        return combined

    logger.info("Pairing data '%s' using method '%s'", name, method)

    source_data = to_xarray(source_data)
    target_data = to_xarray(target_data)

    # Daily leads sampled from several cycles repeat valid times (cycle 1 +
    # 24 h coincides with cycle 2 + 0 h). Monet selects the nearest model time,
    # and pandas refuses that on a non-unique index, so pair per lead group
    # instead: within one lead the valid times are unique, every sample survives,
    # and each part attaches its own lead labels.
    partitions = _lead_partitions(source_data)
    if partitions is not None:
        logger.info(
            "Pairing '%s': model valid times repeat across cycles; pairing %d lead groups separately.",
            name,
            len(partitions),
        )
        # The parts are all Dataset or all DataArray (one pairing kind), but
        # the static list type is the union; xarray's concat overloads cannot
        # express that, so keep the elements dynamic and the result likewise.
        parts: list[Any] = [
            pair_data(
                name,
                method,
                part,
                target_data,
                {
                    **kwargs,
                    "materialize": materialize,
                    "time_tolerance": time_tolerance,
                    "reference_role": reference_role,
                    "reference_source": reference_source,
                    "time_sampling": time_sampling,
                },
                mask=mask,
            )
            for part in partitions
        ]
        if time_sampling == "model":
            parts = [
                _select_model_valid_times(p, src, time_tolerance)
                for p, src in zip(parts, partitions)
            ]
        combined_parts: Any = xr.concat(parts, dim="time")
        if isinstance(combined_parts, xr.Dataset):
            combined_parts = combined_parts.sortby("time")
        return cast(Union[xr.Dataset, xr.DataArray], combined_parts)

    import monet

    backend_close = None
    try:
        # Drop UGRID 'mesh' variable if present — it causes MergeError in xr.merge
        # when monet tries to merge paired model data with observations.
        # This is a known incompatibility between UGRID-convention datasets and xarray.merge.
        if isinstance(target_data, xr.Dataset) and "mesh" in target_data:
            target_data = target_data.drop_vars("mesh")

        source_xr = _drop_duplicate_time_entries(source_data, name, "source")
        target_data = _drop_duplicate_time_entries(target_data, name, "target")

        # Regridding requires consistent chunks along shared dimensions. Zarr
        # stores can carry different on-disk chunk shapes per variable (e.g.
        # data chunked along time while promoted time coordinates are not),
        # which xarray rejects with "inconsistent chunks along dimension ...".
        # Note: even the .chunks property raises on such datasets, so unify
        # unconditionally (a no-op for numpy-backed or already-consistent data).
        source_xr = source_xr.unify_chunks()
        target_data = target_data.unify_chunks()

        # AXIS horizontal regridding requires each spatial core dimension to be
        # a single Dask chunk. Prepared zarr stores may be spatially chunked;
        # collapse non-time dimensions to single chunks, keeping time chunked
        # as the independent batch dimension.
        if any(hasattr(v.data, "dask") for v in source_xr.variables.values()):
            time_dims = {"time", "valid_time", "validdate", "date", "dates"}
            spatial_chunks = {d: -1 for d in source_xr.dims if str(d).lower() not in time_dims}
            if spatial_chunks:
                source_xr = source_xr.chunk(spatial_chunks)

        # Use the unified monet.pair interface
        # Preserve xarray inputs through pairing to maintain Aero Protocol laziness.
        delegated_time_match = kwargs.get("time_match") is not None
        if delegated_time_match:
            kwargs["time_tolerance"] = time_tolerance
        paired_data = monet.util.combinetool.pair(source_xr, target_data, method=method, **kwargs)
        paired_data = to_xarray(paired_data)
        backend_close = getattr(paired_data, "_close", None)
        paired_data = _harmonize_spatial_coordinates(paired_data)

        if delegated_time_match:
            # MONET owns the multi-lead time matching; its summary is the
            # provenance record, and lead labels come from the matched records.
            summary = paired_data.attrs.get("monet_time_match")
            if not isinstance(summary, str):
                raise ValueError("Multi-lead pairing requires MONET forecast time matching metadata.")
            paired_data.attrs["mdt_pairing"] = summary
        else:
            # Feature 003 (contracts/lead-label.md): carry the matched record's
            # forecast lead onto each sample. The nearest-time index is computed
            # here so it is available for labelling even without a tolerance.
            model_time_index = pd.DatetimeIndex(source_xr["time"].values) if "time" in source_xr.coords else pd.DatetimeIndex([])
            if isinstance(paired_data, xr.Dataset) and "time" in paired_data.dims and len(model_time_index) > 0:
                obs_times = pd.DatetimeIndex(paired_data["time"].values)
                ordered = model_time_index.sort_values()
                matched = ordered.get_indexer(obs_times, method="nearest")
                # get_indexer may return -1 for NaT; clamp so indexing stays valid.
                matched = np.where(matched < 0, 0, matched)
                if len(ordered) != len(model_time_index):
                    # Re-map the sorted positions back onto the source's own order.
                    order = np.argsort(model_time_index.values, kind="stable")
                    matched = order[matched]
                paired_data = _attach_lead_labels(paired_data, source_xr, matched, name)

            if time_tolerance is not None:
                paired_data = _apply_time_tolerance(paired_data, model_time_index, time_tolerance, name)

        # Apply region mask(s) if configured. A list attaches several region
        # sets in ONE pass over the paired coordinates: downstream tasks that
        # group by a different set (e.g. coarse zonal bands for a lead
        # scorecard) then find their label already present instead of each
        # re-rasterizing a mask over the full grid — minutes per task.
        if mask is not None:
            masks = [mask] if isinstance(mask, str) else list(mask)
            try:
                from monet.util.mask import query_mask

                for mask_name in masks:
                    paired_data = query_mask(paired_data, mask_name)
                    logger.info("Applied region mask '%s' to paired data '%s'", mask_name, name)
            except Exception as e:
                logger.error("Failed to apply mask '%s' to '%s': %s", mask, name, e)
                raise

        # Provenance Tracking
        msg = f"Paired using method '{method}' with params {kwargs}."
        paired_data = update_history(paired_data, msg)
        if reference_role and isinstance(paired_data, xr.Dataset):
            paired_data.attrs["reference_role"] = str(reference_role)
            if reference_source:
                paired_data.attrs["reference_source"] = str(reference_source)
            logger.info("Pairing '%s': reference_role=%s (source=%s)", name, reference_role, reference_source)

        # Sort by time to ensure monotonicity (important for subsequent resampling/plotting)
        if isinstance(paired_data, xr.Dataset):
            if "time" in paired_data.dims:
                paired_data = paired_data.sortby("time")
                logger.info("Sorted paired xarray dataset by 'time' dimension.")
        if materialize:
            paired_data = _materialize_once(paired_data, name)
            if backend_close is not None:
                close, backend_close = backend_close, None
                close()
        elif backend_close is not None:
            paired_data.set_close(backend_close)
        logger.info("Successfully paired data '%s'", name)
        return cast(Union[xr.Dataset, xr.DataArray], paired_data)

    except ImportError as e:
        if backend_close is not None:
            backend_close()
        logger.error("Required package for pairing not found: %s", e)
        raise
    except Exception as e:
        if backend_close is not None:
            backend_close()
        logger.error("Failed to pair data '%s': %s", name, e)
        raise


def _materialize_once(data: Any, name: str) -> Any:
    """Compute paired data once, at the pairing boundary.

    Every downstream statistic and figure consumes the whole paired dataset,
    and region/level analyses consume it many times. If it stays lazy, each
    consumer re-executes the upstream graph on its own worker (re-reading the
    prepared stores) and N region passes multiply that cost.

    Doing the reduction here is deliberate:

    * it happens exactly once per pairing, not per consumer;
    * it uses the local threaded scheduler, matching ``save_data``'s proven
      pattern (the graph's chunk references are resolved by whatever engine
      produced the inputs, so no scheduler round-trip is needed);
    * consumers receive plain in-memory data, so region loops become cheap
      in-memory passes rather than repeated I/O.

    Guarded so NumPy-backed data passes straight through.
    """
    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        return data
    try:
        is_lazy = any(getattr(var.data, "chunks", None) is not None for var in data.variables.values())
    except Exception:
        return data
    if not is_lazy:
        return data
    logger.info("Materializing paired data '%s' once for downstream consumers.", name)
    return data.compute(scheduler="threads")


def combine_paired_data(
    paired_data: Dict[str, Union[xr.Dataset, xr.DataArray]],
    dim: str = "model",
) -> Union[xr.Dataset, xr.DataArray]:
    """
    Combines multiple paired datasets into a single dataset.

    This is useful for creating a single dataset containing multiple model runs
    alongside observations, facilitating comparative analysis and plotting.

    Parameters
    ----------
    paired_data : dict
        A dictionary mapping model names/identifiers to their corresponding paired data objects.
    dim : str, optional
        The name of the dimension or column to use for the model identifier. Default is 'model'.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The combined dataset.

    Raises
    ------
    ValueError
        If no data is provided.
    TypeError
        If the data types are inconsistent or unsupported.
    """
    if not paired_data:
        raise ValueError("No paired data provided for combination.")

    paired_data = {name: to_xarray(data) for name, data in paired_data.items()}
    names = pd.Index(list(paired_data), name=dim)
    logger.info(f"Combining {len(paired_data)} paired datasets along dimension '{dim}'")

    # Xarray concatenation requires homogeneous Dataset or DataArray inputs.
    # Separate the types so both runtime validation and overload selection agree.
    datasets = [data for data in paired_data.values() if isinstance(data, xr.Dataset)]
    arrays = [data for data in paired_data.values() if isinstance(data, xr.DataArray)]
    if datasets and arrays:
        raise TypeError("All paired items must have the same xarray type (Dataset or DataArray).")
    try:
        if datasets:
            return xr.concat(datasets, dim=names)
        return xr.concat(arrays, dim=names)
    except Exception as e:
        logger.error(f"Failed to combine xarray objects: {e}")
        raise
