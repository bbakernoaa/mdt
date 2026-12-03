"""Thin bridge to MONET's region-mask API (separation of concerns).

Region *definitions* — which regions exist, their polygons, and the raster
labelled mask — are owned by MONET (``monet.util.mask``). MDT only asks for
them; it never hardcodes region names or ships mask data.

Config surface (both optional, in any statistics/plots task):

``region_mask``
    MONET mask name, e.g. ``ipcc_ar6``, ``giorgi``, ``ncep``, ``land``.
``regions``
    Region subset; ``all`` (or omitted) means every region the mask defines.
    A plain list still works and is validated against the mask.

Usage::

    kwargs = apply_region_options(kwargs)   # expands region_mask -> regions
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import xarray as xr

logger = logging.getLogger(__name__)


def resolve_region_options(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ``region_mask``/``regions`` options for statistics or plots.

    When ``region_mask`` is present it is added to the pairing mask chain and
    ``regions`` is expanded through MONET's mask definitions (``"all"`` →
    every region). MDT therefore never needs a hardcoded region list.

    Parameters
    ----------
    kwargs : dict
        Task kwargs, mutated copy returned. Recognized keys: ``region_mask``
        (MONET mask name) and ``regions`` (list, ``"all"``, or None).

    Returns
    -------
    dict
        The kwargs with ``regions`` expanded and ``region_mask`` removed (it
        belongs at pairing time, not statistics time).
    """
    kwargs = dict(kwargs)
    mask_name = kwargs.pop("region_mask", None)
    regions = kwargs.get("regions")
    if mask_name is None:
        # Already-resolved call (e.g. the per-model recursion inside
        # ``compute_statistics`` re-passes ``regions`` without ``region_mask``).
        # Keep the previously resolved mask name: it identifies the label
        # variable that `group_by: region` must group on, so dropping it here
        # makes a perfectly valid region column look absent.
        return kwargs
    from monet.util.mask import resolve_regions

    kwargs["regions"] = resolve_regions(mask_name, regions)
    kwargs["region_mask_name"] = mask_name
    logger.info(
        "Resolved %d region(s) from MONET mask '%s'.",
        len(kwargs["regions"]),
        mask_name,
    )
    return kwargs


def ensure_region_labels(data: Any, mask_name: Optional[str]) -> Any:
    """Attach ``mask_name``'s region labels to ``data`` when they are absent.

    Pairing attaches ONE mask (the one named on the pairing task). A downstream
    statistics task may legitimately ask for a *different* region set — e.g. the
    coarse ``glb_zonal`` bands for a readable lead scorecard while pairing used
    ``giorgi``. Rather than silently grouping by whatever label happens to be
    present, ask MONET to rasterize the requested mask onto the data's own
    coordinates. MONET owns the geometry; MDT only names the mask.

    Returns ``data`` unchanged when the label already exists, when no mask is
    named, or when the data carries no latitude/longitude to query.
    """
    if not mask_name or not isinstance(data, xr.Dataset):
        return data
    if str(mask_name) in data.variables:
        return data
    has_latlon = ("latitude" in data.variables and "longitude" in data.variables) or ("lat" in data.variables and "lon" in data.variables)
    if not has_latlon:
        return data
    from monet.util.mask import query_mask

    logger.info("Attaching region mask '%s' to data for statistics (label was absent).", mask_name)
    return query_mask(data, str(mask_name))
