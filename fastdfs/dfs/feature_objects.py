"""Recognize HopKeeper and Featuretools feature objects.

``rf2sql`` walks a feature list by attribute. HopKeeper builds
``IdentityFeature``, ``DirectFeature``, ``AggregationFeature``, and
``AggregationPrimitive`` in ``hopkeeper.ft_types``. Featuretools objects use
the same attribute names. Featuretools is imported only when an object is not
one of the HopKeeper classes.
"""

from __future__ import annotations

_HK = None
_FT = None

_FEATURETOOLS_INSTALL = (
    "Featuretools is not installed. Install it with: pip install 'fastdfs[featuretools]'"
)


def hopkeeper_types():
    global _HK
    if _HK is None:
        from hopkeeper import ft_types

        _HK = ft_types
    return _HK


def featuretools_module():
    """Import Featuretools, or raise an install error when the extra is missing."""
    global _FT
    if _FT is None:
        try:
            import featuretools as ft
        except ImportError as exc:
            raise ImportError(_FEATURETOOLS_INSTALL) from exc
        _FT = ft
    return _FT


def _featuretools_or_none():
    try:
        return featuretools_module()
    except ImportError:
        return None


def is_identity(feature) -> bool:
    if isinstance(feature, hopkeeper_types().IdentityFeature):
        return True
    ft = _featuretools_or_none()
    return ft is not None and isinstance(feature, ft.IdentityFeature)


def is_direct(feature) -> bool:
    if isinstance(feature, hopkeeper_types().DirectFeature):
        return True
    ft = _featuretools_or_none()
    return ft is not None and isinstance(feature, ft.DirectFeature)


def is_aggregation(feature) -> bool:
    if isinstance(feature, hopkeeper_types().AggregationFeature):
        return True
    ft = _featuretools_or_none()
    return ft is not None and isinstance(feature, ft.AggregationFeature)


def is_direct_or_aggregation(feature) -> bool:
    return is_direct(feature) or is_aggregation(feature)


def is_aggregation_primitive(primitive) -> bool:
    if isinstance(primitive, hopkeeper_types().AggregationPrimitive):
        return True
    ft = _featuretools_or_none()
    return ft is not None and isinstance(
        primitive, ft.primitives.base.AggregationPrimitive
    )
