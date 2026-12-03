"""Recognize HopKeeper and Featuretools feature objects.

``dfs2sql`` walks a feature list by attribute. HopKeeper
(https://github.com/HKUSHXLab/HopKeeper) builds those objects in
``hopkeeper.ft_types``: ``IdentityFeature``, ``DirectFeature``,
``AggregationFeature``, and ``AggregationPrimitive``. The classes follow
Featuretools 1.31, which is what this path used to check with ``isinstance``.

Featuretools objects still match, so the discovery engine is unchanged.
Install HopKeeper with ``pip install -e ".[hopkeeper]"``.
"""

from __future__ import annotations

_HK = None
_HK_TRIED = False
_FT = None


def _hopkeeper_types():
    global _HK, _HK_TRIED
    if not _HK_TRIED:
        _HK_TRIED = True
        try:
            from hopkeeper import ft_types
        except ImportError:
            _HK = None
        else:
            _HK = ft_types
    return _HK


def _featuretools():
    global _FT
    if _FT is None:
        import featuretools as ft

        _FT = ft
    return _FT


def _classes(*hopkeeper_names: str, featuretools):
    found = []
    hk = _hopkeeper_types()
    if hk is not None:
        found.extend(getattr(hk, name) for name in hopkeeper_names)
    found.append(featuretools)
    return tuple(found)


def is_identity(feature) -> bool:
    return isinstance(
        feature,
        _classes("IdentityFeature", featuretools=_featuretools().IdentityFeature),
    )


def is_direct(feature) -> bool:
    return isinstance(
        feature,
        _classes("DirectFeature", featuretools=_featuretools().DirectFeature),
    )


def is_aggregation(feature) -> bool:
    return isinstance(
        feature,
        _classes("AggregationFeature", featuretools=_featuretools().AggregationFeature),
    )


def is_direct_or_aggregation(feature) -> bool:
    return is_direct(feature) or is_aggregation(feature)


def is_aggregation_primitive(primitive) -> bool:
    return isinstance(
        primitive,
        _classes(
            "AggregationPrimitive",
            featuretools=_featuretools().primitives.base.AggregationPrimitive,
        ),
    )
