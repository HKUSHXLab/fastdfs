"""dfs2sql accepts HopKeeper feature objects and Featuretools feature objects."""

import pandas as pd
import pytest

from fastdfs.dfs.hopkeeper_features import (
    is_aggregation,
    is_aggregation_primitive,
    is_direct,
    is_identity,
)

featuretools = pytest.importorskip("featuretools")


def test_featuretools_objects_still_match():
    es = _featuretools_entityset()
    qty = featuretools.IdentityFeature(es["orders"].ww["qty"])
    age = featuretools.IdentityFeature(es["users"].ww["age"])
    direct = featuretools.DirectFeature(age, "orders")
    agg = featuretools.AggregationFeature(qty, "users", featuretools.primitives.Max)

    assert is_identity(qty)
    assert is_direct(direct)
    assert is_aggregation(agg)
    assert is_aggregation_primitive(agg.primitive)
    assert not is_identity(agg)


def test_hopkeeper_identity_direct_and_aggregation():
    hopkeeper_ft = pytest.importorskip("hopkeeper.ft_types")
    es = hopkeeper_ft.EntitySet(id="es")
    es.add_relationship("users", "user_id", "orders", "user_id")
    rel = es.relationships[0]
    qty = hopkeeper_ft.IdentityFeature("orders", "qty")
    direct = hopkeeper_ft.DirectFeature(qty, "orders", rel)
    agg = hopkeeper_ft.AggregationFeature(
        qty,
        "users",
        hopkeeper_ft.Max(),
        hopkeeper_ft.RelationshipPath([(False, rel)]),
    )

    assert is_identity(qty)
    assert is_direct(direct)
    assert is_aggregation(agg)
    assert is_aggregation_primitive(agg.primitive)
    assert not is_identity(agg)
    assert not is_aggregation(qty)


def _featuretools_entityset():
    users = pd.DataFrame({"user_id": [1], "age": [20]})
    orders = pd.DataFrame({"order_id": [1], "user_id": [1], "qty": [3.0]})
    es = featuretools.EntitySet(id="es")
    es.add_dataframe(dataframe_name="users", dataframe=users, index="user_id")
    es.add_dataframe(dataframe_name="orders", dataframe=orders, index="order_id")
    es.add_relationship("users", "user_id", "orders", "user_id")
    return es
