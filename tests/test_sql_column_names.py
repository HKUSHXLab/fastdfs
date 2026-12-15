"""SQL aliases restore the original feature name, including hyphens."""

from __future__ import annotations

import pandas as pd

from fastdfs.api import compute_dfs_features, create_rdb
from fastdfs.dfs.gen_sqls import SqlColumnNames


def test_hyphen_and_dot_do_not_share_an_alias():
    names = SqlColumnNames()
    dotted = "users[uid].MAX(orders[user.id].qty)"
    hyphen = "users[uid].MAX(orders[user-id].qty)"
    dotted_alias = names.alias(dotted)
    hyphen_alias = names.alias(hyphen)
    assert dotted_alias != hyphen_alias
    assert names.original(dotted_alias) == dotted
    assert names.original(hyphen_alias) == hyphen
    assert names.alias(hyphen) == hyphen_alias
    assert names.original("__target_index__") == "__target_index__"


def test_hyphenated_measure_name_survives_rf2sql():
    users = pd.DataFrame({"uid": ["u1"], "age": [20.0]})
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2"],
            "uid": ["u1", "u1"],
            "qty-extra": [1.0, 5.0],
        }
    )
    rdb = create_rdb(
        {"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
    )
    target = pd.DataFrame({"uid": ["u1"]})
    out = compute_dfs_features(
        rdb,
        target,
        {"uid": "users.uid"},
        config_overrides={
            "engine": "rf2sql",
            "engine_path": ":memory:",
            "max_depth": 2,
            "max_nest": 1,
            "agg_primitives": ["max"],
        },
    )
    kept = [column for column in out.columns if "qty-extra" in column]
    corrupted = [column for column in out.columns if "qty.extra" in column]
    assert kept, list(out.columns)
    assert corrupted == []
    assert float(out.loc[0, kept[0]]) == 5.0
