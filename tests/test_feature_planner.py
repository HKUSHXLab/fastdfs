"""HopKeeper is the default planner. Featuretools stays an explicit choice."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from fastdfs.api import compute_dfs_features, create_rdb
from fastdfs.dfs import DFSConfig


def _orders_rdb():
    users = pd.DataFrame({"uid": ["u1", "u2"], "age": [20.0, 30.0]})
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2", "o3"],
            "uid": ["u1", "u1", "u2"],
            "qty": [1.0, 2.0, 3.0],
        }
    )
    return create_rdb(
        {"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
    )


def _posts_rdb():
    posts = pd.DataFrame({"Id": ["p1", "p2"], "Score": [1.0, 2.0]})
    links = pd.DataFrame(
        {
            "Id": ["l1", "l2"],
            "PostId": ["p1", "p2"],
            "RelatedPostId": ["p2", "p1"],
            "LinkTypeId": [1.0, 3.0],
        }
    )
    return create_rdb(
        {"posts": posts, "postLinks": links},
        primary_keys={"posts": "Id", "postLinks": "Id"},
        foreign_keys=[
            ("postLinks", "PostId", "posts", "Id"),
            ("postLinks", "RelatedPostId", "posts", "Id"),
        ],
    )


def _column(matrix: pd.DataFrame, name: str) -> str:
    matches = [c for c in matrix.columns if c == name or c.endswith(f"__{name}")]
    assert matches, list(matrix.columns)
    return matches[0]


def test_default_planner_is_hopkeeper_and_keeps_both_foreign_keys():
    target = pd.DataFrame({"Id": ["p1", "p2"]})
    matrix = compute_dfs_features(
        _posts_rdb(),
        target,
        {"Id": "posts.Id"},
        config=DFSConfig(max_depth=2, max_nest=1, agg_primitives=["max", "count"]),
    )
    assert _column(matrix, "posts[Id].MAX(postLinks[PostId].LinkTypeId)")
    assert _column(matrix, "posts[Id].MAX(postLinks[RelatedPostId].LinkTypeId)")


def test_default_planner_computes_the_max_quantity():
    target = pd.DataFrame({"uid": ["u1", "u2"]})
    matrix = compute_dfs_features(
        _orders_rdb(),
        target,
        {"uid": "users.uid"},
        config=DFSConfig(max_depth=2, max_nest=1, agg_primitives=["max"]),
    )
    col = _column(matrix, "users[uid].MAX(orders[uid].qty)")
    assert float(matrix.loc[matrix["uid"] == "u1", col].iloc[0]) == 2.0


def test_default_planner_sums_quantity():
    target = pd.DataFrame({"uid": ["u1", "u2"]})
    matrix = compute_dfs_features(
        _orders_rdb(),
        target,
        {"uid": "users.uid"},
        config=DFSConfig(max_depth=2, max_nest=1, agg_primitives=["sum"]),
    )
    col = _column(matrix, "users[uid].SUM(orders[uid].qty)")
    assert float(matrix.loc[matrix["uid"] == "u1", col].iloc[0]) == 3.0


def test_default_planner_counts_distinct_channels():
    users = pd.DataFrame({"uid": ["u1", "u2"], "age": [20.0, 30.0]})
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2", "o3"],
            "uid": ["u1", "u1", "u2"],
            "channel": ["web", "app", "web"],
        }
    )
    rdb = create_rdb(
        {"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
    )
    target = pd.DataFrame({"uid": ["u1", "u2"]})
    matrix = compute_dfs_features(
        rdb,
        target,
        {"uid": "users.uid"},
        config=DFSConfig(max_depth=2, max_nest=1, agg_primitives=["num_unique"]),
    )
    col = _column(matrix, "users[uid].NUM_UNIQUE(orders[uid].channel)")
    assert float(matrix.loc[matrix["uid"] == "u1", col].iloc[0]) == 2.0


def test_bool_column_uses_numeric_aggregators():
    users = pd.DataFrame({"uid": ["u1", "u2"], "age": [20.0, 30.0]})
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2", "o3", "o4"],
            "uid": ["u1", "u1", "u1", "u2"],
            "flag": [True, True, False, True],
        }
    )
    rdb = create_rdb(
        {"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
    )
    target = pd.DataFrame({"uid": ["u1", "u2"]})
    matrix = compute_dfs_features(
        rdb,
        target,
        {"uid": "users.uid"},
        config=DFSConfig(
            max_depth=2,
            max_nest=1,
            agg_primitives=["max", "mean", "all", "any", "num_true", "percent_true"],
        ),
    )
    names = list(matrix.columns)
    assert not any(token in name for name in names for token in ("ALL(", "ANY(", "NUM_TRUE(", "PERCENT_TRUE("))
    col = _column(matrix, "users[uid].MAX(orders[uid].flag)")
    assert float(matrix.loc[matrix["uid"] == "u1", col].iloc[0]) == 1.0
    mean = _column(matrix, "users[uid].MEAN(orders[uid].flag)")
    assert float(matrix.loc[matrix["uid"] == "u1", mean].iloc[0]) == pytest.approx(2 / 3)


def test_text_column_is_not_aggregated_and_category_is():
    users = pd.DataFrame({"uid": ["u1"], "age": [20.0]})
    orders = pd.DataFrame(
        {
            "oid": [f"o{i}" for i in range(12)],
            "uid": ["u1"] * 12,
            "channel": ["web", "app"] * 6,
            "note": [f"sentence {i} about a different topic" for i in range(12)],
        }
    )
    rdb = create_rdb(
        {"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
    )
    matrix = compute_dfs_features(
        rdb,
        pd.DataFrame({"uid": ["u1"]}),
        {"uid": "users.uid"},
        config=DFSConfig(max_depth=2, max_nest=1, agg_primitives=["mode", "num_unique"]),
    )
    assert _column(matrix, "users[uid].MODE(orders[uid].channel)")
    assert _column(matrix, "users[uid].NUM_UNIQUE(orders[uid].channel)")
    assert not any("note" in name for name in matrix.columns)


def test_hopkeeper_planner_rejects_the_old_unique_name():
    config = DFSConfig(agg_primitives=["n_unique"])
    from fastdfs.dfs import get_dfs_engine

    engine = get_dfs_engine("rf2sql", config)
    with pytest.raises(ValueError, match="n_unique"):
        engine.prepare_features(
            _orders_rdb(),
            pd.DataFrame({"uid": ["u1"], "__target_index__": [0]}),
            {"uid": "users.uid"},
            None,
            config,
        )


def test_hopkeeper_planner_rejects_the_pandas_engine():
    with pytest.raises(ValueError, match="feature_planner='hopkeeper'"):
        DFSConfig(feature_planner="hopkeeper", engine="featuretools")


def test_unknown_planner_name_is_rejected():
    with pytest.raises(ValueError):
        DFSConfig(feature_planner="nope")


def test_hopkeeper_planner_rejects_featuretools_only_primitives():
    config = DFSConfig(agg_primitives=["quantile_25"])
    from fastdfs.dfs import get_dfs_engine

    engine = get_dfs_engine("rf2sql", config)
    with pytest.raises(ValueError, match="quantile_25"):
        engine.prepare_features(
            _orders_rdb(),
            pd.DataFrame({"uid": ["u1"], "__target_index__": [0]}),
            {"uid": "users.uid"},
            None,
            config,
        )


def test_import_does_not_load_featuretools_and_the_extra_is_named():
    script = r"""
import sys
sys.modules["featuretools"] = None
import fastdfs
assert sys.modules.get("featuretools") is None, "import fastdfs loaded featuretools"
from fastdfs.dfs.feature_objects import featuretools_module
try:
    featuretools_module()
except ImportError as exc:
    if "fastdfs[featuretools]" not in str(exc):
        raise SystemExit(f"missing install hint: {exc}")
else:
    raise SystemExit("featuretools import should fail when the module is blocked")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
