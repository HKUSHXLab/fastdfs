"""A value column that shares its name with a join key stays that name.

``patients.hadm_id`` is a numeric value. ``admissions.hadm_id`` is the primary
key of another table on the same path. The feature SELECT used to project both
as ``hadm_id``, and DuckDB bound ``mean(hadm_id)`` to the key, which is text.
The key is exposed as ``hadm_id__join``. The value stays ``hadm_id``.
"""

from __future__ import annotations

import duckdb
from hopkeeper.ft_types import (
    AggregationFeature,
    DirectFeature,
    IdentityFeature,
    Mean,
    Relationship,
    RelationshipPath,
)

from fastdfs.dfs.gen_sqls import features2sql


def _rel(parent, parent_col, child, child_col):
    return Relationship(None, parent, parent_col, child, child_col)


def _mean_of_stay_column(column_name: str):
    """MEAN(event -> visit -> stay.column), the shape that collided on hadm_id."""
    copied = DirectFeature(
        DirectFeature(
            IdentityFeature("stay", column_name),
            "visit",
            _rel("stay", "stay_id", "visit", "stay_id"),
        ),
        "event",
        _rel("visit", "hadm_id", "event", "hadm_id"),
    )
    return AggregationFeature(
        copied,
        "stay",
        Mean(),
        RelationshipPath([(False, _rel("stay", "stay_id", "event", "stay_id"))]),
    )


def _sql_for(feature, has_cutoff_time=True):
    return features2sql(
        [feature],
        index_name="__target_index__",
        has_cutoff_time=has_cutoff_time,
        cutoff_time_table_name="cutoff_time",
        cutoff_time_col_name="cutoff",
        time_col_mapping={"event": "ts"},
        column_type_map={("stay", "hadm_id"): "DOUBLE", ("stay", "score"): "DOUBLE"},
        include_cutoff_time=True,
    )[0].sql()


def _load(con):
    con.execute(
        """
        CREATE TABLE stay (
            stay_id VARCHAR, hadm_id DOUBLE, score DOUBLE, __target_index__ BIGINT
        );
        CREATE TABLE visit (hadm_id VARCHAR, stay_id VARCHAR);
        CREATE TABLE event (
            event_id VARCHAR, stay_id VARCHAR, hadm_id VARCHAR, ts TIMESTAMP
        );
        CREATE TABLE cutoff_time (
            __target_index__ BIGINT, cutoff TIMESTAMP
        );
        INSERT INTO stay VALUES ('1', 10, 7, 0), ('2', 20, 9, 1);
        INSERT INTO visit VALUES ('100', '1'), ('200', '2');
        INSERT INTO event VALUES
            ('1', '1', '100', TIMESTAMP '2020-01-01'),
            ('2', '1', '100', TIMESTAMP '2020-01-02'),
            ('3', '2', '200', TIMESTAMP '2020-01-03');
        INSERT INTO cutoff_time VALUES
            (0, TIMESTAMP '2020-06-01'),
            (1, TIMESTAMP '2020-06-01');
        """
    )


def _assert_means(sql, expected):
    con = duckdb.connect()
    _load(con)
    rows = con.execute(sql).fetchall()
    by_index = {row[1]: row[0] for row in rows}
    assert by_index == expected


def test_shared_name_keeps_the_value_and_renames_the_key():
    feature = _mean_of_stay_column("hadm_id")
    for cutoff in (True, False):
        sql = _sql_for(feature, has_cutoff_time=cutoff)
        assert '"hadm_id__join"' in sql
        assert "stay_id__join" not in sql
        # The aggregate still names the value column, not the renamed key.
        assert "mean(" in sql.lower()
        assert '"hadm_id__join"' not in sql.lower().split("mean(")[1].split(")")[0]
        _assert_means(sql, {0: 10, 1: 20})


def test_distinct_value_name_is_not_renamed():
    feature = _mean_of_stay_column("score")
    for cutoff in (True, False):
        sql = _sql_for(feature, has_cutoff_time=cutoff)
        assert "score__join" not in sql
        assert "hadm_id__join" not in sql
        _assert_means(sql, {0: 7, 1: 9})
