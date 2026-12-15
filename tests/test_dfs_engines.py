"""
Tests for the new DFS engine interface (Phase 2).

This test file validates that the new DFS engines correctly compute features
for external target dataframes using the simplified RDB dataset interface.
"""

from loguru import logger
logger.enable("fastdfs")

import tempfile

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from fastdfs.dfs import DFSConfig, get_dfs_engine, FeaturetoolsEngine, RF2SQLEngine
from fastdfs.dfs.base_engine import Quantile25, Quantile75, DiscreteEntropy
from fastdfs.dataset.rdb import RDB
from fastdfs.api import load_rdb, compute_dfs_features, create_rdb, DFSPipeline


@pytest.fixture
def test_data_path():
    """Path to new RDB test dataset."""
    return Path(__file__).parent / "data" / "test_rdb_new"

@pytest.fixture
def rdb_dataset(test_data_path):
    """Load RDB dataset directly from new test data."""
    return RDB(test_data_path)

@pytest.fixture
def target_dataframe(rdb_dataset):
    """Create a target dataframe using actual IDs from the dataset."""
    # Get some real user and item IDs from the dataset
    user_table = rdb_dataset.get_table('user')
    item_table = rdb_dataset.get_table('item')

    # Take first few users and items
    user_ids = user_table['user_id'].head(3).tolist()
    item_ids = item_table['item_id'].head(3).tolist()

    return pd.DataFrame({
        "user_id": [user_ids[0], user_ids[1], user_ids[2], user_ids[0], user_ids[1]],
        "item_id": [item_ids[0], item_ids[1], item_ids[2], item_ids[1], item_ids[0]],
        "interaction_time": pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-03",
            "2024-01-04", "2024-01-05"
        ])
    })

@pytest.fixture
def cutoff_test_scenarios():
    """
    Create target dataframes with specific entities and hardcoded cutoff times
    to test different temporal filtering scenarios.

    Based on analysis of the test data:
    - Test User (74253567...): 14 interactions at timestamps 00:00:00 and 00:01:00
    - Test Item (fa9407df...): 14 interactions spread from 00:00:00 to 01:15:00
    """
    # These are actual entity IDs from the test dataset with known timestamp patterns
    TEST_USER_ID = "74253567-a345-43ab-9ea1-502391f5d63b"
    TEST_ITEM_ID = "fa9407df-1720-4652-a17c-94d7ded6ce60"

    scenarios = {
        # Cutoff before all interactions - should give 0 counts
        'before_all': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2022-12-31 23:00:00")]
        }),

        # Cutoff that includes some user interactions (4) and few item interactions (1)
        'partial_interactions': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2023-01-01 00:00:30")]
        }),

        # Cutoff that includes all user interactions (14) and some item interactions (7)
        'middle_spread': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2023-01-01 00:07:30")]
        }),

        # Cutoff that includes most interactions for both entities
        'most_data': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2023-01-01 00:43:30")]
        }),

        # Cutoff after all interactions - should include everything
        'after_all': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2023-01-01 02:00:00")]
        }),

        # Test exact timestamp boundary (at exactly 00:00:00)
        # DFS should exclude interactions AT the cutoff time (strict less-than)
        'exact_boundary': pd.DataFrame({
            "user_id": [TEST_USER_ID],
            "item_id": [TEST_ITEM_ID],
            "cutoff_time": [pd.Timestamp("2023-01-01 00:00:00")]
        })
    }

    return scenarios

@pytest.fixture
def key_mappings():
    """Key mappings for test target dataframe."""
    return {
        "user_id": "user.user_id",
        "item_id": "item.item_id"
    }


def compute_expected_features(rdb_dataset, target_dataframe, cutoff_time_column=None):
    """Compute expected features directly from the raw tables for ground-truth checks."""
    expected = target_dataframe.copy()

    expected['user_id'] = expected['user_id'].astype(str)
    expected['item_id'] = expected['item_id'].astype(str)

    user_table = rdb_dataset.get_table('user').copy()
    user_table['user_id'] = user_table['user_id'].astype(str)
    user_table = user_table.set_index('user_id')

    item_table = rdb_dataset.get_table('item').copy()
    item_table['item_id'] = item_table['item_id'].astype(str)
    item_table = item_table.set_index('item_id')

    expected['d1__user.user_feature_0'] = expected['user_id'].map(user_table['user_feature_0'])
    expected['d1__item.item_feature_0'] = expected['item_id'].map(item_table['item_feature_0'])

    interactions = rdb_dataset.get_table('interaction').copy()
    interactions['user_id'] = interactions['user_id'].astype(str)
    interactions['item_id'] = interactions['item_id'].astype(str)
    interactions['timestamp'] = pd.to_datetime(interactions['timestamp'])

    if cutoff_time_column:
        cutoff_series = pd.to_datetime(expected[cutoff_time_column])
        user_counts = []
        item_counts = []
        for user_id, item_id, cutoff_time in zip(expected['user_id'], expected['item_id'], cutoff_series):
            eligible = interactions[interactions['timestamp'] < cutoff_time]
            user_counts.append(int((eligible['user_id'] == user_id).sum()))
            item_counts.append(int((eligible['item_id'] == item_id).sum()))
        expected['d2__user.COUNT(interaction)'] = user_counts
        expected['d2__item.COUNT(interaction)'] = item_counts
    else:
        user_counts = interactions.groupby('user_id').size()
        item_counts = interactions.groupby('item_id').size()
        expected['d2__user.COUNT(interaction)'] = expected['user_id'].map(user_counts).fillna(0).astype(int)
        expected['d2__item.COUNT(interaction)'] = expected['item_id'].map(item_counts).fillna(0).astype(int)

    return expected


def compute_expected_quantile_features(rdb_dataset, target_dataframe, cutoff_time_column=None):
    """Compute expected depth-3 quantile/mean features for engine comparison tests."""
    expected = target_dataframe.copy()
    expected['user_id'] = expected['user_id'].astype(str)
    expected['item_id'] = expected['item_id'].astype(str)

    user_table = rdb_dataset.get_table('user').copy()
    user_table['user_id'] = user_table['user_id'].astype(str)
    item_table = rdb_dataset.get_table('item').copy()
    item_table['item_id'] = item_table['item_id'].astype(str)

    interactions = rdb_dataset.get_table('interaction').copy()
    interactions['user_id'] = interactions['user_id'].astype(str)
    interactions['item_id'] = interactions['item_id'].astype(str)
    interactions['timestamp'] = pd.to_datetime(interactions['timestamp'])

    user_item = interactions.merge(item_table, on='item_id', how='left')
    item_user = interactions.merge(user_table, on='user_id', how='left')

    cutoff_series = (
        pd.to_datetime(expected[cutoff_time_column])
        if cutoff_time_column is not None
        else None
    )

    user_means, user_q25, user_q75 = [], [], []
    item_means, item_q25, item_q75 = [], [], []

    for idx, (user_id, item_id) in enumerate(zip(expected['user_id'], expected['item_id'])):
        cutoff_time = cutoff_series.iloc[idx] if cutoff_series is not None else None

        user_rows = user_item[user_item['user_id'] == user_id]
        if cutoff_time is not None:
            user_rows = user_rows[user_rows['timestamp'] < cutoff_time]
        user_values = user_rows['item_feature_0']
        user_means.append(user_values.mean() if len(user_values) else np.nan)
        user_q25.append(user_values.quantile(0.25) if len(user_values) else np.nan)
        user_q75.append(user_values.quantile(0.75) if len(user_values) else np.nan)

        item_rows = item_user[item_user['item_id'] == item_id]
        if cutoff_time is not None:
            item_rows = item_rows[item_rows['timestamp'] < cutoff_time]
        item_values = item_rows['user_feature_0']
        item_means.append(item_values.mean() if len(item_values) else np.nan)
        item_q25.append(item_values.quantile(0.25) if len(item_values) else np.nan)
        item_q75.append(item_values.quantile(0.75) if len(item_values) else np.nan)

    expected['d3__user.MEAN(interaction.item.item_feature_0)'] = user_means
    expected['d3__user.QUANTILE_25(interaction.item.item_feature_0)'] = user_q25
    expected['d3__user.QUANTILE_75(interaction.item.item_feature_0)'] = user_q75
    expected['d3__item.MEAN(interaction.user.user_feature_0)'] = item_means
    expected['d3__item.QUANTILE_25(interaction.user.user_feature_0)'] = item_q25
    expected['d3__item.QUANTILE_75(interaction.user.user_feature_0)'] = item_q75

    return expected


def assert_matches_expected(result_df, expected_df):
    """Assert that a result dataframe matches the deterministic expected output."""
    assert set(result_df.columns) == set(expected_df.columns), \
        f"Result columns {list(result_df.columns)} differ from expected {list(expected_df.columns)}"

    aligned_result = result_df[expected_df.columns].copy()
    aligned_expected = expected_df.copy()

    id_like_columns = [col for col in expected_df.columns if col.endswith('_id') or col in {"user_id", "item_id"}]
    for column in id_like_columns:
        aligned_result[column] = aligned_result[column].astype(str)
        aligned_expected[column] = aligned_expected[column].astype(str)

    aligned_result = aligned_result.reset_index(drop=True)
    aligned_expected = aligned_expected.reset_index(drop=True)

    pd.testing.assert_frame_equal(aligned_result, aligned_expected, check_dtype=False)


def compare_engine_results(ft_result, sql_result, target_columns):
    """Compare two engine outputs for shape, columns, and feature values."""
    assert ft_result.shape == sql_result.shape, \
        f"Shape mismatch: FT {ft_result.shape} vs SQL {sql_result.shape}"

    ft_features = [col for col in ft_result.columns if col not in target_columns]
    sql_features = [col for col in sql_result.columns if col not in target_columns]
    assert set(ft_features) == set(sql_features), \
        f"Feature columns differ: FT={ft_features}, SQL={sql_features}"

    for feature in ft_features:
        ft_values = ft_result[feature].fillna(0).values
        sql_values = sql_result[feature].fillna(0).values
        assert np.allclose(ft_values, sql_values, rtol=1e-5, atol=1e-8), \
            f"Feature values differ for {feature}"


class TestCustomAggregationPrimitives:
    """Tests for quantile_25, quantile_75, and discrete_entropy primitives."""

    @pytest.fixture
    def engine(self):
        return get_dfs_engine("featuretools", DFSConfig(feature_planner="featuretools", engine="featuretools"))

    def test_convert_primitives_maps_custom_names(self, engine):
        """Custom primitive names should resolve to primitive objects."""
        primitives = engine._convert_primitives(
            ["quantile_25", "quantile_75", "discrete_entropy", "count"]
        )
        assert isinstance(primitives[0], Quantile25)
        assert isinstance(primitives[1], Quantile75)
        assert isinstance(primitives[2], DiscreteEntropy)
        assert primitives[3] == "count"

    def test_quantile_25_primitive(self):
        """Quantile25 should match pandas 25th percentile."""
        quantile_fn = Quantile25().get_function()
        assert quantile_fn(pd.Series([1.0, 2.0, 3.0, 4.0])) == pytest.approx(1.75)

    def test_quantile_75_primitive(self):
        """Quantile75 should match pandas 75th percentile."""
        quantile_fn = Quantile75().get_function()
        assert quantile_fn(pd.Series([1.0, 2.0, 3.0, 4.0])) == pytest.approx(3.25)

    def test_discrete_entropy_uniform_distribution(self):
        """Uniform categories should have entropy log2(n)."""
        entropy_fn = DiscreteEntropy().get_function()
        assert entropy_fn(pd.Series(['a', 'b', 'c', 'd'])) == pytest.approx(2.0)

    def test_discrete_entropy_single_category(self):
        """A single category should have zero entropy."""
        entropy_fn = DiscreteEntropy().get_function()
        assert entropy_fn(pd.Series(['a', 'a', 'a'])) == pytest.approx(0.0)

    def test_discrete_entropy_all_null(self):
        """All-null input should return NaN."""
        entropy_fn = DiscreteEntropy().get_function()
        assert np.isnan(entropy_fn(pd.Series([np.nan, np.nan])))


class TestDFSConfig:
    """Test DFS configuration."""

    def test_default_config(self):
        """Test default DFS configuration."""
        config = DFSConfig()

        assert config.max_depth == 2
        assert config.use_cutoff_time == True
        assert config.engine == "rf2sql"
        assert config.feature_planner == "hopkeeper"
        assert config.max_nest == 2
        assert "count" in config.agg_primitives
        assert "mean" in config.agg_primitives

    def test_custom_config(self):
        """Test custom DFS configuration."""
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=3,
            engine="rf2sql",
            agg_primitives=["count", "sum"],
            use_cutoff_time=False
        )

        assert config.max_depth == 3
        assert config.engine == "rf2sql"
        assert config.agg_primitives == ["count", "sum"]
        assert config.use_cutoff_time == False


class TestEngineRegistration:
    """Test DFS engine registration system."""

    def test_get_dfs_engine_featuretools(self):
        """Test getting the Featuretools DFS engine."""
        config = DFSConfig(feature_planner="featuretools", engine="featuretools")
        engine = get_dfs_engine("featuretools", config)
        assert isinstance(engine, FeaturetoolsEngine)

    def test_get_dfs_engine_rf2sql(self):
        """Test getting the RF2SQL engine."""
        config = DFSConfig(feature_planner="featuretools", engine="rf2sql")
        engine = get_dfs_engine("rf2sql", config)
        assert isinstance(engine, RF2SQLEngine)


class TestFeaturetoolsEngine:
    """Test Featuretools engine implementation."""

    def test_engine_registration(self):
        """Test that Featuretools engine is properly registered."""
        config = DFSConfig(feature_planner="featuretools", engine="featuretools")
        engine = get_dfs_engine("featuretools", config)
        assert isinstance(engine, FeaturetoolsEngine)
        assert engine.name == "featuretools"

    def test_compute_features_basic(self, rdb_dataset, target_dataframe, key_mappings):
        """Test basic feature computation with Featuretools engine."""
        config = DFSConfig(
            feature_planner="featuretools",
            engine="featuretools",
            max_depth=2,
            agg_primitives=["count", "mean"],
            use_cutoff_time=False
        )

        engine = get_dfs_engine("featuretools", config)

        # Compute features
        result_df = engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None
        )

        print(result_df.columns)

        # Check that result contains original columns
        assert "user_id" in result_df.columns
        assert "item_id" in result_df.columns
        assert "interaction_time" in result_df.columns

        # Check the following features are in the result
        assert "d1__user.user_feature_0" in result_df.columns
        assert "d1__item.item_feature_0" in result_df.columns
        assert "d2__user.COUNT(interaction)" in result_df.columns
        assert "d2__item.COUNT(interaction)" in result_df.columns

        # Check that result has same number of rows
        assert len(result_df) == len(target_dataframe)

    def test_compute_features_with_cutoff_time(self, rdb_dataset, target_dataframe, key_mappings):
        """Test feature computation with cutoff time."""
        config = DFSConfig(
            feature_planner="featuretools",
            engine="featuretools",
            max_depth=2,
            agg_primitives=["count", "mean"],
            use_cutoff_time=True
        )

        engine = get_dfs_engine("featuretools", config)

        # Compute features with cutoff time
        result_df = engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time"
        )

        print(result_df.columns)

        # Check that result contains original columns
        assert "user_id" in result_df.columns
        assert "item_id" in result_df.columns
        assert "interaction_time" in result_df.columns

        # Check the following features are in the result
        assert "d1__user.user_feature_0" in result_df.columns
        assert "d1__item.item_feature_0" in result_df.columns
        assert "d2__user.COUNT(interaction)" in result_df.columns
        assert "d2__item.COUNT(interaction)" in result_df.columns

        # Check that result has same number of rows
        assert len(result_df) == len(target_dataframe)

class TestRF2SQLEngine:
    """Test RF2SQL engine implementation."""

    def test_engine_registration(self):
        """Test that RF2SQL engine is properly registered."""
        config = DFSConfig(feature_planner="featuretools", engine="rf2sql")
        engine = get_dfs_engine("rf2sql", config)
        assert isinstance(engine, RF2SQLEngine)
        assert engine.name == "rf2sql"

    def test_compute_features_basic(self, rdb_dataset, target_dataframe, key_mappings):
        """Test basic feature computation with RF2SQL engine."""
        config = DFSConfig(
            feature_planner="featuretools",
            engine="rf2sql",
            max_depth=2,
            agg_primitives=["count", "mean"],
            use_cutoff_time=False
        )

        engine = get_dfs_engine("rf2sql", config)

        # Compute features
        result_df = engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None
        )

        print(result_df.columns)

        # Check that result contains original columns
        assert "user_id" in result_df.columns
        assert "item_id" in result_df.columns
        assert "interaction_time" in result_df.columns

        # Check the following features are in the result
        assert "d1__user.user_feature_0" in result_df.columns
        assert "d1__item.item_feature_0" in result_df.columns
        assert "d2__user.COUNT(interaction)" in result_df.columns
        assert "d2__item.COUNT(interaction)" in result_df.columns

        # Check that result has same number of rows
        assert len(result_df) == len(target_dataframe)

    def test_num_unique_primitive(self):
        """num_unique should compile to COUNT(DISTINCT ...) and ignore NULLs like pandas nunique.

        A target row without child rows gets 0, like count, so the column is int64 whether
        or not such rows exist and the dtype does not depend on the split.
        """
        users = pd.DataFrame({"user_id": [1, 2, 3, 4]})
        events = pd.DataFrame({
            "event_id": [10, 11, 12, 13, 14, 15, 16],
            "user_id": [1, 1, 1, 2, 2, 3, 3],
            "kind": ["a", "b", "a", "c", None, "d", "d"],
        })
        rdb = create_rdb(
            tables={"user": users, "event": events},
            primary_keys={"user": "user_id", "event": "event_id"},
            foreign_keys=[("event", "user_id", "user", "user_id")],
        )
        config = DFSConfig(
            feature_planner="featuretools",
            engine="rf2sql",
            engine_path=":memory:",
            max_depth=2,
            agg_primitives=["num_unique"],
        )

        column = "d2__user.NUM_UNIQUE(event.kind)"
        expected = events.groupby("user_id")["kind"].nunique()

        with_events = compute_dfs_features(
            rdb,
            pd.DataFrame({"user_id": [1, 2, 3]}),
            key_mappings={"user_id": "user.user_id"},
            config=config,
        )
        assert with_events[column].dtype == "int64"
        assert with_events[column].tolist() == expected.loc[[1, 2, 3]].tolist()

        # User 4 has no events.
        without_events = compute_dfs_features(
            rdb,
            pd.DataFrame({"user_id": [1, 4]}),
            key_mappings={"user_id": "user.user_id"},
            config=config,
        )
        assert without_events[column].dtype == "int64"
        assert without_events[column].tolist() == [expected.loc[1], 0]

    def test_temp_db_file_removed_after_compute(self, tmp_path, monkeypatch):
        """Without engine_path, the generated temp DuckDB file is deleted after one-shot compute."""
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        users = pd.DataFrame({"user_id": [1, 2], "age": [25.0, 30.0]})
        rdb = create_rdb(tables={"user": users}, primary_keys={"user": "user_id"})
        config = DFSConfig(feature_planner="featuretools", engine="rf2sql", max_depth=1)
        assert config.engine_path is None

        compute_dfs_features(
            rdb,
            pd.DataFrame({"user_id": [1, 2]}),
            key_mappings={"user_id": "user.user_id"},
            config=config,
        )

        assert list(tmp_path.glob("fastdfs_*.db*")) == []


class TestEngineComparison:
    """Test that Featuretools and RF2SQL engines produce equivalent results."""

    def test_engines_produce_same_features_basic(self, rdb_dataset, target_dataframe, key_mappings):
        """Test that both engines produce the same features without cutoff time."""

        # Configure both engines with identical settings
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=2,
            agg_primitives=["count", "mean"],
            use_cutoff_time=False
        )

        # Compute features with Featuretools engine
        ft_engine = get_dfs_engine("featuretools", config)
        ft_result = ft_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None
        )

        # Compute features with RF2SQL engine
        sql_engine = get_dfs_engine("rf2sql", config)
        sql_result = sql_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None
        )

        expected = compute_expected_features(rdb_dataset, target_dataframe)

        assert_matches_expected(ft_result, expected)
        assert_matches_expected(sql_result, expected)

        compare_engine_results(ft_result, sql_result, target_dataframe.columns)
        print(f"✓ Both engines produced {len(expected.columns) - len(target_dataframe.columns)} features matching ground truth")

    def test_engines_produce_same_features_with_cutoff_time(self, rdb_dataset, target_dataframe, key_mappings):
        """Test that both engines produce the same features with cutoff time."""

        # Configure both engines with identical settings including cutoff time
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=2,
            agg_primitives=["count", "mean"],
            use_cutoff_time=True
        )

        # Compute features with Featuretools engine
        ft_engine = get_dfs_engine("featuretools", config)
        ft_result = ft_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time"
        )

        # Compute features with RF2SQL engine
        sql_engine = get_dfs_engine("rf2sql", config)
        sql_result = sql_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time"
        )

        expected = compute_expected_features(rdb_dataset, target_dataframe, cutoff_time_column="interaction_time")

        assert_matches_expected(ft_result, expected)
        assert_matches_expected(sql_result, expected)

        compare_engine_results(ft_result, sql_result, target_dataframe.columns)
        print(f"✓ Both engines with cutoff produced {len(expected.columns) - len(target_dataframe.columns)} features matching ground truth")

    def test_engines_produce_same_quantile_features(self, rdb_dataset, target_dataframe, key_mappings):
        """Test quantile_25 and quantile_75 features at depth 3 across both engines."""
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=3,
            agg_primitives=["mean", "quantile_25", "quantile_75"],
            use_cutoff_time=False,
        )

        ft_engine = get_dfs_engine("featuretools", config)
        ft_result = ft_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None,
        )

        sql_engine = get_dfs_engine("rf2sql", config)
        sql_result = sql_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column=None,
        )

        expected = compute_expected_quantile_features(rdb_dataset, target_dataframe)
        quantile_columns = [
            col for col in expected.columns
            if col not in target_dataframe.columns
        ]

        assert_matches_expected(ft_result[expected.columns], expected)
        assert_matches_expected(sql_result[expected.columns], expected)
        compare_engine_results(ft_result, sql_result, target_dataframe.columns)

        for column in quantile_columns:
            assert column in ft_result.columns
            assert column in sql_result.columns

    def test_engines_produce_same_quantile_features_with_cutoff_time(
        self, rdb_dataset, target_dataframe, key_mappings
    ):
        """Test quantile primitives respect temporal cutoff filtering."""
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=3,
            agg_primitives=["mean", "quantile_25", "quantile_75"],
            use_cutoff_time=True,
        )

        ft_engine = get_dfs_engine("featuretools", config)
        ft_result = ft_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time",
        )

        sql_engine = get_dfs_engine("rf2sql", config)
        sql_result = sql_engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time",
        )

        expected = compute_expected_quantile_features(
            rdb_dataset,
            target_dataframe,
            cutoff_time_column="interaction_time",
        )

        assert_matches_expected(ft_result[expected.columns], expected)
        assert_matches_expected(sql_result[expected.columns], expected)
        compare_engine_results(ft_result, sql_result, target_dataframe.columns)

    @pytest.mark.parametrize("engine_name", ["featuretools", "rf2sql"])
    @pytest.mark.parametrize("use_cutoff_time", [True, False])
    @pytest.mark.parametrize("max_depth", [1, 2])
    def test_target_dataframe_row_order_is_preserved(self, rdb_dataset, target_dataframe, key_mappings, engine_name, use_cutoff_time, max_depth):
        """Test that the row order of the target dataframe is preserved after DFS across different configs."""
        # Shuffle the target dataframe to create a non-default order
        shuffled_target_df = target_dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

        config = DFSConfig(
            feature_planner="featuretools",
            engine=engine_name,
            max_depth=max_depth,
            agg_primitives=["count", "max", "mean"],
            use_cutoff_time=use_cutoff_time
        )

        engine = get_dfs_engine(engine_name, config)

        result_df = engine.compute_features(
            rdb=rdb_dataset,
            target_dataframe=shuffled_target_df,
            key_mappings=key_mappings,
            cutoff_time_column="interaction_time" if use_cutoff_time else None
        )

        # The original columns in the result should have the exact same order and values
        # as the shuffled input dataframe.
        original_cols = shuffled_target_df.columns

        # Make a copy to avoid modifying the original dataframes
        left = result_df[original_cols].copy()
        right = shuffled_target_df.copy()

        # Convert key columns to string to handle dtype differences (e.g., categorical vs object)
        for col in key_mappings.keys():
            if col in left.columns and col in right.columns:
                left[col] = left[col].astype(str)
                right[col] = right[col].astype(str)

        # Reset index on both to ensure we are comparing values in order, not by index.
        left = left.reset_index(drop=True)
        right = right.reset_index(drop=True)

        pd.testing.assert_frame_equal(left, right, check_dtype=False)

        print(f"✓ Row order preserved for engine={engine_name}, cutoff={use_cutoff_time}, depth={max_depth}")

class TestHighLevelAPI:
    """Test the high-level API functions."""

    def test_load_rdb(self, test_data_path):
        """Test loading RDB using high-level API."""
        rdb = load_rdb(str(test_data_path))
        assert isinstance(rdb, RDB)
        assert len(rdb.table_names) == 3

    def test_compute_dfs_features_default_config(self, rdb_dataset, target_dataframe, key_mappings):
        """Test computing features with default configuration."""
        result_df = compute_dfs_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings
        )

        # Check basic properties
        assert len(result_df) == len(target_dataframe)
        assert "user_id" in result_df.columns
        assert "item_id" in result_df.columns

    def test_compute_dfs_features_with_overrides(self, rdb_dataset, target_dataframe, key_mappings):
        """Test computing features with config overrides."""
        result_df = compute_dfs_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings,
            config_overrides={
                "max_depth": 1,
                "feature_planner": "featuretools",
                "engine": "featuretools",
                "agg_primitives": ["count"]
            }
        )

        # Check basic properties
        assert len(result_df) == len(target_dataframe)
        assert "user_id" in result_df.columns

    def test_dfs_pipeline(self, rdb_dataset, target_dataframe, key_mappings):
        """Test DFS pipeline functionality."""
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=1,
            agg_primitives=["count"],
            engine="featuretools"
        )

        pipeline = DFSPipeline(
            transform_pipeline=None,  # No transforms for this test
            dfs_config=config
        )

        result_df = pipeline.compute_features(
            rdb=rdb_dataset,
            target_dataframe=target_dataframe,
            key_mappings=key_mappings
        )

        # Check basic properties
        assert len(result_df) == len(target_dataframe)
        assert "user_id" in result_df.columns


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_unknown_engine(self):
        """Test error for unknown engine name."""
        config = DFSConfig(feature_planner="featuretools", engine="nonexistent")

        with pytest.raises(ValueError, match="Unknown DFS engine"):
            get_dfs_engine("nonexistent", config)

    def test_empty_target_dataframe(self, rdb_dataset, key_mappings):
        """Test behavior with empty target dataframe."""
        empty_df = pd.DataFrame(columns=["user_id", "item_id"])

        result_df = compute_dfs_features(
            rdb=rdb_dataset,
            target_dataframe=empty_df,
            key_mappings=key_mappings,
            config_overrides={"max_depth": 1}
        )

        # Should return empty dataframe with original columns
        assert len(result_df) == 0
        assert "user_id" in result_df.columns
        assert "item_id" in result_df.columns

    def test_invalid_key_mappings(self, rdb_dataset, target_dataframe):
        """Test error for invalid key mappings."""
        invalid_mappings = {
            "user_id": "nonexistent.column"
        }

        # This should raise an error when trying to build relationships
        with pytest.raises(Exception):  # Could be various types depending on implementation
            compute_dfs_features(
                rdb=rdb_dataset,
                target_dataframe=target_dataframe,
                key_mappings=invalid_mappings
            )


class TestThoroughCutoffTimeScenarios:
    """
    Comprehensive test cases for cutoff time scenarios using hardcoded timestamps.
    Tests the DFS algorithm's temporal filtering behavior with carefully crafted cutoff times.
    """

    def test_cutoff_before_all_interactions(self, rdb_dataset, cutoff_test_scenarios, key_mappings):
        """Test cutoff time before all interaction timestamps."""
        target_df = cutoff_test_scenarios['before_all']

        print(f"Testing cutoff before all interactions: {target_df['cutoff_time'].iloc[0]}")

        expected = compute_expected_features(rdb_dataset, target_df, cutoff_time_column="cutoff_time")

        # Test with both engines
        for engine_name in ['featuretools', 'rf2sql']:
            config = DFSConfig(
                feature_planner="featuretools",
                engine=engine_name,
                max_depth=2,
                agg_primitives=["count", "mean"],
                use_cutoff_time=True
            )
            engine = get_dfs_engine(engine_name, config)

            result_df = engine.compute_features(
                rdb=rdb_dataset,
                target_dataframe=target_df,
                key_mappings=key_mappings,
                cutoff_time_column="cutoff_time"
            )

            assert_matches_expected(result_df, expected)

            # All count features should be 0 since cutoff is before all interactions
            count_features = [col for col in result_df.columns if 'COUNT' in col]
            for feature in count_features:
                values = result_df[feature].fillna(0)
                assert all(v == 0 for v in values), f"Expected 0 counts for {feature} with cutoff before all interactions in {engine_name}"

            print(f"✓ {engine_name}: Cutoff before all interactions correctly produces 0 counts")

    def test_cutoff_after_all_interactions(self, rdb_dataset, cutoff_test_scenarios, key_mappings):
        """Test cutoff time after all interaction timestamps."""
        target_df = cutoff_test_scenarios['after_all']

        print(f"Testing cutoff after all interactions: {target_df['cutoff_time'].iloc[0]}")

        # Expected counts based on our analysis: User=14, Item=14
        expected_user_count = 14
        expected_item_count = 14

        expected = compute_expected_features(rdb_dataset, target_df, cutoff_time_column="cutoff_time")
        user_count_col = [col for col in expected.columns if 'user.COUNT' in col][0]
        item_count_col = [col for col in expected.columns if 'item.COUNT' in col][0]
        assert expected[user_count_col].iloc[0] == expected_user_count
        assert expected[item_count_col].iloc[0] == expected_item_count

        # Test with both engines
        results = {}
        for engine_name in ['featuretools', 'rf2sql']:
            config = DFSConfig(
                feature_planner="featuretools",
                engine=engine_name,
                max_depth=2,
                agg_primitives=["count", "mean"],
                use_cutoff_time=True
            )
            engine = get_dfs_engine(engine_name, config)

            result_df = engine.compute_features(
                rdb=rdb_dataset,
                target_dataframe=target_df,
                key_mappings=key_mappings,
                cutoff_time_column="cutoff_time"
            )

            results[engine_name] = result_df

            assert_matches_expected(result_df, expected)

            # Check count features
            user_count_col = [col for col in result_df.columns if 'user.COUNT' in col][0]
            item_count_col = [col for col in result_df.columns if 'item.COUNT' in col][0]

            actual_user_count = result_df[user_count_col].fillna(0).iloc[0]
            actual_item_count = result_df[item_count_col].fillna(0).iloc[0]

            print(f"{engine_name}: User count={actual_user_count}, Item count={actual_item_count}")

            # Verify expected counts
            assert actual_user_count == expected_user_count, f"{engine_name}: Expected user count {expected_user_count}, got {actual_user_count}"
            assert actual_item_count == expected_item_count, f"{engine_name}: Expected item count {expected_item_count}, got {actual_item_count}"

            print(f"✓ {engine_name}: Cutoff after all interactions includes all data correctly")

        # Compare results between engines
        compare_engine_results(results['featuretools'], results['rf2sql'], target_df.columns)

    def test_partial_cutoff_scenarios(self, rdb_dataset, cutoff_test_scenarios, key_mappings):
        """Test cutoff times that include partial interaction data."""

        # Test scenarios with expected counts based on our analysis
        test_cases = [
            ('partial_interactions', 4, 1),  # User=4, Item=1
            ('middle_spread', 14, 7),        # User=14, Item=7
            ('most_data', 14, 13)            # User=14, Item=13
        ]

        for scenario_name, expected_user_count, expected_item_count in test_cases:
            target_df = cutoff_test_scenarios[scenario_name]
            cutoff_time = target_df['cutoff_time'].iloc[0]

            print(f"\nTesting {scenario_name} scenario: {cutoff_time}")
            print(f"Expected: User={expected_user_count}, Item={expected_item_count}")

            expected = compute_expected_features(rdb_dataset, target_df, cutoff_time_column="cutoff_time")
            user_count_col = [col for col in expected.columns if 'user.COUNT' in col][0]
            item_count_col = [col for col in expected.columns if 'item.COUNT' in col][0]
            assert expected[user_count_col].iloc[0] == expected_user_count
            assert expected[item_count_col].iloc[0] == expected_item_count

            # Test with both engines
            results = {}
            for engine_name in ['featuretools', 'rf2sql']:
                config = DFSConfig(
                    feature_planner="featuretools",
                    engine=engine_name,
                    max_depth=2,
                    agg_primitives=["count", "mean"],
                    use_cutoff_time=True
                )
                engine = get_dfs_engine(engine_name, config)

                result_df = engine.compute_features(
                    rdb=rdb_dataset,
                    target_dataframe=target_df,
                    key_mappings=key_mappings,
                    cutoff_time_column="cutoff_time"
                )

                results[engine_name] = result_df

                assert_matches_expected(result_df, expected)

                # Check count features
                user_count_col = [col for col in result_df.columns if 'user.COUNT' in col][0]
                item_count_col = [col for col in result_df.columns if 'item.COUNT' in col][0]

                actual_user_count = result_df[user_count_col].fillna(0).iloc[0]
                actual_item_count = result_df[item_count_col].fillna(0).iloc[0]

                print(f"  {engine_name}: User={actual_user_count}, Item={actual_item_count}")

                # Verify expected counts
                assert actual_user_count == expected_user_count, \
                    f"{engine_name} {scenario_name}: Expected user count {expected_user_count}, got {actual_user_count}"
                assert actual_item_count == expected_item_count, \
                    f"{engine_name} {scenario_name}: Expected item count {expected_item_count}, got {actual_item_count}"

            # Compare results between engines
            compare_engine_results(results['featuretools'], results['rf2sql'], target_df.columns)
            print(f"✓ {scenario_name}: Both engines produce correct and consistent results")

    def test_exact_timestamp_boundary(self, rdb_dataset, cutoff_test_scenarios, key_mappings):
        """
        Test cutoff exactly at an interaction timestamp.
        DFS should exclude interactions AT the cutoff time (strict less-than).
        This is the correct behavior - interactions at the exact cutoff time should not be included.
        """
        target_df = cutoff_test_scenarios['exact_boundary']
        cutoff_time = target_df['cutoff_time'].iloc[0]  # 2023-01-01 00:00:00

        print(f"Testing exact boundary at: {cutoff_time}")
        print("DFS should use strict less-than, so interactions AT this timestamp should be excluded")

        # Expected: 0 counts since cutoff should exclude interactions AT the cutoff time
        expected_user_count = 0
        expected_item_count = 0

        expected = compute_expected_features(rdb_dataset, target_df, cutoff_time_column="cutoff_time")
        user_count_col = [col for col in expected.columns if 'user.COUNT' in col][0]
        item_count_col = [col for col in expected.columns if 'item.COUNT' in col][0]
        assert expected[user_count_col].iloc[0] == expected_user_count
        assert expected[item_count_col].iloc[0] == expected_item_count

        # Test with both engines - expecting correct behavior (strict <)
        results = {}
        for engine_name in ['featuretools', 'rf2sql']:
            config = DFSConfig(
                feature_planner="featuretools",
                engine=engine_name,
                max_depth=2,
                agg_primitives=["count"],
                use_cutoff_time=True
            )
            engine = get_dfs_engine(engine_name, config)

            result_df = engine.compute_features(
                rdb=rdb_dataset,
                target_dataframe=target_df,
                key_mappings=key_mappings,
                cutoff_time_column="cutoff_time"
            )

            results[engine_name] = result_df

            assert_matches_expected(result_df, expected)

            user_count_col = [col for col in result_df.columns if 'user.COUNT' in col][0]
            item_count_col = [col for col in result_df.columns if 'item.COUNT' in col][0]

            actual_user_count = result_df[user_count_col].fillna(0).iloc[0]
            actual_item_count = result_df[item_count_col].fillna(0).iloc[0]

            print(f"  {engine_name}: User={actual_user_count}, Item={actual_item_count}")

            # Should equal 0 (strict less-than excludes interactions AT cutoff time)
            assert actual_user_count == expected_user_count, \
                f"{engine_name}: Expected {expected_user_count} (strict <), got {actual_user_count}"
            assert actual_item_count == expected_item_count, \
                f"{engine_name}: Expected {expected_item_count} (strict <), got {actual_item_count}"

            print(f"✓ {engine_name}: Correctly excludes interactions AT cutoff timestamp")

        # Compare results between engines - they should be identical
        compare_engine_results(results['featuretools'], results['rf2sql'], target_df.columns)

    def test_engine_consistency_across_all_scenarios(self, rdb_dataset, cutoff_test_scenarios, key_mappings):
        """Test that both engines produce identical results across all cutoff scenarios.
        Note: Skips exact_boundary scenario due to known featuretools bug with cutoff time boundary handling.
        """

        # Skip exact_boundary due to known featuretools bug (uses <= instead of strict <)
        scenarios_to_test = {k: v for k, v in cutoff_test_scenarios.items() if k != 'exact_boundary'}


        for scenario_name, target_df in scenarios_to_test.items():
            print(f"\nTesting engine consistency for: {scenario_name}")

            expected = compute_expected_features(rdb_dataset, target_df, cutoff_time_column="cutoff_time")

            # Get results from both engines
            ft_config = DFSConfig(feature_planner="featuretools", engine="featuretools", max_depth=2, agg_primitives=["count", "mean"], use_cutoff_time=True)
            sql_config = DFSConfig(feature_planner="featuretools", engine="rf2sql", max_depth=2, agg_primitives=["count", "mean"], use_cutoff_time=True)

            ft_engine = get_dfs_engine("featuretools", ft_config)
            sql_engine = get_dfs_engine("rf2sql", sql_config)

            ft_result = ft_engine.compute_features(
                rdb=rdb_dataset, target_dataframe=target_df, key_mappings=key_mappings, cutoff_time_column="cutoff_time"
            )
            sql_result = sql_engine.compute_features(
                rdb=rdb_dataset, target_dataframe=target_df, key_mappings=key_mappings, cutoff_time_column="cutoff_time"
            )

            assert_matches_expected(ft_result, expected)
            assert_matches_expected(sql_result, expected)

            # Compare results
            compare_engine_results(ft_result, sql_result, target_df.columns)
            print(f"✓ Engines produce identical results for {scenario_name}")

        print(f"\n✓ All engine consistency tests passed across {len(scenarios_to_test)} scenarios")
        print("Note: exact_boundary scenario skipped due to known featuretools cutoff boundary bug")
