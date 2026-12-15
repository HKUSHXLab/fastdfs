"""
Tests for Phase 4 API - New table-centric DFS interface.
"""

from loguru import logger
logger.enable("fastdfs")

import pytest
import pandas as pd
from pathlib import Path

from fastdfs.api import load_rdb, compute_dfs_features, DFSPipeline
from fastdfs.dfs import DFSConfig
from fastdfs.transform import RDBTransformPipeline, HandleDummyTable, FeaturizeDatetime, FilterColumn, RDBTransformWrapper


class TestPhase4API:
    """Test the new Phase 4 table-centric API."""
    
    @pytest.fixture
    def test_rdb_path(self):
        """Path to test RDB dataset."""
        return Path(__file__).parent / "data" / "test_rdb_new"
    
    @pytest.fixture
    def sample_target_df(self, test_rdb_path):
        """Sample target dataframe for testing."""
        # Load actual IDs from the dataset
        import numpy as np
        user_data = np.load(test_rdb_path / "data" / "user.npz", allow_pickle=True)
        item_data = np.load(test_rdb_path / "data" / "item.npz", allow_pickle=True)
        
        user_ids = user_data['user_id'][:3]
        item_ids = item_data['item_id'][:3]

        return pd.DataFrame({
            "user_id": [user_ids[0], user_ids[1], user_ids[2], user_ids[0], user_ids[1]],
            "item_id": [item_ids[0], item_ids[1], item_ids[2], item_ids[1], item_ids[0]],
            "timestamp": pd.to_datetime([
                "2023-01-01 10:00:00", 
                "2023-01-02 11:00:00", 
                "2023-01-03 12:00:00",
                "2023-01-04 13:00:00",
                "2023-01-05 14:00:00"
            ])
        })
    
    def test_load_rdb(self, test_rdb_path):
        """Test loading RDB dataset."""
        rdb = load_rdb(str(test_rdb_path))
        
        assert rdb.metadata.name == "sbm_user_item"
        assert len(rdb.table_names) == 3
        assert "user" in rdb.table_names
        assert "item" in rdb.table_names
        assert "interaction" in rdb.table_names
    
    def test_compute_dfs_features_basic(self, test_rdb_path, sample_target_df):
        """Test basic DFS feature computation."""
        rdb = load_rdb(str(test_rdb_path))
        
        features_df = compute_dfs_features(
            rdb=rdb,
            target_dataframe=sample_target_df,
            key_mappings={
                "user_id": "user.user_id",
                "item_id": "item.item_id"
            },
            cutoff_time_column="timestamp",
            config_overrides={
                "max_depth": 2,
                "feature_planner": "featuretools",
                "engine": "featuretools"
            }
        )
        
        # Should have original columns plus generated features
        assert len(features_df.columns) > len(sample_target_df.columns)
        assert len(features_df) == len(sample_target_df)
        
        # Original columns should be preserved
        for col in sample_target_df.columns:
            assert col in features_df.columns
    
    def test_compute_dfs_features_with_config(self, test_rdb_path, sample_target_df):
        """Test DFS feature computation with custom config."""
        rdb = load_rdb(str(test_rdb_path))
        
        config = DFSConfig(
            feature_planner="featuretools",
            max_depth=1,
            engine="featuretools",
            agg_primitives=["count", "mean"]
        )
        
        features_df = compute_dfs_features(
            rdb=rdb,
            target_dataframe=sample_target_df,
            key_mappings={
                "user_id": "user.user_id",
                "item_id": "item.item_id"
            },
            cutoff_time_column="timestamp",
            config=config
        )
        
        assert len(features_df.columns) > len(sample_target_df.columns)
        assert len(features_df) == len(sample_target_df)
    
    def test_dfs_pipeline_with_transforms(self, test_rdb_path, sample_target_df):
        """Test DFS pipeline with transform preprocessing."""
        rdb = load_rdb(str(test_rdb_path))
        
        # Create transform pipeline
        transform_pipeline = RDBTransformPipeline([
            HandleDummyTable(),
            RDBTransformWrapper(FeaturizeDatetime(features=["year", "month"])),
            RDBTransformWrapper(FilterColumn(drop_redundant=True))
        ])
        
        # Create DFS pipeline
        pipeline = DFSPipeline(
            transform_pipeline=transform_pipeline,
            dfs_config=DFSConfig(feature_planner="featuretools", max_depth=2, engine="featuretools")
        )
        
        features_df = pipeline.compute_features(
            rdb=rdb,
            target_dataframe=sample_target_df,
            key_mappings={
                "user_id": "user.user_id",
                "item_id": "item.item_id"
            },
            cutoff_time_column="timestamp"
        )
        
        assert len(features_df.columns) > len(sample_target_df.columns)
        assert len(features_df) == len(sample_target_df)
    
    def test_different_engines_produce_features(self, test_rdb_path, sample_target_df):
        """Test that both engines can generate features."""
        rdb = load_rdb(str(test_rdb_path))
        
        # Test Featuretools engine
        ft_features = compute_dfs_features(
            rdb=rdb,
            target_dataframe=sample_target_df,
            key_mappings={"user_id": "user.user_id", "item_id": "item.item_id"},
            cutoff_time_column="timestamp",
            config_overrides={
                "max_depth": 2,
                "feature_planner": "featuretools",
                "engine": "featuretools",
            }
        )
        
        # Test RF2SQL engine  
        sql_features = compute_dfs_features(
            rdb=rdb,
            target_dataframe=sample_target_df,
            key_mappings={"user_id": "user.user_id", "item_id": "item.item_id"},
            cutoff_time_column="timestamp",
            config_overrides={"max_depth": 2, "engine": "rf2sql"}
        )
        
        # Both should generate features
        assert len(ft_features.columns) > len(sample_target_df.columns)
        assert len(sql_features.columns) > len(sample_target_df.columns)
        
        # Both should have same number of rows
        assert len(ft_features) == len(sample_target_df)
        assert len(sql_features) == len(sample_target_df)


def test_dfs_config_warns_on_unknown_keyword():
    with pytest.warns(UserWarning, match=r"Unknown DFSConfig key 'max_dpeth' in DFSConfig is ignored\. Did you mean 'max_depth'\?"):
        config = DFSConfig(feature_planner="featuretools", engine="rf2sql", max_dpeth=3)
    assert config.max_depth == DFSConfig().max_depth
    assert not hasattr(config, "max_dpeth")

    with pytest.warns(UserWarning, match="Unknown DFSConfig key 'not_a_field'"):
        DFSConfig.model_validate({"not_a_field": 1})


def test_dfs_config_known_keywords_do_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DFSConfig(feature_planner="featuretools", engine="rf2sql", max_depth=3, engine_path=":memory:")


def test_config_overrides_warn_on_unknown_keys(tiny_rdb):
    target = pd.DataFrame({"user_id": [1, 2]})
    with pytest.warns(UserWarning, match="Unknown DFSConfig key 'copy' in config_overrides") as record:
        out = compute_dfs_features(
            tiny_rdb,
            target,
            key_mappings={"user_id": "user.user_id"},
            config=DFSConfig(feature_planner="featuretools", engine="rf2sql", engine_path=":memory:", agg_primitives=["count"]),
            # "copy" is a method on pydantic models, not a field; it must not be set.
            config_overrides={"max_depth": 1, "copy": 1},
        )
    assert len([w for w in record if "Unknown DFSConfig key" in str(w.message)]) == 1
    # max_depth=1 was applied: only the user's own columns, no aggregations.
    assert not any("COUNT" in c for c in out.columns)
