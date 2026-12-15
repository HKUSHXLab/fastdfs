"""
New DFS Engine Interface Package.

This package provides the new table-centric DFS engine interface.
"""

from .base_engine import DFSEngine, DFSConfig, InvalidTimeColumnError, get_dfs_engine, dfs_engine, dfs_feature_column_name
from .rf2sql_engine import RF2SQLEngine, assemble_rf2sql_feature_frames
from .session import DFSSession, DFSSessionError


def __getattr__(name: str):
    """Import the pandas engine only when a caller asks for the class."""
    if name == "FeaturetoolsEngine":
        from .featuretools_engine import FeaturetoolsEngine

        return FeaturetoolsEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'DFSEngine',
    'DFSConfig',
    'dfs_feature_column_name',
    'get_dfs_engine',
    'dfs_engine',
    'FeaturetoolsEngine',
    'RF2SQLEngine',
    'assemble_rf2sql_feature_frames',
    'DFSSession',
    'DFSSessionError',
    'InvalidTimeColumnError',
]
