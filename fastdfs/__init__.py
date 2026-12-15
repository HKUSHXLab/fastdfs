# FastDFS - Deep Feature Synthesis for Tabular Data
"""
FastDFS - Fast Deep Feature Synthesis

A standalone package for deep feature synthesis using a table-centric approach.
"""

__version__ = "2.0.0"

from loguru import logger
logger.disable("fastdfs")

# Main Table-Centric API
from .api import (
    create_rdb,
    load_rdb,
    compute_dfs_features,
    DFSPipeline,
    DFSSession,
    DFSSessionError,
)

# Core components
from .dfs import DFSConfig, InvalidTimeColumnError
from .dataset.rdb import RDB, RDBDataset
from .transform import (
    RDBTransform,
    RDBTransformPipeline,
    RDBTransformWrapper,
    FeaturizeDatetime, 
    FilterColumn, 
    HandleDummyTable
)

__all__ = [
    # Main API
    "create_rdb",
    "load_rdb",
    "compute_dfs_features", 
    "DFSPipeline",
    "DFSSession",
    "DFSSessionError",
    "InvalidTimeColumnError",
    
    # Core components
    "DFSConfig",
    "RDB",
    "RDBDataset",
    "RDBTransform",
    "RDBTransformPipeline",
    "RDBTransformWrapper",
    "FeaturizeDatetime",
    "FilterColumn", 
    "HandleDummyTable"
]
