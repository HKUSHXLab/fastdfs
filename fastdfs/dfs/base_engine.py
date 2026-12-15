"""
New DFS Engine Interface for table-centric feature engineering.

This module implements the new DFS engine interface that works with external
target dataframes and simplified RDB datasets, removing the dependency on tasks.
"""

import abc
import difflib
import warnings
from typing import Dict, List, Literal, Optional, Any, Tuple
import pandas as pd
import numpy as np
from loguru import logger
import pydantic
import woodwork as ww
from woodwork.type_sys.utils import col_is_datetime

from ..dataset.rdb import RDB
from ..dataset.meta import RDBColumnDType, RDBColumnSchema

__all__ = [
    'DFSConfig',
    'DFSEngine',
    'dfs_feature_column_name',
    'get_dfs_engine',
    'dfs_engine',
    'Quantile25',
    'Quantile75',
    'DiscreteEntropy',
]


def dfs_feature_column_name(feature: Any) -> str:
    """Stable column name for a DFS feature, including Featuretools relationship depth.

    Depth is ``FeatureBase.get_depth()`` (0 = identity on the target row, 1 = one hop, …).
    Format: ``d{depth}__`` + ``feature.get_name()`` so the original Featuretools name stays
    parseable after the prefix.

    Examples
    --------
    - ``d0__intime`` — target-frame identity / time column feature at depth 0
    - ``d2__patients.MEAN(admissions.MEAN(icustays.los_icu))`` — nested aggregation at depth 2
    """
    return f"d{int(feature.get_depth())}__{feature.get_name()}"


def dfs_feature_renames(features: List[Any]) -> Dict[str, str]:
    """Map Featuretools feature names to ``dfs_feature_column_name`` where they differ."""
    renames = {}
    for f in features:
        old = f.get_name()
        new = dfs_feature_column_name(f)
        if old != new:
            renames[old] = new
    return renames


def _warn_unknown_config_keys(keys, known, where: str) -> None:
    """Warn once per key that is not a DFSConfig field (such keys are ignored)."""
    for key in keys:
        if key in known:
            continue
        close = difflib.get_close_matches(str(key), list(known), n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        warnings.warn(f"Unknown DFSConfig key '{key}' in {where} is ignored.{hint}", UserWarning)


class InvalidTimeColumnError(TypeError, ValueError):
    """A time column or cutoff column whose values are not datetimes or numbers.

    Subclasses TypeError, which woodwork raised for these inputs before rf2sql
    planned on 0-row frames, and ValueError, since the values are what is wrong.
    """


def to_naive_datetime(series: pd.Series) -> pd.Series:
    """Convert to naive datetimes with woodwork's ``Datetime`` logical type.

    This is the conversion full-frame planning applied, so values match it: the
    format is inferred from a sample, two-digit years use woodwork's pivot,
    values that don't fit become NaT (with a warning), and timezones are dropped
    keeping the wall time (mixed UTC offsets are converted to UTC first).
    """
    return ww.logical_types.Datetime().transform(series)


def is_valid_time_column(series: pd.Series) -> bool:
    """Woodwork's rule for a ``Datetime`` time index: numeric, or values that all
    parse as datetimes (missing values aside)."""
    return pd.api.types.is_numeric_dtype(series) or col_is_datetime(series)


def coerce_target_key_types(
    rdb: RDB, target_dataframe: pd.DataFrame, key_mappings: Dict[str, str]
) -> None:
    """Validate key mappings and convert target key columns to string, in place."""
    for target_col, rdb_key in key_mappings.items():
        if target_col not in target_dataframe.columns:
            raise ValueError(f"Key column '{target_col}' not found in target dataframe.")

        table_name, col_name = rdb_key.split('.')
        try:
            table_meta = rdb.get_table_metadata(table_name)
        except ValueError:
            raise ValueError(f"Table '{table_name}' not found in RDB.")

        if col_name not in table_meta.column_dict:
            raise ValueError(f"Column '{col_name}' not found in table '{table_name}'.")

        col_meta = table_meta.column_dict[col_name]

        if col_meta.dtype != RDBColumnDType.primary_key:
            raise ValueError(f"RDB column '{rdb_key}' is not a primary key. Key mappings must point to primary keys.")

        if col_meta.dtype in (RDBColumnDType.primary_key, RDBColumnDType.foreign_key):
            # Convert target column to string to match RDB key columns (which should always be string)
            target_col_dtype = target_dataframe[target_col].dtype

            # Convert to string if not already string (categorical is converted for consistency)
            if not pd.api.types.is_string_dtype(target_col_dtype):
                try:
                    target_dataframe[target_col] = target_dataframe[target_col].astype(str)

                    # Log the conversion for transparency
                    logger.debug(
                        f"Converted target column '{target_col}' from {target_col_dtype} to string "
                        f"to match RDB key '{rdb_key}'"
                    )
                except (ValueError, TypeError) as e:
                    # If conversion fails, raise a helpful error
                    raise TypeError(
                        f"Failed to convert column '{target_col}' from {target_col_dtype} to string "
                        f"to match RDB key '{rdb_key}'. Original error: {e}. "
                        f"Please ensure the values are compatible or manually convert: "
                        f"target_df['{target_col}'] = target_df['{target_col}'].astype(str)"
                    )


def __getattr__(name: str):
    """Load Featuretools primitives only when a caller asks for them."""
    if name in {"Quantile25", "Quantile75", "DiscreteEntropy"}:
        from . import featuretools_primitives

        return getattr(featuretools_primitives, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


HOPKEEPER_AGGREGATORS = frozenset(
    {
        "max",
        "min",
        "mean",
        "sum",
        "std",
        "count",
        "mode",
        "num_unique",
        "all",
        "any",
        "num_true",
        "percent_true",
        "passthrough",
    }
)

# Requested-only. HopKeeper applies them to boolean columns.
_BOOLEAN_AGGREGATORS = {
    "all": "All",
    "any": "Any",
    "num_true": "NumTrue",
    "percent_true": "PercentTrue",
}


def reject_hopkeeper_on_featuretools_engine(config: "DFSConfig") -> None:
    """The pandas engine computes Featuretools feature objects, not HopKeeper's."""
    if config.feature_planner == "hopkeeper" and config.engine == "featuretools":
        raise ValueError(
            "feature_planner='hopkeeper' cannot be computed with engine='featuretools'. "
            "Use engine='rf2sql', or set feature_planner='featuretools'."
        )


class DFSConfig(pydantic.BaseModel):
    """
    Configuration model for Deep Feature Synthesis parameters.

    This class defines all the configurable parameters for the DFS process,
    including aggregation primitives, depth limits, and engine selection.

    Attributes:
        agg_primitives: List of aggregation primitive names to use. See
            ``docs/aggregation_primitives.md`` in the package repo for supported
            primitives per engine (rf2sql vs featuretools).
        max_depth: Maximum depth for feature generation
        use_cutoff_time: Whether to use temporal cutoff times
        feature_planner: Who builds the feature list. ``hopkeeper`` is the default.
            ``featuretools`` runs Featuretools DFS and requires the
            ``fastdfs[featuretools]`` extra.
        max_nest: HopKeeper nesting limit. Ignored by the Featuretools planner.
        engine: Name of the engine that computes feature values. ``rf2sql``
            compiles the planned features to DuckDB SQL. ``featuretools`` is
            the pandas executor and requires ``feature_planner='featuretools'``.
        engine_path: Optional path for engine-specific configuration
        max_features: Maximum number of features to generate
        include_entities: List of entities to include in feature generation
        ignore_entities: List of entities to ignore in feature generation
        chunk_size: Chunk size for batch processing
        n_jobs: Number of parallel jobs for computation
        rf2sql_concat_chunk_size: rf2sql only — number of per-feature SQL frames to concat per
            intermediate block when assembling the wide matrix (default 512).
        rf2sql_sql_workers: Number of concurrent queries sharing one DuckDB database.
        rf2sql_merge_queries: Merge compatible feature projections before execution.
        rf2sql_threads: Global DuckDB thread count, independent of worker count.
        rf2sql_memory_limit: DuckDB memory limit; does not limit total process memory.
        rf2sql_temp_directory: Directory for DuckDB spill files.
        include_cutoff_time: When True, include RDB rows whose time equals the task cutoff
            (``<=`` in rf2sql; featuretools ``include_cutoff_time=True``). Default False keeps
            strict ``<`` for other datasets.
    """
    agg_primitives: List[str] = [
        "max",
        "min",
        "mean",
        "std",
        "count",
        "mode",
    ]
    max_depth: int = 2
    feature_planner: Literal["hopkeeper", "featuretools"] = "hopkeeper"
    max_nest: int = pydantic.Field(default=2, ge=0)
    use_cutoff_time: bool = True
    engine: str = "rf2sql"
    engine_path: Optional[str] = None
    max_features: int = -1
    include_entities: Optional[List[str]] = None
    ignore_entities: Optional[List[str]] = None
    chunk_size: Optional[int] = None
    n_jobs: int = 1
    # rf2sql: when stitching one DuckDB result per feature, concat this many skinny frames
    # at a time before a final horizontal concat (memory vs overhead tradeoff).
    rf2sql_concat_chunk_size: int = 512
    # Concurrent queries share one DuckDB database.
    rf2sql_sql_workers: int = 1
    rf2sql_merge_queries: bool = True
    rf2sql_threads: Optional[int] = pydantic.Field(default=None, ge=1)
    rf2sql_memory_limit: Optional[str] = None
    rf2sql_temp_directory: Optional[str] = None
    include_cutoff_time: bool = False

    @pydantic.model_validator(mode="before")
    @classmethod
    def _warn_unknown_keys(cls, data: Any) -> Any:
        # Unknown keys are ignored (pydantic's default); warn so typos are noticed.
        if isinstance(data, dict):
            _warn_unknown_config_keys(data, cls.model_fields, "DFSConfig")
        return data

    @pydantic.model_validator(mode="after")
    def _planner_matches_engine(self) -> "DFSConfig":
        reject_hopkeeper_on_featuretools_engine(self)
        return self


class DFSEngine:
    """Base class for DFS computation engines."""

    # Whether planning registers 0-row RDB frames (columns and types only) in the
    # Featuretools EntitySet. Only valid for engines that compute values outside it.
    plans_on_empty_frames = False

    def __init__(self, config: DFSConfig):
        self.config = config

    def compute_features(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str] = None,
        config_overrides: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        Compute DFS features for a target dataframe using RDB context.

        Args:
            rdb: The relational database providing context for feature generation
            target_dataframe: DataFrame to augment with features (doesn't need to exist in RDB)
            key_mappings: Map from target_dataframe columns to RDB primary keys
                         e.g., {"user_id": "user.user_id", "item_id": "item.item_id"}
            cutoff_time_column: Column name in target_dataframe for temporal cutoff (optional)
            config_overrides: Dictionary of config parameters to override for this computation

        Returns:
            DataFrame with original target_dataframe data plus generated features
        """
        # Merge config overrides
        effective_config = self.config.model_copy(deep=True)
        if config_overrides:
            _warn_unknown_config_keys(config_overrides, DFSConfig.model_fields, "config_overrides")
            for key, value in config_overrides.items():
                # Only declared fields: hasattr() would also accept methods like copy.
                if key in DFSConfig.model_fields:
                    setattr(effective_config, key, value)
            reject_hopkeeper_on_featuretools_engine(effective_config)

        return self._compute_features_impl(
            rdb, target_dataframe, key_mappings, cutoff_time_column, effective_config
        )

    def _compute_features_impl(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        config: DFSConfig
    ) -> pd.DataFrame:
        """Implementation-specific feature computation."""

        # Handle empty target dataframe
        if len(target_dataframe) == 0:
            return target_dataframe

        target_df_with_index, target_df_for_engine = self._prepare_target_for_engine(
            target_dataframe, key_mappings, cutoff_time_column
        )

        # Phase 1: Feature preparation (common logic in base class)
        features = self.prepare_features(rdb, target_df_for_engine, key_mappings, cutoff_time_column, config)

        if len(features) == 0:
            logger.warning("No features generated, check your configuration or data.")
            return target_dataframe

        # Phase 2: Feature computation (engine-specific logic in subclasses)
        feature_matrix = self.compute_feature_matrix(
            rdb, target_df_for_engine, key_mappings, cutoff_time_column, features, config
        )

        renames = dfs_feature_renames(features)
        if renames:
            feature_matrix = feature_matrix.rename(columns=renames, copy=False)

        return self._join_features_to_target(
            target_df_with_index, feature_matrix, target_dataframe.index
        )

    def _prepare_target_for_engine(
        self,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Add ``__target_index__`` and keep only the columns engines may see.

        Returns ``(target_df_with_index, target_df_for_engine)``: the full target
        with the index column, and a defensive copy holding only the index, key
        and cutoff columns, which engines are free to mutate.
        """
        target_index = "__target_index__"
        if target_index in target_dataframe.columns:
            raise ValueError(f"Target dataframe cannot contain reserved column name '{target_index}'.")
        # Assign creates a new dataframe but reuses underlying blocks where possible.
        target_df_with_index = target_dataframe.assign(
            **{target_index: np.arange(len(target_dataframe))}
        )

        # This defines the contract for the engines: they only see keys, time, and index.
        columns_to_keep = {target_index}
        columns_to_keep.update(key_mappings.keys())
        if cutoff_time_column:
            columns_to_keep.add(cutoff_time_column)

        target_df_for_engine = target_df_with_index[list(columns_to_keep)].copy()
        if cutoff_time_column:
            cutoff = target_df_for_engine[cutoff_time_column]
            # Reject values woodwork would reject for a time index: a NaT cutoff
            # would silently match no history. Check all-missing explicitly too,
            # because col_is_datetime accepts an all-NaT datetime64 column by dtype
            # (one-shot planning still rejects it, but a session only plans once).
            # Bool counts as numeric for pandas, but woodwork rejects it as a cutoff.
            # An empty split has nothing to check.
            if len(cutoff) and (
                pd.api.types.is_bool_dtype(cutoff)
                or cutoff.isna().all()
                or not is_valid_time_column(cutoff)
            ):
                raise InvalidTimeColumnError(
                    f"Cutoff time column '{cutoff_time_column}' has values that cannot be "
                    f"parsed as datetimes (or has no values)."
                )
            # Fix the cutoff type here, before planning and ingest, so every split
            # (and every DFSSession compute) reaches DuckDB as datetime64[ns].
            if not pd.api.types.is_numeric_dtype(cutoff):
                target_df_for_engine[cutoff_time_column] = to_naive_datetime(cutoff)
        return target_df_with_index, target_df_for_engine

    def _join_features_to_target(
        self,
        target_df_with_index: pd.DataFrame,
        feature_matrix: pd.DataFrame,
        original_index: pd.Index,
    ) -> pd.DataFrame:
        """Join features onto the target rows by ``__target_index__`` and restore the original index."""
        target_index = "__target_index__"
        if target_index not in feature_matrix.columns:
            raise ValueError(f"Feature matrix is missing the target index column '{target_index}'.")

        target_with_idx = target_df_with_index.set_index(target_index)
        features_with_idx = feature_matrix.set_index(target_index)
        merged = target_with_idx.join(features_with_idx, how="left")
        merged.index = original_index
        return merged

    def prepare_features(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        config: DFSConfig
    ) -> List[Any]:
        """Build the feature list for one planner.

        Several key mappings are planned one key at a time and unioned by
        feature name. ``feature_planner='hopkeeper'`` calls HopKeeper.
        ``feature_planner='featuretools'`` runs Featuretools DFS.
        """
        
        # Workaround for multiple keys: process each key separately
        if len(key_mappings) > 1:
            logger.info(f"Detected {len(key_mappings)} key mappings. Processing each separately to avoid path conflicts.")
            all_features = []
            feature_names_seen = set()
            
            for key_idx, (key_col, rdb_ref) in enumerate(key_mappings.items(), 1):
                logger.info(f"Processing key {key_idx}/{len(key_mappings)}: {key_col} -> {rdb_ref}")
                
                # Recursively call with single key
                single_key_features = self.prepare_features(
                    rdb, target_dataframe, {key_col: rdb_ref}, cutoff_time_column, config
                )
                
                # Collect unique features
                new_count = 0
                for feat in single_key_features:
                    feat_name = feat.get_name()
                    if feat_name not in feature_names_seen:
                        all_features.append(feat)
                        feature_names_seen.add(feat_name)
                        new_count += 1
                
                logger.info(f"Added {new_count} unique features from {key_col}")
            
            logger.info(f"Total unique features from all keys: {len(all_features)}")
            return all_features

        if config.feature_planner == "hopkeeper":
            return self._prepare_hopkeeper_features(
                rdb, target_dataframe, key_mappings, config
            )
        if config.feature_planner == "featuretools":
            return self._prepare_featuretools_features(
                rdb, target_dataframe, key_mappings, cutoff_time_column, config
            )
        raise ValueError(f"Unknown feature_planner: {config.feature_planner!r}")

    def _prepare_hopkeeper_features(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        config: DFSConfig,
    ) -> List[Any]:
        """Plan with HopKeeper and return the lowered feature objects."""
        unknown = [name for name in config.agg_primitives if name not in HOPKEEPER_AGGREGATORS]
        if unknown:
            raise ValueError(
                "HopKeeper planner does not support aggregators "
                f"{unknown}. Supported names: {sorted(HOPKEEPER_AGGREGATORS)}."
            )
        requested_bool = [name for name in config.agg_primitives if name in _BOOLEAN_AGGREGATORS]
        if requested_bool:
            import hopkeeper.ft_types as hk_types

            missing = [
                name
                for name in requested_bool
                if not hasattr(hk_types, _BOOLEAN_AGGREGATORS[name])
            ]
            if missing:
                raise ValueError(
                    "This HopKeeper install cannot plan boolean aggregators "
                    f"{missing}. They need the HopKeeper commit that adds "
                    "all, any, num_true, and percent_true."
                )
        if config.max_features > 0 or config.include_entities or config.ignore_entities:
            raise ValueError(
                "max_features, include_entities, and ignore_entities apply only when "
                "feature_planner='featuretools'."
            )
        if len(key_mappings) != 1:
            raise ValueError("HopKeeper planning expects one key mapping per call.")
        rdb_ref = next(iter(key_mappings.values()))
        parent_table = rdb_ref.split(".", 1)[0]
        from hopkeeper.execute import plan_features_for_rdb

        _bundle, _planned, features, _hops = plan_features_for_rdb(
            rdb,
            target_dataframe,
            key_mappings,
            entity_table=parent_table,
            agg_hop=config.max_depth,
            max_nest=config.max_nest,
            aggregators=tuple(config.agg_primitives),
            periodic=False,
        )
        return features

    def _prepare_featuretools_features(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        config: DFSConfig,
    ) -> List[Any]:
        """Plan with Featuretools DFS. Imports Featuretools on this path only."""
        from .feature_objects import featuretools_module

        ft = featuretools_module()
        entity_set = self._build_entity_set_from_rdb(rdb)

        target_entity_name = "__target__"
        target_index = "__target_index__"

        # Woodwork converts registered frames in place; plan on a copy so the frame
        # engines later compute from never depends on planning.
        entity_set = entity_set.add_dataframe(
            dataframe_name=target_entity_name,
            dataframe=target_dataframe.copy(),
            index=target_index,
            time_index=cutoff_time_column
        )

        self._add_target_relationships(entity_set, target_entity_name, key_mappings)

        logger.debug(entity_set)

        agg_primitives = self._convert_primitives(config.agg_primitives)

        dfs_kwargs = {
            'entityset': entity_set,
            'target_dataframe_name': target_entity_name,
            'max_depth': config.max_depth,
            'agg_primitives': agg_primitives,
            'trans_primitives': [],
            'features_only': True
        }

        if config.max_features > 0:
            dfs_kwargs['max_features'] = config.max_features
        if config.include_entities:
            dfs_kwargs['include_entities'] = config.include_entities
        if config.ignore_entities:
            dfs_kwargs['ignore_entities'] = config.ignore_entities

        features = ft.dfs(**dfs_kwargs)

        filtered_features = self._filter_features(features, entity_set, target_entity_name, config)

        return filtered_features

    def _build_entity_set_from_rdb(self, rdb: RDB):
        """Build EntitySet from RDB tables only (adapted from existing build_dataframes logic)."""
        from .feature_objects import featuretools_module

        ft = featuretools_module()
        entity_set = ft.EntitySet(id=rdb.metadata.name)

        # Add all RDB tables as entities
        for table_name in rdb.table_names:
            df = rdb.get_table(table_name)
            table_meta = rdb.get_table_metadata(table_name)
            if self.plans_on_empty_frames:
                # Featuretools only needs columns and logical types (set below from
                # metadata) to plan; values come from the engine, not this EntitySet.
                df = df.iloc[:0].copy()
                # Woodwork cannot convert an empty column of strings to a time index,
                # so give a datetime time column its real type up front.
                time_col = table_meta.time_column
                if (
                    time_col in df.columns
                    and table_meta.column_dict[time_col].dtype == RDBColumnDType.datetime_t
                ):
                    df[time_col] = to_naive_datetime(df[time_col])

            # Parse columns and build logical types/semantic tags (reuse existing logic)
            logical_types = {}
            semantic_tags = {}
            index_col = None

            for col_schema in table_meta.columns:
                col_name = col_schema.name
                col_data = df[col_name].values
                series, log_ty, tag = parse_one_column(col_schema, col_data)
                logical_types[col_name] = log_ty

                if col_schema.dtype == RDBColumnDType.primary_key:
                    index_col = col_name
                    # Don't set semantic tag for index
                else:
                    semantic_tags[col_name] = tag

            # Add default index if needed
            if index_col is None:
                df["__index__"] = np.arange(len(df))
                index_col = "__index__"

            entity_set = entity_set.add_dataframe(
                dataframe_name=table_name,
                dataframe=df,
                index=index_col,
                time_index=table_meta.time_column,
                logical_types=logical_types,
                semantic_tags=semantic_tags
            )

        # Add relationships between RDB tables
        # Skip self-referential relationships to avoid recursion errors
        for child_table, child_col, parent_table, parent_col in rdb.get_relationships():
            # Skip self-referential relationships (e.g., posts.ParentId -> posts.Id)
            if child_table == parent_table:
                logger.warning(f"Skipping self-referential relationship: {child_table}.{child_col} -> {parent_table}.{parent_col}")
                continue
            entity_set = entity_set.add_relationship(
                parent_dataframe_name=parent_table,
                parent_column_name=parent_col,
                child_dataframe_name=child_table,
                child_column_name=child_col
            )

        return entity_set

    def _add_target_relationships(
        self, entity_set, target_entity_name: str, key_mappings: Dict[str, str]
    ):
        """Add relationships from target entity to RDB entities."""

        for target_col, rdb_ref in key_mappings.items():
            parent_table, parent_col = rdb_ref.split('.')

            entity_set = entity_set.add_relationship(
                parent_dataframe_name=parent_table,
                parent_column_name=parent_col,
                child_dataframe_name=target_entity_name,
                child_column_name=target_col
            )

    def _convert_primitives(self, primitive_names: List[str]) -> List:
        """Convert primitive names to primitive objects.
        
        Supports:
        - Built-in featuretools primitives (by name string)
        - Custom quantile primitives: 'quantile_25', 'quantile_75'
        - Custom discrete entropy primitive: 'discrete_entropy'
        """
        from .featuretools_primitives import DiscreteEntropy, Quantile25, Quantile75

        primitives = []
        for prim in primitive_names:
            # Handle custom quantile primitives
            if prim == "quantile_25":
                primitives.append(Quantile25())
            elif prim == "quantile_75":
                primitives.append(Quantile75())
            elif prim == "discrete_entropy":
                primitives.append(DiscreteEntropy())
            else:
                # Built-in featuretools primitives (passed as string name)
                primitives.append(prim)
        return primitives

    def _filter_features(
        self,
        features: List[Any],
        entity_set,
        target_entity_name: str,
        config: DFSConfig
    ) -> List[Any]:
        """Filter features (adapted from existing filter_features logic)."""

        if len(features) == 0:
            return features

        # Get foreign/primary keys from relationships
        keys = set()
        for rel in entity_set.relationships:
            keys.add((rel.parent_name, rel.parent_column.name))
            keys.add((rel.child_name, rel.child_column.name))

        new_features = []
        for feat in features:
            feat_str = str(feat)

            # Remove features involving the target table
            if target_entity_name in feat_str:
                continue

            # Remove key-based features
            if base_feature_is_key(feat, keys):
                continue

            new_features.append(feat)

        return new_features

    @abc.abstractmethod
    def compute_feature_matrix(
        self,
        rdb: RDB,
        target_dataframe: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        features: List[Any],
        config: DFSConfig
    ) -> pd.DataFrame:
        """
        Compute actual feature values from feature specifications.

        This is engine-specific logic implemented by subclasses.

        Contract:
        1. Input `target_dataframe`:
           - Contains ONLY the necessary columns:
             - `__target_index__`: Unique identifier for alignment.
             - Columns specified in `key_mappings`.
             - `cutoff_time_column` (if provided).
           - Does NOT contain other columns from the original user input.
        
        2. Output DataFrame:
           - Must contain `__target_index__` column (or index) for alignment.
           - Must contain the computed feature columns.
           - Should NOT contain columns from the input `target_dataframe` (keys, cutoff time)
             to avoid duplication when merging back to the original data.
           - Must return a valid DataFrame even if no features are computed (containing just the index).
        """
        pass


# Registry for DFS engines (reuse existing pattern)
_DFS_ENGINE_REGISTRY = {}

def dfs_engine(engine_class):
    """Decorator to register DFS engines."""
    _DFS_ENGINE_REGISTRY[engine_class.name] = engine_class
    return engine_class

def get_dfs_engine(name: str, config: DFSConfig) -> DFSEngine:
    """Get DFS engine by name."""
    if name == "featuretools" and name not in _DFS_ENGINE_REGISTRY:
        from .feature_objects import featuretools_module

        featuretools_module()
        from . import featuretools_engine  # noqa: F401  (registers FeaturetoolsEngine)
    if name not in _DFS_ENGINE_REGISTRY:
        raise ValueError(f"Unknown DFS engine: {name}")
    return _DFS_ENGINE_REGISTRY[name](config)

# Internal utilities

def parse_one_column(
    col_schema: RDBColumnSchema, col_data: np.ndarray
) -> Tuple[pd.Series, str, str]:
    if col_schema.dtype == RDBColumnDType.category_t:
        series = pd.Series(col_data, copy=False)
        log_ty = "Categorical"
        tag = "category"
    elif col_schema.dtype == RDBColumnDType.float_t:
        if col_data.ndim > 1:
            series = pd.Series(list(col_data))
            log_ty = "Array"
            tag = "array"
        else:
            series = pd.Series(col_data, copy=False)
            log_ty = "Double"
            tag = "numeric"
    elif col_schema.dtype == RDBColumnDType.datetime_t:
        series = pd.Series(col_data, copy=False)
        log_ty = "Datetime"
        tag = "string"
    elif col_schema.dtype == RDBColumnDType.text_t:
        series = pd.Series(col_data, copy=False)
        log_ty = "NaturalLanguage"
        tag = "text"
    elif col_schema.dtype == RDBColumnDType.primary_key:
        series = pd.Series(col_data, copy=False)
        log_ty = "Categorical"
        tag = "index"
    elif col_schema.dtype == RDBColumnDType.foreign_key:
        series = pd.Series(col_data, copy=False)
        log_ty = "Categorical"
        tag = "foreign_key"
    else:
        raise ValueError(f"Unsupported dtype {col_schema.dtype}.")
    return series, log_ty, tag

def get_primitive_name(feature):
    """Extract primitive name from an AggregationFeature."""
    from .feature_objects import is_aggregation

    if is_aggregation(feature):
        primitive = feature.primitive
        if hasattr(primitive, 'name'):
            return primitive.name.lower()
        elif hasattr(primitive, '__name__'):
            return primitive.__name__.lower()
        elif isinstance(primitive, str):
            return primitive.lower()
    return None

def base_feature_is_key(feature, keys):
    """
    Check if a feature's base feature is a key (primary/foreign key).
    
    Exception: COUNT over an entity is valid even if it uses keys internally,
    because it counts records (rows), not aggregating key values.
    
    For COUNT(entity), the structure is:
    - AggregationFeature(COUNT) -> IdentityFeature(entity.index)
    - This counts rows, not key values, so it's valid and should NOT be filtered.
    """
    # Special case: COUNT over entire entity (not aggregating a key column value)
    # COUNT(entity) uses the entity's index (a key) for grouping, but counts rows
    from .feature_objects import is_aggregation, is_direct, is_direct_or_aggregation, is_identity

    if is_aggregation(feature):
        if get_primitive_name(feature) == 'count':
            # COUNT over entity: base is IdentityFeature of entity's index
            if feature.base_features:
                base = feature.base_features[0]
                if is_identity(base):
                    # This is COUNT(entity) - counts rows, not key values
                    # Even though it uses a key internally, it's valid
                    return False
    
    # For DirectFeature wrapping COUNT(entity), also allow it
    if is_direct(feature):
        if feature.base_features:
            base = feature.base_features[0]
            # Check if base is COUNT over entity
            if is_aggregation(base):
                if get_primitive_name(base) == 'count':
                    if base.base_features:
                        agg_base = base.base_features[0]
                        if is_identity(agg_base):
                            # COUNT over entity - don't filter
                            return False
            # Otherwise check recursively
            return base_feature_is_key(base, keys)
    
    # Original logic: recursively check base features
    if is_direct_or_aggregation(feature):
        if feature.base_features:
            return base_feature_is_key(feature.base_features[0], keys)
    
    # Check if IdentityFeature is a key
    elif is_identity(feature):
        return (feature.dataframe_name, feature.get_name()) in keys
    
    else:
        raise NotImplementedError(f'Unsupported subfeature {feature}')
