# FastDFS User Guide

## Table of Contents

1. [Introduction](#introduction)
2. [Core Concepts](#core-concepts)
3. [Getting Started](#getting-started)
4. [RDB Format](#rdb-format)
5. [Basic Usage](#basic-usage)
6. [Transform Pipeline](#transform-pipeline)
7. [Advanced Configuration](#advanced-configuration)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Introduction

### What is Deep Feature Synthesis?

Deep Feature Synthesis (DFS) is an automated feature engineering technique that creates new features by applying aggregation functions across relationships in relational data. Instead of manually crafting features, DFS automatically discovers patterns and generates meaningful aggregations.

**Example**: Given user-item interaction data, DFS can automatically create features like:
- `user_avg_rating`: Average rating given by each user
- `item_count_interactions`: Number of times each item was interacted with
- `user_std_rating_last_30days`: Standard deviation of user ratings in the last 30 days

### Why FastDFS?

FastDFS takes a **table-centric approach** to feature engineering:

- **Flexible Target Data**: Generate features for any dataframe, not just predefined datasets
- **Temporal Consistency**: Built-in cutoff time support prevents data leakage
- **Multiple Engines**: Choose the best engine for your data size and performance needs
- **Composable Transforms**: Clean and preprocess data before feature generation

## Core Concepts

### 1. Relational Database (RDB)

An RDB in FastDFS represents your data as a collection of related tables, similar to a traditional database:

```
Users Table          Items Table         Interactions Table
+---------+-------+  +----------+-----+  +---------+----------+-----+------+
| user_id | age   |  | item_id  | cat |  | user_id | item_id  | ts  | rating |
+---------+-------+  +----------+-----+  +---------+----------+-----+------+
| u1      | 25    |  | i1       | A   |  | u1      | i1       | ... | 4.5  |
| u2      | 30    |  | i2       | B   |  | u2      | i2       | ... | 3.0  |
+---------+-------+  +----------+-----+  +---------+----------+-----+------+
```

### 2. Target Dataframe

The target dataframe is what you want to augment with features. It can be:
- Training data for machine learning
- New prediction instances
- Any dataframe with columns that can be mapped to your RDB

```python
target_df = pd.DataFrame({
    "user_id": ["u1", "u2", "u3"],
    "item_id": ["i1", "i2", "i3"],
    "prediction_time": ["2024-01-01", "2024-01-02", "2024-01-03"]
})
```

### 3. Key Mappings

Key mappings connect columns in your target dataframe to primary keys in your RDB:

```python
key_mappings = {
    "user_id": "user.user_id",    # target_df.user_id -> users table primary key
    "item_id": "item.item_id"     # target_df.item_id -> items table primary key
}
```

### 4. Cutoff Time

Cutoff time ensures temporal consistency by only using RDB data that occurred before each target dataframe row's cutoff time:

```python
# Only use interaction data before each prediction_time
cutoff_time_column = "prediction_time"
```

## Getting Started

### Installation

```bash
pip install fastdfs
```

### Your First Feature Generation

Let's walk through a complete example using e-commerce data created from scratch:

#### Step 1: Define Your Data

First, create your data as pandas DataFrames:

```python
import pandas as pd

# Users table
users_df = pd.DataFrame({
    "user_id": ["u1", "u2", "u3"],
    "age": [25, 30, 35],
    "registration_date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])
})

# Items table
items_df = pd.DataFrame({
    "item_id": ["i1", "i2", "i3"],
    "category": ["electronics", "books", "electronics"],
    "price": [100.0, 20.0, 50.0]
})

# Interactions table
interactions_df = pd.DataFrame({
    "user_id": ["u1", "u1", "u2", "u3"],
    "item_id": ["i1", "i2", "i2", "i3"],
    "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"]),
    "rating": [5, 4, 3, 5]
})
```

#### Step 2: Create RDB

Use `create_rdb` to automatically infer the schema and relationships:

```python
import fastdfs

rdb = fastdfs.create_rdb(
    name="ecommerce",
    tables={
        "users": users_df,
        "items": items_df,
        "interactions": interactions_df
    },
    primary_keys={
        "users": "user_id",
        "items": "item_id"
    },
    foreign_keys=[
        ("interactions", "user_id", "users", "user_id"),
        ("interactions", "item_id", "items", "item_id")
    ],
    time_columns={
        "interactions": "timestamp"
    }
)
```

#### Step 3: Generate Features

```python
# Create target dataframe (what we want to predict on)
target_df = pd.DataFrame({
    "user_id": ["u1", "u2", "u3"],
    "item_id": ["i1", "i2", "i3"],
    "prediction_time": pd.to_datetime(["2024-01-05", "2024-01-05", "2024-01-05"])
})

# Generate features
features = fastdfs.compute_dfs_features(
    rdb=rdb,
    target_dataframe=target_df,
    key_mappings={
        "user_id": "users.user_id",
        "item_id": "items.item_id"
    },
    cutoff_time_column="prediction_time"
)

print(f"Generated {len(features.columns)} total features")
# Example features: users.mean(interactions.rating), items.count(interactions)
```

## Creating an RDB

FastDFS provides flexible ways to create an `RDB` object, which is the core data structure for feature generation.

### From DataFrames (Recommended)

The easiest way to start is by creating an RDB from in-memory pandas DataFrames using `create_rdb`.

```python
rdb = fastdfs.create_rdb(
    name="my_dataset",
    tables={"table1": df1, "table2": df2},
    primary_keys={"table1": "id"},
    foreign_keys=[("table2", "t1_id", "table1", "id")],
    time_columns={"table2": "timestamp"}
)
```

FastDFS will automatically:
1. Infer column types (numeric, categorical, datetime, etc.)
2. Validate relationships
3. Set up the schema metadata

### From SQL Databases

You can load data directly from SQL databases using adapters:

```python
from fastdfs.adapter.sqlite import SQLiteAdapter

adapter = SQLiteAdapter("ecommerce.db")
rdb = adapter.load()
```

Supported adapters include SQLite, MySQL, PostgreSQL, and DuckDB.

### From Disk (Advanced)

For large datasets or sharing, you can save/load RDBs to disk. The format consists of a `metadata.yaml` file and data files (Parquet or NPZ).

**Saving:**
```python
rdb.save("my_dataset_rdb/")
```

**Loading:**
```python
rdb = fastdfs.load_rdb("my_dataset_rdb/")
```

**metadata.yaml Structure:**
```yaml
name: dataset_name
tables:
- name: users
  source: data/users.parquet
  columns:
  - name: user_id
    dtype: primary_key
  ...
```

### Supported Data Types

| dtype | Description | Example |
|-------|-------------|---------|
| `primary_key` | Unique identifier | `user_id`, `item_id` |
| `foreign_key` | Reference to another table | `user_id` in interactions table |
| `datetime` | Timestamp column | `2024-01-01 10:30:00` |
| `float` | Numeric values | `4.5`, `29.99` |
| `int` | Integer values | `1`, `100` |
| `category` | Categorical data | `"electronics"`, `"books"` |
| `text` | Text data | `"product description"` |
| `boolean` | True/False values | `True`, `False` |

### Data File Formats

FastDFS supports two data formats:

**NPZ Format** (recommended for mixed types):
```python
import numpy as np
import pandas as pd

# Save dataframe as npz
df = pd.DataFrame({"user_id": ["u1", "u2", "u3"], "age": [25, 30, 35]})
arrays_dict = {col: df[col].values for col in df.columns}
np.savez("users.npz", **arrays_dict)
```

**Parquet Format** (good for large datasets):
```python
df.to_parquet("users.parquet", index=False)
```

## Basic Usage

### Creating or Loading an RDB

You can create an RDB from DataFrames or load it from disk/database.

```python
import fastdfs

# Option 1: From DataFrames
rdb = fastdfs.create_rdb(...)

# Option 2: From Disk
rdb = fastdfs.load_rdb("path/to/rdb/")

# Inspect the RDB
print(f"Dataset: {rdb.metadata.name}")
print(f"Tables: {rdb.table_names}")
print(f"Relationships: {rdb.get_relationships()}")

# Access individual tables
users_df = rdb.get_table("users")
interactions_df = rdb.get_table("interactions")
```

### Computing Features

The main function for feature generation:

```python
features = fastdfs.compute_dfs_features(
    rdb=rdb,                           # Your loaded RDB
    target_dataframe=target_df,        # Dataframe to augment
    key_mappings=key_mappings,         # Column mappings
    cutoff_time_column="timestamp",    # Optional: temporal cutoff
    config=fastdfs.DFSConfig(          # Optional: engine and other settings
        engine="rf2sql",              # (the engine must be set here, not in config_overrides)
    ),
    config_overrides={                 # Optional: per-call DFS parameters
        "max_depth": 2,
        "agg_primitives": ["count", "mean", "max", "min"]
    }
)
```

### Working with Different Target DataFrames

FastDFS can augment any dataframe, not just data from your RDB:

```python
# Training data
train_df = pd.read_csv("train.csv")
train_features = fastdfs.compute_dfs_features(rdb, train_df, key_mappings)

# Test data  
test_df = pd.read_csv("test.csv")
test_features = fastdfs.compute_dfs_features(rdb, test_df, key_mappings)

# New prediction instances
new_data = pd.DataFrame({
    "user_id": ["u999"],
    "item_id": ["i888"], 
    "prediction_time": ["2024-12-01"]
})
new_features = fastdfs.compute_dfs_features(rdb, new_data, key_mappings)
```

### Reusing Work Across Splits with `DFSSession`

When several target dataframes share the same RDB, key mappings and cutoff column, a session plans the features and loads the RDB into DuckDB once, then reuses both for every split:

```python
config = fastdfs.DFSConfig(engine="rf2sql")

with fastdfs.DFSSession(
    rdb, key_mappings, cutoff_time_column="timestamp", config=config
) as session:
    train_features = session.compute(train_df)  # plans features and loads the RDB
    val_features = session.compute(val_df)      # reuses both; only the target changes
    test_features = session.compute(test_df)
```

`DFSSession` requires `engine="rf2sql"`. The feature columns are fixed by the first `compute`, so every split gets the same columns in the same order. For a single feature matrix, `compute_dfs_features` is still the simplest option.

## Transform Pipeline

Transforms preprocess your RDB before feature generation. They're useful for data cleaning, feature engineering, and handling data quality issues.

### Available Transforms

```python
from fastdfs.transform import (
    RDBTransformPipeline,
    HandleDummyTable,
    FeaturizeDatetime, 
    FilterColumn,
    RDBTransformWrapper
)
```

#### HandleDummyTable

Removes or processes dummy/placeholder tables:

```python
transform = HandleDummyTable()
cleaned_rdb = transform(rdb)
```

#### FeaturizeDatetime

Extracts datetime components (year, month, day, hour, etc.):

```python
# Apply to all datetime columns
transform = RDBTransformWrapper(
    FeaturizeDatetime(features=["year", "month", "day", "hour", "dayofweek"])
)
rdb_with_time_features = transform(rdb)
```

#### FilterColumn

Removes redundant or problematic columns:

```python
transform = RDBTransformWrapper(
    FilterColumn(drop_redundant=True, min_unique_values=2)
)
filtered_rdb = transform(rdb)
```

### Creating Transform Pipelines

Combine multiple transforms:

```python
pipeline = RDBTransformPipeline([
    HandleDummyTable(),
    RDBTransformWrapper(FeaturizeDatetime(features=["year", "month", "hour"])),
    RDBTransformWrapper(FilterColumn(drop_redundant=True))
])

# Apply pipeline
transformed_rdb = pipeline(rdb)

# Then generate features
features = fastdfs.compute_dfs_features(
    rdb=transformed_rdb,
    target_dataframe=target_df,
    key_mappings=key_mappings
)
```

### Using DFSPipeline

Combine transforms with feature generation:

```python
pipeline = fastdfs.DFSPipeline(
    transform_pipeline=RDBTransformPipeline([
        HandleDummyTable(),
        RDBTransformWrapper(FeaturizeDatetime(features=["year", "month"]))
    ]),
    dfs_config=fastdfs.DFSConfig(max_depth=2, engine="rf2sql")
)

features = pipeline.compute_features(
    rdb=rdb,
    target_dataframe=target_df,
    key_mappings=key_mappings,
    cutoff_time_column="timestamp"
)
```

## Advanced Configuration

### DFS Configuration

For a full list of supported aggregation primitives (defaults, rf2sql vs featuretools, custom quantiles and entropy), see **[Aggregation Primitives](aggregation_primitives.md)**.

Customize feature generation with `DFSConfig`:

```python
config = fastdfs.DFSConfig(
    feature_planner="hopkeeper",   # "hopkeeper" (default) or "featuretools"
    agg_primitives=["count", "mean", "max", "min", "std", "mode"],
    max_depth=3,                    # HopKeeper agg_hop, or Featuretools DFS depth
    max_nest=2,                     # HopKeeper only
    use_cutoff_time=True,          # Enable temporal consistency
    engine="rf2sql"               # "rf2sql" (default) or "featuretools"
)

features = fastdfs.compute_dfs_features(
    rdb=rdb,
    target_dataframe=target_df,
    key_mappings=key_mappings,
    config=config
)
```

### Engine Selection

#### Featuretools Engine
- **Best for**: Small to medium datasets (< 1M rows)
- **Pros**: Rich set of aggregation primitives, mature ecosystem
- **Cons**: Memory intensive, slower on large data

```python
config = fastdfs.DFSConfig(feature_planner="featuretools", engine="featuretools", max_depth=2)
```

#### RF2SQL Engine  
- **Best for**: Large datasets (> 1M rows)
- **Pros**: High performance, low memory usage, SQL-based
- **Cons**: Limited primitive set, newer codebase

```python
config = fastdfs.DFSConfig(engine="rf2sql", engine_path="/tmp/duckdb.db")
```

After each feature SQL runs, rf2sql stitches many skinny result tables. The field `rf2sql_concat_chunk_size` (default 512) controls how many of those tables are concatenated at a time before building the final wide matrix; it is a memory versus overhead tradeoff and does not change numerical results.

### Runtime Configuration Overrides

Override config parameters at runtime:

```python
# Use base config
base_config = fastdfs.DFSConfig(max_depth=2, engine="rf2sql")

# Override for specific computation
features = fastdfs.compute_dfs_features(
    rdb=rdb,
    target_dataframe=target_df, 
    key_mappings=key_mappings,
    config=base_config,
    config_overrides={
        "max_depth": 3,                    # Override depth
        "agg_primitives": ["count", "mean"] # Override primitives
    }
)
```

The engine is chosen from `config` before overrides are applied, so `engine` cannot be overridden; set it in the config you pass.

## Best Practices

### 1. Preventing Data Leakage

**Always use cutoff times** when generating features for ML:

```python
# ✅ Good: Use cutoff time
train_features = fastdfs.compute_dfs_features(
    rdb=rdb,
    target_dataframe=train_df,
    key_mappings=key_mappings,
    cutoff_time_column="interaction_time"  # Only use data before this time
)

# ❌ Bad: No cutoff time (uses all data)
train_features = fastdfs.compute_dfs_features(
    rdb=rdb,
    target_dataframe=train_df,
    key_mappings=key_mappings
    # Missing cutoff_time_column!
)
```

### 2. Handling Train/Test Splits

Apply transforms to RDB once, then generate features separately:

```python
# Clean RDB once
clean_rdb = transform_pipeline(rdb)

# Generate features for each split with proper cutoffs
train_features = fastdfs.compute_dfs_features(
    rdb=clean_rdb,
    target_dataframe=train_df,
    key_mappings=key_mappings,
    cutoff_time_column="timestamp"
)

test_features = fastdfs.compute_dfs_features(
    rdb=clean_rdb, 
    target_dataframe=test_df,
    key_mappings=key_mappings,
    cutoff_time_column="timestamp"
)
```

### 3. Performance Optimization

**For large datasets**:
- Use `engine="rf2sql"` for better performance
- Start with `max_depth=1` and increase gradually
- Filter columns before DFS to reduce computation

```python
# Optimize for large data
config = fastdfs.DFSConfig(
    engine="rf2sql",
    max_depth=1,  # Start shallow
    agg_primitives=["count", "mean"]  # Use fewer primitives
)
```

**For small datasets**:
- Set `feature_planner="hopkeeper"` and `engine="rf2sql"`.
- Higher `max_depth` values are feasible

### 4. Feature Selection

Remove redundant or problematic features:

```python
# Generate all features first
all_features = fastdfs.compute_dfs_features(rdb, target_df, key_mappings)

# Remove features that might leak target information
safe_features = all_features.drop(columns=[
    col for col in all_features.columns 
    if any(keyword in col.lower() for keyword in ['label', 'target', 'ground_truth'])
])

# Remove high-cardinality features that might overfit
unique_counts = safe_features.nunique()
final_features = safe_features.drop(columns=[
    col for col in safe_features.columns 
    if unique_counts[col] > len(safe_features) * 0.95  # > 95% unique values
])
```

### 5. Memory Management

For very large datasets:

```python
# Process in chunks
chunk_size = 10000
all_features = []

for i in range(0, len(target_df), chunk_size):
    chunk = target_df.iloc[i:i+chunk_size]
    chunk_features = fastdfs.compute_dfs_features(
        rdb=rdb,
        target_dataframe=chunk,
        key_mappings=key_mappings,
        config=fastdfs.DFSConfig(engine="rf2sql")
    )
    all_features.append(chunk_features)

final_features = pd.concat(all_features, ignore_index=True)
```

## Advanced: Target History Augmentation

In many time-series prediction tasks, features derived from past target values (e.g., "average of user's past ratings") are highly predictive. By default, DFS algorithms only see data in the RDB tables, not the target dataframe.

You can augment the RDB with your target dataframe to generate these features automatically using `add_table`.

### Adding Target History

```python
# 1. Existing RDB
rdb = fastdfs.load_rdb("ecommerce/")

# 2. Your target dataframe (e.g. user, item, timestamp, rating)
target_df = pd.DataFrame(...)

# 3. Add target dataframe as a table to the RDB
# This allows DFS to generate features like user.MEAN(history.rating)
rdb_augmented = rdb.add_table(
    dataframe=target_df,
    name="history",
    time_column="timestamp",
    foreign_keys=[
        ("user_id", "users", "user_id"),
        ("item_id", "items", "item_id")
    ]
)

# 4. Run DFS with the augmented RDB
features = fastdfs.compute_dfs_features(
    rdb=rdb_augmented,
    target_dataframe=target_df, # or a prediction subset
    key_mappings={"user_id": "users.user_id", "item_id": "items.item_id"},
    cutoff_time_column="timestamp"
)
```

**Key Benefits:**
- **Automatic Lag Features**: Generates rolling means, counts, etc. on past target values.
- **Leakage Prevention**: DFS strictly enforces cutoff times, so features at time `t` only use history `< t`.

## Troubleshooting

### Common Issues

#### 1. "Table not found" Error
```
KeyError: "Table 'users' not found in RDB"
```

**Solution**: Check your `metadata.yaml` table names match the key mappings:
```python
# Check available tables
print(rdb.table_names)

# Fix key mapping
key_mappings = {
    "user_id": "user.user_id"  # Use correct table name
}
```

#### 2. "Column not found" Error
```
KeyError: "Column 'user_id' not found in table 'users'"
```

**Solution**: Verify column names in your data:
```python
# Check table schema
print(rdb.get_table_metadata("users").columns)

# Check actual data
print(rdb.get_table("users").columns.tolist())
```

#### 3. Memory Issues with Large Data

**Solution**: Use RF2SQL engine and reduce feature depth:
```python
config = fastdfs.DFSConfig(
    engine="rf2sql",
    max_depth=1,
    agg_primitives=["count", "mean"]  # Fewer primitives
)
```

#### 4. No Features Generated

**Possible causes**:
- Incorrect key mappings
- No relationships found
- Cutoff time too restrictive

**Debug steps**:
```python
# Check relationships
print(rdb.get_relationships())

# Check target dataframe alignment
target_sample = target_df.head()
print("Target columns:", target_sample.columns.tolist())
print("Key mappings:", key_mappings)

# Check data overlap
users_in_target = set(target_df['user_id'].unique())
users_in_rdb = set(rdb.get_table('users')['user_id'].unique())
print(f"Overlap: {len(users_in_target & users_in_rdb)} users")
```

### Getting Help

1. **Check the logs**: FastDFS provides detailed logging
   ```python
   from fastdfs.utils.logging_config import configure_logging
   configure_logging(level="DEBUG")
   ```

2. **Inspect intermediate results**:
   ```python
   # Check RDB after transforms
   transformed_rdb = transform_pipeline(rdb)
   print(transformed_rdb.table_names)
   
   # Check feature names
   print([col for col in features.columns if col not in target_df.columns])
   ```

3. **Start simple**: Begin with minimal configuration and add complexity gradually

For more help, see the [API Reference](api_reference.md) or check the project's GitHub issues.
