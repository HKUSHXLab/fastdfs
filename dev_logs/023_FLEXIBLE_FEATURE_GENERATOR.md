# Plan: `rf2sql` engine and a selectable feature planner

**Status:** implemented locally, not committed. Branch `feat/flexible-feature-generator`, based on `master` at `eb47b9a` ("Bump version to 1.3"). On machine 1, `pytest tests` passed 282 tests, and HopKeeper `pytest tests -m "not slow"` passed 39.

## Goal

FastDFS keeps one SQL executor and gains two planners.

- The SQL executor is renamed from `dfs2sql` to `rf2sql` (relational feature to SQL). It compiles a list of relational features to DuckDB SQL. It does not choose which features exist.
- A new `DFSConfig.feature_planner` selects the planner: `hopkeeper` (default) or `featuretools`.
- `pip install fastdfs` installs HopKeeper and does not install Featuretools. Featuretools is the extra `fastdfs[featuretools]`.

`DFSConfig`, `compute_dfs_features`, `DFSSession`, and the package name stay. "DFS" remains the name of the product and of the Featuretools algorithm. Only the SQL engine identifier changes.

## Decisions

1. `engine` default becomes `"rf2sql"`. The other engine value stays `"featuretools"` (the pandas executor).
2. `feature_planner` default is `"hopkeeper"`.
3. `feature_planner="hopkeeper"` with `engine="featuretools"` raises `ValueError` when the config is built. The pandas engine computes through Featuretools' feature matrix, and HopKeeper features are not those objects.
4. `feature_planner="featuretools"` works with either engine.
5. No compatibility alias for `"dfs2sql"` or the `dfs2sql_*` settings. Existing callers break until they use the new names.
6. There is no silent fallback. Selecting the Featuretools planner or the pandas engine when Featuretools is not installed raises an error that tells the user to `pip install fastdfs[featuretools]`.
7. HopKeeper periodic features are out of this change. The HopKeeper planner emits the non-period plan only. Period aggregates stay on HopKeeper's own SQL path.

A default `compute_dfs_features` call then returns HopKeeper features, not the Featuretools DFS set. Column names and which paths are kept both change. Featuretools names a unique join with the bare table. HopKeeper, including the fix on `fix/keep-both-foreign-keys`, qualifies every join as `table[fk]`.

## Public config

Add to `DFSConfig` in `fastdfs/dfs/base_engine.py`:

| Field | Default | Used by |
| --- | --- | --- |
| `feature_planner` | `"hopkeeper"` | both planners |
| `max_nest` | `2` | HopKeeper only (`plan_directed`) |

`feature_planner` accepts `"hopkeeper"` and `"featuretools"`.

Map the fields that already exist:

| `DFSConfig` | HopKeeper | Featuretools DFS |
| --- | --- | --- |
| `max_depth` | `agg_hop` | `ft.dfs(max_depth=...)` |
| `agg_primitives` | `aggregators` | `ft.dfs(agg_primitives=...)` |
| `max_nest` | `max_nest` | ignored |
| `max_features`, `include_entities`, `ignore_entities` | raise if set away from the default | passed through to `ft.dfs` |
| `use_cutoff_time`, `include_cutoff_time` | unchanged; the SQL executor applies them | unchanged |

The default `agg_primitives` list is `max`, `min`, `mean`, `std`, `count`, `mode`, which is HopKeeper's `STANDARD_AGGS`. Pass that tuple through. Do not switch to HopKeeper's `DEFAULT_AGGS`.

HopKeeper aggregators are that fixed set plus `sum`, `num_unique`, `all`, `any`, `num_true`, `percent_true`, and `passthrough`. The planner reads `RDBColumnDType`: `float` (including a pandas bool or int) is numeric, `category` takes `mode` and `num_unique`, and `text` takes no column aggregation. `all`, `any`, `num_true`, and `percent_true` apply to a boolean kind and are emitted only when requested. This schema has no boolean type, so a pandas bool column stays numeric. `median`, `quantile_25`, `quantile_75`, and `discrete_entropy` stay Featuretools-planner primitives. The HopKeeper planner raises if `agg_primitives` contains anything outside its set.

Validate the illegal engine/planner pair and the unknown planner name in a `DFSConfig` model validator, so the error happens at construction.

## Dependencies

In `pyproject.toml`:

- Remove `featuretools` from `project.dependencies`.
- Add `hopkeeper`. HopKeeper's own dependencies are numpy, pandas, and duckdb, so this does not pull Featuretools in.
- Add `woodwork`. `base_engine.py` and `dfs2sql_engine.py` import it directly. Today it arrives only because Featuretools depends on it.
- Add an extra:

```toml
featuretools = ["featuretools"]
```

`all` stays the database-adapter extra. It does not gain Featuretools.

Depend on the HopKeeper branch `feat/unified-fast-api`:

```toml
"hopkeeper @ git+https://github.com/HKUSHXLab/HopKeeper.git@feat/unified-fast-api"
```

That branch is at `46a19bb`, which has `sum`, `num_unique`, and the boolean aggregators `all`, `any`, `num_true`, and `percent_true`. A PyPI pin cannot select them: `0.1.1a1` is the previous commit, and stable `0.1.1` sorts above that alpha.

Packaging has no cycle: FastDFS depends on HopKeeper, and HopKeeper does not declare FastDFS. Keep it that way. Import HopKeeper inside the planner function, and keep HopKeeper's FastDFS imports inside its execute functions.

## Rename the SQL engine

User-facing strings and the Python names that spell `dfs2sql` move together.

| Current | New |
| --- | --- |
| `engine="dfs2sql"` | `engine="rf2sql"` |
| `DFS2SQLEngine` | `RF2SQLEngine` |
| `dfs2sql_engine.py` | `rf2sql_engine.py` |
| `assemble_dfs2sql_feature_frames` | `assemble_rf2sql_feature_frames` |
| `merge_dfs2sql_feature_frames_legacy` | `merge_rf2sql_feature_frames_legacy` |
| `dfs2sql_concat_chunk_size` | `rf2sql_concat_chunk_size` |
| `dfs2sql_sql_workers` | `rf2sql_sql_workers` |
| `dfs2sql_merge_queries` | `rf2sql_merge_queries` |
| `dfs2sql_threads` | `rf2sql_threads` |
| `dfs2sql_memory_limit` | `rf2sql_memory_limit` |
| `dfs2sql_temp_directory` | `rf2sql_temp_directory` |
| `RF2SQLEngine.name` | `"rf2sql"` |

`release_duckdb` keeps its name.

`DFSSession` requires `engine="rf2sql"` and resolves the engine with `get_dfs_engine("rf2sql", ...)`.

Test modules follow the file rename:

- `tests/test_dfs2sql_validation.py`
- `tests/test_dfs2sql_types.py`
- `tests/test_dfs2sql_parallel.py`
- `tests/test_dfs2sql_assembly.py`

Do not edit the historical notes under `dev_logs/` other than this file. Update the current docs and examples: `README.md`, `docs/user_guide.md`, `docs/api_reference.md`, `docs/aggregation_primitives.md`, `docs/dfs2sql_parallel_sql_benchmarks.md`, `examples/basic_usage.py`, and `examples/session_train_val_example.py`. Rename the parallel-SQL benchmark doc to `docs/rf2sql_parallel_sql_benchmarks.md`.

## Planner dispatch

`DFSEngine.prepare_features` is the switch.

1. Several `key_mappings` stay a loop over one key at a time, then a union by `feature.get_name()`. Both planners use that loop. HopKeeper plans one entity table per key, taken from the parent side of `table.column` in the mapping.
2. `feature_planner="hopkeeper"` calls a new `_prepare_hopkeeper_features`. It builds the plan with HopKeeper's `plan_features_for_rdb` (or `plan_directed` plus `lower_planned`) and returns the lowered feature objects. Pass `aggregators` from `agg_primitives`, `agg_hop` from `max_depth`, and `max_nest` from `max_nest`. Leave periodic planning off.
3. `feature_planner="featuretools"` calls the current body: build an EntitySet, call `ft.dfs`, then `_filter_features`. That body moves to `_prepare_featuretools_features` and imports Featuretools inside the function.

`compute_dfs_features` stays a thin wrapper: build the config, then `get_dfs_engine(config.engine, config)`.

## SQL compiler accepts both feature objects

`rf2sql` walks features by attribute and by primitive class. On `master` those checks are `isinstance(..., featuretools....)`, so a HopKeeper `Max` is compiled as a plain column and the SQL has no aggregate. The `hopkeeper` branch of FastDFS already recognizes `hopkeeper.ft_types` beside Featuretools in `fastdfs/dfs/hopkeeper_features.py`. Bring that recognition onto this branch, with one change: do not import Featuretools to classify a HopKeeper object.

- HopKeeper is installed with FastDFS, so the HopKeeper classes can be imported directly.
- Featuretools classes are imported only after the object failed the HopKeeper checks and the caller is on the Featuretools planner. A missing Featuretools install raises the extra-install error there.
- `gen_sqls.py` uses those helpers instead of `ft.primitives.base.AggregationPrimitive`, `ft.IdentityFeature`, `ft.AggregationFeature`, and `ft.DirectFeature`.

HopKeeper's lowered objects already implement `get_name()` and `get_depth()`. `dfs_feature_column_name` can keep prefixing `d{depth}__`.

## Import boundary

`import fastdfs` must not import Featuretools. Today it does, because `fastdfs/dfs/__init__.py` imports both engines at load time and several modules import Featuretools at module level.

- `featuretools_engine.py` may keep a module-level Featuretools import. `fastdfs/dfs/__init__.py` must not import that module up front. `get_dfs_engine("featuretools", ...)` imports and registers it on demand.
- Register `RF2SQLEngine` at import time. Its name is `"rf2sql"`.
- Remove the unused `import featuretools` in `duckdb_database.py`.
- Replace module-level `import featuretools` in `base_engine.py`, `rf2sql_engine.py`, and `gen_sqls.py` with local imports on the Featuretools path, or with the shared classifier above.
- Type the feature list as a protocol with `get_name` and `get_depth`, not as `ft.FeatureBase`, on the shared engine API.

`import fastdfs` still imports woodwork.

## HopKeeper follow-up

HopKeeper calls this executor by the old name. In the same window, update the HopKeeper branch that contains the foreign-key fix:

- `hopkeeper/session.py`: `DFSConfig(engine="rf2sql")` and `get_dfs_engine("rf2sql", ...)`.
- `hopkeeper/execute.py`: the same, and import `RF2SQLEngine` from `fastdfs.dfs.rf2sql_engine`.
- `tests/test_session_cutoff_hash.py`: the same.

HopKeeper does not grow a dependency on Featuretools.

## Tests

Run the FastDFS suite with Featuretools installed and once without it.

With the extra installed:

- Executor parity tests (`featuretools` engine vs `rf2sql`) pass `feature_planner="featuretools"`. They compare two executors of one Featuretools plan. They must not pick up the new default planner.
- A new test uses the default config on a synthetic database and checks a HopKeeper column such as `users[uid].MAX(orders[uid].qty)`, including the numeric value.
- A new test with two foreign keys from `postLinks` to `posts` keeps both `PostId` and `RelatedPostId` paths.
- `DFSConfig(feature_planner="hopkeeper", engine="featuretools")` raises.
- `DFSConfig(feature_planner="nope")` raises.
- `DFSSession` rejects `engine="featuretools"` and accepts the default.

Without the extra, in a clean environment:

- `import fastdfs` succeeds, and `featuretools` is absent from `sys.modules`.
- `compute_dfs_features` with the default config runs.
- `DFSConfig(feature_planner="featuretools")` and `DFSConfig(engine="featuretools")` raise the install error.

## Work order

1. Rename the SQL engine, its config fields, tests, and current docs. Leave the planner as Featuretools during this step so the existing parity tests still describe the same features. Pin those tests to `feature_planner="featuretools"` only after the field exists; until then they keep today's single planner.
2. Add `feature_planner` and `max_nest`, the validator, and the Featuretools extra. Move `featuretools` and add `hopkeeper` and `woodwork` in `pyproject.toml`.
3. Split `prepare_features` and make Featuretools imports lazy. Confirm `import fastdfs` does not load Featuretools.
4. Teach `gen_sqls.py` to treat HopKeeper primitives as aggregations. Turn on the HopKeeper default and add the HopKeeper planner tests.
5. Update HopKeeper's executor calls to `rf2sql`.
6. Set `__version__` in `fastdfs/__init__.py` and `version` in `pyproject.toml` to the same new value. `__init__.py` currently says `1.2` while `pyproject.toml` says `1.3`. This change breaks `engine="dfs2sql"` and changes the default feature set, so the release is `2.0.0`.

## Out of scope

- Keeping `"dfs2sql"` as a deprecated alias.
- Running a HopKeeper plan on the pandas engine.
- HopKeeper period features inside `rf2sql`.
- Rewriting old `dev_logs`.
- Changing Featuretools' own conditional `table[fk]` rule. The HopKeeper planner uses HopKeeper names.
