## 1. Tests first (red)

- [x] 1.1 `select_cluster_representatives`: default call unchanged (existing tests pass
      untouched); `metric="variance"` explicit equals default.
- [x] 1.2 `metric="heritability"`: highest score chosen; representative is invariant when
      one trait's values are multiplied by 1000 (and differs from the variance choice in
      that fixture).
- [x] 1.3 Ranking edge cases: missing key ranks last; NaN ranks last; H² = 0 beats
      missing; tie breaks alphabetically; cluster with no scores picks alphabetically
      first; singleton cluster returned as is.
- [x] 1.4 Argument validation: unknown metric raises `ValueError`; `"heritability"`
      without `scores` raises; `"variance"` with `scores` raises.
- [x] 1.5 `CrossPlatformConfig`: default metric is `"variance"`; invalid value rejected
      with the valid options listed; the three new keys load from YAML.
- [x] 1.6 `ReduceTraitRedundancyStep` with `"heritability"`: table found at explicit
      path; found at `<data dir>/data/08_heritability_results.csv`; found at
      `<data dir>/08_heritability_results.csv`; explicit path wins over both; an explicit
      path that does not exist is an error even when a default table exists.
- [x] 1.7 Step errors: no table → `FileNotFoundError` listing paths tried; missing
      column → `ValueError`; zero trait overlap → `ValueError`; partial overlap → warning
      naming the traits, run succeeds.
- [x] 1.8 Step only requires a table for experiments in `trait_reduction_target`.
- [x] 1.9 Cluster table has `selection_metric` and `selection_score`; `variance` column
      still present; under `"variance"` the two score columns agree; metadata records the
      metric and resolved path.
- [x] 1.10 Default-metric run selects the same representatives as before (existing
      trait-redundancy, harness and reproduction tests pass unchanged).

## 2. Implementation (green)

- [x] 2.1 Add `metric`/`scores` to `select_cluster_representatives`; update docstring.
- [x] 2.2 Add the three fields and validation to `CrossPlatformConfig`; wire config
      loading.
- [x] 2.3 Heritability-table resolver and loader in `reduce_trait_redundancy.py`.
- [x] 2.4 Pass scores through `_cluster_experiment`; write the new columns and metadata.
- [x] 2.5 Update the comment at `_PREDICTION_REPRESENTATIVE_SELECTION_METRICS`
      (the function now has a metric parameter; prediction still restricts to variance).

## 3. Outputs and docs

- [x] 3.1 Committed expected `exp{1,2}_trait_clusters.csv` snapshots are left as recorded
      (static records of earlier runs; no test regenerates them).
- [x] 3.2 Changelog entry under Unreleased / Added.
- [x] 3.3 `CrossPlatformConfig` docstring documents the three keys and the lookup order.

## 4. Verification

- [x] 4.1 `openspec validate update-cluster-representative-metric --strict`.
- [x] 4.2 Black, Ruff, mypy baseline unchanged or reduced.
- [ ] 4.3 Full local suite including slow and integration tests.
