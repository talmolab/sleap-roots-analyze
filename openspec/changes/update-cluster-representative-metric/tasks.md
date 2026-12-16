## 1. Tests first (red)

- [ ] 1.1 `select_cluster_representatives`: default call unchanged (existing tests pass
      untouched); `metric="variance"` explicit equals default.
- [ ] 1.2 `metric="heritability"`: highest score chosen; representative is invariant when
      one trait's values are multiplied by 1000 (and differs from the variance choice in
      that fixture).
- [ ] 1.3 Ranking edge cases: missing key ranks last; NaN ranks last; H² = 0 beats
      missing; tie breaks alphabetically; cluster with no scores picks alphabetically
      first; singleton cluster returned as is.
- [ ] 1.4 Argument validation: unknown metric raises `ValueError`; `"heritability"`
      without `scores` raises; `"variance"` with `scores` raises.
- [ ] 1.5 `CrossPlatformConfig`: default metric is `"variance"`; invalid value rejected
      with the valid options listed; the three new keys load from YAML.
- [ ] 1.6 `ReduceTraitRedundancyStep` with `"heritability"`: table found at explicit
      path; found at `<data dir>/data/08_heritability_results.csv`; found at
      `<data dir>/08_heritability_results.csv`; explicit path wins over both.
- [ ] 1.7 Step errors: no table → `FileNotFoundError` listing paths tried; missing
      column → `ValueError`; zero trait overlap → `ValueError`; partial overlap → warning
      naming the traits, run succeeds.
- [ ] 1.8 Step only requires a table for experiments in `trait_reduction_target`.
- [ ] 1.9 Cluster table has `selection_metric` and `selection_score`; `variance` column
      still present; under `"variance"` the two score columns agree; metadata records the
      metric and resolved path.
- [ ] 1.10 Default-metric run: `cross_platform_correlations.csv` identical to the
      committed expected output.

## 2. Implementation (green)

- [ ] 2.1 Add `metric`/`scores` to `select_cluster_representatives`; update docstring.
- [ ] 2.2 Add the three fields and validation to `CrossPlatformConfig`; wire config
      loading.
- [ ] 2.3 Heritability-table resolver and loader in `reduce_trait_redundancy.py`.
- [ ] 2.4 Pass scores through `_cluster_experiment`; write the new columns and metadata.
- [ ] 2.5 Update the comment at `_PREDICTION_REPRESENTATIVE_SELECTION_METRICS`
      (the function now has a metric parameter; prediction still restricts to variance).

## 3. Outputs and docs

- [ ] 3.1 Regenerate committed expected `exp{1,2}_trait_clusters.csv` files (two added
      columns only; verify no other diff).
- [ ] 3.2 Changelog entry under Unreleased / Added.
- [ ] 3.3 Config reference and commented example cross-platform configs: document the
      three keys and the lookup order.

## 4. Verification

- [ ] 4.1 `openspec validate update-cluster-representative-metric --strict`.
- [ ] 4.2 Black, Ruff, mypy baseline unchanged or reduced.
- [ ] 4.3 Full local suite including slow and integration tests.
