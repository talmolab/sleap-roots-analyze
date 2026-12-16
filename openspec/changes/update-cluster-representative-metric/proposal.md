# Proposal: Choose cluster representatives by heritability, not only raw variance

## Why

When the cross-platform pipeline reduces trait redundancy, it clusters correlated traits and
keeps one representative per cluster. The representative is the trait with the highest
variance of genotype means, computed on raw values
(`select_cluster_representatives`, `cross_experiment_analysis.py`; called from
`ReduceTraitRedundancyStep._cluster_experiment`). Raw variance depends on measurement
units, so the choice is driven by scale rather than by which trait is best measured
([#238](https://github.com/talmolab/sleap-roots-analyze/issues/238)):

- Within a cluster the trait in the larger unit wins: an area in mm² beats a length in mm,
  a mass in mg beats the same mass in g, a count beats a ratio.
- Changing a unit in an upstream config silently changes which traits are tested downstream.
- The trait kept can be the less reliable one, which lowers the cross-platform correlations
  that can be observed.

Entry-mean heritability (H²) is unit-free and measures how reliable a trait's genotype
means are, which is the quantity that limits an observable between-platform correlation.
Each QC run already writes it to `08_heritability_results.csv`, with the same trait names
as the cleaned data the cross-platform pipeline loads.

## What Changes

- **`select_cluster_representatives`** gains two keyword arguments, `metric`
  (`"variance"` default, or `"heritability"`) and `scores` (trait name → score, required
  for `"heritability"`). Ranking is by score, highest first; a trait with no score or a
  NaN score ranks last; ties break alphabetically, as now. Calls that pass neither
  argument behave exactly as before.
- **`CrossPlatformConfig`** gains:
  - `trait_representative_metric`: `"variance"` (default) or `"heritability"`.
  - `exp1_heritability_path`, `exp2_heritability_path`: optional paths to each
    experiment's heritability table. When unset and the metric is `"heritability"`, the
    table is looked up next to the experiment's data file
    (`<data dir>/data/08_heritability_results.csv`, then
    `<data dir>/08_heritability_results.csv`).
- **`ReduceTraitRedundancyStep`** loads the heritability table for each experiment it
  clusters and passes the scores through. It raises a clear error, with the paths it
  tried, when the metric is `"heritability"` and no table is found, when the table lacks
  the `trait` or `heritability` column, or when none of the experiment's traits appear in
  it, has no usable estimate for any of them, or lists a trait twice. There is **no silent
  fallback to variance**. A partial match logs a warning naming the traits with no
  estimate and lists them in step metadata.
- **`run-all`** redirects an explicit `exp{N}_heritability_path` to the fresh QC run, as it
  already does for `exp{N}_data_path`.
- **Cluster membership file** (`exp{1,2}_trait_clusters.csv`) keeps its `variance` column
  and gains `selection_metric` and `selection_score`, so the file records why each
  representative was chosen. Step metadata records the metric and the resolved table path.
- **Default is unchanged** (`"variance"`), so existing configurations select the same
  representatives and produce the same correlations.

### Not changed

- `PredictionConfig.representative_selection_metric` stays `"variance"`-only. The
  prediction step keeps calling `select_cluster_representatives` with the default.
  Extending it is a separate decision (it would interact with `blup_refit_per_fold`).
- Heritability is **not recomputed** in the cross-platform pipeline. The aligned
  cross-platform data carry no design terms, so a recomputed value would be a second,
  different H² for the same trait.
- No coefficient-of-variation or standardized-variance metric is added. CV is undefined
  for traits centred on zero and unstable for ratios and angles; standardizing makes every
  variance equal to one, which reduces selection to the alphabetical tie-break.
- The heritability threshold used by the QC pipeline is not applied here; H² only ranks
  traits within a cluster.

## Impact

- **Affected spec:** `cross-platform-analysis` (MODIFIED: "Trait Redundancy Reduction
  Configuration", "Cluster Representative Selection", "Reduce Trait Redundancy Pipeline
  Step", and one sentence of "Cross-Platform Prediction Configuration" that said
  `select_cluster_representatives` has no metric parameter).
- **Affected code:** `cross_experiment_analysis.py` (`select_cluster_representatives`),
  `pipeline/steps/reduce_trait_redundancy.py`, `pipeline/config/components.py`
  (`CrossPlatformConfig`), `pipeline_runner.py` (run-all path redirection).
- **Outputs:** two new columns in `exp{1,2}_trait_clusters.csv` for every clustering run,
  including under the default metric. The committed expected outputs under
  `tests/fixtures/real/` are static snapshots of earlier runs that no test regenerates
  or compares column-for-column, so they are left as recorded. Existing columns keep
  their names and order;
  `cross_platform_correlations.csv` is byte-identical under the default metric.
- **Not breaking:** no default changes; no existing key changes meaning.
- **Docs:** changelog entry; the `CrossPlatformConfig` docstring (the reference for these
  keys) documents the three new keys and the lookup order.
