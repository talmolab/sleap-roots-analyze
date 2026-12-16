# Design: cluster representative metric

## Context

`select_cluster_representatives(df, clusters)` is called from two places: the
correlation path (`ReduceTraitRedundancyStep`) and the prediction path
(`PredictCrossPlatformStep`, twice). It ranks by `df[trait].var()` on raw genotype means.
Issue #238 asks for a unit-free criterion.

## Decision 1: scores are passed in, not computed in the function

`select_cluster_representatives(df, clusters, *, metric="variance", scores=None)`.

- `metric="variance"`: scores are computed from `df` as today; `scores` must be `None`.
- `metric="heritability"`: `scores` is a mapping trait → H²; `df` is used only to check
  that cluster traits exist. A missing key or NaN value ranks last.

The function stays pure and file-free, and the prediction path is untouched because both
new arguments are keyword-only with defaults.

*Alternative rejected:* pass a heritability DataFrame or path into the function. That
couples a statistics helper to a file layout.

## Decision 2: H² comes from the QC run's table, never recomputed

The table is `08_heritability_results.csv` (columns `trait`, `heritability`, …), written
by the QC statistical-analysis step into the run's `data/` directory. Its trait names are
the sanitized names that also head the cleaned data files the cross-platform pipeline
loads, so the join is by exact name.

*Alternative rejected:* recompute entry-mean H² from the aligned cross-platform frames.
Those frames have no replicate/block/fixed-effect terms, so the estimate would differ
from the QC run's, and one trait would carry two H² values in one analysis.

## Decision 3: lookup order, and no fallback

For each experiment that is clustered (per `trait_reduction_target`):

- `exp{N}_heritability_path` if set (relative paths resolve like `exp{N}_data_path`).
  An explicit path that does not exist is an error; the defaults are not consulted, so a
  typo cannot silently select a different run's table.
- Otherwise, the first that exists of
  `<parent of exp{N}_data_path>/data/08_heritability_results.csv` and
  `<parent of exp{N}_data_path>/08_heritability_results.csv`.

If none exists the step raises `FileNotFoundError` listing every path tried and naming
the config key that sets it explicitly. It does not fall back to variance: a silent
fallback would reintroduce the unit dependence the user asked to remove, with no trace in
the outputs.

Table problems raise `ValueError`: missing `trait` or `heritability` column; or zero
overlap between the table's traits and the experiment's traits (almost always a wrong
file). Partial overlap is allowed: traits without an estimate rank last and are named in
one warning.

An experiment that is not clustered needs no table, and a path set for it is ignored.

## Decision 4: selection rule

Within a cluster, highest score wins; NaN/missing ranks below every real value; ties
break alphabetically. If no trait in a cluster has a score, the alphabetically first
trait is chosen and the cluster is named in the warning. Negative or zero H² values are
ordinary scores (a trait with H² = 0 still beats a trait with no estimate).

## Decision 5: the cluster table records the criterion

`exp{N}_trait_clusters.csv` columns become
`trait, cluster_id, is_representative, variance, selection_metric, selection_score`.
`variance` is kept (existing readers, and it remains informative). Under
`metric="variance"`, `selection_score` equals `variance`. Step metadata gains
`trait_representative_metric` and, when used, `exp{N}_heritability_path` (resolved).

## Decision 6: default stays "variance"

Results of existing configurations do not change. Analyses that want the unit-free rule
set `trait_representative_metric: heritability`.

## Risks

- **Correlation and prediction paths can pick different representatives** when the metric
  is `"heritability"`, because prediction stays on variance. Documented in the config
  reference; resolving it is the follow-up that extends `PredictionConfig`.
- **Selection on H² favours traits with high within-platform reliability**, not traits
  known to transfer across platforms. That is the intended, stated criterion, and it uses
  no cross-platform information, so it does not bias the downstream correlation tests.
- **Stale tables:** an explicit path can point at a different QC run than the data file.
  The resolved path is written to metadata so the pairing is auditable.
