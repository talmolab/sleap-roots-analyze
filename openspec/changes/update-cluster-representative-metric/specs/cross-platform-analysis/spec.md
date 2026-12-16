## MODIFIED Requirements

### Requirement: Trait Redundancy Reduction Configuration

The system SHALL provide configuration options for trait redundancy reduction in `CrossPlatformConfig` with the following parameters:

- `trait_reduction_method`: Method for reducing trait redundancy before correlation analysis
  - `"none"` (default): No reduction, all traits are used
  - `"clustering"`: Hierarchical clustering of correlated traits
- `trait_clustering_threshold`: Minimum |r| for traits to be considered redundant (default: 0.8)
  - Must be in range (0, 1]
  - Higher values = more stringent = more clusters = fewer traits removed
- `trait_clustering_linkage`: Linkage method for hierarchical clustering
  - `"complete"` (default): Maximum distance between all pairs
  - `"average"`: Average distance between all pairs
  - `"single"`: Minimum distance between any pair
- `trait_representative_metric`: Criterion for choosing one representative trait per cluster
  - `"variance"` (default): Highest variance of genotype means, on raw values (unit-dependent)
  - `"heritability"`: Highest entry-mean heritability (H²) from the experiment's QC run (unit-free)
- `exp1_heritability_path`, `exp2_heritability_path`: Optional path to each experiment's
  heritability table (a CSV with `trait` and `heritability` columns). Default: unset. Used only
  when `trait_representative_metric` is `"heritability"`.

#### Scenario: Default configuration preserves existing behavior

- **WHEN** user creates CrossPlatformConfig without trait reduction parameters
- **THEN** trait_reduction_method defaults to "none"
- **AND** all original traits are used in correlation analysis
- **AND** behavior is identical to previous pipeline versions

#### Scenario: Enable clustering-based reduction

- **WHEN** user sets trait_reduction_method to "clustering" with threshold 0.8
- **THEN** traits with |r| >= 0.8 are grouped into clusters
- **AND** one representative per cluster is selected for correlation analysis
- **AND** original trait count is reduced to cluster count

#### Scenario: Invalid threshold raises error

- **WHEN** user sets trait_clustering_threshold to 0 or negative value
- **THEN** configuration validation fails with error indicating valid range (0, 1]

#### Scenario: Invalid threshold above 1 raises error

- **WHEN** user sets trait_clustering_threshold to 1.5
- **THEN** configuration validation fails with error indicating valid range (0, 1]

#### Scenario: Invalid linkage method raises error

- **WHEN** user sets trait_clustering_linkage to "ward" (unsupported)
- **THEN** configuration validation fails with error listing valid options

#### Scenario: Invalid reduction method raises error

- **WHEN** user sets trait_reduction_method to "invalid_method"
- **THEN** configuration validation fails with error listing valid options: "none", "clustering"

#### Scenario: Representative metric defaults to variance

- **WHEN** user creates CrossPlatformConfig without `trait_representative_metric`
- **THEN** `trait_representative_metric` is "variance"
- **AND** `exp1_heritability_path` and `exp2_heritability_path` are unset
- **AND** the representatives selected are identical to previous pipeline versions

#### Scenario: Invalid representative metric raises error

- **WHEN** user sets `trait_representative_metric` to "cv" (unsupported)
- **THEN** configuration validation fails with error listing valid options: "variance", "heritability"

### Requirement: Cluster Representative Selection

The system SHALL provide a function `select_cluster_representatives(df, clusters, *, metric="variance", scores=None)` in `cross_experiment_analysis.py` that selects one representative trait per cluster:

1. **Score each trait** according to `metric`:
   - `"variance"`: variance of the trait across genotypes, computed from `df`
   - `"heritability"`: the trait's value in `scores`, a mapping of trait name to entry-mean H² supplied by the caller
2. **Select representative**: Trait with the highest score
3. **Missing scores**: A trait whose score is NaN, infinite or absent from `scores` ranks below every trait that has a score
4. **Tie-breaking**: If scores are equal, select alphabetically first trait
5. **Return**: List of representative trait names (one per cluster)

The function SHALL NOT read files or compute heritability. Calling it without `metric` and `scores` SHALL behave exactly as the two-argument form did.

#### Scenario: Select highest variance representative

- **WHEN** cluster contains traits with variances [0.5, 0.8, 0.3]
- **THEN** trait with variance 0.8 is selected as representative

#### Scenario: Alphabetical tie-breaking

- **WHEN** cluster contains traits "Beta" and "Alpha" with identical variance
- **THEN** "Alpha" is selected as representative (alphabetically first)

#### Scenario: Singleton cluster

- **WHEN** cluster contains only one trait
- **THEN** that trait is returned as representative

#### Scenario: Handle NaN variance

- **WHEN** a trait has NaN variance (all NaN values)
- **THEN** that trait is not selected as representative
- **AND** next highest variance trait is selected

#### Scenario: Select highest heritability representative

- **WHEN** `metric` is "heritability"
- **AND** a cluster contains traits "A", "B", "C" with scores 0.40, 0.75, 0.60
- **THEN** "B" is selected as representative
- **AND** the variances of the traits in `df` do not affect the choice

#### Scenario: Heritability selection is invariant to measurement units

- **GIVEN** a cluster of two traits and `metric` "heritability"
- **WHEN** the values of one trait in `df` are multiplied by 1000
- **THEN** the selected representative is unchanged

#### Scenario: Trait without a heritability estimate ranks last

- **WHEN** `metric` is "heritability"
- **AND** a cluster contains "A" with score 0.0, "B" with score NaN, and "C" absent from `scores`
- **THEN** "A" is selected as representative

#### Scenario: Cluster with no heritability estimates

- **WHEN** `metric` is "heritability"
- **AND** no trait in a cluster has a score
- **THEN** the alphabetically first trait in that cluster is selected

#### Scenario: Inconsistent metric arguments raise error

- **WHEN** `metric` is "heritability" and `scores` is None
- **THEN** a ValueError is raised
- **WHEN** `metric` is "variance" and `scores` is provided
- **THEN** a ValueError is raised
- **WHEN** `metric` is not "variance" or "heritability"
- **THEN** a ValueError is raised listing the valid options

### Requirement: Reduce Trait Redundancy Pipeline Step

The system SHALL provide a pipeline step `ReduceTraitRedundancyStep` that reduces trait redundancy before correlation analysis:

**Inputs**:
- `data`: Dict containing `exp1_df`, `exp2_df`, and trait name lists from LoadCrossPlatformDataStep
- `config`: CrossPlatformConfig with trait reduction settings

**Behavior**:
- When `trait_reduction_method` is `"none"`: Pass through data unchanged
- When `trait_reduction_method` is `"clustering"`:
  1. Cluster exp2 traits (typically the larger set)
  2. Select representative per cluster, by `trait_representative_metric`
  3. Filter exp2_df to representative columns only
  4. Update trait name lists in metadata
- When `trait_representative_metric` is `"heritability"`, for each experiment that is clustered the step SHALL load that experiment's heritability table:
  - from `exp{N}_heritability_path` when it is set (the default locations are then not consulted)
  - otherwise from the first of these that exists:
    1. `data/08_heritability_results.csv` in the directory of `exp{N}_data_path`
    2. `08_heritability_results.csv` in the directory of `exp{N}_data_path`
- The step SHALL NOT recompute heritability and SHALL NOT fall back to variance when a table cannot be used

**Outputs**:
- `data`: Dict with reduced trait DataFrames and updated trait lists
- `metadata`: Reduction statistics (original count, reduced count, method), the representative metric and, when a heritability table was used, its absolute path and the list of the experiment's traits that had no estimate
- `files_generated`: Path to `trait_clusters.csv`

#### Scenario: Reduction step produces correct metadata

- **WHEN** ReduceTraitRedundancyStep executes with clustering enabled
- **AND** exp2 has 2048 traits that reduce to 150 clusters
- **THEN** metadata includes `original_exp2_traits: 2048`
- **AND** metadata includes `reduced_exp2_traits: 150`
- **AND** metadata includes `reduction_ratio: 0.927` (92.7% reduction)

#### Scenario: Cluster membership file is traceable

- **WHEN** ReduceTraitRedundancyStep executes with clustering enabled
- **THEN** `trait_clusters.csv` is generated with columns:
  - `trait`: Original trait name
  - `cluster_id`: Integer cluster assignment
  - `is_representative`: Boolean indicating if this trait was selected
  - `variance`: Trait variance across genotypes
  - `selection_metric`: The metric used for selection ("variance" or "heritability")
  - `selection_score`: The trait's score under that metric (NaN if it has none)

#### Scenario: Downstream steps receive reduced traits

- **WHEN** ReduceTraitRedundancyStep completes
- **THEN** `exp2_trait_names` in output metadata contains only representatives
- **AND** CalculateCrossPlatformCorrelationsStep uses reduced trait list
- **AND** total correlations = exp1_traits × reduced_exp2_traits

#### Scenario: Method none is a no-op

- **WHEN** trait_reduction_method is "none"
- **THEN** step returns data unchanged
- **AND** metadata indicates `reduction_ratio: 0.0`
- **AND** no trait_clusters.csv is generated

#### Scenario: Variance metric reproduces previous outputs

- **WHEN** ReduceTraitRedundancyStep executes with clustering enabled and `trait_representative_metric` "variance"
- **THEN** the representatives are identical to those selected before this option existed
- **AND** `selection_score` equals `variance` for every row of `trait_clusters.csv`
- **AND** no heritability table is read

#### Scenario: Heritability table found next to the data file

- **GIVEN** `trait_representative_metric` is "heritability" and `exp2_heritability_path` is unset
- **AND** `data/08_heritability_results.csv` exists in the directory of `exp2_data_path`
- **WHEN** ReduceTraitRedundancyStep clusters exp2
- **THEN** representatives are selected by the `heritability` values in that file
- **AND** metadata records `trait_representative_metric: "heritability"` and the resolved file path

#### Scenario: Explicit heritability path takes precedence

- **GIVEN** `exp2_heritability_path` is set and a default-location table also exists
- **WHEN** ReduceTraitRedundancyStep clusters exp2 with metric "heritability"
- **THEN** the table at `exp2_heritability_path` is used

#### Scenario: Explicit heritability path that does not exist is an error

- **GIVEN** `exp2_heritability_path` is set to a file that does not exist
- **AND** a table exists at a default location
- **WHEN** ReduceTraitRedundancyStep clusters exp2 with metric "heritability"
- **THEN** a FileNotFoundError is raised naming the explicit path
- **AND** the default-location table is not used

#### Scenario: Missing heritability table is an error

- **GIVEN** `trait_representative_metric` is "heritability"
- **AND** no explicit path is set and no heritability table exists at either default location for a clustered experiment
- **WHEN** ReduceTraitRedundancyStep executes
- **THEN** a FileNotFoundError is raised that lists every path tried and names the config key that sets the path
- **AND** no representatives are selected by variance instead

#### Scenario: Unusable heritability table is an error

- **WHEN** the heritability table lacks a `trait` or `heritability` column
- **THEN** a ValueError is raised naming the missing column and the file
- **WHEN** none of the experiment's traits appear in the table's `trait` column
- **THEN** a ValueError is raised stating that the table does not match the experiment's data
- **WHEN** the table lists a trait more than once
- **THEN** a ValueError is raised naming the repeated traits
- **WHEN** the experiment's traits appear in the table but none has a finite numeric `heritability`
- **THEN** a ValueError is raised and no representatives are selected
- **WHEN** the table file is empty
- **THEN** a ValueError is raised naming the file

#### Scenario: Traits without an estimate are reported

- **GIVEN** a heritability table that covers some but not all of a clustered experiment's traits
- **WHEN** ReduceTraitRedundancyStep executes with metric "heritability"
- **THEN** the step completes
- **AND** a warning names the traits with no estimate
- **AND** metadata lists them under `exp{N}_traits_without_heritability`
- **AND** those traits have NaN `selection_score` and rank last within their clusters

#### Scenario: Table required only for clustered experiments

- **GIVEN** `trait_reduction_target` is "exp2" and metric "heritability"
- **AND** no heritability table exists for exp1
- **WHEN** ReduceTraitRedundancyStep executes
- **THEN** the step completes without error

### Requirement: Cross-Platform Prediction Configuration

The system SHALL provide a `PredictionConfig` dataclass (nested as the `prediction` field on
`CrossPlatformConfig`) with the following parameters:

- `enabled`: bool, default `False`. When `False`, `__post_init__` SHALL perform no validation at
  all (not even structural checks on other fields), so every existing `CrossPlatformConfig` that
  predates this requirement remains valid unchanged.
- `predictor_source`: `"blup"` or `"genotype_means"`, default `"blup"`.
- `reduction_method`: the primary dimensionality-reduction method passed to `logo_cv_predict`
  (`"pls_latent"`, `"representatives"`, or `"pc1"`), default `"pls_latent"`.
- `comparison_methods`: list of additional reduction methods for robustness reporting, each drawn
  from the same `{"pls_latent", "representatives", "pc1"}` set as `reduction_method`, default
  `["representatives"]`. SHALL NOT contain `reduction_method`'s own value (would silently produce
  two methods writing to the same output file).
- `representative_selection_metric`: `"variance"` only for this tier. `"heritability"` is not a
  valid value here — the prediction step calls `select_cluster_representatives` with its default
  `"variance"` metric. Heritability-based selection is available to the correlation path only,
  through `CrossPlatformConfig.trait_representative_metric`.
- `platform_pairs`: list of `{"source": str, "target": str}` dicts, default empty. When
  `enabled=True`, SHALL contain **exactly one** entry (not zero, not more than one) naming which of
  the enclosing `CrossPlatformConfig`'s `exp1_name`/`exp2_name` is the predictor and which is
  predicted.
- `blup_refit_per_fold`: bool, default `False`. Present in the schema for forward compatibility with
  a future heritability-based `representative_selection_metric`, but currently inert in this tier —
  no valid `representative_selection_metric` value triggers any auto-force or validation on it.
- `source_blup_path` / `target_blup_path`: `Optional[str]`, default `None`. Required and
  existence-checked on disk only when `enabled=True` and `predictor_source="blup"`. Not required
  when `predictor_source="genotype_means"`.
- `visualize`: bool, default `False`. Gates whether `VisualizePredictionStep` (see the Visualize
  Cross-Platform Prediction Pipeline Step requirement) is added to `CrossPlatformPipeline`.
  Requires `enabled=True` — validated in `CrossPlatformConfig.__post_init__` (see below), since
  visualization has nothing to visualize without a prior prediction run.
- `n_permutations`: int, default `1000`. Number of shuffled-label permutations `permutation_test()`
  draws per (target, method) combination when `visualize=True`. Only meaningful (and only
  validated) when `visualize=True`.
- `permutation_random_state`: int, default `42`. Seed for the permutation shuffles.
- `permutation_n_jobs`: int, default `8`. Number of `joblib.Parallel` workers `VisualizePredictionStep`
  uses to parallelize permutation testing across independent prediction targets.

`PredictionConfig.__post_init__` SHALL raise `ValueError` (not a new exception type) for any
validation failure, matching every other config dataclass's existing convention in this codebase.
`CrossPlatformConfig.__post_init__` SHALL additionally raise `ValueError` when
`prediction.visualize=True` and `prediction.enabled=False`.

#### Scenario: Validation is a full no-op when disabled

- **WHEN** `PredictionConfig(enabled=False, predictor_source="not_a_real_value",
  source_blup_path="/does/not/exist")` is constructed
- **THEN** no exception SHALL be raised

#### Scenario: Invalid enum field rejected when enabled

- **GIVEN** `enabled=True`
- **WHEN** `predictor_source`, `reduction_method`, `representative_selection_metric`, or any entry
  in `comparison_methods` is not one of its documented valid values
- **THEN** `ValueError` SHALL be raised naming the invalid field and value

#### Scenario: heritability metric is rejected, not accepted, in this tier

- **GIVEN** `enabled=True`
- **WHEN** `representative_selection_metric="heritability"`
- **THEN** `ValueError` SHALL be raised (same as any other invalid enum value) — this tier only
  supports `"variance"`

#### Scenario: comparison_methods rejects a duplicate of reduction_method

- **GIVEN** `enabled=True, reduction_method="pls_latent"`
- **WHEN** `comparison_methods` contains `"pls_latent"`
- **THEN** `ValueError` SHALL be raised at construction time

#### Scenario: comparison_methods rejects a duplicate entry within itself

- **GIVEN** `enabled=True`
- **WHEN** `comparison_methods` contains the same method twice (e.g.
  `["representatives", "representatives"]`), independent of `reduction_method`'s value
- **THEN** `ValueError` SHALL be raised at construction time (the same silent output-overwrite risk
  as the cross-field case above, just self-inflicted within the list)

#### Scenario: blup predictor_source requires resolvable paths (pre-flight guard)

- **GIVEN** `enabled=True, predictor_source="blup"`
- **WHEN** `source_blup_path` or `target_blup_path` does not resolve to an existing file
- **THEN** `ValueError` SHALL be raised at config-construction time, before any pipeline step runs

#### Scenario: genotype_means predictor_source does not require BLUP paths

- **GIVEN** `enabled=True, predictor_source="genotype_means"`
- **WHEN** `source_blup_path` and `target_blup_path` are both `None`
- **THEN** no exception SHALL be raised

#### Scenario: visualize=True requires enabled=True

- **GIVEN** `prediction.visualize=True` on a `CrossPlatformConfig`
- **WHEN** `prediction.enabled=False`
- **THEN** `CrossPlatformConfig.__post_init__` SHALL raise `ValueError`

#### Scenario: visualize field validation is skipped when visualize is False

- **GIVEN** `enabled=True, visualize=False`
- **WHEN** `n_permutations` is set to an invalid value (e.g. `0` or negative)
- **THEN** no exception SHALL be raised from `PredictionConfig`/`CrossPlatformConfig`
  construction — `n_permutations` is only meaningful, and only validated, when `visualize=True`

#### Scenario: n_permutations must be positive when visualize is True

- **GIVEN** `enabled=True, visualize=True`
- **WHEN** `n_permutations <= 0`
- **THEN** `ValueError` SHALL be raised at construction time

#### Scenario: permutation_n_jobs must be positive when visualize is True

- **GIVEN** `enabled=True, visualize=True`
- **WHEN** `permutation_n_jobs <= 0`
- **THEN** `ValueError` SHALL be raised at construction time naming the field, rather than
  surfacing `joblib.Parallel`'s own raw `ValueError` for a non-positive `n_jobs` deep inside
  `VisualizePredictionStep`

#### Scenario: permutation_random_state must be a valid seed when visualize is True

- **GIVEN** `enabled=True, visualize=True`
- **WHEN** `permutation_random_state` is not a non-negative integer (e.g. negative, or not an
  `int`)
- **THEN** `ValueError` SHALL be raised at construction time naming the field, rather than
  surfacing `numpy.random.SeedSequence`'s own raw error deep inside `VisualizePredictionStep`
