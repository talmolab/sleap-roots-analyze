"""Step: Reduce trait redundancy before cross-platform correlation analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage as hierarchical_linkage
from scipy.spatial.distance import squareform

from sleap_roots_analyze.cross_experiment_analysis import (
    cluster_correlated_traits,
    select_cluster_representatives,
)
from sleap_roots_analyze.data_utils import sanitize_single_trait_name
from sleap_roots_analyze.pipeline.core import BaseStep, StepResult

logger = logging.getLogger(__name__)

# File the QC statistical-analysis step writes (into the run's data/ directory).
HERITABILITY_RESULTS_FILENAME = "08_heritability_results.csv"


def resolve_heritability_path(
    data_path: str | Path,
    explicit_path: Optional[str | Path],
    exp_name: str,
) -> Path:
    """Locate an experiment's heritability table.

    An explicit path is used as given and must exist; the default locations
    are then not consulted. Otherwise the table is looked up relative to the
    experiment's data file: first ``data/08_heritability_results.csv`` in the
    data file's directory, then ``08_heritability_results.csv`` in that
    directory. Relative paths resolve against the working directory, like
    ``exp{N}_data_path``.

    Args:
        data_path: The experiment's data file (``exp{N}_data_path``).
        explicit_path: ``exp{N}_heritability_path`` from the config. None or
            a blank string means unset.
        exp_name: ``"exp1"`` or ``"exp2"``, used in the error message.

    Returns:
        Absolute path to an existing heritability table.

    Raises:
        FileNotFoundError: If no table exists. The message lists every path
            tried and names the config key that sets the path.
    """
    if explicit_path is not None and str(explicit_path).strip():
        explicit = Path(explicit_path)
        if explicit.is_file():
            return explicit.resolve()
        raise FileNotFoundError(
            f"{exp_name}_heritability_path does not exist or is not a file: "
            f"{explicit}. Correct the path, or remove the key to look the "
            f"table up next to {exp_name}_data_path."
        )

    data_dir = Path(data_path).parent
    candidates = [
        data_dir / "data" / HERITABILITY_RESULTS_FILENAME,
        data_dir / HERITABILITY_RESULTS_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = "\n".join(f"  - {c}" for c in candidates)
    raise FileNotFoundError(
        f"trait_representative_metric is 'heritability' but no heritability "
        f"table was found for {exp_name}. Tried:\n{tried}\n"
        f"Set {exp_name}_heritability_path to the QC run's "
        f"{HERITABILITY_RESULTS_FILENAME}, or use "
        f"trait_representative_metric: variance."
    )


def load_heritability_scores(
    path: Path, trait_names: List[str], exp_name: str
) -> Dict[str, float]:
    """Read trait -> heritability for an experiment's traits.

    The table must be a UTF-8 CSV with ``trait`` and ``heritability``
    columns, as written by the QC pipeline. Trait names are matched exactly
    after stripping surrounding whitespace. Values that are missing,
    non-numeric or infinite count as "no estimate".

    Args:
        path: Heritability table.
        trait_names: The experiment's trait columns.
        exp_name: ``"exp1"`` or ``"exp2"``, used in messages.

    Returns:
        Mapping of trait name to heritability for the traits in
        ``trait_names`` that have a finite estimate. Never empty.

    Raises:
        ValueError: If the table is empty or lacks a required column, lists a
            trait more than once, matches none of ``trait_names``, or holds no
            finite estimate for any of them.
    """
    try:
        table = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Heritability table for {exp_name} is empty: {path}") from exc
    for column in ("trait", "heritability"):
        if column not in table.columns:
            raise ValueError(
                f"Heritability table for {exp_name} has no '{column}' column: "
                f"{path} (columns: {list(table.columns)})"
            )
    names = table["trait"].astype(str).str.strip()
    duplicated = sorted(set(names[names.duplicated()]))
    if duplicated:
        raise ValueError(
            f"Heritability table for {exp_name} lists {len(duplicated)} trait(s) "
            f"more than once, so their heritability is ambiguous: "
            f"{_format_trait_list(duplicated)} ({path})"
        )
    values = pd.to_numeric(table["heritability"], errors="coerce")
    by_trait = dict(zip(names, values))
    matched = [t for t in trait_names if t in by_trait]
    if not matched:
        raise ValueError(
            f"Heritability table for {exp_name} does not match the experiment's "
            f"data: none of its {len(trait_names)} traits appear in the 'trait' "
            f"column of {path}"
        )
    scores = {t: float(by_trait[t]) for t in matched if np.isfinite(by_trait[t])}
    if not scores:
        raise ValueError(
            f"Heritability table for {exp_name} has no usable heritability "
            f"estimate for any of the experiment's traits ({len(matched)} matched "
            f"by name, all missing, non-numeric or infinite): {path}"
        )
    without = [t for t in trait_names if t not in scores]
    if without:
        logger.warning(
            "%s: %d of %d traits have no heritability estimate in %s and rank "
            "last within their clusters: %s",
            exp_name,
            len(without),
            len(trait_names),
            path,
            _format_trait_list(without),
        )
    return scores


def _format_trait_list(traits: List[str], limit: int = 10) -> str:
    """Join trait names for a message, truncating long lists."""
    shown = ", ".join(traits[:limit])
    if len(traits) > limit:
        shown += f", ... ({len(traits) - limit} more)"
    return shown


class ReduceTraitRedundancyStep(BaseStep):
    """Reduce trait redundancy before cross-platform correlation analysis.

    This step clusters highly correlated traits and selects one representative
    per cluster, reducing the multiple testing burden in downstream correlation
    analysis.

    Configuration options:
        - trait_reduction_method: "none" or "clustering"
        - trait_reduction_target: "exp1", "exp2", or "both"
        - trait_clustering_threshold: Correlation threshold for clustering (0-1)
        - trait_clustering_linkage: "complete", "average", or "single"
        - trait_representative_metric: "variance" or "heritability"
        - exp1_heritability_path / exp2_heritability_path: optional paths to the
          heritability tables used when the metric is "heritability"

    Outputs (when clustering enabled):
        - exp1_trait_clusters.csv: Cluster membership for exp1 (if exp1 clustered)
        - exp2_trait_clusters.csv: Cluster membership for exp2 (if exp2 clustered)
        - exp1_trait_clustering_dendrogram.png: Dendrogram for exp1 (if exp1 clustered)
        - exp2_trait_clustering_dendrogram.png: Dendrogram for exp2 (if exp2 clustered)
        - exp1_trait_cluster_heatmap.png: Correlation heatmap for exp1 (if exp1 clustered)
        - exp2_trait_cluster_heatmap.png: Correlation heatmap for exp2 (if exp2 clustered)
    """

    def __init__(self):
        """Initialize ReduceTraitRedundancyStep."""
        super().__init__(
            step_name="ReduceTraitRedundancy",
            description="Reduce trait redundancy via hierarchical clustering",
        )

    def execute(
        self,
        data: Any,
        config: Any,
        run_dir: Path,
        prev_result: Optional[StepResult] = None,
    ) -> StepResult:
        """Execute the trait redundancy reduction step.

        Args:
            data: Data dict from LoadCrossPlatformDataStep with exp1_df, exp2_df.
            config: CrossPlatformConfig with trait reduction parameters.
            run_dir: Directory to save outputs.
            prev_result: Previous step result with metadata including trait names.

        Returns:
            StepResult with potentially reduced trait DataFrames and metadata.
        """
        # Get data from previous step
        exp1_df = data["exp1_df"].copy()
        exp2_df = data["exp2_df"].copy()

        # Get trait names from previous step metadata
        exp1_trait_names = list(prev_result.metadata["exp1_trait_names"])
        exp2_trait_names = list(prev_result.metadata["exp2_trait_names"])

        # Initialize output metadata from previous step
        metadata = dict(prev_result.metadata)
        files_generated: List[Path] = []

        if config.trait_reduction_method == "none":
            # No reduction - pass through unchanged
            logger.info(
                "Trait reduction method is 'none', passing data through unchanged"
            )

            metadata["trait_reduction_method"] = "none"
            metadata["trait_reduction_target"] = None
            metadata["exp1_original_traits"] = len(exp1_trait_names)
            metadata["exp1_reduced_traits"] = len(exp1_trait_names)
            metadata["exp2_original_traits"] = len(exp2_trait_names)
            metadata["exp2_reduced_traits"] = len(exp2_trait_names)

            result_data = {
                "exp1_df": exp1_df,
                "exp2_df": exp2_df,
                "common_genotypes": data.get("common_genotypes", []),
            }

            return StepResult(
                data=result_data,
                metadata=metadata,
                files_generated=files_generated,
            )

        # Clustering-based reduction
        target = config.trait_reduction_target
        logger.info(
            "Applying clustering-based trait reduction (target=%s, threshold=%.2f, linkage=%s)",
            target,
            config.trait_clustering_threshold,
            config.trait_clustering_linkage,
        )

        # Update metadata with clustering parameters
        metadata["trait_reduction_method"] = "clustering"
        metadata["trait_reduction_target"] = target
        metadata["trait_clustering_threshold"] = config.trait_clustering_threshold
        metadata["trait_clustering_linkage"] = config.trait_clustering_linkage
        metric = config.trait_representative_metric
        metadata["trait_representative_metric"] = metric

        # Heritability tables are needed only for the experiments being
        # clustered. Resolve and read them before writing any output, so a
        # missing table fails the step cleanly (no fallback to variance).
        scores_by_exp: Dict[str, Optional[Dict[str, float]]] = {
            "exp1": None,
            "exp2": None,
        }
        if metric == "heritability":
            for exp_name, data_path, explicit_path, names in (
                (
                    "exp1",
                    config.exp1_data_path,
                    config.exp1_heritability_path,
                    exp1_trait_names,
                ),
                (
                    "exp2",
                    config.exp2_data_path,
                    config.exp2_heritability_path,
                    exp2_trait_names,
                ),
            ):
                if target not in (exp_name, "both"):
                    continue
                h2_path = resolve_heritability_path(data_path, explicit_path, exp_name)
                exp_scores = load_heritability_scores(h2_path, names, exp_name)
                scores_by_exp[exp_name] = exp_scores
                metadata[f"{exp_name}_heritability_path"] = str(h2_path)
                # Traits ranked last for want of an estimate; recorded so a
                # degraded selection is visible in the pipeline summary.
                metadata[f"{exp_name}_traits_without_heritability"] = [
                    t for t in names if t not in exp_scores
                ]

        # Process exp1 if target includes it
        if target in ["exp1", "both"]:
            exp1_df, exp1_trait_names, exp1_files, exp1_n_clusters = (
                self._cluster_experiment(
                    exp1_df,
                    exp1_trait_names,
                    config,
                    run_dir,
                    exp_name="exp1",
                    exp_display_name=config.exp1_name,
                    metric=metric,
                    scores=scores_by_exp["exp1"],
                )
            )
            files_generated.extend(exp1_files)
            metadata["exp1_original_traits"] = len(
                prev_result.metadata["exp1_trait_names"]
            )
            metadata["exp1_reduced_traits"] = len(exp1_trait_names)
            metadata["exp1_n_clusters"] = exp1_n_clusters
            metadata["exp1_trait_names"] = exp1_trait_names
        else:
            metadata["exp1_original_traits"] = len(exp1_trait_names)
            metadata["exp1_reduced_traits"] = len(exp1_trait_names)

        # Process exp2 if target includes it
        if target in ["exp2", "both"]:
            exp2_df, exp2_trait_names, exp2_files, exp2_n_clusters = (
                self._cluster_experiment(
                    exp2_df,
                    exp2_trait_names,
                    config,
                    run_dir,
                    exp_name="exp2",
                    exp_display_name=config.exp2_name,
                    metric=metric,
                    scores=scores_by_exp["exp2"],
                )
            )
            files_generated.extend(exp2_files)
            metadata["exp2_original_traits"] = len(
                prev_result.metadata["exp2_trait_names"]
            )
            metadata["exp2_reduced_traits"] = len(exp2_trait_names)
            metadata["exp2_n_clusters"] = exp2_n_clusters
            metadata["exp2_trait_names"] = exp2_trait_names
        else:
            metadata["exp2_original_traits"] = len(exp2_trait_names)
            metadata["exp2_reduced_traits"] = len(exp2_trait_names)

        result_data = {
            "exp1_df": exp1_df,
            "exp2_df": exp2_df,
            "common_genotypes": data.get("common_genotypes", []),
        }

        return StepResult(
            data=result_data,
            metadata=metadata,
            files_generated=files_generated,
        )

    def _cluster_experiment(
        self,
        df: pd.DataFrame,
        trait_names: List[str],
        config: Any,
        run_dir: Path,
        exp_name: str,
        exp_display_name: str,
        metric: str = "variance",
        scores: Optional[Mapping[str, float]] = None,
    ) -> Tuple[pd.DataFrame, List[str], List[Path], int]:
        """Cluster traits for a single experiment.

        Args:
            df: DataFrame with genotype column and trait columns.
            trait_names: List of trait column names.
            config: CrossPlatformConfig with clustering parameters.
            run_dir: Directory to save outputs.
            exp_name: Short name for files (e.g., "exp1", "exp2").
            exp_display_name: Display name for plots (e.g., "Turface 19 Genotypes").
            metric: config.trait_representative_metric ("variance" or
                "heritability").
            scores: Trait -> heritability for this experiment. Required when
                metric is "heritability"; None otherwise.

        Returns:
            Tuple of (reduced_df, representative_trait_names, files_generated, n_clusters).
        """
        files_generated: List[Path] = []

        # Aggregate by genotype for trait correlations
        trait_data = df.groupby("genotype")[trait_names].mean()

        # Compute correlation matrix
        corr_matrix = trait_data.corr(method="spearman")

        # Cluster traits
        clusters = cluster_correlated_traits(
            trait_data,
            threshold=config.trait_clustering_threshold,
            linkage=config.trait_clustering_linkage,
        )

        # Select representatives
        # select_cluster_representatives rejects metric="heritability" without
        # scores, so a missing table can never degrade to variance here.
        representatives = select_cluster_representatives(
            trait_data, clusters, metric=metric, scores=scores
        )

        # Variances are always recorded; under the variance metric they are
        # also the selection score.
        variances = {trait: trait_data[trait].var() for trait in trait_names}
        selection_scores: Mapping[str, float] = variances if scores is None else scores

        # Build cluster membership dataframe
        cluster_records = []
        for cluster_id, traits in clusters.items():
            for trait in traits:
                cluster_records.append(
                    {
                        "trait": trait,
                        "cluster_id": cluster_id,
                        "is_representative": trait in representatives,
                        "variance": variances.get(trait, np.nan),
                        "selection_metric": metric,
                        "selection_score": selection_scores.get(trait, np.nan),
                    }
                )

        cluster_df = pd.DataFrame(cluster_records)

        # Save cluster membership file
        cluster_file = run_dir / f"{exp_name}_trait_clusters.csv"
        cluster_df.to_csv(cluster_file, index=False)
        files_generated.append(cluster_file)

        logger.info(
            "Saved %s cluster membership to %s (%d traits -> %d clusters -> %d representatives)",
            exp_name,
            cluster_file,
            len(trait_names),
            len(clusters),
            len(representatives),
        )

        # Generate dendrogram visualization
        dendrogram_file = self._create_dendrogram(
            corr_matrix,
            trait_names,
            clusters,
            config.trait_clustering_threshold,
            config.trait_clustering_linkage,
            run_dir,
            exp_name,
            exp_display_name,
        )
        files_generated.append(dendrogram_file)

        # Generate cluster heatmap visualization
        heatmap_file = self._create_cluster_heatmap(
            corr_matrix,
            clusters,
            representatives,
            run_dir,
            exp_name,
            exp_display_name,
        )
        files_generated.append(heatmap_file)

        # Filter df to only include representative columns (plus genotype)
        keep_cols = ["genotype"] + representatives
        df_reduced = df[keep_cols].copy()

        n_clusters = len(clusters)
        return df_reduced, representatives, files_generated, n_clusters

    def _create_dendrogram(
        self,
        corr_matrix: pd.DataFrame,
        trait_names: List[str],
        clusters: Dict[int, List[str]],
        threshold: float,
        linkage_method: str,
        run_dir: Path,
        exp_name: str,
        exp_display_name: str,
    ) -> Path:
        """Create and save a dendrogram visualization.

        Args:
            corr_matrix: Correlation matrix of traits.
            trait_names: List of trait names.
            clusters: Dictionary mapping cluster_id to list of traits.
            threshold: Clustering threshold.
            linkage_method: Linkage method used.
            run_dir: Directory to save output.
            exp_name: Short name for file.
            exp_display_name: Display name for title.

        Returns:
            Path to saved dendrogram image.
        """
        # Convert correlation to distance (1 - |r|)
        dist_matrix = 1 - np.abs(corr_matrix.values)
        np.fill_diagonal(dist_matrix, 0)

        # Compute linkage
        condensed_dist = squareform(dist_matrix)
        Z = hierarchical_linkage(condensed_dist, method=linkage_method)

        # Create figure
        n_traits = len(trait_names)
        fig_height = max(8, n_traits * 0.15)
        fig, ax = plt.subplots(figsize=(12, fig_height))

        # Plot dendrogram
        dendrogram(
            Z,
            labels=trait_names,
            orientation="right",
            leaf_font_size=8,
            ax=ax,
            color_threshold=1 - threshold,  # Convert threshold to distance
        )

        # Add threshold line
        ax.axvline(
            x=1 - threshold,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Threshold (|r| = {threshold})",
        )

        ax.set_xlabel("Distance (1 - |r|)")
        ax.set_title(
            f"Trait Clustering Dendrogram: {exp_display_name}\n"
            f"({len(clusters)} clusters from {n_traits} traits)"
        )
        ax.legend(loc="upper right")

        # Save figure
        output_path = run_dir / f"{exp_name}_trait_clustering_dendrogram.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info("Saved %s dendrogram to %s", exp_name, output_path)
        return output_path

    def _create_cluster_heatmap(
        self,
        corr_matrix: pd.DataFrame,
        clusters: Dict[int, List[str]],
        representatives: List[str],
        run_dir: Path,
        exp_name: str,
        exp_display_name: str,
    ) -> Path:
        """Create and save a correlation heatmap with cluster structure.

        Args:
            corr_matrix: Correlation matrix of traits.
            clusters: Dictionary mapping cluster_id to list of traits.
            representatives: List of representative trait names.
            run_dir: Directory to save output.
            exp_name: Short name for file.
            exp_display_name: Display name for title.

        Returns:
            Path to saved heatmap image.
        """
        # Order traits by cluster membership
        ordered_traits = []
        cluster_boundaries = []
        current_pos = 0

        for cluster_id in sorted(clusters.keys()):
            traits_in_cluster = clusters[cluster_id]
            ordered_traits.extend(traits_in_cluster)
            current_pos += len(traits_in_cluster)
            cluster_boundaries.append(current_pos)

        # Reorder correlation matrix
        ordered_corr = corr_matrix.loc[ordered_traits, ordered_traits]

        # Create figure
        n_traits = len(ordered_traits)
        fig_size = max(10, n_traits * 0.12)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))

        # Plot heatmap
        sns.heatmap(
            ordered_corr,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            ax=ax,
            xticklabels=True,
            yticklabels=True,
            cbar_kws={"label": "Spearman r", "shrink": 0.5},
        )

        # Highlight cluster boundaries
        for boundary in cluster_boundaries[:-1]:
            ax.axhline(y=boundary, color="black", linewidth=2)
            ax.axvline(x=boundary, color="black", linewidth=2)

        # Sanitize tick labels for better readability
        sanitized_labels = [
            sanitize_single_trait_name(trait, abbreviate=False)
            for trait in ordered_traits
        ]
        ax.set_xticklabels(sanitized_labels)
        ax.set_yticklabels(sanitized_labels)

        # Create mapping from sanitized back to original for representative highlighting
        sanitized_to_original = dict(zip(sanitized_labels, ordered_traits))

        # Mark representative traits
        for i, trait in enumerate(ordered_traits):
            if trait in representatives:
                ax.get_yticklabels()[i].set_weight("bold")
                ax.get_yticklabels()[i].set_color("green")
                ax.get_xticklabels()[i].set_weight("bold")
                ax.get_xticklabels()[i].set_color("green")

        ax.set_title(
            f"Trait Correlation Heatmap: {exp_display_name}\n"
            f"({len(clusters)} clusters, {len(representatives)} representatives in bold green)"
        )

        # Rotate labels
        plt.xticks(rotation=90, fontsize=6)
        plt.yticks(fontsize=6)

        # Save figure
        output_path = run_dir / f"{exp_name}_trait_cluster_heatmap.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info("Saved %s cluster heatmap to %s", exp_name, output_path)
        return output_path
