"""Tests for the cluster-representative selection metric (#238).

Representatives can be chosen by raw variance (default, unit-dependent) or by
entry-mean heritability read from the experiment's QC run (unit-free).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleap_roots_analyze.cross_experiment_analysis import (
    select_cluster_representatives,
)
from sleap_roots_analyze.pipeline.config.components import CrossPlatformConfig
from sleap_roots_analyze.pipeline.config.utils import load_cross_platform_config
from sleap_roots_analyze.pipeline.core import StepResult
from sleap_roots_analyze.pipeline.steps.reduce_trait_redundancy import (
    ReduceTraitRedundancyStep,
)

H2_FILE = "08_heritability_results.csv"


@pytest.fixture
def two_trait_frame():
    """Two perfectly correlated traits; "Big" has the far larger variance."""
    base = np.arange(10, dtype=float)
    return pd.DataFrame({"Big": base * 1000.0, "Small": base * 0.001})


# ============================================================================
# select_cluster_representatives
# ============================================================================


class TestSelectClusterRepresentativesMetric:
    """`metric` / `scores` arguments of select_cluster_representatives."""

    def test_default_is_variance(self, two_trait_frame):
        """Default is variance."""
        clusters = {0: ["Big", "Small"]}
        assert select_cluster_representatives(two_trait_frame, clusters) == ["Big"]
        assert select_cluster_representatives(
            two_trait_frame, clusters, metric="variance"
        ) == ["Big"]

    def test_heritability_picks_highest_score(self):
        """Heritability picks highest score."""
        df = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.5], "C": [10.0, 20.0, 30.0]}
        )
        reps = select_cluster_representatives(
            df,
            {0: ["A", "B", "C"]},
            metric="heritability",
            scores={"A": 0.40, "B": 0.75, "C": 0.60},
        )
        # C has by far the largest variance; B has the highest heritability.
        assert reps == ["B"]

    def test_heritability_choice_is_unit_invariant(self, two_trait_frame):
        """Heritability choice is unit invariant."""
        clusters = {0: ["Big", "Small"]}
        scores = {"Big": 0.3, "Small": 0.8}
        before = select_cluster_representatives(
            two_trait_frame, clusters, metric="heritability", scores=scores
        )
        rescaled = two_trait_frame.assign(Big=two_trait_frame["Big"] * 1000.0)
        after = select_cluster_representatives(
            rescaled, clusters, metric="heritability", scores=scores
        )
        assert before == after == ["Small"]
        # The variance rule picks the other trait on the same data.
        assert select_cluster_representatives(two_trait_frame, clusters) == ["Big"]

    def test_missing_and_nan_scores_rank_last(self):
        """Missing and nan scores rank last."""
        df = pd.DataFrame({t: [1.0, 2.0, 3.0] for t in "ABC"})
        reps = select_cluster_representatives(
            df,
            {0: ["A", "B", "C"]},
            metric="heritability",
            scores={"A": 0.0, "B": np.nan},  # C absent
        )
        assert reps == ["A"]

    def test_negative_score_beats_missing(self):
        """Negative score beats missing."""
        df = pd.DataFrame({t: [1.0, 2.0, 3.0] for t in "AB"})
        reps = select_cluster_representatives(
            df, {0: ["A", "B"]}, metric="heritability", scores={"B": -0.1}
        )
        assert reps == ["B"]

    def test_tie_breaks_alphabetically(self):
        """Tie breaks alphabetically."""
        df = pd.DataFrame({t: [1.0, 2.0, 3.0] for t in ("Beta", "Alpha")})
        reps = select_cluster_representatives(
            df,
            {0: ["Beta", "Alpha"]},
            metric="heritability",
            scores={"Beta": 0.5, "Alpha": 0.5},
        )
        assert reps == ["Alpha"]

    def test_cluster_with_no_scores_picks_alphabetically_first(self):
        """Cluster with no scores picks alphabetically first."""
        df = pd.DataFrame({t: [1.0, 2.0, 3.0] for t in ("Zed", "Mid")})
        reps = select_cluster_representatives(
            df, {0: ["Zed", "Mid"]}, metric="heritability", scores={}
        )
        assert reps == ["Mid"]

    def test_singleton_needs_no_score(self):
        """Singleton needs no score."""
        df = pd.DataFrame({"Only": [1.0, 2.0, 3.0]})
        reps = select_cluster_representatives(
            df, {0: ["Only"]}, metric="heritability", scores={}
        )
        assert reps == ["Only"]

    def test_heritability_without_scores_raises(self, two_trait_frame):
        """Heritability without scores raises."""
        with pytest.raises(ValueError, match="scores"):
            select_cluster_representatives(
                two_trait_frame, {0: ["Big", "Small"]}, metric="heritability"
            )

    def test_variance_with_scores_raises(self, two_trait_frame):
        """Variance with scores raises."""
        with pytest.raises(ValueError, match="scores"):
            select_cluster_representatives(
                two_trait_frame,
                {0: ["Big", "Small"]},
                metric="variance",
                scores={"Big": 0.5},
            )

    def test_unknown_metric_raises(self, two_trait_frame):
        """Unknown metric raises."""
        with pytest.raises(ValueError, match="variance.*heritability"):
            select_cluster_representatives(
                two_trait_frame, {0: ["Big", "Small"]}, metric="cv"
            )


# ============================================================================
# CrossPlatformConfig
# ============================================================================


def _config(tmp_path: Path, **kwargs) -> CrossPlatformConfig:
    """Clustering config whose exp data files live under tmp_path/exp{1,2}/."""
    paths = {}
    for exp in ("exp1", "exp2"):
        exp_dir = tmp_path / exp
        exp_dir.mkdir(exist_ok=True)
        data_path = exp_dir / "07_data_outliers_removed.csv"
        data_path.touch()
        paths[exp] = data_path
    defaults = dict(
        exp1_data_path=str(paths["exp1"]),
        exp1_name="Exp1",
        exp1_genotype_col="genotype",
        exp2_data_path=str(paths["exp2"]),
        exp2_name="Exp2",
        exp2_genotype_col="genotype",
        trait_reduction_method="clustering",
        trait_reduction_target="exp2",
        trait_clustering_threshold=0.8,
    )
    defaults.update(kwargs)
    return CrossPlatformConfig(**defaults)


class TestCrossPlatformConfigRepresentativeMetric:
    """New CrossPlatformConfig keys."""

    def test_defaults(self, tmp_path):
        """Defaults."""
        config = _config(tmp_path)
        assert config.trait_representative_metric == "variance"
        assert config.exp1_heritability_path is None
        assert config.exp2_heritability_path is None

    def test_heritability_accepted(self, tmp_path):
        """Heritability accepted."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        assert config.trait_representative_metric == "heritability"

    def test_invalid_metric_rejected(self, tmp_path):
        """Invalid metric rejected."""
        with pytest.raises(ValueError, match="trait_representative_metric"):
            _config(tmp_path, trait_representative_metric="cv")

    def test_keys_load_from_yaml(self, tmp_path):
        """Keys load from yaml."""
        yaml_path = tmp_path / "cp.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "exp1_data_path: a.csv",
                    "exp1_name: Exp1",
                    "exp1_genotype_col: genotype",
                    "exp2_data_path: b.csv",
                    "exp2_name: Exp2",
                    "exp2_genotype_col: genotype",
                    "trait_reduction_method: clustering",
                    "trait_reduction_target: both",
                    "trait_representative_metric: heritability",
                    "exp1_heritability_path: h1.csv",
                    "exp2_heritability_path: h2.csv",
                ]
            ),
            encoding="utf-8",
        )
        config = load_cross_platform_config(yaml_path)
        assert config.trait_representative_metric == "heritability"
        assert config.exp1_heritability_path == "h1.csv"
        assert config.exp2_heritability_path == "h2.csv"


# ============================================================================
# ReduceTraitRedundancyStep
# ============================================================================


@pytest.fixture
def prev_result():
    """Exp2 has one tight cluster (Len_mm, Len_m, Area) and one loner."""
    rng = np.random.default_rng(238)
    n = 20
    base = rng.normal(100.0, 10.0, n)
    genotypes = [f"G{i}" for i in range(n)]
    exp2_df = pd.DataFrame(
        {
            "genotype": genotypes,
            "Len_mm": base + rng.normal(0, 0.1, n),
            "Len_m": (base + rng.normal(0, 0.1, n)) / 1000.0,
            "Area": (base + rng.normal(0, 0.1, n)) * 50.0,
            "Loner": rng.normal(0.0, 1.0, n),
        }
    )
    exp1_df = pd.DataFrame(
        {
            "genotype": genotypes,
            "Yield": base + rng.normal(0, 0.1, n),
            "Yield_kg": (base + rng.normal(0, 0.1, n)) * 1000.0,
        }
    )
    return StepResult(
        data={"exp1_df": exp1_df, "exp2_df": exp2_df, "common_genotypes": genotypes},
        metadata={
            "exp1_name": "Exp1",
            "exp2_name": "Exp2",
            "exp1_trait_names": ["Yield", "Yield_kg"],
            "exp2_trait_names": ["Len_mm", "Len_m", "Area", "Loner"],
        },
    )


EXP2_H2 = {"Len_mm": 0.55, "Len_m": 0.90, "Area": 0.40, "Loner": 0.20}


def _write_h2(path: Path, scores: dict, **extra_cols) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"trait": list(scores), "heritability": list(scores.values())})
    for name, value in extra_cols.items():
        table[name] = value
    table.to_csv(path, index=False)
    return path


def _run(config, prev_result, run_dir):
    run_dir.mkdir(exist_ok=True)
    return ReduceTraitRedundancyStep().execute(
        data=prev_result.data, config=config, run_dir=run_dir, prev_result=prev_result
    )


class TestReduceTraitRedundancyStepRepresentativeMetric:
    """Heritability-based selection in the pipeline step."""

    def test_variance_metric_unchanged_and_reads_no_table(self, prev_result, tmp_path):
        """Variance metric unchanged and reads no table."""
        config = _config(tmp_path)  # no heritability table exists anywhere
        result = _run(config, prev_result, tmp_path / "run")

        # Area has the largest raw variance in the cluster.
        assert result.metadata["exp2_trait_names"] == ["Area", "Loner"]
        assert result.metadata["trait_representative_metric"] == "variance"
        assert "exp2_heritability_path" not in result.metadata

        clusters = pd.read_csv(tmp_path / "run" / "exp2_trait_clusters.csv")
        assert list(clusters.columns) == [
            "trait",
            "cluster_id",
            "is_representative",
            "variance",
            "selection_metric",
            "selection_score",
        ]
        assert (clusters["selection_metric"] == "variance").all()
        np.testing.assert_allclose(clusters["selection_score"], clusters["variance"])

    def test_table_found_in_data_subdirectory(self, prev_result, tmp_path):
        """Table found in data subdirectory."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        h2_path = _write_h2(
            tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2, n_genotypes=20
        )
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Len_m", "Loner"]
        assert result.metadata["trait_representative_metric"] == "heritability"
        assert Path(result.metadata["exp2_heritability_path"]) == h2_path

        clusters = pd.read_csv(tmp_path / "run" / "exp2_trait_clusters.csv")
        assert (clusters["selection_metric"] == "heritability").all()
        by_trait = clusters.set_index("trait")
        for trait, h2 in EXP2_H2.items():
            assert by_trait.loc[trait, "selection_score"] == pytest.approx(h2)
        assert by_trait.loc["Len_m", "is_representative"]
        assert not by_trait.loc["Area", "is_representative"]
        assert by_trait["variance"].notna().all()

    def test_table_found_next_to_data_file(self, prev_result, tmp_path):
        """Table found next to data file."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        h2_path = _write_h2(tmp_path / "exp2" / H2_FILE, EXP2_H2)
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Len_m", "Loner"]
        assert Path(result.metadata["exp2_heritability_path"]) == h2_path

    def test_data_subdirectory_preferred_over_same_directory(
        self, prev_result, tmp_path
    ):
        """Data subdirectory preferred over same directory."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        _write_h2(tmp_path / "exp2" / H2_FILE, {**EXP2_H2, "Area": 0.99})
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Len_m", "Loner"]

    def test_explicit_path_takes_precedence(self, prev_result, tmp_path):
        """Explicit path takes precedence."""
        explicit = _write_h2(
            tmp_path / "elsewhere" / "h2.csv", {**EXP2_H2, "Area": 0.99}
        )
        config = _config(
            tmp_path,
            trait_representative_metric="heritability",
            exp2_heritability_path=str(explicit),
        )
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Area", "Loner"]
        assert Path(result.metadata["exp2_heritability_path"]) == explicit

    def test_missing_explicit_path_is_an_error_even_if_default_exists(
        self, prev_result, tmp_path
    ):
        """Missing explicit path is an error even if default exists."""
        config = _config(
            tmp_path,
            trait_representative_metric="heritability",
            exp2_heritability_path=str(tmp_path / "nope.csv"),
        )
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        with pytest.raises(FileNotFoundError, match="nope.csv"):
            _run(config, prev_result, tmp_path / "run")

    def test_missing_table_is_an_error_not_a_fallback(self, prev_result, tmp_path):
        """Missing table is an error not a fallback."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        with pytest.raises(FileNotFoundError) as excinfo:
            _run(config, prev_result, tmp_path / "run")

        message = str(excinfo.value)
        assert "exp2_heritability_path" in message
        assert str(Path("data") / H2_FILE) in message
        assert not (tmp_path / "run" / "exp2_trait_clusters.csv").exists()

    @pytest.mark.parametrize("missing", ["trait", "heritability"])
    def test_table_missing_a_column_is_an_error(self, prev_result, tmp_path, missing):
        """Table missing a column is an error."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        path = _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        pd.read_csv(path).drop(columns=[missing]).to_csv(path, index=False)
        with pytest.raises(ValueError, match=missing):
            _run(config, prev_result, tmp_path / "run")

    def test_table_with_no_matching_traits_is_an_error(self, prev_result, tmp_path):
        """Table with no matching traits is an error."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, {"Other": 0.5, "Else": 0.6})
        with pytest.raises(ValueError, match="does not match"):
            _run(config, prev_result, tmp_path / "run")

    def test_partial_table_warns_and_ranks_missing_last(
        self, prev_result, tmp_path, caplog
    ):
        """Partial table warns and ranks missing last."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        partial = {"Len_mm": 0.10, "Loner": 0.20}  # Len_m and Area have no estimate
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, partial)
        with caplog.at_level(logging.WARNING):
            result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Len_mm", "Loner"]
        warning_text = " ".join(r.getMessage() for r in caplog.records)
        assert "Len_m" in warning_text and "Area" in warning_text

        clusters = pd.read_csv(tmp_path / "run" / "exp2_trait_clusters.csv")
        by_trait = clusters.set_index("trait")
        assert np.isnan(by_trait.loc["Area", "selection_score"])
        assert np.isnan(by_trait.loc["Len_m", "selection_score"])

    def test_nan_heritability_ranks_last(self, prev_result, tmp_path):
        """Nan heritability ranks last."""
        config = _config(tmp_path, trait_representative_metric="heritability")
        scores = {"Len_mm": 0.05, "Len_m": np.nan, "Area": np.nan, "Loner": 0.2}
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, scores)
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp2_trait_names"] == ["Len_mm", "Loner"]

    def test_table_only_needed_for_clustered_experiment(self, prev_result, tmp_path):
        """Table only needed for clustered experiment."""
        # target is exp2; no exp1 table exists.
        config = _config(tmp_path, trait_representative_metric="heritability")
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["exp1_trait_names"] == ["Yield", "Yield_kg"]
        assert "exp1_heritability_path" not in result.metadata

    def test_both_experiments_use_their_own_tables(self, prev_result, tmp_path):
        """Both experiments use their own tables."""
        config = _config(
            tmp_path,
            trait_representative_metric="heritability",
            trait_reduction_target="both",
        )
        _write_h2(tmp_path / "exp2" / "data" / H2_FILE, EXP2_H2)
        _write_h2(tmp_path / "exp1" / "data" / H2_FILE, {"Yield": 0.7, "Yield_kg": 0.3})
        result = _run(config, prev_result, tmp_path / "run")

        # Yield_kg has the larger variance; Yield has the higher heritability.
        assert result.metadata["exp1_trait_names"] == ["Yield"]
        assert result.metadata["exp2_trait_names"] == ["Len_m", "Loner"]
        assert "exp1_heritability_path" in result.metadata

    def test_method_none_reads_no_table(self, prev_result, tmp_path):
        """Method none reads no table."""
        config = _config(
            tmp_path,
            trait_representative_metric="heritability",
            trait_reduction_method="none",
            trait_reduction_target=None,
        )
        result = _run(config, prev_result, tmp_path / "run")

        assert result.metadata["trait_reduction_method"] == "none"
        assert len(result.metadata["exp2_trait_names"]) == 4
