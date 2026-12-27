"""Tests for DetectOutliersStep (Step 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import warnings

from sleap_roots_analyze.pipeline import (
    ColumnConfig,
    DataConfig,
    OutlierDetectionConfig,
    QCPipelineConfig,
)
from sleap_roots_analyze.pipeline.core import StepResult
from sleap_roots_analyze.pipeline.steps import DetectOutliersStep


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 30
    data = {
        "Barcode": [f"plant{i}" for i in range(n_samples)],
        "geno": (["A"] * 10 + ["B"] * 10 + ["C"] * 10),
        "rep": [1, 2, 3] * 10,
        "trait1": np.random.randn(n_samples) * 10 + 50,
        "trait2": np.random.randn(n_samples) * 5 + 25,
        "trait3": np.random.randn(n_samples) * 3 + 15,
    }
    return pd.DataFrame(data)


@pytest.fixture
def config_no_methods():
    """Create config with NO outlier detection methods."""
    return QCPipelineConfig(
        pipeline_name="test_qc",
        columns=ColumnConfig(barcode="Barcode", genotype="geno", replicate="rep"),
        data=DataConfig(csv_path="dummy.csv"),
        outlier_detection=OutlierDetectionConfig(
            traditional_methods=[],
            clustering_methods=[],
        ),
    )


@pytest.fixture
def prev_result(sample_data):
    """Create mock previous step result."""
    trait_cols = ["trait1", "trait2", "trait3"]
    return StepResult(
        data=sample_data,
        metadata={
            "valid_trait_names": trait_cols,
            "trait_names": trait_cols,
            "samples": len(sample_data),
        },
        files_generated=[],
    )


class TestDetectOutliersStepBasic:
    """Test basic functionality of DetectOutliersStep."""

    def test_step_initialization(self):
        """Test that step initializes with correct name and description."""
        step = DetectOutliersStep()

        assert step.step_name == "DetectOutliers"
        assert "outlier" in step.description.lower()

    @pytest.mark.parametrize(
        "group,method",
        [
            ("traditional_methods", "pca"),
            ("traditional_methods", "isolation_forest"),
            ("traditional_methods", "mahalanobis"),
            ("clustering_methods", "kmeans"),
            ("clustering_methods", "gmm"),
            ("clustering_methods", "hierarchical"),
        ],
    )
    def test_configured_method_runs(
        self, group, method, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Exercise each detector through the step and check PCA settings (#243)."""
        detection = config_no_methods.outlier_detection
        setattr(detection, group, [method])
        detection.pca.explained_variance = 0.80
        detection.pca.threshold = 1.75
        prev_result.metadata["column_mapping"] = {
            "barcode": "Barcode",
            "genotype": "geno",
            "replicate": "rep",
        }

        result = DetectOutliersStep().execute(
            data=sample_data,
            config=config_no_methods,
            run_dir=tmp_path,
            prev_result=prev_result,
        )

        assert result.metadata["methods_run"] == [method]
        report = result.metadata["outlier_results"][method]
        assert report.get("error") is None
        assert result.metadata["outlier_counts"][method] == len(
            report["outlier_indices"]
        )
        if method == "pca":
            assert report["explained_variance_threshold"] == 0.80
            assert report["outlier_threshold"] == 1.75

    def test_no_methods_configured_warning(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test that warning is raised when no methods are configured."""
        step = DetectOutliersStep()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

            # Check that a warning was raised
            assert len(w) == 1
            assert "No outlier detection methods configured" in str(w[0].message)

        # Should return with empty results
        assert isinstance(result, StepResult)
        assert result.metadata["methods_run"] == []
        assert result.metadata["outlier_results"] == {}
        assert result.metadata["total_methods"] == 0

    def test_data_unchanged_no_methods(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test that data is unchanged when no methods configured."""
        step = DetectOutliersStep()

        original_data = sample_data.copy()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        pd.testing.assert_frame_equal(result.data, original_data)

    def test_no_files_generated(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test that no files are generated (detection-only step)."""
        step = DetectOutliersStep()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        assert len(result.files_generated) == 0


class TestDetectOutliersStepMetadata:
    """Test metadata handling."""

    def test_metadata_structure(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test that metadata has expected structure."""
        step = DetectOutliersStep()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        # Check all expected metadata keys
        assert "samples" in result.metadata
        assert "methods_run" in result.metadata
        assert "outlier_results" in result.metadata
        assert "outlier_counts" in result.metadata
        assert "total_methods" in result.metadata
        assert "trait_names" in result.metadata
        assert "valid_trait_names" in result.metadata

    def test_trait_names_propagation(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test that trait names are propagated."""
        step = DetectOutliersStep()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        assert result.metadata["trait_names"] == ["trait1", "trait2", "trait3"]
        assert result.metadata["valid_trait_names"] == ["trait1", "trait2", "trait3"]

    def test_sample_count(self, sample_data, config_no_methods, prev_result, tmp_path):
        """Test that sample count is recorded."""
        step = DetectOutliersStep()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        assert result.metadata["samples"] == 30


class TestDetectOutliersStepEdgeCases:
    """Test edge cases."""

    def test_empty_methods_lists(
        self, sample_data, config_no_methods, prev_result, tmp_path
    ):
        """Test with empty method lists."""
        step = DetectOutliersStep()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = step.execute(
                data=sample_data,
                config=config_no_methods,
                run_dir=tmp_path,
                prev_result=prev_result,
            )

        assert result.metadata["outlier_counts"] == {}
        assert result.metadata["methods_run"] == []


class TestDetectOutliersStepFeatureNamesGuardrail:
    """Regression guardrail for #183.

    DetectOutliersStep builds numeric_df from the raw DataFrame via
    get_numeric_traits_only(), which excludes barcode/genotype/replicate but
    not a stray constant trait — so the clustering-based outlier detectors'
    own internal filtering (fixed in #183) is what keeps a constant column
    out of feature_names here, not anything DetectOutliersStep does itself.
    This confirms that protection holds at the pipeline-integration layer.
    """

    def test_clustering_methods_exclude_constant_trait_from_feature_names(
        self, tmp_path
    ):
        """A stray constant trait in the raw frame never reaches feature_names."""
        np.random.seed(42)
        n_samples = 30
        data = pd.DataFrame(
            {
                "Barcode": [f"plant{i}" for i in range(n_samples)],
                "geno": (["A"] * 10 + ["B"] * 10 + ["C"] * 10),
                "rep": [1, 2, 3] * 10,
                "trait1": np.random.randn(n_samples) * 10 + 50,
                "trait2": np.random.randn(n_samples) * 5 + 25,
                "trait3": np.random.randn(n_samples) * 3 + 15,
                # Present in the raw frame but already excluded from
                # valid_trait_names upstream (simulating #177's cleanup) --
                # DetectOutliersStep does not itself re-filter to
                # valid_trait_names before building numeric_df.
                "constant_trait": np.full(n_samples, 7.0),
            }
        )
        trait_cols = ["trait1", "trait2", "trait3"]

        config = QCPipelineConfig(
            pipeline_name="test_qc",
            columns=ColumnConfig(barcode="Barcode", genotype="geno", replicate="rep"),
            data=DataConfig(csv_path="dummy.csv"),
            outlier_detection=OutlierDetectionConfig(
                traditional_methods=[],
                clustering_methods=["kmeans", "gmm", "hierarchical"],
            ),
        )
        prev_result = StepResult(
            data=data,
            metadata={
                "valid_trait_names": trait_cols,
                "trait_names": trait_cols,
                "samples": len(data),
                "column_mapping": {
                    "barcode": "Barcode",
                    "genotype": "geno",
                    "replicate": "rep",
                },
            },
            files_generated=[],
        )

        step = DetectOutliersStep()
        result = step.execute(
            data=data, config=config, run_dir=tmp_path, prev_result=prev_result
        )

        for method in ("kmeans", "gmm", "hierarchical"):
            method_result = result.metadata["outlier_results"][method]
            assert method_result.get("error") is None
            assert method_result["feature_names"] == trait_cols


class TestDetectOutliersStepAdditionalExcludeCols:
    """Regression tests for #237.

    `data.additional_exclude_cols` must keep excluded numeric columns (plot,
    entry or germplasm IDs) out of the outlier feature matrix, the same way
    every other trait-selecting step honours it.
    """

    @staticmethod
    def _make_data():
        """Trait table plus a large-range numeric ID column and one outlier."""
        rng = np.random.default_rng(237)
        n_samples = 60
        data = pd.DataFrame(
            {
                "Barcode": [f"plant{i}" for i in range(n_samples)],
                "Genotype": [f"G{i % 20}" for i in range(n_samples)],
                "Replicate": [(i // 20) + 1 for i in range(n_samples)],
                # Numeric ID with a range of millions, not a trait.
                "GermplasmNum": rng.integers(1_000_000, 9_000_000, n_samples),
                "trait1": rng.normal(50, 10, n_samples),
                "trait2": rng.normal(25, 5, n_samples),
                "trait3": rng.normal(15, 3, n_samples),
                "trait4": rng.normal(5, 1, n_samples),
            }
        )
        # One sample that is extreme in trait space.
        data.loc[7, ["trait1", "trait2", "trait3", "trait4"]] = [120, 60, 40, 12]
        return data

    # The planted sample is extreme in trait space, not necessarily in PCA
    # reconstruction error. Check PCA's feature selection separately.
    TRADITIONAL_METHODS = ["pca", "isolation_forest", "mahalanobis"]
    CLUSTERING_METHODS = ["kmeans", "gmm", "hierarchical"]
    ALL_METHODS = TRADITIONAL_METHODS + CLUSTERING_METHODS
    # Isolation Forest does not report the feature names it used.
    METHODS_REPORTING_FEATURES = ["pca", "mahalanobis"] + CLUSTERING_METHODS
    TRAIT_COLS = ["trait1", "trait2", "trait3", "trait4"]

    @classmethod
    def _run(cls, data, additional_exclude_cols):
        config = QCPipelineConfig(
            pipeline_name="test_qc",
            columns=ColumnConfig(
                barcode="Barcode", genotype="Genotype", replicate="Replicate"
            ),
            data=DataConfig(
                csv_path="dummy.csv",
                additional_exclude_cols=additional_exclude_cols,
            ),
            outlier_detection=OutlierDetectionConfig(
                traditional_methods=cls.TRADITIONAL_METHODS,
                clustering_methods=cls.CLUSTERING_METHODS,
            ),
        )
        prev_result = StepResult(
            data=data,
            metadata={
                "valid_trait_names": cls.TRAIT_COLS,
                "trait_names": cls.TRAIT_COLS,
                "samples": len(data),
                "column_mapping": {
                    "barcode": "Barcode",
                    "genotype": "Genotype",
                    "replicate": "Replicate",
                },
            },
            files_generated=[],
        )
        return DetectOutliersStep().execute(
            data=data, config=config, run_dir=None, prev_result=prev_result
        )

    @pytest.mark.parametrize("method", METHODS_REPORTING_FEATURES)
    def test_excluded_numeric_column_not_in_feature_matrix(self, method):
        """A numeric column in additional_exclude_cols is never a feature."""
        result = self._run(self._make_data(), ["GermplasmNum"])

        method_result = result.metadata["outlier_results"][method]
        assert method_result.get("error") is None
        assert method_result["feature_names"] == self.TRAIT_COLS

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_flagged_samples_match_run_with_column_dropped(self, method):
        """Excluding via config equals dropping the column beforehand."""
        data = self._make_data()
        excluded = self._run(data, ["GermplasmNum"])
        dropped = self._run(data.drop(columns=["GermplasmNum"]), None)

        got = excluded.metadata["outlier_results"][method]
        want = dropped.metadata["outlier_results"][method]
        assert got.get("error") is None
        assert list(got["outlier_indices"]) == list(want["outlier_indices"])

    @pytest.mark.parametrize("method", ["isolation_forest", "mahalanobis"])
    def test_planted_outlier_flagged_with_column_excluded(self, method):
        """The comparison above is not between two empty lists."""
        result = self._run(self._make_data(), ["GermplasmNum"])

        indices = list(result.metadata["outlier_results"][method]["outlier_indices"])
        assert 7 in indices

    def test_missing_value_in_excluded_column_keeps_row_evaluated(self):
        """A NaN in an excluded column does not drop the row from detection.

        The detectors drop rows with any NaN in the feature matrix. Before the
        fix an excluded ID column was in that matrix, so a sample with a
        missing ID was never evaluated and could not be flagged.
        """
        data = self._make_data()
        data["GermplasmNum"] = data["GermplasmNum"].astype(float)
        data.loc[7, "GermplasmNum"] = np.nan

        with_nan = self._run(data, ["GermplasmNum"])
        dropped = self._run(data.drop(columns=["GermplasmNum"]), None)

        for method in self.ALL_METHODS:
            got = with_nan.metadata["outlier_results"][method]
            want = dropped.metadata["outlier_results"][method]
            assert list(got["outlier_indices"]) == list(want["outlier_indices"])
        mahalanobis = with_nan.metadata["outlier_results"]["mahalanobis"]
        assert 7 in list(mahalanobis["outlier_indices"])

    @pytest.mark.parametrize("no_exclusions", [None, []])
    def test_no_exclusions_configured_still_runs(self, no_exclusions):
        """None (the default) and an empty list both mean no exclusions."""
        result = self._run(
            self._make_data().drop(columns=["GermplasmNum"]), no_exclusions
        )

        method_result = result.metadata["outlier_results"]["mahalanobis"]
        assert method_result.get("error") is None
        assert method_result["feature_names"] == self.TRAIT_COLS
        assert 7 in list(method_result["outlier_indices"])
