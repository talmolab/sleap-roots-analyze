"""Regression tests for pandas 3 behaviour changes (issue #248).

pandas 3 changes two defaults that this package relied on:

- Copy-on-Write is the only mode, so ``DataFrame.values`` can return a
  read-only view and writing into it raises
  ``ValueError: underlying array is read-only``.
- Text columns get the new ``str`` dtype instead of ``object``, so code that
  checks ``dtype == "object"`` to recognise labels treats them as numbers.

pandas 2.3 has both behind options (``mode.copy_on_write`` and
``future.infer_string``), so these tests switch them on there and run
unchanged on pandas 3, where the options are deprecated or already the default.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from sleap_roots_analyze.cross_experiment_analysis import cluster_correlated_traits
from sleap_roots_analyze.visualization import create_pca_biplot

PANDAS_MAJOR = int(pd.__version__.split(".")[0])


@pytest.fixture
def copy_on_write():
    """Run the test with Copy-on-Write on, whichever pandas is installed."""
    if PANDAS_MAJOR >= 3:
        yield
    else:
        with pd.option_context("mode.copy_on_write", True):
            yield


@pytest.fixture
def string_dtype():
    """Run the test with text columns stored as the ``str`` dtype."""
    if PANDAS_MAJOR >= 3:
        yield
    else:
        with pd.option_context("future.infer_string", True):
            yield


@pytest.fixture
def correlated_frame():
    """Two strongly correlated traits and one unrelated trait."""
    rng = np.random.default_rng(248)
    base = rng.normal(size=30)
    return pd.DataFrame(
        {
            "a": base,
            "b": base + rng.normal(scale=0.01, size=30),
            "c": rng.normal(size=30),
        }
    )


# ============================================================================
# Copy-on-Write: read-only views
# ============================================================================


def test_values_view_is_read_only_under_copy_on_write(copy_on_write):
    """Guard: the fixture really produces the read-only view the bug needs."""
    distance = 1 - pd.DataFrame(np.eye(3)).abs()
    assert not distance.values.flags.writeable


def test_cluster_correlated_traits_under_copy_on_write(copy_on_write, correlated_frame):
    """Clustering must not write into a read-only correlation view (#248)."""
    clusters = cluster_correlated_traits(correlated_frame, threshold=0.8)

    groups = sorted(sorted(members) for members in clusters.values())
    assert groups == [["a", "b"], ["c"]]


def test_cluster_correlated_traits_same_result_with_and_without_copy_on_write(
    correlated_frame,
):
    """Copy-on-Write changes how memory is shared, not the clusters."""
    if PANDAS_MAJOR >= 3:
        pytest.skip("Copy-on-Write cannot be switched off in pandas 3")

    without = cluster_correlated_traits(correlated_frame, threshold=0.8)
    with pd.option_context("mode.copy_on_write", True):
        with_cow = cluster_correlated_traits(correlated_frame, threshold=0.8)

    assert without == with_cow


# ============================================================================
# str dtype: label columns
# ============================================================================


def test_label_column_has_str_dtype(string_dtype, pca_viz_dataframe):
    """Guard: the fixture really produces a ``str`` column, not ``object``."""
    geno = pca_viz_dataframe["geno"].astype(str)
    assert geno.dtype != object
    assert pd.api.types.is_string_dtype(geno)


def test_pca_biplot_colours_str_label_column_by_category(
    string_dtype, pca_viz_results, pca_viz_dataframe
):
    """A ``str`` genotype column is coloured by category, like ``object`` (#248)."""
    df = pca_viz_dataframe.copy()
    df["geno"] = df["geno"].astype(str)

    fig = create_pca_biplot(
        pca_viz_results,
        df,
        pca_viz_results["feature_names"],
        color_by="geno",
    )
    try:
        legend = fig.axes[0].get_legend()
        assert legend is not None
        labels = sorted(text.get_text() for text in legend.get_texts())
        assert labels == sorted(df["geno"].unique())
    finally:
        plt.close(fig)
