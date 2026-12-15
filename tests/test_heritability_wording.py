"""Heritability is entry-mean (genotype-mean) H², not broad-sense (issue #234).

``calculate_heritability_estimates`` computes
``H² = σ²_G / (σ²_G + σ²_E / n̄)`` with n̄ the mean number of replicates per
genotype. That is entry-mean heritability. Docstrings, generated report text
and figure titles must say so and must not present the value as textbook
broad-sense ``σ²_G / (σ²_G + σ²_E)``. These tests pin the wording only; the
computation is covered elsewhere and is intentionally unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from sleap_roots_analyze import statistics  # noqa: E402
from sleap_roots_analyze.statistics import (
    calculate_heritability_estimates,
)  # noqa: E402
from sleap_roots_analyze.visualization import create_heritability_plot  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent


def _broad_sense_only_negated(text: str) -> bool:
    """True if every "broad-sense"/"broad sense" mention is a negation ("not ...")."""
    for match in re.finditer(r"broad[- ]sense", text, flags=re.IGNORECASE):
        preceding = text[max(0, match.start() - 40) : match.start()].lower()
        if "not" not in preceding:
            return False
    return True


class TestStatisticsDocstrings:
    """statistics.py describes its heritability as entry-mean."""

    def test_module_docstring_says_entry_mean(self):
        """Module docstring names entry-mean H² and only negates broad-sense."""
        doc = statistics.__doc__
        assert "entry-mean" in doc.lower()
        assert _broad_sense_only_negated(doc)

    def test_function_docstring_says_entry_mean(self):
        """Function docstring names entry-mean H² and only negates broad-sense."""
        doc = calculate_heritability_estimates.__doc__
        assert "entry-mean" in doc.lower()
        assert _broad_sense_only_negated(doc)

    def test_function_docstring_states_formula_and_replication_dependence(self):
        """Docstring gives the n̄ formula and the replication caveat."""
        doc = calculate_heritability_estimates.__doc__
        assert "σ²_G / (σ²_G + σ²_E / n̄)" in doc
        assert "mean number of replicates per genotype" in doc
        # The value depends on replication, so it is not comparable across
        # experiments grown with different numbers of replicates.
        assert "not comparable" in doc


class TestMethodsSectionWording:
    """The run report's generated Methods paragraph says entry-mean."""

    def test_methods_section_says_entry_mean(self, tmp_path):
        """Methods text names entry-mean H², not broad-sense."""
        from sleap_roots_analyze.pipeline_runner import PipelineRunner

        manifest_path = tmp_path / "manifest.yaml"
        manifest_path.write_text("run_name: Test\nqc_configs: []")
        runner = PipelineRunner(manifest_path, output_dir=tmp_path / "runs")

        text = "\n".join(runner._format_methods_section())

        assert "Entry-mean heritability" in text
        assert _broad_sense_only_negated(text)


class TestHeritabilityFigureTitles:
    """Heritability bar-plot titles say entry-mean."""

    @staticmethod
    def _results(n_traits: int) -> dict:
        """Minimal heritability results for ``n_traits`` traits."""
        return {f"trait_{i}": {"heritability": 0.5} for i in range(n_traits)}

    def test_single_figure_title(self):
        """Unpaginated figure title."""
        fig = create_heritability_plot(self._results(3), traits_per_page=50)
        try:
            title = fig.axes[0].get_title()
            assert title.startswith("Entry-mean Heritability Estimates")
            assert "broad" not in title.lower()
        finally:
            plt.close(fig)

    def test_paginated_figure_titles(self):
        """Every page title of a paginated figure."""
        figs = create_heritability_plot(self._results(5), traits_per_page=2)
        try:
            assert isinstance(figs, list) and len(figs) == 3
            for fig in figs:
                title = fig.axes[0].get_title()
                assert title.startswith("Entry-mean Heritability Estimates (Page ")
                assert "broad" not in title.lower()
        finally:
            for fig in figs:
                plt.close(fig)


@pytest.mark.parametrize("relpath", ["README.md", "docs/API.md"])
def test_user_docs_do_not_call_it_broad_sense(relpath):
    """User-facing docs don't present the value as broad-sense H²."""
    text = (REPO_ROOT / relpath).read_text(encoding="utf-8")
    assert _broad_sense_only_negated(text), relpath
