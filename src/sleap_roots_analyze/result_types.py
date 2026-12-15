"""Serializable stdlib dataclass result types for analytical functions.

This module is the shared home for the serializable-result-types epic (#130):
flat ``@dataclass`` views that hold **only JSON-serializable science** — native
Python scalars and lists, never ``numpy`` arrays, ``pandas`` frames, or sklearn
objects. Because every field is JSON-native, ``json.dumps(asdict(result))``
round-trips with no custom serializer, which is what lets these results cross a
JSON boundary (bloom-mcp, a cached artifact, an API) and anchor the
reproducibility CI gate.

**Finite-floats contract.** The JSON boundary is *strict* JSON: floats must be
finite. ``json.dumps`` will happily emit the non-standard ``NaN``/``Infinity``
tokens (which a strict consumer such as bloom-mcp rejects), so each result type
exposes a ``to_json`` method that serializes with ``allow_nan=False`` — a
degenerate science value (e.g. an all-zero-loadings PCA producing a ``NaN``
fractional contribution, a non-finite ``h2``/``bic``) raises a ``ValueError`` at
serialization rather than silently producing invalid JSON. Callers crossing the
boundary should use ``to_json`` (or pass ``allow_nan=False`` themselves).

The first type is :class:`PCAResult` (issue #127, the detailed exemplar);
``HeritabilityResult`` (#128), ``ClusterResult`` (#129), ``UMAPResult``
(#180), and ``BLUPResult`` (#109) follow the same convention here. This
module imports nothing from the analytical modules (``pca.py`` etc.) so
dependencies stay one-way.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

__all__ = [
    "FeatureContribution",
    "PCAResult",
    "TraitHeritability",
    "HeritabilityResult",
    "ClusterResult",
    "KMeansResult",
    "GMMResult",
    "HierarchicalResult",
    "UMAPResult",
    "BLUPResult",
    "TargetPrediction",
    "CrossPlatformPredictionResult",
    "ALGORITHM_KMEANS",
    "ALGORITHM_GMM",
    "ALGORITHM_HIERARCHICAL",
]

# Key the heritability dict reserves for calculation metadata (not a trait).
_HERITABILITY_METADATA_KEY = "__calculation_metadata__"

# Clustering ``algorithm`` discriminator values — the JSON tag a consumer branches
# on to pick KMeansResult vs GMMResult vs HierarchicalResult. Named constants (not
# inline literals) so the producer and any consumer share one spelling.
ALGORITHM_KMEANS = "kmeans"
ALGORITHM_GMM = "gmm"
ALGORITHM_HIERARCHICAL = "hierarchical"


@dataclass(frozen=True)
class FeatureContribution:
    """A single feature's contribution to the retained PCA components.

    Attributes:
        feature: Feature (column) name the contribution belongs to.
        total_contribution: Sum over retained components of
            ``loading**2 * eigenvalue`` for this feature (variance contributed).
        fractional_contribution: ``total_contribution`` normalized to sum to 1
            across all features.
    """

    feature: str
    total_contribution: float
    fractional_contribution: float


@dataclass(frozen=True)
class PCAResult:
    """JSON-serializable view of a PCA run (science only, no sklearn objects).

    Built from the legacy ``perform_pca_analysis`` dict via
    :meth:`from_pca_dict`. Component-indexed fields cover only the retained
    components; the fitted ``PCA``/``StandardScaler`` objects are intentionally
    excluded (still available via the legacy dict for in-process callers), as are
    the secondary per-feature variance breakdowns
    (``explained_variance_ratio_per_feature``, ``feature_variances``) — this view
    keeps only the primary component-level science.

    ``frozen=True`` is shallow: the dataclass fields cannot be rebound, but the
    nested ``list`` fields (``loadings``, ``scores``, ``feature_contributions``)
    are still mutable in place. Treat the result as read-only. Float fields must be
    finite to satisfy the JSON boundary — use :meth:`to_json` to enforce it.

    Attributes:
        n_components: Number of retained principal components.
        feature_names: Feature (column) names in their original order; row order
            of ``loadings``.
        explained_variance_ratio: Per-component fraction of total variance
            explained, length ``n_components``.
        eigenvalues: Per-component eigenvalues, length ``n_components``.
        cumulative_variance_ratio: Per-component cumulative sum of
            ``explained_variance_ratio``, length ``n_components``.
        loadings: ``(n_features, n_components)`` nested list of component
            loadings.
        scores: ``(n_samples, n_components)`` nested list of transformed sample
            coordinates.
        standardized: Whether the data was standardized (a ``StandardScaler``
            was fitted) before PCA.
        random_state: Random state used for the run, stamped for reproducibility
            provenance; ``None`` if not supplied to the adapter.
        explained_variance_threshold: Cumulative-variance threshold used for
            component selection, stamped for provenance; ``None`` if not
            supplied to the adapter.
        feature_contributions: Per-feature contributions, ordered by
            ``total_contribution`` descending.
    """

    n_components: int
    feature_names: list[str]
    explained_variance_ratio: list[float]
    eigenvalues: list[float]
    cumulative_variance_ratio: list[float]
    loadings: list[list[float]]
    scores: list[list[float]]
    standardized: bool
    random_state: Optional[int] = None
    explained_variance_threshold: Optional[float] = None
    feature_contributions: list[FeatureContribution] = field(default_factory=list)

    @property
    def cumulative_variance(self) -> float:
        """Total fraction of variance explained by the retained components."""
        return float(sum(self.explained_variance_ratio))

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value (``NaN``/``Infinity``
        from a degenerate run) raises a ``ValueError`` here rather than emitting the
        non-standard tokens that a strict JSON consumer (e.g. bloom-mcp) rejects.
        Extra keyword arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_pca_dict(
        cls,
        d: dict,
        *,
        random_state: Optional[int] = None,
        explained_variance_threshold: Optional[float] = None,
    ) -> "PCAResult":
        """Build a :class:`PCAResult` from a ``perform_pca_analysis`` dict.

        Assumes the canonical key set returned by ``perform_pca_analysis``
        (``n_components_selected``, ``feature_names``, ``loadings``,
        ``eigenvalues``, ``explained_variance_ratio``,
        ``cumulative_variance_ratio``, ``transformed_data``, ``scaler``,
        ``feature_contributions``). Does not mutate ``d``.

        Provenance caveat: ``random_state`` and ``explained_variance_threshold``
        are *stamped as supplied* — the source dict does not carry them, so they
        are recorded on trust, not cross-checked. Pass the **same** values that
        produced ``d`` (e.g. the ``random_state`` handed to ``perform_pca_analysis``);
        a mismatched seed creates a false-but-authoritative reproducibility record.

        Args:
            d: The dict returned by ``perform_pca_analysis``.
            random_state: Random state to stamp into the result for provenance.
                Must match the seed used to produce ``d`` (see caveat above).
            explained_variance_threshold: Threshold to stamp into the result for
                provenance. Must match the threshold used to produce ``d``.

        Returns:
            A frozen :class:`PCAResult` holding only JSON-serializable science.
        """
        n = int(d["n_components_selected"])

        fc_df = d.get("feature_contributions")
        feature_contributions: list[FeatureContribution] = []
        if fc_df is not None:
            for idx, row in fc_df.iterrows():
                feature_contributions.append(
                    FeatureContribution(
                        feature=str(idx),
                        total_contribution=float(row["total_contribution"]),
                        fractional_contribution=float(row["fractional_contribution"]),
                    )
                )

        return cls(
            n_components=n,
            feature_names=[str(name) for name in d["feature_names"]],
            explained_variance_ratio=np.asarray(d["explained_variance_ratio"])[
                :n
            ].tolist(),
            eigenvalues=np.asarray(d["eigenvalues"])[:n].tolist(),
            cumulative_variance_ratio=np.asarray(d["cumulative_variance_ratio"])[
                :n
            ].tolist(),
            loadings=np.asarray(d["loadings"])[:, :n].tolist(),
            scores=np.asarray(d["transformed_data"])[:, :n].tolist(),
            standardized=d.get("scaler") is not None,
            random_state=random_state,
            explained_variance_threshold=explained_variance_threshold,
            feature_contributions=feature_contributions,
        )


@dataclass(frozen=True)
class TraitHeritability:
    """A single trait's heritability estimate.

    The source ``calculate_heritability_estimates`` computes
    ``H² = var_G / (var_G + var_E / mean_n_reps)`` — a genotype-mean
    (repeatability) heritability, **not** the textbook broad-sense
    ``var_G / (var_G + var_E)``. Because ``var_E`` is divided by the mean number
    of replicates, ``h2`` runs higher than broad-sense H². Within an experiment,
    when ``mean_n_reps`` is the same for every trait, it ranks traits in the same
    order as ``var_G / (var_G + var_E)``; ``mean_n_reps`` is computed per trait
    after dropping that trait's missing values.

    Attributes:
        trait: Trait (column) name.
        h2: Genotype-mean heritability estimate in ``[0, 1]`` (see above — not
            textbook broad-sense).
        passed_threshold: Whether ``h2`` meets the result's threshold.
        var_genetic: Genetic variance component (σ²_G).
        var_residual: Residual/environmental variance component (σ²_E).
        n_genotypes: Number of genotypes used for this trait.
        n_observations: Number of observations used for this trait.
        model_type: Model used for this trait (e.g. ``"mixed_model"``,
            ``"anova_based"``, ``"no_variance"``).
    """

    trait: str
    h2: float
    passed_threshold: bool
    var_genetic: float
    var_residual: float
    n_genotypes: int
    n_observations: int
    model_type: str


@dataclass(frozen=True)
class HeritabilityResult:
    """JSON-serializable view of a heritability run (science only).

    Built from the legacy ``calculate_heritability_estimates`` dict via
    :meth:`from_heritability_dict`. Traits that failed estimation are listed in
    ``failed_traits`` rather than ``per_trait``; no statsmodels model object is
    retained.

    ``frozen=True`` is shallow: the fields cannot be rebound, but the nested
    ``per_trait`` / ``failed_traits`` lists are still mutable in place — treat the
    result as read-only. Float fields must be finite for the JSON boundary; use
    :meth:`to_json` to enforce it.

    Attributes:
        method: Estimation method applied to all traits (e.g.
            ``"mixed_model"``).
        threshold: H² threshold used to classify ``passed_threshold``.
        per_trait: Per-trait heritability estimates that succeeded.
        failed_traits: Names of traits whose estimation errored or produced no
            heritability value.
        error: Run-level error message when the whole calculation short-circuited
            (e.g. missing required columns) and produced no per-trait results;
            ``None`` for a normal run. Distinct from ``failed_traits``, which holds
            individual traits that failed within an otherwise-successful run.
    """

    method: str
    threshold: float
    per_trait: list[TraitHeritability] = field(default_factory=list)
    failed_traits: list[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def mean_h2(self) -> float:
        """Mean H² over successful traits (``0.0`` when there are none)."""
        if not self.per_trait:
            return 0.0
        return float(sum(t.h2 for t in self.per_trait) / len(self.per_trait))

    @property
    def n_above_threshold(self) -> int:
        """Number of successful traits whose H² meets the threshold."""
        return sum(1 for t in self.per_trait if t.passed_threshold)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value (e.g. a degenerate
        ``h2``) raises a ``ValueError`` here rather than emitting the non-standard
        ``NaN``/``Infinity`` tokens a strict consumer (bloom-mcp) rejects. Extra
        keyword arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_heritability_dict(cls, d: dict, threshold: float) -> "HeritabilityResult":
        """Build a :class:`HeritabilityResult` from a heritability dict.

        Accepts the ``calculate_heritability_estimates`` return dict (the
        ``remove_low_h2=False`` form, or the first element of the
        ``remove_low_h2=True`` tuple). Does not mutate ``d``.

        A run-level short-circuit — ``{"error": "..."}`` with no per-trait entries,
        returned when the calculation aborts before processing any trait (e.g.
        missing required columns) — is surfaced on ``error``, not mistaken for a
        trait named ``"error"``. The string value distinguishes it from a per-trait
        failure (whose value is always a dict).

        Provenance caveat: ``threshold`` is applied *as supplied* — the source dict
        does not carry it, so it is recorded on trust, not cross-checked. Pass the
        threshold you intend the ``passed_threshold`` classification to reflect.

        Args:
            d: Trait-keyed heritability dict, optionally including the
                ``__calculation_metadata__`` entry.
            threshold: H² threshold used to set each trait's
                ``passed_threshold`` (see provenance caveat above).

        Returns:
            A frozen :class:`HeritabilityResult` holding only serializable
            science.
        """
        metadata = d.get(_HERITABILITY_METADATA_KEY) or {}
        method = str(metadata.get("method_used_for_all_traits", "unknown"))
        threshold = float(threshold)

        # Run-level short-circuit: a lone {"error": "<str>"} (no metadata, no
        # per-trait entries). The string value distinguishes it from a per-trait
        # failure (always a dict), so a trait legitimately named "error" is unaffected.
        run_error = d.get("error")
        if isinstance(run_error, str):
            return cls(method=method, threshold=threshold, error=run_error)

        per_trait: list[TraitHeritability] = []
        failed_traits: list[str] = []
        for trait, entry in d.items():
            if trait == _HERITABILITY_METADATA_KEY:
                continue
            if not isinstance(entry, dict) or "heritability" not in entry:
                failed_traits.append(str(trait))
                continue
            h2 = float(entry["heritability"])
            per_trait.append(
                TraitHeritability(
                    trait=str(trait),
                    h2=h2,
                    passed_threshold=h2 >= threshold,
                    var_genetic=float(entry.get("var_genetic", 0.0)),
                    var_residual=float(entry.get("var_residual", 0.0)),
                    n_genotypes=int(entry.get("n_genotypes", 0)),
                    n_observations=int(entry.get("n_observations", 0)),
                    model_type=str(entry.get("model_type", "unknown")),
                )
            )

        return cls(
            method=method,
            threshold=threshold,
            per_trait=per_trait,
            failed_traits=failed_traits,
        )


@dataclass(frozen=True)
class ClusterResult:
    """JSON-serializable base view of a clustering run (science only).

    KMeans, GMM, and hierarchical clustering return substantially different
    results, so the algorithm-specific science lives on the :class:`KMeansResult`
    / :class:`GMMResult` / :class:`HierarchicalResult` subclasses; this base holds
    only the fields common to all three. The ``algorithm`` field discriminates the
    concrete type for a JSON consumer (compare against :data:`ALGORITHM_KMEANS` /
    :data:`ALGORITHM_GMM` / :data:`ALGORITHM_HIERARCHICAL`). Build via
    :meth:`from_kmeans_dict` / :meth:`from_gmm_dict` / :meth:`from_hierarchical_dict`.

    ``frozen=True`` is shallow: the fields cannot be rebound, but the nested list
    fields (``cluster_labels``, ``cluster_centers``, ...) are still mutable in
    place — treat the result as read-only. Float fields must be finite for the JSON
    boundary; use :meth:`to_json` to enforce it.

    Attributes:
        algorithm: Clustering algorithm, :data:`ALGORITHM_KMEANS` (``"kmeans"``),
            :data:`ALGORITHM_GMM` (``"gmm"``), or :data:`ALGORITHM_HIERARCHICAL`
            (``"hierarchical"``).
        n_clusters: Number of clusters (KMeans ``n_clusters`` / GMM
            ``n_components``).
        cluster_labels: Hard cluster assignment per sample.
        cluster_sizes: Number of samples assigned to each cluster.
        silhouette_score: Silhouette quality metric in ``[-1, 1]``.
        davies_bouldin_score: Davies-Bouldin quality metric (lower is better).
        calinski_harabasz_score: Calinski-Harabasz quality metric (higher is
            better).
        feature_names: Feature (column) names used for clustering.
        random_state: Random seed stamped for reproducibility, or ``None`` when the
            algorithm is deterministic / no seed was supplied (e.g. hierarchical).
    """

    algorithm: str
    n_clusters: int
    cluster_labels: list[int]
    cluster_sizes: list[int]
    silhouette_score: float
    davies_bouldin_score: float
    calinski_harabasz_score: float
    feature_names: list[str]
    random_state: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value (e.g. a degenerate GMM
        ``bic``/``aic``) raises a ``ValueError`` here rather than emitting the
        non-standard ``NaN``/``Infinity`` tokens a strict consumer (bloom-mcp)
        rejects. Extra keyword arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_kmeans_dict(cls, d: dict, *, random_state: int) -> "KMeansResult":
        """Build a :class:`KMeansResult` from a ``perform_kmeans_clustering`` dict.

        Provenance caveat: ``random_state`` is stamped *as supplied* — the dict does
        not carry it, so it is recorded on trust, not cross-checked. Pass the same
        seed handed to ``perform_kmeans_clustering``; a mismatch creates a
        false-but-authoritative reproducibility record. Does not mutate ``d``.

        Args:
            d: The dict returned by ``perform_kmeans_clustering``.
            random_state: Seed to stamp into the result for reproducibility (must
                match the seed used to produce ``d``).

        Returns:
            A frozen :class:`KMeansResult` holding only serializable science.
        """
        return KMeansResult(
            algorithm=ALGORITHM_KMEANS,
            n_clusters=int(d["n_clusters"]),
            cluster_labels=[int(x) for x in np.asarray(d["cluster_labels"])],
            cluster_sizes=[int(x) for x in d["cluster_sizes"]],
            silhouette_score=float(d["silhouette_score"]),
            davies_bouldin_score=float(d["davies_bouldin_score"]),
            calinski_harabasz_score=float(d["calinski_harabasz_score"]),
            feature_names=[str(name) for name in d["feature_names"]],
            random_state=int(random_state),
            cluster_centers=np.asarray(d["cluster_centers"]).tolist(),
            inertia=float(d["inertia"]),
        )

    @classmethod
    def from_gmm_dict(cls, d: dict, *, random_state: int) -> "GMMResult":
        """Build a :class:`GMMResult` from a ``perform_gmm_clustering`` dict.

        Maps ``n_components`` to ``n_clusters`` and the GMM ``means`` to
        ``cluster_centers``, and retains the per-component ``covariances`` (the
        fitted cluster shapes). Stamps ``random_state``.

        Provenance caveat: ``random_state`` is stamped *as supplied* — the dict does
        not carry it, so it is recorded on trust, not cross-checked. Pass the same
        seed handed to ``perform_gmm_clustering``. Does not mutate ``d``.

        Intentionally omitted (not part of the selected-model science this view
        captures): per-sample ``probabilities`` and ``log_likelihoods`` (scale with
        the sample count), and the per-``k`` ``bic_scores``/``aic_scores`` selection
        sweep (the selected model's ``bic``/``aic`` are kept).

        Args:
            d: The dict returned by ``perform_gmm_clustering``.
            random_state: Seed to stamp into the result for reproducibility (must
                match the seed used to produce ``d``).

        Returns:
            A frozen :class:`GMMResult` holding only serializable science.
        """
        return GMMResult(
            algorithm=ALGORITHM_GMM,
            n_clusters=int(d["n_components"]),
            cluster_labels=[int(x) for x in np.asarray(d["cluster_labels"])],
            cluster_sizes=[int(x) for x in d["cluster_sizes"]],
            silhouette_score=float(d["silhouette_score"]),
            davies_bouldin_score=float(d["davies_bouldin_score"]),
            calinski_harabasz_score=float(d["calinski_harabasz_score"]),
            feature_names=[str(name) for name in d["feature_names"]],
            random_state=int(random_state),
            cluster_centers=np.asarray(d["means"]).tolist(),
            covariances=np.asarray(d["covariances"]).tolist(),
            weights=[float(w) for w in np.asarray(d["weights"])],
            bic=float(d["bic"]),
            aic=float(d["aic"]),
            converged=bool(d["converged"]),
            n_iter=int(d["n_iter"]),
            covariance_type=str(d["covariance_type"]),
        )

    @classmethod
    def from_hierarchical_dict(cls, d: dict) -> "HierarchicalResult":
        """Build a :class:`HierarchicalResult` from a ``hierarchical_cluster_labels`` dict.

        Unlike :meth:`from_kmeans_dict` / :meth:`from_gmm_dict`, this adapter takes no
        ``random_state`` argument: hierarchical (agglomerative) clustering is
        deterministic — there is no seed — so ``random_state`` is stamped as ``None``
        (matching :class:`PCAResult`). Maps the labeled dict into the typed view and
        carries the hierarchical provenance (``linkage_method``, ``distance_metric``,
        ``cophenetic_correlation``, ``cut_height``). Does not mutate ``d``.

        Args:
            d: The dict returned by ``hierarchical_cluster_labels``.

        Returns:
            A frozen :class:`HierarchicalResult` holding only serializable science.
        """
        return HierarchicalResult(
            algorithm=ALGORITHM_HIERARCHICAL,
            n_clusters=int(d["n_clusters"]),
            cluster_labels=[int(x) for x in np.asarray(d["cluster_labels"])],
            cluster_sizes=[int(x) for x in d["cluster_sizes"]],
            silhouette_score=float(d["silhouette_score"]),
            davies_bouldin_score=float(d["davies_bouldin_score"]),
            calinski_harabasz_score=float(d["calinski_harabasz_score"]),
            feature_names=[str(name) for name in d["feature_names"]],
            random_state=None,
            linkage_method=str(d["linkage_method"]),
            distance_metric=str(d["distance_metric"]),
            cophenetic_correlation=float(d["cophenetic_correlation"]),
            cut_height=float(d["cut_height"]),
        )


@dataclass(frozen=True)
class KMeansResult(ClusterResult):
    """JSON-serializable view of a K-Means run.

    Attributes:
        algorithm: Always :data:`ALGORITHM_KMEANS` (``"kmeans"``) for this type.
        n_clusters: Number of clusters.
        cluster_labels: Hard cluster assignment per sample.
        cluster_sizes: Number of samples assigned to each cluster.
        silhouette_score: Silhouette quality metric in ``[-1, 1]``.
        davies_bouldin_score: Davies-Bouldin quality metric (lower is better).
        calinski_harabasz_score: Calinski-Harabasz quality metric (higher is
            better).
        feature_names: Feature (column) names used for clustering.
        random_state: Random seed stamped for reproducibility. Never ``None`` — KMeans
            always has a real seed via its producer.
        cluster_centers: ``(n_clusters, n_features)`` nested list of centroids.
        inertia: Within-cluster sum of squares.
    """

    cluster_centers: list[list[float]] = field(default_factory=list)
    inertia: float = 0.0

    def __post_init__(self) -> None:
        """Reject ``random_state=None``: KMeans is seeded, unlike hierarchical."""
        if self.random_state is None:
            raise TypeError(
                "KMeansResult.random_state must not be None — KMeans always has a "
                "real seed via perform_kmeans_clustering; only HierarchicalResult "
                "(deterministic, no seed) may omit it."
            )


@dataclass(frozen=True)
class GMMResult(ClusterResult):
    """JSON-serializable view of a Gaussian Mixture Model run.

    Attributes:
        algorithm: Always :data:`ALGORITHM_GMM` (``"gmm"``) for this type.
        n_clusters: Number of mixture components.
        cluster_labels: Hard cluster assignment (argmax of probabilities) per
            sample.
        cluster_sizes: Number of samples assigned to each component.
        silhouette_score: Silhouette quality metric in ``[-1, 1]``.
        davies_bouldin_score: Davies-Bouldin quality metric (lower is better).
        calinski_harabasz_score: Calinski-Harabasz quality metric (higher is
            better).
        feature_names: Feature (column) names used for clustering.
        random_state: Random seed stamped for reproducibility. Never ``None`` — GMM
            always has a real seed via its producer.
        cluster_centers: ``(n_clusters, n_features)`` nested list of component
            means.
        covariances: Per-component covariances (the fitted cluster shapes), as a
            nested list. Shape depends on ``covariance_type``: ``"full"`` →
            ``(n_clusters, n_features, n_features)``, ``"tied"`` →
            ``(n_features, n_features)``, ``"diag"`` → ``(n_clusters, n_features)``,
            ``"spherical"`` → ``(n_clusters,)``.
        weights: Mixture weight per component.
        bic: Bayesian Information Criterion of the selected model.
        aic: Akaike Information Criterion of the selected model.
        converged: Whether the EM algorithm converged.
        n_iter: Number of EM iterations performed.
        covariance_type: Covariance parameterization used (e.g. ``"full"``).

    Note:
        Per-sample ``probabilities``/``log_likelihoods`` and the per-``k``
        ``bic_scores``/``aic_scores`` model-selection sweep from the source dict are
        intentionally omitted — see :meth:`from_gmm_dict`.
    """

    cluster_centers: list[list[float]] = field(default_factory=list)
    covariances: list = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    bic: float = 0.0
    aic: float = 0.0
    converged: bool = False
    n_iter: int = 0
    covariance_type: str = "full"

    def __post_init__(self) -> None:
        """Reject ``random_state=None``: GMM is seeded, unlike hierarchical."""
        if self.random_state is None:
            raise TypeError(
                "GMMResult.random_state must not be None — GMM always has a real "
                "seed via perform_gmm_clustering; only HierarchicalResult "
                "(deterministic, no seed) may omit it."
            )


@dataclass(frozen=True)
class HierarchicalResult(ClusterResult):
    """JSON-serializable view of a hierarchical (agglomerative) clustering run.

    Agglomerative clustering has no centroids (so no ``cluster_centers``) and takes no
    seed (so ``random_state`` is always ``None``) — there is no RNG in the composed
    call path, so identical input yields identical labels **within one process**.
    scipy's ``linkage``/``fcluster`` tie-breaking is BLAS/platform-sensitive, so this is
    not a promise of byte-for-byte reproducibility across machines. Build via
    :meth:`ClusterResult.from_hierarchical_dict`.

    Attributes:
        algorithm: Always :data:`ALGORITHM_HIERARCHICAL` (``"hierarchical"``) for
            this type.
        n_clusters: Number of clusters the dendrogram was cut into.
        cluster_labels: Hard cluster assignment per sample.
        cluster_sizes: Number of samples assigned to each cluster.
        silhouette_score: Silhouette quality metric in ``[-1, 1]`` (``0.0`` for a
            single cluster, where it is undefined).
        davies_bouldin_score: Davies-Bouldin quality metric (lower is better).
        calinski_harabasz_score: Calinski-Harabasz quality metric (higher is
            better).
        feature_names: Feature (column) names used for clustering.
        random_state: Always ``None`` — hierarchical clustering is deterministic and
            takes no seed.
        linkage_method: Linkage method used to build the hierarchy (e.g. ``"ward"``).
        distance_metric: Distance metric used (e.g. ``"euclidean"``).
        cophenetic_correlation: How faithfully the dendrogram preserves pairwise
            distances, in ``[0, 1]`` (higher is better).
        cut_height: Dendrogram height at which the tree was cut to yield the clusters.
    """

    linkage_method: str = "ward"
    distance_metric: str = "euclidean"
    cophenetic_correlation: float = 0.0
    cut_height: float = 0.0


@dataclass(frozen=True)
class UMAPResult:
    """JSON-serializable view of a UMAP run (science only, no fitted objects).

    Built from the ``perform_umap_analysis`` dict via :meth:`from_umap_dict`. Holds
    only the serializable embedding and its provenance; the fitted ``umap.UMAP``
    ``reducer`` and ``StandardScaler`` ``scaler`` are intentionally excluded (still
    available via the legacy dict for in-process callers), mirroring how
    :class:`PCAResult` omits the fitted ``PCA``/``StandardScaler``.

    ``frozen=True`` is shallow: the dataclass fields cannot be rebound, but the nested
    ``embedding`` / ``feature_names`` lists are still mutable in place. Treat the result
    as read-only. Float fields must be finite to satisfy the JSON boundary — use
    :meth:`to_json` to enforce it.

    ``n_samples`` and ``n_components`` are stored fields (materialized into the
    serialized payload), not derived properties, even though both are recoverable from
    ``embedding``'s shape: a JSON consumer reads the result after it has crossed the
    boundary as a plain dict, where a ``@property`` would be unavailable.

    Attributes:
        embedding: ``(n_samples, n_components)`` nested list of UMAP coordinates — the
            serializable payload (mirroring how :class:`PCAResult` stores ``scores``
            rather than the fitted reducer).
        n_neighbors: Size of the local neighborhood used — the effective value the run
            applied (UMAP clamps it to ``n_samples - 1`` when the request is larger).
        min_dist: Minimum distance between embedded points used for the run.
        n_components: Number of embedding dimensions (the embedding width).
        feature_names: Feature (column) names used for the embedding, in input order.
        n_samples: Number of embedded samples (the embedding row count).
        standardized: Whether the features were standardized (a ``StandardScaler`` was
            fitted) before UMAP.
        random_state: Random seed used for the run, stamped for reproducibility
            provenance; ``None`` if no seed was supplied to the adapter or carried by the
            source dict. UMAP is stochastic, so the seed governs the embedding — a
            ``None`` value here means this result is **not** reproducible; it does not
            mean "no randomness was involved."
    """

    embedding: list[list[float]]
    n_neighbors: int
    min_dist: float
    n_components: int
    feature_names: list[str]
    n_samples: int
    standardized: bool
    random_state: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite embedding value
        (``NaN``/``Infinity`` from a degenerate run) raises a ``ValueError`` here rather
        than emitting the non-standard tokens a strict JSON consumer (e.g. bloom-mcp)
        rejects. Extra keyword arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_umap_dict(
        cls, d: dict, *, random_state: Optional[int] = None
    ) -> "UMAPResult":
        """Build a :class:`UMAPResult` from a ``perform_umap_analysis`` dict.

        Reads ``embedding``, ``n_neighbors``, ``min_dist``, and ``feature_names`` from
        ``d``; derives ``n_components`` from the embedding width and ``n_samples`` from
        its row count; and sets ``standardized`` from ``d.get("scaler") is not None``.
        Does not mutate ``d``.

        The seed is resolved from the explicit ``random_state`` argument when supplied,
        otherwise from ``d.get("random_state")`` (which ``perform_umap_analysis``
        echoes). Because UMAP's seed is load-bearing — it governs the stochastic
        embedding — falling back to the echoed seed records the value the run actually
        used rather than one stamped on trust.

        Args:
            d: The dict returned by ``perform_umap_analysis``.
            random_state: Seed to stamp into the result for reproducibility provenance;
                overrides the dict's echoed seed. When ``None`` (the default), the seed
                is taken from ``d.get("random_state")``.

        Returns:
            A frozen :class:`UMAPResult` holding only JSON-serializable science.
        """
        embedding = np.asarray(d["embedding"], dtype=float)
        seed = random_state if random_state is not None else d.get("random_state")
        return cls(
            embedding=embedding.tolist(),
            n_neighbors=int(d["n_neighbors"]),
            min_dist=float(d["min_dist"]),
            n_components=int(embedding.shape[1]),
            feature_names=[str(name) for name in d["feature_names"]],
            n_samples=int(embedding.shape[0]),
            standardized=d.get("scaler") is not None,
            random_state=None if seed is None else int(seed),
        )


@dataclass(frozen=True)
class BLUPResult:
    """JSON-serializable view of a BLUP-adjusted-means run (science only).

    Built from an ``extract_blup_table()`` DataFrame via
    :meth:`from_blup_table`. Holds the genotype x trait adjusted-means matrix
    for traits whose mixed model succeeded, plus the names of traits that
    failed (mirroring :class:`HeritabilityResult`'s ``per_trait``/
    ``failed_traits`` split, one level up: genotype x trait matrix instead of
    a per-trait scalar).

    A trait column must be *entirely* finite to be included in
    ``adjusted_means``/``trait_names`` — a genuine ``NaN`` column (the
    model failed, used the ANOVA-based/no-variance path, or was skipped) and
    a column with even a single cell-level ``NaN`` (a genotype covered by one
    succeeded trait's model but not another's) are both classified as
    failed, listed in ``failed_traits`` by name only. This keeps
    ``adjusted_means`` always finite, satisfying :meth:`to_json`'s
    ``allow_nan=False`` contract even though the source
    ``extract_blup_table()`` DataFrame carries real ``NaN``s.

    ``frozen=True`` is shallow: the dataclass fields cannot be rebound, but the
    nested ``list``/``dict`` fields are still mutable in place. Treat the
    result as read-only. Float fields must be finite to satisfy the JSON
    boundary — use :meth:`to_json` to enforce it.

    Attributes:
        genotype_names: Genotype labels, in the source DataFrame's row order.
        trait_names: Names of traits whose model succeeded (excludes failed
            traits), in the source DataFrame's column order.
        adjusted_means: ``(n_genotypes, n_traits)`` nested list of BLUP-adjusted
            means (``intercept + blup[genotype]``), aligned to
            ``genotype_names`` x ``trait_names``. Always finite.
        failed_traits: Names of traits excluded from ``trait_names`` — no
            model fit, or at least one cell-level gap. Names only, no values.
        intercepts: Fixed-effect intercept per succeeded trait in
            ``trait_names``; empty if not supplied to the adapter. When the
            source ``calculate_heritability_estimates`` call used a
            non-empty ``fixed_effects`` (#114), a value here is the
            empirical, sample frequency-weighted intercept described in
            that function's docstring — a sample-composition-dependent
            quantity that can differ trait-to-trait, not a population-typical
            or EMM/lsmeans-style equally-weighted value. ``BLUPResult`` and
            its adapter are unaware of ``fixed_effects`` and store whatever
            ``intercept`` float each trait's source dict carries, unchanged.
    """

    genotype_names: list[str]
    trait_names: list[str]
    adjusted_means: list[list[float]]
    failed_traits: list[str] = field(default_factory=list)
    intercepts: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value (``NaN``/
        ``Infinity`` from a degenerate run) raises a ``ValueError`` here rather
        than emitting the non-standard tokens a strict JSON consumer (e.g.
        bloom-mcp) rejects. Extra keyword arguments are forwarded to
        :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_blup_table(
        cls, df: pd.DataFrame, *, intercepts: Optional[dict[str, float]] = None
    ) -> "BLUPResult":
        """Build a :class:`BLUPResult` from an ``extract_blup_table()`` DataFrame.

        Partitions ``df.columns`` into succeeded (entirely finite, non-empty)
        and failed (any non-finite value, or zero rows) columns. A zero-row
        column is explicitly treated as failed — ``pd.Series([],
        dtype=float).notna().all()`` is vacuously ``True`` in pandas, so
        relying on ``.notna().all()`` alone would misclassify an
        all-traits-failed input (zero genotype universe) as all-succeeded.
        Does not mutate ``df``.

        Args:
            df: The DataFrame returned by ``extract_blup_table()`` — rows are
                genotypes, columns are traits, failed traits are ``NaN``
                columns.
            intercepts: Fixed-effect intercept per trait, keyed by trait name
                (typically each succeeded trait's ``heritability_results[trait]
                ["intercept"]``). Entries for traits not in the resulting
                ``trait_names`` are dropped; defaults to ``{}`` if omitted.

        Returns:
            A frozen :class:`BLUPResult` holding only JSON-serializable
            science.
        """
        genotype_names = [str(g) for g in df.index]

        trait_names: list[str] = []
        failed_traits: list[str] = []
        for column in df.columns:
            is_succeeded = len(df) > 0 and bool(df[column].notna().all())
            if is_succeeded:
                trait_names.append(str(column))
            else:
                failed_traits.append(str(column))

        # df[trait_names] naturally yields one (possibly empty) row per genotype
        # even when trait_names is empty, keeping adjusted_means aligned to
        # genotype_names — do not special-case `if trait_names else []`, which
        # would collapse a non-empty genotype universe to `[]` instead of
        # `[[], [], ...]` when every trait failed via cell-level gaps.
        adjusted_means = df[trait_names].to_numpy(dtype=float).tolist()
        resolved_intercepts = {
            str(trait): float(intercepts[trait])
            for trait in trait_names
            if intercepts is not None and trait in intercepts
        }

        return cls(
            genotype_names=genotype_names,
            trait_names=trait_names,
            adjusted_means=adjusted_means,
            failed_traits=failed_traits,
            intercepts=resolved_intercepts,
        )


@dataclass(frozen=True)
class TargetPrediction:
    """JSON-serializable per-target leave-one-genotype-out (LOGO-CV) prediction.

    One entry per prediction target within a
    :class:`CrossPlatformPredictionResult` run: each cluster-representative
    trait in the target platform, plus one entry with ``target_name="PC1"``
    for the first-principal-component target (Tier 3, #194).

    Attributes:
        target_name: Name of the predicted target -- a representative trait
            name, or ``"PC1"``.
        r2: Aggregate R^2 over the concatenated leave-one-out predictions.
        rmse: Aggregate Root Mean Squared Error over the same predictions.
            Not comparable across ``TargetPrediction`` entries with
            different underlying trait scales (e.g. a representative trait
            vs. ``PC1``, or across platform pairs).
        spearman_rho: Aggregate Spearman rank correlation over the same
            predictions.
        spearman_p: ``spearman_rho``'s p-value. An asymptotic approximation;
            scipy's own documentation states this p-value "is only accurate
            for very large samples (>500 observations)" -- descriptive, not
            hypothesis-test-grade, at this program's n~=19 genotypes.
        genotype_names: Genotype labels, same order as ``y_true``/``y_pred``.
        y_true: Observed target values, one per genotype.
        y_pred: Leave-one-genotype-out predicted values, one per genotype.

    Note:
        A zero-variance (constant) ``y`` is a legal ``logo_cv_predict()`` input
        (it does not raise), but produces a non-finite ``spearman_rho``/
        ``spearman_p`` (``scipy.stats.spearmanr`` returns ``nan`` for constant
        input) -- and, since ``r2_score`` special-cases a constant ``y_true``
        matched exactly by predictions, ``r2`` can read as a "perfect"
        ``1.0`` right next to a ``nan`` rho, which could look like a clean fit
        to a reader who doesn't notice the ``nan``. With
        ``reduction_method="pls_latent"``, a constant ``y`` also emits a
        `UserWarning`/`ConstantInputWarning` **per fold** (one per genotype),
        which would multiply into the tens-of-thousands if a degenerate
        (e.g. permutation-shuffled) ``y`` were ever fed through a future
        tight loop. Wrapping such a result in
        :class:`CrossPlatformPredictionResult` and calling
        :meth:`CrossPlatformPredictionResult.to_json` will then raise
        ``ValueError`` under this module's finite-floats contract
        (``allow_nan=False``) -- both sides individually honor their own
        documented behavior, but the combination is a real gap a caller
        constructing a result from possibly-degenerate LOGO-CV output should
        anticipate (e.g. by checking for non-finite fields before serializing).
    """

    target_name: str
    r2: float
    rmse: float
    spearman_rho: float
    spearman_p: float
    genotype_names: list[str]
    y_true: list[float]
    y_pred: list[float]


@dataclass(frozen=True)
class CrossPlatformPredictionResult:
    """JSON-serializable view of a cross-platform LOGO-CV prediction run.

    Built from one or more ``logo_cv_predict()`` outputs (Tier 3, #194) via
    :meth:`from_logo_cv_results`. Holds one instance per (platform pair,
    reduction method) combination; a nested :class:`TargetPrediction` list
    covers every prediction target (each cluster-representative trait, plus
    ``"PC1"``). A ``comparison_methods`` sweep (an additional reduction
    method reported alongside the primary one) produces a separate
    ``CrossPlatformPredictionResult`` instance, not a third nesting level.

    ``frozen=True`` is shallow: the dataclass fields cannot be rebound, but
    the nested ``predictions`` list is still mutable in place. Treat the
    result as read-only. Float fields must be finite to satisfy the JSON
    boundary -- use :meth:`to_json` to enforce it.

    Attributes:
        source_platform: Name of the platform whose genotype effects are the
            predictor.
        target_platform: Name of the platform whose genotype effects are
            being predicted.
        predictor_source: ``{"blup", "genotype_means"}`` -- provenance
            metadata describing which substrate the predictor matrix came
            from. Stored, not validated: this type and its adapter do not
            branch on this value or check it against anything. The
            corresponding runtime guard (rejecting an unresolvable BLUP
            path) is Tier 3.5's ``PredictionConfig`` scope, not this type's.
        reduction_method: The dimensionality-reduction method used for this
            run (``"pls_latent"``, ``"representatives"``, or ``"pc1"``).
        predictions: One :class:`TargetPrediction` per prediction target.
    """

    source_platform: str
    target_platform: str
    predictor_source: str
    reduction_method: str
    predictions: list[TargetPrediction] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value raises a
        ``ValueError`` here rather than emitting the non-standard tokens a
        strict JSON consumer (e.g. bloom-mcp) rejects. Extra keyword
        arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_logo_cv_results(
        cls,
        *,
        source_platform: str,
        target_platform: str,
        predictor_source: str,
        reduction_method: str,
        logo_cv_results: dict[str, Any],
    ) -> "CrossPlatformPredictionResult":
        """Build a :class:`CrossPlatformPredictionResult` from LOGO-CV outputs.

        Accepts any object exposing ``r2``, ``rmse``, ``spearman_rho``,
        ``spearman_p``, ``genotypes``, ``y_true``, ``y_pred`` attributes
        (duck-typed to ``cross_platform_prediction.LOGOCVResult`` without
        importing it -- this module imports nothing from the analytical
        modules, keeping dependencies one-way). Does not mutate its inputs.

        Args:
            source_platform: Name of the predictor platform.
            target_platform: Name of the predicted platform.
            predictor_source: ``{"blup", "genotype_means"}`` provenance label.
            reduction_method: The reduction method used for this run.
            logo_cv_results: Mapping of target name (a representative trait
                name, or ``"PC1"``) to its LOGO-CV result object.

        Returns:
            A frozen :class:`CrossPlatformPredictionResult` holding only
            JSON-serializable science.
        """
        predictions = [
            TargetPrediction(
                target_name=str(target_name),
                r2=float(result.r2),
                rmse=float(result.rmse),
                spearman_rho=float(result.spearman_rho),
                spearman_p=float(result.spearman_p),
                genotype_names=[str(g) for g in result.genotypes],
                y_true=[float(v) for v in result.y_true],
                y_pred=[float(v) for v in result.y_pred],
            )
            for target_name, result in logo_cv_results.items()
        ]
        return cls(
            source_platform=source_platform,
            target_platform=target_platform,
            predictor_source=predictor_source,
            reduction_method=reduction_method,
            predictions=predictions,
        )


@dataclass(frozen=True)
class PermutationResult:
    """JSON-serializable permutation-null significance test for one prediction target.

    One entry per prediction target within a
    :class:`CrossPlatformPermutationResult` run (Tier 4, #200). Kept
    **separate** from (not nested inside) :class:`TargetPrediction` --
    permutation is an optional, substantially heavier concern than the
    observed-result computation it wraps (design.md Decision 3).

    Attributes:
        target_name: Name of the predicted target -- a representative trait
            name, or ``"PC1"``.
        observed_r2: Aggregate R^2 from one ``logo_cv_predict()`` call on the
            real (unshuffled) ``y``.
        observed_rmse: Aggregate RMSE from the same observed call.
        observed_spearman_rho: Aggregate Spearman rho from the same observed
            call.
        observed_top_quartile_recovery: ``top_quartile_recovery()`` computed
            from the same observed call's predictions.
        null_r2: R^2 for each of ``n_permutations`` shuffled-``y`` calls.
        null_rmse: RMSE for each shuffled-``y`` call.
        null_spearman_rho: Spearman rho for each shuffled-``y`` call.
        null_top_quartile_recovery: ``top_quartile_recovery()`` for each
            shuffled-``y`` call, using that permutation's own shuffled ``y``
            as ground truth (not the original, unshuffled ``y``).
        p_value_r2: One-sided p-value, right-tailed (higher R^2 is better):
            ``(count(null_r2 >= observed_r2) + 1) / (n_permutations + 1)``.
        p_value_rmse: One-sided p-value, **left-tailed** (lower RMSE is
            better -- the opposite convention from R^2/rho):
            ``(count(null_rmse <= observed_rmse) + 1) / (n_permutations + 1)``.
            Do not read a low ``p_value_rmse`` as indicating a bad fit.
        p_value_spearman_rho: One-sided p-value, right-tailed, same formula
            as ``p_value_r2``.
        n_permutations: Number of permutations run (length of every
            ``null_*`` list).
    """

    target_name: str
    observed_r2: float
    observed_rmse: float
    observed_spearman_rho: float
    observed_top_quartile_recovery: float
    null_r2: list[float]
    null_rmse: list[float]
    null_spearman_rho: list[float]
    null_top_quartile_recovery: list[float]
    p_value_r2: float
    p_value_rmse: float
    p_value_spearman_rho: float
    n_permutations: int


@dataclass(frozen=True)
class CrossPlatformPermutationResult:
    """JSON-serializable view of a cross-platform permutation-null test run.

    Mirrors :class:`CrossPlatformPredictionResult`'s shape and
    ``to_dict()``/``to_json()`` convention exactly, but is a new, independent
    dataclass (Tier 4, #200) -- not new fields grafted onto
    :class:`CrossPlatformPredictionResult`/:class:`TargetPrediction` (design.md
    Decision 3). Holds one instance per (platform pair, reduction method)
    combination; a nested :class:`PermutationResult` list covers every
    prediction target.

    Attributes:
        source_platform: Name of the platform whose genotype effects are the
            predictor.
        target_platform: Name of the platform whose genotype effects are
            being predicted.
        reduction_method: The dimensionality-reduction method used for this
            run (``"pls_latent"``, ``"representatives"``, or ``"pc1"``).
        predictions: One :class:`PermutationResult` per prediction target.
    """

    source_platform: str
    target_platform: str
    reduction_method: str
    predictions: list[PermutationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` view via :func:`dataclasses.asdict`."""
        return dataclasses.asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize to a strict-JSON string, enforcing the finite-floats contract.

        Defaults to ``allow_nan=False`` so a non-finite value raises a
        ``ValueError`` here rather than emitting the non-standard tokens a
        strict JSON consumer (e.g. bloom-mcp) rejects. Extra keyword
        arguments are forwarded to :func:`json.dumps`.

        Raises:
            ValueError: If any float field is non-finite (under the default
                ``allow_nan=False``).
        """
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_permutation_test_results(
        cls,
        *,
        source_platform: str,
        target_platform: str,
        reduction_method: str,
        permutation_test_results: dict[str, Any],
    ) -> "CrossPlatformPermutationResult":
        """Build a :class:`CrossPlatformPermutationResult` from permutation_test outputs.

        Accepts any object exposing ``observed_r2``/``observed_rmse``/
        ``observed_spearman_rho``/``observed_top_quartile_recovery``,
        ``null_r2``/``null_rmse``/``null_spearman_rho``/
        ``null_top_quartile_recovery``, ``p_value_r2``/``p_value_rmse``/
        ``p_value_spearman_rho``, and ``n_permutations`` attributes
        (duck-typed to ``cross_platform_prediction.permutation_test()``'s
        return value without importing it -- this module imports nothing
        from the analytical modules, keeping dependencies one-way). Does not
        mutate its inputs.

        Args:
            source_platform: Name of the predictor platform.
            target_platform: Name of the predicted platform.
            reduction_method: The reduction method used for this run.
            permutation_test_results: Mapping of target name (a
                representative trait name, or ``"PC1"``) to its
                ``permutation_test()`` result object.

        Returns:
            A frozen :class:`CrossPlatformPermutationResult` holding only
            JSON-serializable science.
        """
        predictions = [
            PermutationResult(
                target_name=str(target_name),
                observed_r2=float(result.observed_r2),
                observed_rmse=float(result.observed_rmse),
                observed_spearman_rho=float(result.observed_spearman_rho),
                observed_top_quartile_recovery=float(
                    result.observed_top_quartile_recovery
                ),
                null_r2=[float(v) for v in result.null_r2],
                null_rmse=[float(v) for v in result.null_rmse],
                null_spearman_rho=[float(v) for v in result.null_spearman_rho],
                null_top_quartile_recovery=[
                    float(v) for v in result.null_top_quartile_recovery
                ],
                p_value_r2=float(result.p_value_r2),
                p_value_rmse=float(result.p_value_rmse),
                p_value_spearman_rho=float(result.p_value_spearman_rho),
                n_permutations=int(result.n_permutations),
            )
            for target_name, result in permutation_test_results.items()
        ]
        return cls(
            source_platform=source_platform,
            target_platform=target_platform,
            reduction_method=reduction_method,
            predictions=predictions,
        )
