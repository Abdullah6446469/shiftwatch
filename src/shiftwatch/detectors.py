"""Multivariate dataset-shift detectors.

All detectors compare a *reference* sample with a *current* sample, both of shape
``(n_samples, n_features)``, and return a :class:`DetectionResult`.

Detectors
---------
* ``psi_detector``: Population Stability Index, an industry heuristic (no p-value).
* ``ks_detector``: per-feature two-sample Kolmogorov-Smirnov with Bonferroni correction.
* ``mmd_detector``: kernel Maximum Mean Discrepancy with a permutation test.
* ``classifier_two_sample_test``: held-out domain-classifier AUC with a
  Mann-Whitney U p-value (valid under H0 because the held-out half is independent
  of the fitted classifier).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of a single detector run."""

    name: str
    statistic: float
    p_value: float | None
    drifted: bool


def _as_2d(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, n_features), got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def _check_pair(reference: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref, cur = _as_2d(reference, "reference"), _as_2d(current, "current")
    if ref.shape[1] != cur.shape[1]:
        raise ValueError(
            f"feature mismatch: reference has {ref.shape[1]}, current has {cur.shape[1]}"
        )
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("need at least 2 samples in both reference and current")
    return ref, cur


# --------------------------------------------------------------------------- PSI
def psi(
    reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4
) -> np.ndarray:
    """Per-feature Population Stability Index using reference-quantile bins."""
    ref, cur = _check_pair(reference, current)
    out = np.empty(ref.shape[1])
    for j in range(ref.shape[1]):
        edges = np.unique(np.quantile(ref[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], edges, [np.inf]])
        p_ref = np.histogram(ref[:, j], edges)[0] / len(ref)
        p_cur = np.histogram(cur[:, j], edges)[0] / len(cur)
        p_ref, p_cur = np.clip(p_ref, eps, None), np.clip(p_cur, eps, None)
        out[j] = np.sum((p_cur - p_ref) * np.log(p_cur / p_ref))
    return out


def psi_detector(
    reference: np.ndarray, current: np.ndarray, threshold: float = 0.2, bins: int = 10
) -> DetectionResult:
    """Flag drift if the maximum per-feature PSI exceeds ``threshold``.

    0.2 is the common rule of thumb. PSI has a positive small-sample bias and no
    calibrated false-positive rate, which the benchmark in this repo quantifies.
    """
    stat = float(psi(reference, current, bins=bins).max())
    return DetectionResult("psi", stat, None, stat > threshold)


# ---------------------------------------------------------------------------- KS
def ks_detector(reference: np.ndarray, current: np.ndarray, alpha: float = 0.05) -> DetectionResult:
    """Per-feature KS test; Bonferroni-corrected minimum p-value."""
    ref, cur = _check_pair(reference, current)
    pvals = np.array(
        [stats.ks_2samp(ref[:, j], cur[:, j]).pvalue for j in range(ref.shape[1])]
    )
    p = float(min(1.0, pvals.min() * ref.shape[1]))
    stat = float(max(stats.ks_2samp(ref[:, j], cur[:, j]).statistic for j in range(ref.shape[1])))
    return DetectionResult("ks", stat, p, p < alpha)


# --------------------------------------------------------------------------- MMD
def mmd_detector(
    reference: np.ndarray,
    current: np.ndarray,
    alpha: float = 0.05,
    n_perm: int = 200,
    seed: int | None = None,
) -> DetectionResult:
    """Unbiased MMD^2 with an RBF kernel (median heuristic) and a permutation p-value."""
    ref, cur = _check_pair(reference, current)
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd == 0] = 1.0
    z = np.vstack([(ref - mu) / sd, (cur - mu) / sd])
    n, m = len(ref), len(cur)

    sq = euclidean_distances(z, squared=True)
    off_diag = sq[~np.eye(len(z), dtype=bool)]
    med = float(np.median(off_diag))
    gamma = 1.0 / (2.0 * med) if med > 0 else 1.0
    k = np.exp(-gamma * sq)
    np.fill_diagonal(k, 0.0)

    def mmd2(v: np.ndarray) -> np.ndarray:
        """v: (P, N) indicator rows marking group A. Returns (P,) unbiased MMD^2."""
        w = 1.0 - v
        kv, kw = v @ k, w @ k
        aa = (kv * v).sum(1) / (n * (n - 1))
        bb = (kw * w).sum(1) / (m * (m - 1))
        ab = (kv * w).sum(1) / (n * m)
        return aa + bb - 2.0 * ab

    base = np.zeros(n + m)
    base[:n] = 1.0
    observed = float(mmd2(base[None, :])[0])

    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(base) for _ in range(n_perm)])
    null = mmd2(perms)
    p = float((1 + np.sum(null >= observed)) / (n_perm + 1))
    return DetectionResult("mmd", observed, p, p < alpha)


# ------------------------------------------------------------ classifier two-sample
def classifier_two_sample_test(
    reference: np.ndarray,
    current: np.ndarray,
    alpha: float = 0.05,
    seed: int | None = None,
) -> DetectionResult:
    """Domain-classifier test on a 50/50 train/held-out split.

    A logistic regression learns to separate reference (0) from current (1). On the
    held-out half, the AUC is tested against 0.5 with a one-sided Mann-Whitney U test.
    Under H0 held-out scores are exchangeable, so the p-value is valid; the price is
    using only half of the data for testing.
    """
    ref, cur = _check_pair(reference, current)
    x = np.vstack([ref, cur])
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.5, stratify=y, random_state=seed
    )
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(x_tr, y_tr)
    scores = clf.decision_function(x_te)
    auc = float(roc_auc_score(y_te, scores))
    mw = stats.mannwhitneyu(scores[y_te == 1], scores[y_te == 0], alternative="greater")
    p = float(mw.pvalue)
    return DetectionResult("classifier", auc, p, p < alpha)


# ----------------------------------------------------------------------- Monitor
Detector = Callable[[np.ndarray, np.ndarray], DetectionResult]


class DriftMonitor:
    """Run several detectors against a stored reference window.

    >>> monitor = DriftMonitor().fit(x_reference)      # doctest: +SKIP
    >>> report = monitor.check(x_batch)                # doctest: +SKIP
    """

    def __init__(self, detectors: dict[str, Detector] | None = None, alpha: float = 0.05):
        self.alpha = alpha
        self.detectors: dict[str, Detector] = detectors or {
            "psi": psi_detector,
            "ks": lambda r, c: ks_detector(r, c, alpha=alpha),
            "mmd": lambda r, c: mmd_detector(r, c, alpha=alpha, seed=0),
            "classifier": lambda r, c: classifier_two_sample_test(r, c, alpha=alpha, seed=0),
        }
        self._reference: np.ndarray | None = None

    def fit(self, reference: np.ndarray) -> DriftMonitor:
        self._reference = _as_2d(reference, "reference")
        return self

    def check(self, current: np.ndarray) -> dict[str, DetectionResult]:
        if self._reference is None:
            raise RuntimeError("call fit(reference) before check()")
        return {name: det(self._reference, current) for name, det in self.detectors.items()}
