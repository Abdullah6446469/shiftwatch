import numpy as np
import pytest

from shiftwatch import DriftMonitor, classifier_two_sample_test, ks_detector, mmd_detector, psi
from shiftwatch.detectors import psi_detector


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_psi_near_zero_for_identical(rng):
    x = rng.normal(size=(500, 3))
    assert psi(x, x).max() < 1e-9


def test_psi_grows_with_shift(rng):
    x = rng.normal(size=(1000, 2))
    assert psi(x, x + 1.0).min() > psi(x, x + 0.1).max()


@pytest.mark.parametrize("det", [ks_detector, mmd_detector, classifier_two_sample_test])
def test_detects_strong_shift(rng, det):
    ref, cur = rng.normal(size=(200, 5)), rng.normal(size=(200, 5)) + 1.5
    res = det(ref, cur) if det is ks_detector else det(ref, cur, seed=0)
    assert res.drifted and res.p_value < 0.01


@pytest.mark.parametrize("det", [ks_detector, mmd_detector, classifier_two_sample_test])
def test_false_positive_rate_controlled(det):
    rng = np.random.default_rng(1)
    trials, hits = 60, 0
    for t in range(trials):
        ref, cur = rng.normal(size=(80, 4)), rng.normal(size=(80, 4))
        res = det(ref, cur) if det is ks_detector else det(ref, cur, seed=t)
        hits += res.drifted
    assert hits / trials <= 0.15  # nominal 0.05; generous bound for 60 trials


def test_mmd_p_value_valid_range(rng):
    res = mmd_detector(rng.normal(size=(50, 3)), rng.normal(size=(50, 3)), n_perm=50, seed=0)
    assert 0 < res.p_value <= 1


def test_input_validation(rng):
    with pytest.raises(ValueError, match="2-D"):
        ks_detector(rng.normal(size=10), rng.normal(size=10))
    with pytest.raises(ValueError, match="feature mismatch"):
        ks_detector(rng.normal(size=(10, 2)), rng.normal(size=(10, 3)))
    bad = rng.normal(size=(10, 2))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        psi_detector(bad, bad)


def test_monitor_requires_fit_and_reports_all(rng):
    ref = rng.normal(size=(100, 3))
    with pytest.raises(RuntimeError):
        DriftMonitor().check(ref)
    report = DriftMonitor().fit(ref).check(ref + 2.0)
    assert set(report) == {"psi", "ks", "mmd", "classifier"}
    assert all(r.drifted for r in report.values())


def test_psi_null_bias_matches_theory():
    """E[PSI | no shift] ~ (bins-1) * (1/n_ref + 1/n_cur): why fixed thresholds fail at small n."""
    rng = np.random.default_rng(0)
    n = 500
    vals = [psi(rng.normal(size=(n, 1)), rng.normal(size=(n, 1)))[0] for _ in range(200)]
    theory = 9 * 2 / n
    assert abs(np.mean(vals) - theory) / theory < 0.25
