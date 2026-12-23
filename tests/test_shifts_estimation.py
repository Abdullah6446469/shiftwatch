import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from shiftwatch import atc_estimate, atc_threshold, average_confidence, shifts
from shiftwatch.benchmark import run_detection_benchmark, run_estimation_benchmark


def test_mean_shift_only_touches_selected_features():
    x = np.zeros((10, 4))
    out = shifts.mean_shift(x, 2.0, np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 3]))
    assert np.allclose(out[:, [0, 2]], 0)
    assert np.allclose(out[:, 1], 4) and np.allclose(out[:, 3], 8)


def test_label_shift_hits_target_prior():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100), np.ones(100)]
    x = np.arange(200, dtype=float)[:, None]
    out = shifts.label_shift(x, y, 0.8, 100, rng)
    assert len(out) == 100 and np.mean(out[:, 0] >= 100) == 0.8


def test_average_confidence_bounds():
    probs = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert np.isclose(average_confidence(probs), 0.7)


def test_atc_accurate_in_distribution():
    x, y = load_digits(return_X_y=True)
    x_tr, x_rest, y_tr, y_rest = train_test_split(x, y, test_size=0.5, random_state=0)
    x_val, x_te, y_val, y_te = train_test_split(x_rest, y_rest, test_size=0.5, random_state=0)
    model = LogisticRegression(max_iter=3000).fit(x_tr, y_tr)
    thr = atc_threshold(model.predict_proba(x_val), y_val)
    est = atc_estimate(model.predict_proba(x_te), thr)
    assert abs(est - model.score(x_te, y_te)) < 0.05


def test_benchmarks_smoke():
    det = run_detection_benchmark(window=40, trials=3, n_perm=20)
    assert set(det["rates"]) == {"mean_shift", "gaussian_noise", "label_shift"}
    est = run_estimation_benchmark(seeds=1, noise_levels=(0.0, 4.0))
    assert set(est["summary"]) == {"logreg", "random_forest"}
