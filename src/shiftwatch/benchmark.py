"""Reproducible Monte-Carlo benchmarks.

* ``run_detection_benchmark``: rejection rate of each detector vs. shift magnitude.
  Magnitude 0 is the empirical false-positive rate (nominal alpha = 0.05).
* ``run_estimation_benchmark``: label-free accuracy estimation under Gaussian pixel
  noise on ``sklearn.datasets.load_digits``.

Caveat: reference/current windows are sampled from finite pools, so trials are not
fully independent; rates carry Monte-Carlo and pool-reuse uncertainty.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import shifts
from .detectors import (
    DetectionResult,
    classifier_two_sample_test,
    ks_detector,
    mmd_detector,
    psi_detector,
)
from .estimation import atc_estimate, atc_threshold, average_confidence

SHIFT_GRIDS: dict[str, list[float]] = {
    "mean_shift": [0.0, 0.2, 0.4, 0.8, 1.2],
    "gaussian_noise": [0.0, 0.25, 0.5, 1.0, 1.5],
    "label_shift": [0.0, 0.1, 0.2, 0.3, 0.4],
}


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _detectors(alpha: float, n_perm: int, seed: int) -> dict[str, Callable[..., DetectionResult]]:
    return {
        "psi": lambda r, c, s: psi_detector(r, c),
        "ks": lambda r, c, s: ks_detector(r, c, alpha=alpha),
        "mmd": lambda r, c, s: mmd_detector(r, c, alpha=alpha, n_perm=n_perm, seed=seed + s),
        "classifier": lambda r, c, s: classifier_two_sample_test(r, c, alpha=alpha, seed=seed + s),
    }


def run_detection_benchmark(
    window: int = 100,
    trials: int = 100,
    alpha: float = 0.05,
    n_perm: int = 100,
    k_features: int = 5,
    seed: int = 0,
) -> dict:
    x, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    x, y = x[order], y[order]
    half = len(x) // 2
    ref_pool, cur_pool, cur_y = x[:half], x[half:], y[half:]
    std = ref_pool.std(0)
    base_rate = float(cur_y.mean())
    dets = _detectors(alpha, n_perm, seed)

    results: dict = {"config": dict(window=window, trials=trials, alpha=alpha, n_perm=n_perm,
                                    k_features=k_features, seed=seed, dataset="breast_cancer",
                                    n_features=x.shape[1]), "rates": {}}
    for shift, grid in SHIFT_GRIDS.items():
        results["rates"][shift] = {d: {} for d in dets}
        for mag in grid:
            hits = {d: 0 for d in dets}
            for t in range(trials):
                trng = np.random.default_rng([seed, t, int(mag * 1000), len(shift)])
                ref = ref_pool[trng.choice(len(ref_pool), window, replace=False)]
                if shift == "label_shift":
                    rate = float(np.clip(base_rate + mag, 0.02, 0.98))
                    cur = shifts.label_shift(cur_pool, cur_y, rate, window, trng)
                else:
                    cur = cur_pool[trng.choice(len(cur_pool), window, replace=False)]
                    if shift == "mean_shift":
                        feats = trng.choice(x.shape[1], k_features, replace=False)
                        cur = shifts.mean_shift(cur, mag, std, feats)
                    else:
                        cur = shifts.gaussian_noise(cur, mag, std, trng)
                for name, det in dets.items():
                    hits[name] += int(det(ref, cur, t).drifted)
            for name in dets:
                lo, hi = _wilson(hits[name], trials)
                results["rates"][shift][name][str(mag)] = {
                    "rate": hits[name] / trials, "ci_low": lo, "ci_high": hi}
    return results


def run_estimation_benchmark(
    seeds: int = 5, noise_levels: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0)
) -> dict:
    x, y = load_digits(return_X_y=True)
    models = {
        "logreg": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": lambda s: RandomForestClassifier(n_estimators=100, random_state=s),
    }
    rows = []
    for seed in range(seeds):
        x_tr, x_rest, y_tr, y_rest = train_test_split(
            x, y, test_size=0.5, stratify=y, random_state=seed)
        x_val, x_te, y_val, y_te = train_test_split(
            x_rest, y_rest, test_size=0.6, stratify=y_rest, random_state=seed)
        for mname, make in models.items():
            model = make(seed).fit(x_tr, y_tr)
            thr = atc_threshold(model.predict_proba(x_val), y_val)
            for lvl in noise_levels:
                rng = np.random.default_rng([seed, int(lvl * 10)])
                xt = x_te + rng.normal(0, lvl, x_te.shape) if lvl > 0 else x_te
                probs = model.predict_proba(xt)
                true_acc = float(np.mean(probs.argmax(1) == y_te))
                rows.append({"seed": seed, "model": mname, "noise": lvl, "true": true_acc,
                             "ac": average_confidence(probs), "atc": atc_estimate(probs, thr)})
    summary: dict = {}
    for mname in models:
        summary[mname] = {}
        for meth in ("ac", "atc"):
            errs = [abs(r[meth] - r["true"]) for r in rows if r["model"] == mname]
            summary[mname][meth] = {"mae": float(np.mean(errs))}
        for lvl in noise_levels:
            sel = [r for r in rows if r["model"] == mname and r["noise"] == lvl]
            summary[mname][f"noise_{lvl}"] = {
                k: float(np.mean([r[k] for r in sel])) for k in ("true", "ac", "atc")}
    return {"config": {"seeds": seeds, "noise_levels": list(noise_levels), "dataset": "digits"},
            "summary": summary, "rows": rows}


def save(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2))


def plot_detection(result: dict, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shifts_ = list(result["rates"])
    fig, axes = plt.subplots(1, len(shifts_), figsize=(4.2 * len(shifts_), 3.6), sharey=True)
    for ax, shift in zip(np.atleast_1d(axes), shifts_, strict=True):
        for det, series in result["rates"][shift].items():
            mags = [float(m) for m in series]
            ax.plot(mags, [v["rate"] for v in series.values()], marker="o", label=det)
        ax.axhline(result["config"]["alpha"], color="grey", ls="--", lw=1)
        ax.set_title(shift.replace("_", " "))
        ax.set_xlabel("shift magnitude")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("rejection rate")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_estimation(result: dict, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(result["summary"]), figsize=(5.5, 3.6), sharey=True)
    levels = result["config"]["noise_levels"]
    for ax, (model, s) in zip(np.atleast_1d(axes), result["summary"].items(), strict=True):
        for key, label in (("true", "true accuracy"), ("ac", "avg. confidence"), ("atc", "ATC")):
            ax.plot(levels, [s[f"noise_{lv}"][key] for lv in levels], marker="o", label=label)
        ax.set_title(model)
        ax.set_xlabel("pixel noise sd")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("accuracy")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
