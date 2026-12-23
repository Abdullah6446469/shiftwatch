# shiftwatch

[![CI](https://github.com/Abdullah6446469/shiftwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah6446469/shiftwatch/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Dataset-shift detection and label-free accuracy estimation for production ML,
plus a **reproducible benchmark** that measures how well each method actually works
(false-positive rate, power, estimation error) instead of assuming it does.

## Why

A deployed model silently degrades when its input distribution changes. Teams usually
monitor this with a fixed-threshold heuristic (PSI > 0.2) and hope. This repo implements
several detectors behind one interface and quantifies their failure modes.

## Install & use

```bash
pip install -e ".[dev]"
```

```python
from shiftwatch import DriftMonitor

monitor = DriftMonitor(alpha=0.05).fit(x_reference)   # (n_samples, n_features)
report = monitor.check(x_batch)
for name, r in report.items():
    print(name, r.statistic, r.p_value, r.drifted)
```

```bash
shiftwatch detect reference.csv current.csv      # exit code 1 if any detector fires
shiftwatch benchmark detection --out docs        # ~1 min, reproduces the tables below
shiftwatch benchmark estimation --out docs       # a few seconds
```

## Methods

| Detector | Idea | Calibrated p-value |
|---|---|---|
| `psi` | max per-feature Population Stability Index, threshold 0.2 | no |
| `ks` | per-feature two-sample KS, Bonferroni-corrected | yes |
| `mmd` | unbiased MMD² (RBF, median heuristic) + permutation test | yes |
| `classifier` | logistic-regression domain classifier, held-out AUC + Mann-Whitney U | yes |

Label-free accuracy estimation: mean max-probability (**average confidence**) and
**Average Thresholded Confidence (ATC)**, implemented from Garg et al., *Leveraging
Unlabeled Data to Predict Out-of-Distribution Performance*, ICLR 2022.

## Results

All numbers below are produced by the commands above (seeded) and stored in `docs/*.json`.

### Detection: rejection rate vs. shift magnitude

Setup: `breast_cancer` (30 features), windows of 100 samples, 100 trials per cell,
alpha = 0.05. Magnitude 0 is the empirical **false-positive rate**.
*mean shift* moves 5 random features by k standard deviations; *gaussian noise* adds
noise with sd = k × feature sd; *label shift* raises the positive-class share by k.

![detection power](docs/detection_power.png)

| Shift (magnitude) | psi | ks | mmd | classifier |
|---|---|---|---|---|
| none (0) | **1.00** | 0.00–0.02 | 0.00–0.02 | 0.01–0.09 |
| mean shift (0.2) | 1.00 | 0.33 | 0.08 | **1.00** |
| mean shift (0.4) | 1.00 | 0.97 | 0.45 | 1.00 |
| gaussian noise (0.5) | 1.00 | 0.43 | 0.36 | 0.01 |
| gaussian noise (1.5) | 1.00 | 1.00 | 1.00 | 0.06 |
| label shift (0.2) | 1.00 | 0.62 | **0.86** | 0.25 |
| label shift (0.4) | 1.00 | 1.00 | 1.00 | 0.88 |

Findings:

1. **PSI with the usual 0.2 threshold is unusable at this window size**: it fires in
   100% of trials with *no* shift. This is not a bug: the expected null PSI is about
   `(bins-1)(1/n_ref + 1/n_cur)` (≈0.18 for n=100, 10 bins), and a max over 30 features
   then exceeds 0.2 almost surely. A unit test checks this against theory. PSI
   thresholds need to scale with sample size, or be replaced by a test with a p-value.
2. **No detector dominates.** The classifier test is far more sensitive to mean shifts
   (full power at 0.2 sd) but is blind to added noise, because a *linear* domain
   classifier cannot see a variance change. MMD and KS catch noise and label shift.
3. The three tests keep false-positive rates near or below nominal in this setup.
   The classifier's 0.09 at label-shift magnitude 0 is within Monte-Carlo error for
   100 trials (95% Wilson CIs are stored in the JSON).

### Label-free accuracy estimation

Setup: `digits`, 5 seeds, Gaussian pixel noise of increasing sd applied to the test
set; ATC threshold calibrated on a clean validation split.

![estimation](docs/estimation.png)

| Model | Mean abs. error: avg. confidence | Mean abs. error: ATC |
|---|---|---|
| random forest | 0.361 | **0.163** |
| logistic regression | **0.408** | 0.430 |

- For the random forest, ATC is clearly better than raw confidence, which is
  badly under-confident even on clean data (0.74 estimated vs 0.97 true).
- For logistic regression, **both estimators fail**: true accuracy drops from 0.96 to
  0.22 under noise while estimated accuracy stays above 0.89, because the model stays
  confident on out-of-distribution inputs. ATC is not better than the baseline here.

Takeaway: confidence-based accuracy estimates are only as good as the model's
calibration under shift. Treat them as a signal to investigate, and pair them with a
shift detector rather than relying on them alone.

## Limitations

- Benchmarks use small tabular datasets and synthetic shifts; real shifts differ.
- Windows are sampled from finite pools, so trials are not fully independent.
- The classifier test uses one linear model and half the data; a stronger model would
  raise power at higher cost.
- Detectors are univariate (PSI, KS) or kernel-based (MMD); no per-feature attribution yet.

## Development

```bash
ruff check . && pytest -q
```

## License

MIT
