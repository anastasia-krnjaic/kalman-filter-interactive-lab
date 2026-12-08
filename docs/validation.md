# Mathematical validation and regression

The core mathematical suite, introduced in Phase 3, validates the actual [notebook](../kalman_filter_interactive_lab.ipynb), without extracting its numerical engine into another implementation. The [test loader](../tests/notebook_loader.py) executes its imports, constants, and function definitions; it skips plotting magic, experiment launches, and benchmark execution. Independent reference calculations live only in tests. SciPy and pytest are [test dependencies](../requirements-test.txt), not notebook runtime dependencies.

The current suite contains **52 tests: 39 core mathematical/regression checks plus 13 research-extension checks**. The latter cover Study 2 trajectory consistency, calibration/test separation, paired recordings, masks, metric definitions, estimator inputs, and aggregation; [research validation evidence](research-extension.md#validation-evidence) records their results.

## Reproduce the checks

From the repository root, using Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pip check
python -m pytest -q -s tests
```

Tested in a fresh Python 3.12.2 environment with NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, pandas 3.1.2, Matplotlib 3.11.2, nbclient 0.11.0 and nbformat 5.11.1; `pip check` passed. Requirements remain lower bounds rather than a lockfile.

The suite prints measured errors. It includes eight real default-seed model runs as a cheap regression against published CSVs, and checks that CONFIG still matches its published snapshot. It does not rerun the complete 30-seed experiment.

For complete **Study 1 notebook/explorer** reproduction, copy the public project to a temporary directory outside the checkout and run its existing exporter there:

```bash
python /path/to/temporary-project/scripts/export_docs.py --work-dir /path/to/execution
python tests/run_explorer_smoke.py /path/to/execution/standalone/kalman_explorer.html
```

Use the same environment for both commands. The exporter executes every notebook code cell from top to bottom, then exports figures and tables **into that temporary project**. Compare those CSVs with the published ones before replacing any presentation assets. The smoke command requires Node.js with native `DecompressionStream`; Node 26.0.0 was tested. It reuses the embedded harness rather than maintaining another frontend implementation.

## Independent methods, ranges, and tolerances

| Purpose | Reference and properties | Float64 tolerance |
| --- | --- | --- |
| CV-WNA | Analytical position/velocity F and Q; six-state ordering; independent axes; zero acceleration slots; dt = 0.0001–10 s, q = 0.01, 2, 6, 18, 100 | F exact; Q relative 5e-15, absolute 0 |
| Singer | Continuous-time six-state system, independent matrix exponential for F and Van Loan block exponential for Q; 132 combinations of tau = 0.1, 1, 3, 10 s, acceleration SD = 0.2, 1, 3, and dt/tau = 1e-7–100 | F/Q entrywise relative 2e-12, absolute 0 |
| Gaussian update | Independent information-form conditioning for scalar and correlated multidimensional examples; innovation, S, NIS, gain, Joseph covariance; sequential independent sensors versus one joint update | Relative 2e-12, absolute 2e-13 |
| Soft gate and availability | Independent chi-square threshold, retained precision weight and conditional update using R/weight; below/above threshold, disabled gate/sensors, missing/unscheduled observations, irregular positive intervals | Same update tolerances; unchanged arrays/statuses exact |
| RTS | One-shot conditioning of the full joint state Gaussian, not another RTS recursion; ordinary and frozen-gate models; irregular F indexing, singular CV slots, missing observations, one-state cases | Relative/absolute 3e-11; PSD/order allowance 3e-11 |
| Regions and evaluation | Analytical diagonal/rotated/correlated 2D covariance, independent chi-square quantiles at p = 0.5, 0.95, 0.99; explicit vector RMSE and 2x2 quadratic forms; phase/outage boundaries | Ellipse axes 2e-14 and boundary 3e-14 relative/absolute; controlled RMSE absolute 1e-14; coverage/masks exact |
| Simulation and regression | Repeated seeds, shared draws across availability scenarios, identical array objects across four model runs, common position/velocity prior and sensor settings | Pairing exact; published seed-100 floating metrics relative 1e-11 / absolute 1e-12; coverage exact |

The Singer grid includes both covariance branches and neighboring representable values around dt/tau = 1. Scaling and composition are tested separately: F(t+s) = F(s)F(t), Q(t+s) = F(s)Q(t)F(s)^T + Q(s); Q scales linearly with CV q and quadratically with Singer acceleration SD. Covariances must be finite and symmetric. Motion PSD checks allow only 64 machine epsilons times the matrix spectral norm for eigensolver roundoff.

The Van Loan reference balances state units and composes substeps with dt/tau at most 1. This avoids an exponentially growing auxiliary block at large ratios and loss of relative accuracy in tiny Qxx entries. An initial unscaled reference differed by 1.99e-10 relatively at dt/tau = 0.001; a separate 70-digit Decimal integral showed that the reference, not the notebook, caused that discrepancy. The balanced reference agrees with that integral. The final tolerance was tightened, not relaxed. The 2e-12 motion allowance covers cancellation near the notebook's response-expression switch at 0.001; zero absolute tolerance prevents tiny covariance terms from being hidden by a fixed error floor.

These are controlled mathematical checks, not additional research scenarios. Update and RTS examples are well-conditioned small problems; tolerances accommodate accumulated float64 solves and pseudoinverses while remaining far below meaningful state errors.

## Measured agreement

The Phase 3 core run passed **39 tests**, grouped as 9 motion, 8 filtering/gating/causality, 9 smoothing, 11 ellipse/metric, and 2 simulation/pairing/regression checks.

| Comparison | Maximum measured error |
| --- | ---: |
| CV analytical Q, absolute | 7.28e-12 |
| Singer F, entrywise relative | 1.95e-13 |
| Singer Q, entrywise relative | 4.01e-15 |
| Singer F/Q, dimensionless normwise relative | 3.19e-16 / 2.23e-15 |
| Singer F/Q, absolute | 1.82e-12 / 1.30e-4 |
| CV / Singer Q composition, entrywise relative | 2.39e-16 / 1.58e-15 |
| Gaussian mean / covariance, absolute | 4.44e-16 / 4.44e-16 |
| Soft-gate conditional covariance, absolute | 1.33e-15 |
| RTS mean / covariance versus batch conditioning, absolute | 3.20e-14 / 2.73e-15 |
| Ellipse semi-axis / chi-square boundary, absolute | 1.78e-15 / 1.07e-14 |
| Controlled position/velocity RMSE | 0 |

Absolute errors across differently scaled covariance entries require context: the largest Singer Q error, 1.30e-4, occurs for Qxx approximately 5.82e10 at tau = 10 s, SD = 3, dt/tau = 100; its relative error is approximately 2.23e-15. The small-ratio Decimal Qxx check agrees exactly after conversion to float64.

The above-threshold gate example has NIS 246.868522168 and retained precision weight 0.0373086867905. Its finite observation still changes the estimate. Below-threshold and disabled-gate cases match ordinary fusion exactly. Perturbing future observations leaves earlier filtered means/covariances exactly unchanged; changing truth, initial truth, and spike labels leaves all filtered estimates unchanged. Simulation labels enter evaluation, not estimation. Scheduled position outages remove exactly 36 of 320 fixes in the default route; 284 remain and all 320 velocity observations remain available.

RTS terminal means/covariances and forward arrays remain exactly unchanged. Smoothed covariances obey the PSD ordering for the frozen linear Gaussian model. This is not a claim that smoothing decreases realized error at every time, nor that adaptive robust covariance is an exact Gaussian posterior.

## Baseline, fixes, and full regression

The baseline was reconciled to published commit `b112d4f646282f2dc1cf36bd6b5afd2c2c775599`. Before the authorized mixed reset, all 23 public paths, file types, bytes and executable permissions matched the fetched tree and recoverable Phase 1 review ZIP; the previous HEAD was an ancestor with no divergent commits. After reset, all working files were unchanged and main was clean and synchronized. No hard reset, clean, remote change, or history rewrite was used.

Two targeted corrections were made:

1. The original harness was found as `_INTERACTION_HARNESS` inside the notebook, not as a separate public file. Running it on the Phase 1 HTML reproduced `TypeError: Cannot read properties of undefined (reading 'findIndex')`. The single lookup `records.position` became `__kalmanTest.run().position`, matching the current per-recording compressed payload. No application JavaScript changed.
2. Custom historical metadata incorrectly described a Q=0 CV baseline, two configurations, an old runtime, and obsolete validation claims. It now names the actual four configurations and links to this document.

No numerical defect was found in the tested domain. CONFIG, numerical cells, benchmark definitions, saved outputs, and all cell metadata remain unchanged. The full notebook hash changes solely because of the embedded harness and custom notebook metadata:

- Published Phase 1: `a5b742890dfd0a7dc50a15efcb7a958441c5a946d34df74ee5afacf317cedeaf`
- Phase 3: `d7bff172b1b4d40c696ef13e4a83ae70ef260871b27ca9a1d96fdfcac01a7591`

One complete isolated export executed all ten original code cells plus its export cell, sequentially and without cell errors. The regenerated 240 model records, eight model summaries, six paired summaries, and all 480 explorer metric records matched Phase 1 **byte for byte**. Using round-trip CSV parsing, every numeric column had maximum absolute and relative differences **0**, including coverage and paired win fractions; undefined-value masks also matched. No scientific conclusion changed. All nine existing presentation assets (including the GIF and both screenshots) and five published result/provenance files retain their original hashes; regenerated assets stayed in the temporary copy.

These byte-identical results describe that execution environment, not a cross-environment guarantee. [Study 2 reproduction](research-extension.md#independent-reproduction-and-recording-hashes) distinguishes numerical agreement from recording hashes and CSV byte identity. Its experiment runner is separate from the notebook export above.

The corrected Node smoke harness passed on the fresh HTML: 60 recordings, both modes, comparison/phase/gallery/benchmark/movie views, playback, stepping, scrubbing, looping, phase ranges, downweight markers and full-precision phase metrics. Its DOM/canvas stand-in is not a browser layout test. Separate real-browser checks confirmed scenario selection, native seed changes, smoothing, phase/gallery and benchmark navigation, movie playback/pause/step, and offline labeling, with no console warnings/errors. The default recording has no irregular timestamps, so the harness's irregular-clock branch was not exercised; Python tests cover irregular intervals.

## Limits and references

Tests validate stated mathematical properties on finite parameter grids and controlled problems. They do not establish real-world performance, universal numerical stability, sensor-fault detection, or safety-critical readiness. Cross-browser/mobile behavior and extreme ill-conditioning/overflow are not validated. The elapsed-time cache rounds to 12 decimal places; distinctions below approximately 1e-12 s are outside the tested filter domain. The explorer CSV retains redundant dictionary-valued velocity-phase columns alongside correct flattened columns; this existing formatting issue does not change the numerical values and was left outside the targeted fixes.

The reference uses the block exponential exp([[A,D],[0,-A^T]]h), with Q equal to its upper-right block times F^T. Matrix exponentials are computed by [SciPy's documented expm implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html), independently of the notebook's quadrature and closed expressions. The original filtering, Singer and RTS references remain in the [README](../README.md). See [methodology](methodology.md) for the scientific assumptions and interpretation.
