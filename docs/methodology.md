# Methodology and interpretation

This document describes the implementation in [the notebook](../kalman_filter_interactive_lab.ipynb), including distinctions needed to interpret the portfolio figures. The notebook remains the source of the numerical implementation and educational explanations.

The reproduced data are available as [per-seed results](results/model-detail.csv), [model summaries](results/model-summary.csv), and [paired comparison summaries](results/paired-summary.csv). [The configuration](results/default-config.json) records the settings used; [the reproduction record](results/reproduction.json) records dependency versions, the notebook checksum, output counts, and executed consistency checks.

## Experimental design

The default experiment traverses one deterministic, synthetic two-dimensional route over 160 seconds. Its nine phases include bends, two loops, connectors, a U-turn, a return leg, a sharp corner, and a final straight. Nominal speed is 2 m/s, with a slowdown and acceleration through the sharp corner. `make_route` integrates commanded velocity with the trapezoidal rule. The evaluated grid contains 1,600 timestamps, from 0.1 to 160 seconds; the initial state at time zero is not an evaluated sample.

Position and velocity measurements are both scheduled every 0.5 seconds. The scenarios differ in position availability:

| Scenario | Position measurements | Velocity measurements |
| --- | --- | --- |
| Continuous positions | All 320 scheduled fixes are available | All 320 scheduled readings are available |
| Position outages | 36 fixes are missing in `[44, 56)` and `[150, 156)` seconds; 284 remain | The same 320 readings remain available |

Seeds 100–129 generate **30 sensor realizations of this same route**. They are not 30 independently sampled trajectories. Each seed is reused across both availability scenarios and every model configuration.

`make_trial` creates four random streams from `numpy.random.SeedSequence(seed).spawn(4)`: nominal position noise, velocity noise, spike occurrence, and spike offsets. It draws the arrays before applying schedules and outage masks. Available position readings outside outages, all velocity readings, and ground truth therefore agree between the paired scenarios.

### Sensor assumptions

| Quantity | Default specification |
| --- | --- |
| Position noise SD, x and y | 1.6 m and 1.1 m |
| Position noise correlation | 0.35 |
| Velocity noise SD, x and y | 0.25 m/s and 0.35 m/s |
| Velocity noise correlation | Zero |
| Extra position-spike probability | 0.01 per available scheduled fix |
| Extra spike SD | 8 m independently on each axis |

The nominal measurement covariance matrices are

$$
R_p=\begin{bmatrix}2.56&0.616\\0.616&1.21\end{bmatrix}\;\mathrm{m^2},
\qquad
R_v=\begin{bmatrix}0.0625&0\\0&0.1225\end{bmatrix}\;(\mathrm{m/s})^2.
$$

Spikes add zero-mean Gaussian offsets to the usual position noise. The resulting position-noise distribution is a mixture; the estimator uses the nominal covariance and its soft gate, rather than receiving the simulator's spike labels. Velocity readings have nominal Gaussian noise and no injected spikes in this experiment.

## Motion models and fair comparison

`paired_motion_model_comparison` evaluates three settings of the **same CV-WNA family**, `q = 2, 6, 18 m²/s³`, and one Singer configuration. It creates one trial per scenario and seed, then passes the same observations, schedules, and elapsed times to all four filters. Every row uses **causal gated fusion**, including the same nominal sensor covariances, gate probability, and measurement-update order. The benchmark does not compare different fusion methods or include smoothed estimates.

### CV-WNA

The active state is position and velocity, with a deterministic constant-velocity transition. Continuous white acceleration permits departures from constant velocity. For each axis, the discrete process covariance is

$$
Q_{\mathrm{CV}}(\Delta t)=q
\begin{bmatrix}
\Delta t^3/3&\Delta t^2/2\\
\Delta t^2/2&\Delta t
\end{bmatrix}.
$$

The notebook uses shared six-dimensional storage `[x, y, vx, vy, ax, ay]`; CV acceleration slots remain deterministic zero. Positive process covariance in position and velocity means this is **not** a zero-process-noise baseline.

### Singer acceleration

Singer estimates acceleration as well as position and velocity. Acceleration follows a mean-reverting, exponentially correlated process, with stationary SD 1 m/s² and correlation time 3 seconds on each axis. Acceleration persistence can help represent maneuvers between observations, subject to the adequacy of that assumption for the route.

`motion_matrices` uses an analytic exponential transition. It calculates Singer process covariance by 12-point Gauss–Legendre integration of the impulse-response outer product when `dt/tau < 1`, and an analytic expression otherwise. The default grid uses the quadrature branch. The axes are independent in the process model; position sensor noise is correlated across axes.

The integrated acceleration autocovariance motivates the reference scale

$$q_{\mathrm{reference}}=2\sigma_a^2\tau=6\;\mathrm{m^2/s^3}.$$

This scale does not make the two models equivalent or establish an optimal CV setting. The supplied q=2 setting has the smallest median errors among the tested CV settings; it must remain visible alongside the q=6 reference. These fixed parameter values were retained without tuning in Phase 1.

### Shared prior and measurement updates

The models share the **position/velocity prior**: zero means, independent position SDs of 2 m, and independent velocity SDs of 2 m/s. Singer additionally has independent zero-mean acceleration priors with SD 1 m/s²; CV's acceleration slots have zero variance. Their complete six-dimensional priors are therefore not identical.

At each timestamp the filter predicts, updates with velocity if available, and then updates with position if available. `correct_state` uses a Joseph-form covariance update followed by symmetric averaging. Neither ground truth nor phase or spike labels are filter inputs; truth is used afterward in `summarize`.

## Metric definitions

For position error vector $e_t=\hat p_t-p_t$, a single run's full-trajectory position RMSE is

$$\operatorname{RMSE}_p=\sqrt{\frac{1}{N}\sum_{t=1}^{N}\lVert e_t\rVert_2^2}.$$

Velocity RMSE uses the same definition for the two-dimensional velocity error. These are vector errors, not the average of coordinate-wise RMSE values.

| CSV column | Per-seed calculation | Summary across 30 seeds |
| --- | --- | --- |
| `position_rmse` | Position RMSE over all 1,600 timestamps, in metres | Median |
| `velocity_rmse` | Velocity-vector RMSE over all timestamps, in m/s | Median |
| `outage_rmse` | Position RMSE only at timestamps in the two outage windows, in metres | Median |
| `position_coverage` | Fraction of timestamps whose joint 2D position region contains truth | Mean |
| `velocity_coverage` | Fraction whose joint 2D velocity region contains truth | Mean |

Outage RMSE evaluates 180 timestamps over both windows, not only the 36 missing scheduled fixes. It is undefined in the continuous-position scenario; empty CSV fields indicate this absence of applicable samples, not zero error. Full-trajectory RMSE in the outage scenario still evaluates the entire route and is a different quantity.

For position coverage, `summarize` tests

$$e_t^\top P_{p,t}^{-1}e_t\leq\chi^2_{2,0.95}=5.991464547107979.$$

The calculation uses the full 2×2 position covariance, including its cross-covariance. It includes prediction-only timestamps and periods when uncertainty regions are hidden in the interface. Every run has the same number of timestamps, so the mean of per-seed coverage fractions also equals the pooled fraction for that scenario and model.

**A nominal 95% region is a joint two-dimensional region at one timestamp.** It is not two separate 95% coordinate intervals or a simultaneous 95% confidence band for the whole route. Aggregate coverage near 95% describes this evaluation; it does not prove calibration in each motion phase, during every outage, or at every uncertainty level. Coverage above 95% is overcoverage, not higher estimation accuracy. Region size and conditional calibration are not separately evaluated by this benchmark.

### Relative reductions and paired comparisons

Reported reductions in median error are calculated as

$$100\left(1-\frac{\operatorname{median}(\operatorname{RMSE}_{\mathrm{Singer}})}{\operatorname{median}(\operatorname{RMSE}_{\mathrm{CV}})}\right)\%.$$

They are ratios of aggregate medians, not medians of per-seed percentage reductions. The denominator must identify q=2, q=6, or q=18, and the metric must identify full-trajectory or outage-only RMSE.

`paired-summary.csv` records the fraction of seeds for which Singer's **full-trajectory position RMSE** is strictly lower than the matched CV result. These are descriptive counts, not outage-specific win rates, confidence intervals, or significance tests. Temporal samples within a run are dependent, and reusing one route does not establish generalization to other trajectories. No statistical-significance claim is made.

![Paired full-trajectory position comparisons](assets/paired-seed-consistency.png)

## Soft gate and offline smoothing

The position innovation's normalized squared magnitude is computed using the nominal innovation covariance. With `gate_probability=0.99`, the two-dimensional threshold is $-2\log(1-0.99)\approx9.21034$. A position observation above threshold receives weight `threshold/NIS`, and its effective measurement covariance becomes `R/weight`.

**A surprising observation still contributes to the update.** A diagnostic flag or reduced weight is not confirmation of a sensor fault; disagreement can also reflect ordinary noise, model mismatch, or prior uncertainty. Only simulator labels identify injected spikes, and those labels are reserved for evaluation and optional display.

The gate's effective covariance depends on the observation. The Joseph update therefore gives covariance conditional on that choice, an approximate robust Gaussian description rather than an exact Gaussian posterior for the spike mixture.

`conditional_rts_smooth` reconstructs past states using the complete recording, including future observations. The forward estimates remain unchanged. For gated fusion it freezes the forward-pass weights, so the smoothed covariance is conditional on those weights. The backward pass uses a pseudoinverse to accommodate CV's deterministic zero-acceleration subspace. This is an offline reconstruction; its gains are unavailable to a causal estimator at the original timestamp.

The explorer precomputes both filtered and smoothed histories even though default `smoothing_enabled=False` selects the filtered view initially. The four-configuration motion-model benchmark remains filtered only.

## Display and exported-data caveats

- Python metrics retain full numerical precision. Plotting coordinates and covariances are rounded for the portable payload, and the compressed HTML stores drawing arrays as float32. The CSV results come from Python metric tables, not reconstructed browser coordinates.
- The explorer selects precomputed seeds, scenarios, fusion methods, and filter/smoother views. New model parameters or sensor settings require changing `CONFIG` and rerunning Python.
- Position ellipses are hidden before the first relevant fix and after the configured 5 seconds without a recent fix. This changes drawing only; filtering and coverage calculations continue.
- Map bounds follow the course and sensor locations. Estimates outside those bounds may be clipped; their full errors remain in the error plots.
- Missing-fix crosses are annotations at the simulated true location. There is no measured position at a missing fix, and the filter receives none.

## Limitations and pre-existing issues

The experiment uses synthetic observations, one route, fixed sensor assumptions, one Singer setting, and three CV settings. It includes no independent validation on real-world sensor recordings, no parameter-optimization study, and no expanded scenario search. The soft gate is a heuristic robustness mechanism; aggregate empirical coverage alone does not establish a fully calibrated posterior. Offline smoothing requires future data. The work supports a computational study and educational laboratory, with no safety-critical or production-deployment claim.

The source review also identified issues retained for a later phase:

1. **Historical notebook metadata is stale.** It refers to a “Constant Velocity baseline (Q=0),” a two-model comparison, an earlier approximate runtime, and an interactive UI not fully re-executed in that packaging pass. Current executable code uses positive-q CV-WNA and four configurations. Use the current code and [reproduction record](results/reproduction.json) for this phase's settings and checks.
2. **The embedded JavaScript smoke harness contains an outdated data access.** It accesses `records.position`, although the current compressed export stores positions in each decoded run. Its failure at that access is a harness issue, not evidence that the application itself fails. Browser checks must be reported separately; the unmodified harness cannot be claimed to pass.
3. **Historical parameter-selection timing is not independently established.** Notebook prose describes the settings as pre-declared. This workspace has no Git metadata with which to verify that history. Phase 1 preserves the supplied values and performs no tuning; this does not independently substantiate how they were originally selected.
4. **Simulator labels need careful reading.** Existing UI headings include “Injected faults flagged.” Those labels concern known synthetic injections and do not establish that any flagged real observation would be faulty.

These observations are documented without mathematical corrections, algorithm changes, or changes to interactive behavior.
