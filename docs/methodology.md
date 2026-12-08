# Study 1: methodology and interpretation

This document describes **Study 1**, the original fixed-configuration route benchmark in [the notebook](../kalman_filter_interactive_lab.ipynb), and the shared estimation methods. **[Study 2](research-extension.md)** separately calibrates the same model families and evaluates held-out synthetic routes and soft gating. The notebook remains the source of the numerical implementation and educational explanations.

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

This scale does not make the two models equivalent or establish an optimal CV setting. The supplied q=2 setting has the smallest median errors among the tested CV settings; it must remain visible alongside the q=6 reference. These fixed parameter values were retained without tuning for Study 1; Study 2 reports separate calibration-selected configurations.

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

**A nominal 95% region is a joint two-dimensional region at one timestamp.** It is not two separate 95% coordinate intervals or a simultaneous 95% confidence band for the whole route. Aggregate coverage near 95% describes this evaluation; it does not prove calibration in each motion phase, during every outage, or at every uncertainty level. Coverage above 95% is overcoverage, not higher estimation accuracy. Region size and conditional calibration are not separately evaluated by Study 1; Study 2 additionally reports ellipse area and outage-specific coverage.

### Relative reductions and paired comparisons

Reported reductions in median error are calculated as

$$100\left(1-\frac{\operatorname{median}(\operatorname{RMSE}_{\mathrm{Singer}})}{\operatorname{median}(\operatorname{RMSE}_{\mathrm{CV}})}\right)\%.$$

They are ratios of aggregate medians, not medians of per-seed percentage reductions. The denominator must identify q=2, q=6, or q=18, and the metric must identify full-trajectory or outage-only RMSE.

`paired-summary.csv` records the fraction of seeds for which Singer's **full-trajectory position RMSE** is strictly lower than the matched CV result. These are descriptive counts, not outage-specific win rates, confidence intervals, or significance tests. Temporal samples within a run are dependent, and reusing one route does not establish generalization to other trajectories. No statistical-significance claim is made.

![Paired full-trajectory position comparisons](assets/paired-seed-consistency.png)

## Original-route result summary

This table is retained from the original README. It describes Study 1's fixed configurations, not Study 2's tuned models. RMSE columns are medians over 30 sensor realizations; coverage is the mean of per-realization coverage fractions. Outage RMSE uses only outage timestamps and is undefined for continuous positions.

| Scenario | Configuration | Position RMSE [m] | Velocity RMSE [m/s] | Position coverage | Outage RMSE [m] |
| --- | --- | ---: | ---: | ---: | ---: |
| Continuous positions | CV-WNA q=2 | 0.655 | 0.421 | 98.0% | — |
| Continuous positions | CV-WNA q=6 (reference) | 0.711 | 0.439 | 99.1% | — |
| Continuous positions | CV-WNA q=18 | 0.825 | 0.447 | 99.4% | — |
| Continuous positions | Singer | 0.640 | 0.412 | 94.8% | — |
| Position outages | CV-WNA q=2 | 0.689 | 0.422 | 98.2% | 0.871 |
| Position outages | CV-WNA q=6 (reference) | 0.738 | 0.439 | 99.3% | 0.947 |
| Position outages | CV-WNA q=18 | 0.847 | 0.447 | 99.5% | 1.016 |
| Position outages | Singer | 0.667 | 0.412 | 95.0% | 0.808 |

Singer reduces median outage RMSE by **14.7% versus q=6** and **7.3% versus q=2**. Full-route errors are lower on 30/30 seeds against q=6, but on only **27/30 and 26/30 against q=2** (continuous positions / position outages). These descriptive results do not establish statistical significance or generalization beyond this route.

[Full-route position-error figure](assets/model-position-rmse.png) · [Position coverage](assets/position-uncertainty-coverage.png) · [Outage-specific errors](assets/outage-position-rmse.png) · [Per-seed numerical results](results/model-detail.csv). Singer's velocity coverage is about 98%, so near-nominal position coverage does not imply uniform uncertainty calibration across state components.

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

## Scope, limitations, and validation history

Study 1 uses synthetic observations, one route, fixed sensor assumptions, one Singer setting, and three CV settings. It includes no parameter calibration or expanded trajectory search. Study 2 adds these controlled comparisons, but neither study includes independent validation on real-world sensor recordings. The soft gate is a heuristic robustness mechanism; aggregate empirical coverage alone does not establish a fully calibrated posterior. Offline smoothing requires future data. The work supports a computational study and educational laboratory, with no safety-critical or production-deployment claim.

The Phase 3 review independently validated the numerical implementation; see [validation methods and measured agreement](validation.md).

- The stale custom notebook metadata (Q=0 and two-model descriptions) was corrected, and obsolete validation claims were replaced by a link to current evidence.
- The embedded JavaScript harness now reads positions from the selected decoded run. Its smoke results are reported separately from real-browser checks.
- Historical parameter-selection timing is not independently established. Phase 1 preserved the supplied values without tuning; the available release history does not establish when those values were originally selected.
- Existing UI headings such as “Injected faults flagged” refer to known synthetic injections, not confirmed faults in real observations.

No numerical equation, experiment setting, benchmark definition, or interactive behavior changed in Phase 3.
