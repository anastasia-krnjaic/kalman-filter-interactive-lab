# Kalman Filter Interactive Lab

**How does the motion model affect tracking accuracy and uncertainty when position and velocity measurements are noisy, intermittent, or occasionally corrupted?**

Tracking means estimating where something is and how fast it is moving from imperfect sensor readings. This project implements the estimation algorithms, builds controlled synthetic experiments, and tests whether apparent improvements survive fair comparison. **RMSE** (root mean square error) summarizes the distance between estimated and true position, penalizing larger errors; lower is better.

![Recorded Prediction movie: Singer gated fusion, seed 100, position outages, causal filtering](docs/assets/prediction-movie.gif)

**Prediction movie:** Singer, gated fusion, position outages, seed 100; causal filtering, with offline smoothing disabled. Playback shows precomputed synthetic estimates, not live browser-side estimation. [Recording details](docs/reproduction.md#prediction-movie-recording).

## What this project implements

- **Two motion models:** CV-WNA estimates position and velocity, allowing random acceleration around constant-velocity motion. Its parameter q controls that variability. Singer also estimates acceleration and models its persistence over time, potentially helping during maneuvers.
- **A self-contained NumPy estimation engine:** Kalman prediction and sensor updates, Joseph-form covariance updates, innovation-based soft gating, and offline RTS smoothing. Filtering uses observations available now; smoothing revisits past estimates using future observations.
- **Reproducible experiments and an explorer:** configurable noise, outliers, and position outages; paired recordings for fair comparisons; synchronized trajectory playback and uncertainty displays.
- **Independent mathematical validation:** 52 mathematical/research tests, including Van Loan process-covariance discretization, batch Gaussian conditioning for RTS smoothing, and causality checks. [Methods and measured agreement](docs/validation.md).

## Main findings

- **Study 1:** Singer performs better with the original fixed settings, but the advantage depends strongly on the CV parameter used for comparison.
- **Study 2:** after parameter tuning, the models achieve comparable accuracy—only about **5 mm apart in aggregate score**. Neither model is universally superior.
- **Robust gating:** it helps with injected spikes, but also worsens some runs. Without spikes, it offers no consistent accuracy benefit.

## Study 1 — a maneuvering route with noisy sensors

The original experiment follows one synthetic route through bends, loops, a U-turn, and a sharp corner. Position and velocity readings arrive every half-second, with correlated position noise and occasional large position spikes. Two scheduled gaps remove position readings while velocity measurements continue. Thirty sensor realizations reuse the same route; every model receives the same observations within a comparison.

![Synthetic route, nine motion phases, and scheduled position outages](docs/assets/course-and-outages.png)

Singer reduces median full-route position RMSE by **9.6–10.0% versus CV q=6**, but only **2.3–3.2% versus q=2**, across the two availability conditions. q=6 is a reference setting, not an optimal baseline; q=2 is the strongest tested CV setting here. These are parameter settings of one model family, not separate algorithms.

![Study 1 median full-route position RMSE](docs/assets/model-position-rmse.png)

**Uncertainty calibration** asks whether reported uncertainty matches observed errors. Singer's nominal 95% position regions contain truth at approximately 95% of timestamps; the tested CV settings cover about 98–99.5%, indicating conservative uncertainty. These are joint 2D regions at individual timestamps, not a confidence band for the whole route. Coverage and accuracy are different properties.

[Complete results, outage-specific errors, assumptions, and original figures](docs/methodology.md#original-route-result-summary).

## Study 2 — Does a more complex motion model actually help?

Singer performed better in Study 1. Was that improvement due to the motion model itself, or the choice of parameters? A second study separates that question from the effect of robust measurement handling.

### Experiment 1 — Model comparison after parameter tuning

Each model family is tuned on designated training routes and sensor realizations. One setting per family is then frozen and evaluated on different, held-out routes and realizations. The test routes cover constant velocity, smooth maneuvers, and abrupt but finite changes in motion, with continuous positions or short/extended position outages. No parameters are selected using test results.

The comparison uses six held-out synthetic trajectories, 20 sensor-noise realizations per trajectory, and gated fusion under continuous-position, 6-second position-outage, and 20-second position-outage conditions.

Tuned CV and Singer score **0.661646 m and 0.666673 m**: approximately **5 mm apart**. The score averages per-route/per-availability median RMSEs; it is not a pooled timestamp RMSE. The small difference does not demonstrate universal CV superiority.

![Original versus tuned model scores on the same held-out data](docs/assets/research/model-tuning-summary.png)

All points use the same held-out dataset. Parameter tuning improves both families, bringing their accuracy close. Continuously available velocity readings may limit the benefit of modeling persistent acceleration; this is a plausible interpretation, not a separately isolated causal finding. [Detailed model comparisons and uncertainty analysis](docs/research-extension.md#held-out-accuracy-and-paired-comparisons).

### Experiment 2 — Does robust gating improve tracking?

Ordinary fusion trusts the declared sensor-noise model. Soft gating reduces the influence of position readings that disagree strongly with the prediction, while still using them. A downweighted reading is not necessarily a sensor fault.

The frozen models are compared with and without gating on identical recordings. Clean and contaminated conditions share underlying noise draws; contamination adds occasional position spikes with 1% probability. Clean measurements still contain Gaussian noise.

![Paired effect of soft gating with and without injected spikes](docs/assets/research/gating-summary.png)

With injected spikes, the median paired RMSE improvement is about **6.2 cm**, yet **12.7%** of comparisons worsen. Without injections, the median change is effectively zero and **50%** worsen. Each figure row pools 480 matched comparisons across both tuned models and the tested position-availability conditions. Shared recordings and noise streams make these correlated descriptive comparisons, not independent trials or significance tests. [Breakdown by motion and availability](docs/research-extension.md#what-does-soft-gating-contribute).

## Explore or reproduce

Python 3.12.2 was tested. Install dependencies and open the notebook:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Run [the notebook](kalman_filter_interactive_lab.ipynb) top to bottom with unchanged `CONFIG` for Study 1 and the explorer. Export with `lab['export']('kalman_exports')`; the resulting HTML needs no Python backend. Controls inspect precomputed seeds, scenarios, fusion methods, and filtered/smoothed histories. [Screenshots and export instructions](docs/reproduction.md).

Study 2 uses a [separate research runner](docs/research-extension.md#metrics-implementation-and-reproduction), reusing the validated notebook definitions. Its instructions keep outputs outside the checkout and require a fresh cache when changing computational environments. For validation, install `requirements-test.txt` and run `python -m pytest -q tests`.

## Limits and further reading

Both studies use fixed synthetic trajectories and sensor assumptions, without real-world validation. Shared noise streams and correlated timestamps limit statistical interpretation. Velocity remains available throughout position outages. Tuning explores finite grids; Singer selects boundary values, which do not establish an optimum beyond the grid. Soft-gate uncertainty is approximate, and aggregate coverage can hide local miscalibration. Offline smoothing is not causal. This is a research and educational laboratory, not a production or safety-critical tracking system.

[Study 1 methodology](docs/methodology.md) · [Study 2 design, full results, and figures](docs/research-extension.md) · [Mathematical validation](docs/validation.md).

The notebook contains the scientific engine; `research/` contains the frozen study and results; `tests/` contains independent checks; `docs/` contains technical explanations and assets. [MIT license](LICENSE).

Methods: [Kalman (1960)](https://doi.org/10.1115/1.3662552), [Singer (1970)](https://doi.org/10.1109/TAES.1970.310128), [Rauch, Tung & Striebel (1965)](https://doi.org/10.2514/3.3166).
