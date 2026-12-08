# Kalman Filter Interactive Lab

**How does the motion model affect tracking accuracy and uncertainty when position and velocity measurements are noisy, intermittent, or occasionally corrupted?**

A reproducible computational study and interactive educational laboratory for 2D state estimation and sensor fusion. The [notebook](kalman_filter_interactive_lab.ipynb) connects motion modeling, Kalman filtering, offline smoothing, and quantitative evaluation on synthetic data.

![Recorded Prediction movie: Singer gated fusion, seed 100, position outages, causal filtering](docs/assets/prediction-movie.gif)

**Prediction movie:** Singer · gated fusion · position outages · seed 100 · causal filtering (offline smoothing off). The full route plays at 8× with position readings and pointwise uncertainty enabled. The synchronized trajectory, error plot, time cursor, maneuver, and measurement status replay **precomputed synthetic estimates**; the browser does not perform live numerical estimation. [Full-size GIF and recording details](docs/reproduction.md#prediction-movie-recording).

## Research questions and key findings

Does a motion-model advantage survive parameter calibration? How do position outages affect accuracy when velocity readings continue? When does robust gating help, and are reported uncertainties calibrated?

Two paired synthetic studies address these questions using **causal filtering**:

- **Study 1 — fixed configurations on the original route:** Singer reduces median full-route position RMSE by **10.0% / 9.6% versus reference CV-WNA q=6**, and **2.3% / 3.2% versus q=2** (continuous positions / position outages).
- **Study 2 — calibration and held-out routes:** calibration changes the aggregate ranking. Selected CV-WNA scores **0.661646 m**, versus **0.666673 m** for selected Singer, whose score is 0.8% higher. This score averages per-route/per-condition median RMSEs. Neither model is universally superior.
- **Robust gating has conditional benefits:** with injected spikes, it reduces median paired RMSE in every tested Study 2 ablation group, but worsens **5–20%** of individual pairs. Without injections, median effects are negligible and **45–55%** of pairs worsen. Downweighting a reading does not establish a sensor fault.

## Implementation and validation highlights

- NumPy implementations of CV-WNA and Singer motion models, Kalman filtering, Joseph-form covariance updates, innovation-based soft gating, and offline RTS smoothing.
- Configurable synthetic sensors with correlated position noise, intermittent observations, and random position outliers; paired experiments measure accuracy, coverage, and uncertainty-region area.
- A self-contained browser explorer with synchronized trajectory playback, uncertainty visualization, and quantitative analysis of precomputed runs.
- **52 mathematical/research tests**, including independent **Van Loan discretization**, **batch Gaussian conditioning for RTS smoothing**, and **causality checks** using changed future observations. [Validation methods and measured agreement](docs/validation.md).

## Study 1 — original route, fixed configurations

The 160-second route includes bends, loops, a U-turn, and a sharp corner. Evaluation uses a 0.1 s grid; position and velocity readings arrive every 0.5 s. Position noise has axis SDs 1.6/1.1 m and correlation 0.35; velocity SDs are 0.25/0.35 m/s. Position readings have a 1% probability of an additional Gaussian spike, SD 8 m per axis.

![Synthetic route, nine motion phases, and scheduled position outages](docs/assets/course-and-outages.png)

Position outages cover **[44, 56) s and [150, 156) s**; velocity remains available. The **30 paired seeds, 100–129**, represent sensor realizations on one route. All configurations receive identical observations, nominal sensor covariances, position/velocity prior, and gated-fusion update method. [Sensor inputs](docs/assets/sensor-inputs.png) · [Methodology](docs/methodology.md).

**CV-WNA** allows white-noise acceleration around constant-velocity motion; q controls its process intensity. **Singer** estimates correlated acceleration, which can represent persistent maneuvers. Study 1 tests CV q=2, 6, 18 m²/s³ and Singer acceleration SD 1 m/s² with correlation time 3 s. The q values are settings of one model family. **q=6 is a reference scale, not an optimal CV configuration**; q=2 is the strongest tested CV setting here.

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

RMSE columns are medians of per-seed 2D vector RMSEs; coverage is the mean of per-seed coverage fractions. **Outage RMSE uses only outage timestamps**, and is undefined for continuous positions. Singer reduces median outage RMSE by **14.7% versus q=6** and **7.3% versus q=2**. Its full-route RMSE is lower on 30/30 seeds against q=6, but on only **27/30 and 26/30 against q=2**. These are descriptive comparisons, without significance claims.

![Study 1 full-route position RMSE](docs/assets/model-position-rmse.png)

Singer's nominal 95% position regions contain truth at **94.8% / 95.0%** of timestamps; the tested CV settings cover about **98–99.5%**, indicating conservative uncertainty. These are **joint 2D regions at individual timestamps**, not a simultaneous confidence band for the route. Coverage measures uncertainty reliability, separately from accuracy; aggregate coverage can hide local miscalibration. Singer's velocity coverage is about 98%.

[Coverage figure](docs/assets/position-uncertainty-coverage.png) · [Outage-specific errors](docs/assets/outage-position-rmse.png) · [Paired-seed consistency](docs/assets/paired-seed-consistency.png) · [Full-precision results](docs/methodology.md).

## Study 2 — calibrated, held-out research extension

The [controlled study](docs/research-extension.md) uses constant velocity, smooth maneuvers, and abrupt finite maneuvers. Each family has one calibration path and two held-out paths. Nine candidates per model family are calibrated using seeds **200–209**; one global choice per family is frozen before testing seeds **300–319**. Test conditions have continuous positions or **6/20 s position outages**; velocity readings continue.

Selected CV **q=0.06** scores **0.661646 m**, versus **0.666673 m** for selected Singer (**SD=0.3 m/s², correlation time 9 s**). The score is an equally weighted mean of **18 per-path/per-availability median full-route RMSEs**, not a pooled timestamp RMSE. Original Singer still improves on original CV q=2/q=6 by **1.1%/7.4%**, but there is no consistent advantage over calibrated CV. Singer selects two grid boundaries; the declared grid was not expanded after inspecting results.

![Study 2 held-out model comparison across motion and position availability](docs/assets/research/heldout-model-comparison.png)

Both calibrated models achieve mean position coverage near 95% with similar uncertainty-region areas. The separate gating ablation pairs ordinary and gated fusion on identical recordings, sharing underlying noise draws between clean and contaminated conditions with frozen parameters: with injected spikes, median paired RMSE reductions are **0.041–0.079 m**, alongside the individual losses reported above. These findings concern the new held-out routes; they qualify the original fixed-configuration findings without replacing them.

[Trajectory families](docs/assets/research/trajectory-families.png) · [Calibration sensitivity](docs/assets/research/calibration-sensitivity.png) · [Coverage and sharpness](docs/assets/research/heldout-uncertainty-and-sharpness.png) · [Gating ablation](docs/assets/research/soft-gating-ablation.png) · [Predefined outage examples](docs/assets/research/predefined-outage-evolution.png) · [Protocol, full results, and interpretation](docs/research-extension.md).

## Interactive explorer and technical details

[Compact screenshot](docs/assets/interactive-explorer-compact.jpg) · [Full-page screenshot](docs/assets/interactive-explorer.jpg).

Inspect trajectories, errors, phase-specific metrics, uncertainty, seed comparisons, and prediction playback. Controls select recorded seeds, scenarios, fusion methods, filtered/smoothed views, and playback options. The default explorer shows **Singer with four fusion methods**: position only, velocity only, ordinary fusion, and gated fusion. Study 1's motion-model comparison is a separate notebook section; Study 2 uses a separate research runner. Browser controls explore precomputed runs; new model or sensor parameters require Python execution.

The numerical engine uses motion-model discretization, sequential velocity/position updates, and Joseph-form covariance updates. The soft innovation gate inflates position measurement covariance: surprising observations are **downweighted and still used**. Offline RTS smoothing uses future observations and freezes forward gate weights; both studies' primary comparisons use causal filtering. [Mathematics and implementation](docs/methodology.md).

## Reproducing the project

Python 3.10+ is the documented starting requirement; **Python 3.12.2** was tested. Other Python versions and dependency minimums were not verified. [Environment details and original asset reproduction](docs/reproduction.md).

**Interactive notebook and Study 1:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Open `kalman_filter_interactive_lab.ipynb` and choose **Run → Run All**. Keep `CONFIG` unchanged for Study 1; edit it and rerun Python for exploratory settings. After execution, export the standalone explorer from a new cell:

```python
lab['export']('kalman_exports')
```

Open `kalman_exports/kalman_explorer.html` in a modern browser; no Python backend is needed. The [original documentation exporter](docs/reproduction.md#regenerating-study-1-figures-and-results) executes the notebook and regenerates Study 1 artifacts.

**Controlled Study 2:** follow the [separate runner instructions](docs/research-extension.md#metrics-implementation-and-reproduction). They load validated notebook definitions once, calibrate before held-out evaluation, and write results/figures outside the checkout. Running the notebook alone does not reproduce Study 2 or change its frozen protocol. [Numerical agreement versus file/recording hashes](docs/research-extension.md#independent-reproduction-and-recording-hashes).

**Validation:** install `requirements-test.txt`, then run `python -m pytest -q tests`. The 52 tests exercise the actual notebook implementation and research workflow without rerunning either complete experiment.

## Limitations

Study 1 uses one fixed synthetic route; Study 2 uses three calibration and six held-out synthetic paths. Seeds represent sensor realizations, not independent trajectories. Shared noise streams across conditions and Study 2 variants create correlated comparisons; timestamps are also dependent. Finite calibration grids, fixed sensor assumptions, and continuously available velocity measurements limit generalizability. Singer's boundary selection does not establish an optimum beyond the tested grid. Neither study has independent real-world sensor validation or supports broad statistical-significance claims.

Coverage can hide local miscalibration; soft-gate covariance is an approximate uncertainty model. Offline smoothing cannot supply causal estimates at the original timestamp. Mathematical validation establishes properties within tested domains, not real-world performance or production/safety-critical readiness.

## References and repository map

[Kalman (1960), recursive linear estimation](https://doi.org/10.1115/1.3662552) · [Singer (1970), correlated acceleration model](https://doi.org/10.1109/TAES.1970.310128) · [Rauch, Tung & Striebel (1965), offline smoothing](https://doi.org/10.2514/3.3166).

- `kalman_filter_interactive_lab.ipynb` — self-contained scientific implementation, explanations, explorer, and Study 1.
- `scripts/export_docs.py` — notebook execution and original asset/result export.
- `research/` — frozen Study 2 protocol, experiment/plot scripts, and full-precision results.
- `docs/assets/` — figures, browser screenshots, and prediction GIF; Study 2 figures in `docs/assets/research/`.
- `docs/results/` — original benchmark CSVs, configuration, and historical provenance.
- `docs/` — methodology, reproduction, mathematical validation, research report, and historical deployment assessment. Deployment is not part of the project.
- `tests/`, `requirements-test.txt` — mathematical/research validation; `requirements.txt` — runtime dependencies.
- `.gitignore`, [LICENSE](LICENSE) — local artifact exclusions and MIT license.
