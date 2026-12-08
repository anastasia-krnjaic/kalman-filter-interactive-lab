# Kalman Filter Interactive Lab

**How does the motion model affect tracking accuracy and uncertainty when position and velocity measurements are noisy, intermittent, or occasionally corrupted?**

A reproducible computational study and interactive educational laboratory for 2D state estimation and sensor fusion. The [notebook](kalman_filter_interactive_lab.ipynb) connects motion modeling, Kalman filtering, offline smoothing, and quantitative evaluation on synthetic data.

![Recorded Prediction movie: Singer gated fusion, seed 100, position outages, causal filtering](docs/assets/prediction-movie.gif)

**Prediction movie:** Singer · gated fusion · position outages · seed 100 · causal filtering (offline smoothing off). The full route plays at 8× with position readings and pointwise uncertainty enabled. The synchronized trajectory, error plot, time cursor, maneuver, and measurement status replay **precomputed synthetic estimates**; the browser does not perform live numerical estimation. [Full-size GIF and recording details](docs/reproduction.md#prediction-movie-recording).

## Research questions and key findings

- How do CV-WNA and correlated acceleration models compare on a maneuvering route?
- What changes when position measurements disappear while velocity measurements continue?
- Do nominal 95% uncertainty regions match observed errors?

The default benchmark was reproduced with **30 paired sensor realizations, seeds 100–129**, on the **same underlying route**. Every configuration uses causal gated fusion. RMSE measures estimation error; smaller is better.

**Main findings on this route:**

- **Position accuracy:** Singer reduced median full-trajectory RMSE by **10.0% / 9.6% versus reference q=6**, and **2.3% / 3.2% versus q=2**, the strongest tested CV-WNA setting (continuous positions / position outages).
- **During outages:** Singer reduced median outage-specific position RMSE by **14.7% versus q=6** and **7.3% versus q=2**. These gains concern only the missing-position windows.
- **Uncertainty calibration:** Singer's nominal 95% position regions contained the true position at **94.8% / 95.0%** of evaluated timestamps—close to the intended 95 out of 100. The tested CV settings contained truth more often, about **98–99.5%**, indicating conservative coverage. Coverage describes uncertainty reliability, separately from estimation accuracy.

## Implementation highlights

- NumPy implementations of CV-WNA and Singer motion models, Kalman filtering, innovation-based soft gating, and offline RTS smoothing.
- Configurable synthetic sensor experiments with correlated measurement noise, intermittent observations, and random position outliers.
- Paired numerical experiments evaluating estimation accuracy, robustness to position outages, and empirical uncertainty calibration.
- A self-contained browser explorer with synchronized trajectory playback, uncertainty visualization, and quantitative performance analysis.

## Experimental setup

The 160-second route includes bends, loops, a U-turn, and a sharp corner. Simulation runs at 0.1 s; position and velocity readings arrive every 0.5 s. Gaussian position noise has axis SDs 1.6/1.1 m and correlation 0.35; velocity SDs are 0.25/0.35 m/s. Position readings have a 1% probability of an additional zero-mean Gaussian spike, SD 8 m per axis.

![Synthetic route, nine motion phases, and scheduled position outages](docs/assets/course-and-outages.png)

Position outages cover **[44, 56) s and [150, 156) s**; velocity remains available. Each model receives identical measurements for each scenario/seed, the same nominal sensor covariances, common position/velocity prior, and measurement-update method. Noise is drawn before outage masking. [Actual sensor-input figure](docs/assets/sensor-inputs.png) · [Full protocol](docs/methodology.md).

## Motion models and quantitative results

**CV-WNA** estimates position and velocity; white-noise acceleration allows departures from constant velocity. Its process intensity q is tested at 2, 6, and 18 m²/s³. **Singer** also estimates acceleration, allowing maneuvers to persist with a 3 s correlation time and stationary acceleration SD 1 m/s². The reference q=6 follows the integrated acceleration autocovariance scale, not exact equivalence between models.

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

RMSE columns are medians of per-seed 2D vector RMSEs; coverage is the mean of per-seed coverage fractions. Position/velocity RMSE and coverage use the full trajectory. **Outage RMSE uses only timestamps inside the outages**; it is undefined for continuous positions. [Full-precision results and definitions](docs/methodology.md).

Singer won the full-trajectory comparison on 30/30 seeds against q=6 in each scenario, but only **27/30 and 26/30 against q=2**. These are descriptive paired comparisons, without a statistical significance claim. q=6 is a reference scale, **not an optimal baseline**; the three q values are settings of one model family.

![Full-trajectory position RMSE for every model configuration and both scenarios](docs/assets/model-position-rmse.png)

![Empirical joint 2D position coverage and nominal 95% reference](docs/assets/position-uncertainty-coverage.png)

Coverage concerns **joint 2D position regions at individual timestamps**, not a simultaneous confidence band for the whole trajectory. Singer's aggregate coverage is near 95%; all tested CV settings overcover. Calibration and accuracy are separate: near-nominal coverage does not establish small errors or calibration in every maneuver. Singer's velocity coverage is about 98%, so its uncertainty is not uniformly calibrated across state components.

![Position RMSE restricted to the scheduled outage windows](docs/assets/outage-position-rmse.png)

The gains are specific to this route and these settings. [Paired-seed consistency](docs/assets/paired-seed-consistency.png) shows that Singer does not win every comparison against q=2.

## Interactive explorer

[Compact explorer screenshot](docs/assets/interactive-explorer-compact.jpg) · [Full-page explorer screenshot](docs/assets/interactive-explorer.jpg).

Inspect trajectories, errors, phase-specific metrics, uncertainty regions, seed comparisons, and prediction playback. Browser controls select recorded seeds, scenarios, fusion methods, filtered/smoothed views, and display/playback options.

The default explorer shows **Singer with four sensor-fusion methods**: position only, velocity only, ordinary fusion, and gated fusion. The four-configuration **motion-model benchmark is a separate notebook section**. Browser controls explore precomputed runs; change `CONFIG` and rerun Python to change model or sensor assumptions.

## Technical implementation details

NumPy implements CV-WNA discretization, Singer's exponential transition and integrated process covariance, sequential velocity/position updates, and Joseph-form covariance updates. The soft innovation gate inflates position measurement covariance: surprising observations are **downweighted, still used**, and not confirmed sensor faults. Offline RTS smoothing uses future observations and holds forward gate weights fixed; it is separate from the causal benchmark. [Mathematics and implementation details](docs/methodology.md) · [Independent mathematical validation](docs/validation.md).

## Reproducing the results

Python 3.10+ is the documented starting requirement; Phase 1 verified **Python 3.12.2** in a fresh environment with [requirements.txt](requirements.txt). Other Python versions and minimum dependency versions were not tested. [Exact tested versions](docs/results/reproduction.json).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Open `kalman_filter_interactive_lab.ipynb` and choose **Run → Run All**. Keep `CONFIG` unchanged to reproduce the tables. To explore other settings, edit that first configuration cell and rerun the notebook.

After execution, export the existing standalone explorer from a new notebook cell:

```python
lab['export']('kalman_exports')
```

Open `kalman_exports/kalman_explorer.html` in a modern browser. It needs no Python backend. To execute every notebook code cell and regenerate the documentation figures/CSV files:

```bash
python scripts/export_docs.py --work-dir /tmp/kalman-docs
```

[Asset generation and validation](docs/reproduction.md) · [Historical deployment assessment](docs/deployment.md). No public deployment is included.

## Limitations

Synthetic data, one route, and fixed model/sensor assumptions limit generalizability. The 30 seeds are sensor realizations, not independent trajectories. No real sensor recordings provide independent validation. Soft gating gives an approximate uncertainty model; aggregate coverage can hide local miscalibration. Offline smoothing cannot supply causal estimates at the original timestamp. This is a research/educational study with no production or safety-critical deployment claims. No parameter tuning or benchmark expansion was performed in Phase 1.

## References and repository map

[Kalman (1960), recursive linear estimation](https://doi.org/10.1115/1.3662552) · [Singer (1970), correlated acceleration model](https://doi.org/10.1109/TAES.1970.310128) · [Rauch, Tung & Striebel (1965), offline smoothing](https://doi.org/10.2514/3.3166).

- `kalman_filter_interactive_lab.ipynb` — scientific implementation, explanations, saved outputs, explorer, benchmark.
- `scripts/export_docs.py` — executes the notebook and exports presentation assets without duplicating its numerical engine.
- `docs/assets/` — six scientific figures, compact/full-page browser screenshots, and the recorded prediction GIF.
- `docs/results/` — full-precision per-seed/summary CSVs, default configuration, and execution provenance.
- `docs/` — public methodology, reproducibility instructions, and deployment assessment.
- `requirements.txt`, `.gitignore`, [LICENSE](LICENSE) — dependencies, local artifact exclusions, and MIT license.
