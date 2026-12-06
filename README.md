# Kalman Filter Interactive Lab

An offline, interactive Jupyter notebook for exploring how a Kalman filter estimates 2D motion from noisy position and velocity measurements.

The experiment follows a synthetic route with bends, loops, a U-turn, and a sharp corner. It lets you inspect four sensor-fusion approaches on the same recordings:

- **Position only**
- **Velocity only**
- **Ordinary fusion**
- **Gated fusion**, which reduces the influence of surprising position readings without discarding them

You can also switch between two motion models: **constant velocity with white-noise acceleration (CV-WNA)** and the **Singer acceleration model**.

## Getting started

### 1. Requirements

- Python 3.10 or newer
- JupyterLab

### 2. Install dependencies

From the repository directory, run:

```bash
python -m pip install -r requirements.txt
```

### 3. Launch JupyterLab

```bash
jupyter lab
```

Open `kalman_filter_interactive_lab.ipynb`, then choose **Run → Run All**. The first settings cell (`CONFIG`) is the main place to change experiment parameters.

The notebook is self-contained. It generates its route and sensor recordings locally; no external datasets, APIs, cloud services, or proprietary packages are needed.

## What you can explore

- Change position and velocity sensor update intervals.
- Turn velocity measurements on or off.
- Compare continuous position updates with periods when position fixes are unavailable.
- Enable or disable soft outlier handling and adjust its gate probability.
- Switch between CV-WNA and Singer motion models.
- Change the CV-WNA process-noise intensity and Singer acceleration assumptions.
- Inspect position and velocity errors, uncertainty regions, and offline smoothing.
- Replay saved estimates in synchronized views.
- Compare both motion models across paired random seeds and two sensor-availability scenarios.

## The two motion models

### CV-WNA baseline

The baseline estimates position and velocity. Its deterministic motion model assumes constant velocity, while a continuous-time white-acceleration process-noise model allows velocity to change between measurements. The process-noise intensity is `q` (`cv_acceleration_spectral_density_m2_s3`). Larger `q` allows more unmodelled acceleration and makes uncertainty grow faster during gaps.

The benchmark checks three pre-declared values (`q = 2`, `6`, and `18`) as a sensitivity analysis. They are settings of one model family, not three separate algorithms.

### Singer model

Singer estimates position, velocity, and acceleration. Acceleration is modelled as a temporally correlated process: it tends to persist for a while and gradually decay. Its main parameters are:

- `acceleration_sd_mps2`: stationary standard deviation of modelled acceleration on each axis.
- `acceleration_correlation_s`: acceleration memory time. A larger value means acceleration tends to persist longer.

These are model assumptions, not acceleration measurements or sensor-noise settings.

## How to read the comparison

Section 4 compares the models using the same synthetic sensor recordings, initial prior, sensor-noise assumptions, and measurement-fusion method. It presents the results visually and explains them in plain language.

In the default experiment, Singer performs **somewhat better** than the CV-WNA baseline on the tested route, including during simulated position outages. The difference is useful but not overwhelming. The comparison also checks whether the models' predicted 95% uncertainty regions match the observed errors. The conclusion should be read as a result for this simulator and these declared settings—not as evidence that Singer is always better.

Lower RMSE means smaller estimation error. Empirical coverage near 95% means the predicted 95% regions contain the true state about 95% of the time across the evaluated samples. Coverage substantially above 95% indicates conservative (wider) regions; coverage below 95% suggests regions that are too narrow on average. Accuracy and uncertainty calibration should be considered together.

## Dependencies

The notebook uses:

- NumPy
- Matplotlib
- pandas
- IPython
- JupyterLab

Install the dependencies with `python -m pip install -r requirements.txt`.

## Scope and limitations

This is an educational demonstration based on synthetic data. Because the simulator provides ground truth, the notebook can calculate estimation errors and empirical uncertainty coverage. Real recordings often do not provide ground truth; they require independent validation, realistic sensor models, careful time synchronization, and testing on representative data.

The results are specific to the simulated route, sensor assumptions, model parameters, and tested seeds. They are not a universal ranking of motion models. This notebook is not intended for safety-critical deployment.
