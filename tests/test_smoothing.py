"""RTS checked against joint Gaussian conditioning, not another RTS recursion."""

import numpy as np
import pytest
from scipy.linalg import block_diag

from notebook_loader import load_notebook


def batch_condition(initial_mean, initial_covariance, transitions, noises, observations):
    """Form the complete state/observation joint law and condition once.

    observations contains (time index, H, z, R). The state prior may be
    singular; the observation covariance remains positive definite through R.
    """
    n, dimension = len(transitions), len(initial_mean)
    means = np.empty((n, dimension))
    covariance = np.zeros((n, dimension, n, dimension))
    previous_mean, previous_covariance = initial_mean, initial_covariance
    for k, (transition, noise) in enumerate(zip(transitions, noises)):
        means[k] = transition @ previous_mean
        covariance[k, :, k, :] = transition @ previous_covariance @ transition.T + noise
        for j in range(k):
            covariance[k, :, j, :] = transition @ covariance[k - 1, :, j, :]
            covariance[j, :, k, :] = covariance[k, :, j, :].T
        previous_mean, previous_covariance = means[k], covariance[k, :, k, :]
    prior = covariance.reshape(n * dimension, n * dimension)
    if not observations:
        return means, np.array([covariance[k, :, k, :] for k in range(n)])
    rows, readings, noise_blocks = [], [], []
    for k, observation, reading, noise in observations:
        row = np.zeros((len(reading), n * dimension))
        row[:, k * dimension:(k + 1) * dimension] = observation
        rows.append(row)
        readings.append(reading)
        noise_blocks.append(noise)
    observation = np.vstack(rows)
    sensor_covariance = block_diag(*noise_blocks)
    cross = prior @ observation.T
    innovation_covariance = observation @ cross + sensor_covariance
    conditioned_mean = means.ravel() + cross @ np.linalg.solve(
        innovation_covariance, np.concatenate(readings) - observation @ means.ravel())
    conditioned_covariance = prior - cross @ np.linalg.solve(innovation_covariance, cross.T)
    blocks = [conditioned_covariance[k * dimension:(k + 1) * dimension,
                                     k * dimension:(k + 1) * dimension] for k in range(n)]
    return conditioned_mean.reshape(n, dimension), np.array(blocks)


@pytest.mark.parametrize("model", ["singer", "cv_white_noise"])
@pytest.mark.parametrize("method", ["Ordinary fusion", "Gated fusion"])
def test_rts_matches_batch_conditioning(model, method):
    api = load_notebook()
    config = dict(api["CONFIG"])
    elapsed = np.array([0.13, 0.8, 0.25, 1.1])  # Different F at every step exposes indexing errors.
    positions = np.array([[0.1, -0.2], [30.0, -25.0], [np.nan, np.nan], [0.7, 0.5]])
    velocities = np.array([[0.2, -0.1], [np.nan, np.nan], [0.3, 0.4], [-0.1, 0.2]])
    initial_mean = np.array([0.3, -0.2, 0.1, 0.4, 0.0, 0.0])
    factor = np.eye(6)
    factor[2, 0], factor[3, 1], factor[4, 2] = 0.2, -0.3, 0.1
    initial_covariance = factor @ factor.T
    if model == "cv_white_noise":
        initial_covariance[4:, :] = initial_covariance[:, 4:] = 0
    forward = api["run_filter"](
        positions, velocities, np.ones(4, bool), np.ones(4, bool), elapsed,
        method=method, config=config, initial_state=initial_mean,
        initial_covariance=initial_covariance, motion_model=model)
    original = {key: value.copy() for key, value in forward.items() if isinstance(value, np.ndarray)}
    matrices = [api["motion_matrices"](dt, motion_model=model) for dt in elapsed]
    observations = []
    for k in range(4):
        if np.isfinite(velocities[k]).all():
            observations.append((k, api["velocity_observation"], velocities[k],
                                 api["velocity_noise_covariance"](config)))
        if np.isfinite(positions[k]).all():
            # Conditioning on weights chosen by the forward pass is the stated
            # approximation; it is not an exact posterior for adaptive gating.
            observations.append((k, api["position_observation"], positions[k],
                                 api["position_noise_covariance"](config) / forward["position_weight"][k]))
    reference_mean, reference_covariance = batch_condition(
        initial_mean, initial_covariance, [item[0] for item in matrices],
        [item[1] for item in matrices], observations)
    smooth = api["conditional_rts_smooth"](forward)
    # Four small, well-conditioned observation blocks: errors should be near
    # roundoff. The 3e-11 allowance covers solve/pseudoinverse accumulation.
    np.testing.assert_allclose(smooth["smoothed"], reference_mean, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(smooth["P_smoothed"], reference_covariance, rtol=3e-11, atol=3e-11)
    np.testing.assert_array_equal(smooth["smoothed"][-1], forward["updated"][-1])
    np.testing.assert_array_equal(smooth["P_smoothed"][-1], forward["P_updated"][-1])
    for key, value in original.items():
        np.testing.assert_array_equal(forward[key], value)
    for filtered, smoothed in zip(forward["P_updated"], smooth["P_smoothed"]):
        np.testing.assert_allclose(smoothed, smoothed.T, rtol=0, atol=1e-13)
        assert np.linalg.eigvalsh(smoothed).min() >= -3e-11
        assert np.linalg.eigvalsh(filtered - smoothed).min() >= -3e-11
    if model == "cv_white_noise":
        np.testing.assert_array_equal(smooth["smoothed"][:, 4:], 0)
        np.testing.assert_array_equal(smooth["P_smoothed"][:, 4:, :], 0)
    if method == "Gated fusion":
        assert np.any(forward["position_weight"] < 1)
        assert "held fixed" in smooth["smoothing_note"]
    print(f"RTS {model}/{method}: max |mean error|="
          f"{np.max(np.abs(smooth['smoothed'] - reference_mean)):.3e}, "
          f"max |covariance error|={np.max(np.abs(smooth['P_smoothed'] - reference_covariance)):.3e}")


@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize("model", ["singer", "cv_white_noise"])
def test_rts_without_observations(count, model):
    api = load_notebook()
    missing = np.full((count, 2), np.nan)
    forward = api["run_filter"](missing, missing, np.ones(count, bool), np.ones(count, bool),
                                np.linspace(0.1, 0.7, count), motion_model=model)
    smooth = api["conditional_rts_smooth"](forward)
    # No future information: smoothing leaves the predictive law unchanged.
    np.testing.assert_allclose(smooth["smoothed"], forward["updated"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(smooth["P_smoothed"], forward["P_updated"], rtol=0, atol=1e-13)


def test_single_observed_state_is_unchanged():
    api = load_notebook()
    forward = api["run_filter"]([[0.4, -0.7]], [[0.2, 0.1]], [True], [True], [0.23])
    smooth = api["conditional_rts_smooth"](forward)
    np.testing.assert_array_equal(smooth["smoothed"], forward["updated"])
    np.testing.assert_array_equal(smooth["P_smoothed"], forward["P_updated"])
