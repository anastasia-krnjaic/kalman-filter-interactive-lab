"""Analytical joint regions and deliberately nonuniform controlled errors."""

import numpy as np
import pytest
from scipy.stats import chi2

from notebook_loader import load_notebook


@pytest.mark.parametrize("probability", [0.5, 0.95, 0.99])
@pytest.mark.parametrize("angle", [0.0, 0.73, -0.46])
def test_joint_position_ellipse(probability, angle):
    api = load_notebook()
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    variances = np.array([9.0, 0.25])
    covariance = rotation @ np.diag(variances) @ rotation.T
    result = api["joint_position_ellipse"](covariance, probability)
    quantile = chi2.ppf(probability, df=2)
    axes = np.sqrt(variances * quantile)
    np.testing.assert_allclose(result["semi_axes"], axes, rtol=2e-14, atol=2e-14)
    theta = result["angle_radians"]
    direction = np.array([np.cos(theta), np.sin(theta)])
    np.testing.assert_allclose(np.outer(direction, direction),
                               np.outer(rotation[:, 0], rotation[:, 0]), rtol=0, atol=2e-14)
    assert result["gaussian_probability"] == probability
    # Both major/minor endpoints must lie on the same joint chi-square boundary.
    perpendicular = np.array([-direction[1], direction[0]])
    endpoints = np.array([direction * result["semi_axes"][0], perpendicular * result["semi_axes"][1]])
    distances = np.einsum("ij,ji->i", endpoints, np.linalg.solve(covariance, endpoints.T))
    np.testing.assert_allclose(distances, quantile, rtol=3e-14, atol=3e-14)
    print(f"Ellipse p={probability}, angle={angle}: max |axis error|="
          f"{np.max(np.abs(result['semi_axes'] - axes)):.3e}, "
          f"max |chi-square boundary error|={np.max(np.abs(distances - quantile)):.3e}")


def test_degenerate_valid_position_covariance():
    result = load_notebook()["joint_position_ellipse"](np.diag([4.0, 0.0]))
    np.testing.assert_allclose(result["semi_axes"], [2 * np.sqrt(chi2.ppf(0.95, 2)), 0], atol=1e-14)


def test_vector_rmse_coverage_outage_and_phase_metrics():
    api = load_notebook()
    time = np.array([0.1, 0.5, 1.0, 1.5, 2.0, 2.5])
    position_error = np.array([[0, 0], [1, 1], [6, 0], [0, 3], [2, -1], [0.1, 0.2]])
    velocity_error = np.array([[0, 0], [0.5, 0], [0, 0.5], [2, 0], [0, 2], [0.1, -0.1]])
    truth = np.column_stack([time, -time, time / 2, -time / 3])
    state = np.column_stack([truth[:, :2] + position_error, truth[:, 2:] + velocity_error, np.zeros((6, 2))])
    covariance = np.broadcast_to(np.eye(6), (6, 6, 6)).copy()
    covariance[:, :2, :2] = [[4, 1.2], [1.2, 1]]
    covariance[:, 2:4, 2:4] = [[0.25, -0.05], [-0.05, 0.36]]
    data = dict(time=time, truth=truth, outage_windows=[(0.5, 1.5)],
                scheduled=np.ones(6, bool), missing=np.array([False, True, True, False, False, False]),
                spikes=np.array([False, False, False, True, False, False]),
                scenario="controlled", seed=0,
                phases=[dict(name="first", start=0, end=1), dict(name="second", start=1, end=2.5)])
    result = dict(updated=state, P_updated=covariance, method="controlled", uses_position=True,
                  position_flagged=np.array([False, False, False, True, False, False]),
                  position_status=np.array(["accepted", "missing", "missing", "downweighted", "accepted", "accepted"]))
    metrics = api["summarize"](result, data)
    # Explicit sums avoid accidentally testing scalar-coordinate RMSE instead
    # of the documented 2D vector magnitude RMSE (a factor sqrt(2) apart).
    position_squared = position_error[:, 0] ** 2 + position_error[:, 1] ** 2
    velocity_squared = velocity_error[:, 0] ** 2 + velocity_error[:, 1] ** 2
    expected_position = np.sqrt(position_squared.sum() / len(time))
    expected_velocity = np.sqrt(velocity_squared.sum() / len(time))
    assert metrics["rmse"] == pytest.approx(expected_position, rel=0, abs=1e-14)
    assert metrics["velocity_rmse"] == pytest.approx(expected_velocity, rel=0, abs=1e-14)
    assert metrics["outage_rmse"] == pytest.approx(np.sqrt(position_squared[[1, 2]].mean()), rel=0, abs=1e-14)
    np.testing.assert_array_equal(api["interval_mask"](time, [(0.5, 1.5)]), [False, True, True, False, False, False])
    masks = [np.array([True, True, True, False, False, False]), np.array([False, False, False, True, True, True])]
    # Closed 2x2 quadratic forms independently account for correlation.
    pos_d2 = (position_error[:, 0] ** 2 - 2.4 * position_error[:, 0] * position_error[:, 1]
              + 4 * position_error[:, 1] ** 2) / (4 - 1.2 ** 2)
    vel_d2 = (0.36 * velocity_error[:, 0] ** 2 + 0.1 * velocity_error[:, 0] * velocity_error[:, 1]
              + 0.25 * velocity_error[:, 1] ** 2) / (0.25 * 0.36 - 0.05 ** 2)
    cutoff = chi2.ppf(0.95, df=2)
    assert metrics["coverage95"] == np.mean(pos_d2 <= cutoff)
    assert metrics["velocity_coverage95"] == np.mean(vel_d2 <= cutoff)
    for phase, mask in zip(data["phases"], masks):
        np.testing.assert_array_equal(api["phase_mask"](time, phase), mask)
        name = phase["name"]
        assert metrics["phase_rmse"][name] == pytest.approx(np.sqrt(position_squared[mask].mean()), rel=0, abs=1e-14)
        assert metrics["phase_velocity_rmse"][name] == pytest.approx(np.sqrt(velocity_squared[mask].mean()), rel=0, abs=1e-14)
        assert metrics["phase_coverage95"][name] == np.mean(pos_d2[mask] <= cutoff)
        assert metrics["phase_velocity_coverage95"][name] == np.mean(vel_d2[mask] <= cutoff)
    assert metrics["position_total"] == 4
    assert metrics["spike_total"] == metrics["spike_downweighted"] == 1
    assert metrics["gaussian_total"] == 3
    assert metrics["gaussian_downweighted"] == 0
    assert metrics["p95_error"] == pytest.approx(np.percentile(np.sqrt(position_squared), 95), rel=0, abs=1e-14)
    assert metrics["max_error"] == 6
    no_outage = api["summarize"](result, {**data, "outage_windows": []})
    assert np.isnan(no_outage["outage_rmse"])
    assert np.isnan(api["rmse"]([]))
    evaluated_truth = np.column_stack([truth, np.zeros((6, 2))])
    override = api["summarize"](result, data, mode="controlled override", states=evaluated_truth, covariances=covariance)
    assert override["rmse"] == override["velocity_rmse"] == 0
    assert override["coverage95"] == override["velocity_coverage95"] == 1
    assert override["mode"] == "controlled override"
    print(f"Metrics: |position RMSE error|={abs(metrics['rmse'] - expected_position):.3e}, "
          f"|velocity RMSE error|={abs(metrics['velocity_rmse'] - expected_velocity):.3e}; "
          "full/phase coverage and outage boundaries exactly matched")
