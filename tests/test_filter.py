"""Independent Gaussian conditioning and causal sensor-handling checks.

Small, well-conditioned examples use 2e-12 relative / 2e-13 absolute
tolerances: comfortably above float64 roundoff accumulated by the solves,
and far below any physically meaningful state or covariance discrepancy.
Adaptive gate covariances are checked conditionally on their frozen weights,
not interpreted as exact unconditional Gaussian posteriors.
"""
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from notebook_loader import load_notebook


@pytest.fixture(scope="module")
def lab():
    return load_notebook()


def gaussian_condition(mean, covariance, observation, noise, value):
    """Information-form Gaussian conditioning, independent of Joseph code."""
    precision = np.linalg.inv(covariance)
    noise_precision = np.linalg.inv(noise)
    posterior = np.linalg.inv(precision + observation.T @ noise_precision @ observation)
    updated = posterior @ (precision @ mean + observation.T @ noise_precision @ value)
    return updated, posterior


def check_covariances(covariances):
    assert np.isfinite(covariances).all()
    assert_allclose(covariances, np.swapaxes(covariances, -1, -2), rtol=0, atol=2e-13)
    # Roundoff tolerance scales with the matrix norm; zero CV slots are allowed.
    eigenvalues = np.linalg.eigvalsh(covariances)
    scale = np.maximum(1, np.linalg.norm(covariances, axis=(-2, -1)))
    assert np.all(eigenvalues[..., 0] >= -2e-13 * scale)


@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "correlated-multivariate"])
def test_prediction_diagnostics_and_joseph_update(lab, scalar):
    if scalar:
        m, p, f, q = np.array([2.]), np.array([[3.]]), np.array([[1.2]]), np.array([[.4]])
        h, r, y = np.array([[.7]]), np.array([[.6]]), np.array([-1.])
    else:
        m = np.array([1., -2., .3])
        p = np.array([[2., .3, .2], [.3, 1., -.1], [.2, -.1, .7]])
        f = np.array([[1., 0., .3], [0., 1., -.2], [0., 0., .8]])
        q = np.diag([.05, .03, .02])
        h = np.array([[1., 0., .2], [0., 1., -.1]])
        r = np.array([[.8, .25], [.25, .5]])
        y = np.array([2.5, -.8])
    mp, pp = lab["predict_state"](m, p, f, q)
    assert_allclose(mp, f @ m, rtol=0, atol=2e-15)
    assert_allclose(pp, f @ p @ f.T + q, rtol=0, atol=2e-15)
    expected, innovation, s, nis = lab["measurement_diagnostics"](mp, pp, y, h, r)
    assert_allclose(expected, h @ mp, rtol=0, atol=2e-15)
    assert_allclose(innovation, y - h @ mp, rtol=0, atol=2e-15)
    assert_allclose(s, h @ pp @ h.T + r, rtol=0, atol=2e-15)
    assert_allclose(nis, innovation @ np.linalg.inv(s) @ innovation, rtol=2e-12)
    actual_m, actual_p, gain = lab["correct_state"](mp, pp, innovation, s, h, r)
    ref_m, ref_p = gaussian_condition(mp, pp, h, r, y)
    assert_allclose(gain, pp @ h.T @ np.linalg.inv(s), rtol=2e-12, atol=2e-13)
    assert_allclose(actual_m, ref_m, rtol=2e-12, atol=2e-13)
    assert_allclose(actual_p, ref_p, rtol=2e-12, atol=2e-13)
    check_covariances(actual_p)
    print(f"Gaussian {'scalar' if scalar else 'multivariate'}: max mean error "
          f"{np.max(np.abs(actual_m-ref_m)):.3e}; covariance "
          f"{np.max(np.abs(actual_p-ref_p)):.3e}")


def test_sequential_position_velocity_equals_joint(lab):
    # Independent sensor noises; prior has cross-state correlations.
    a = np.array([[2., .1, .2, 0., .1, 0.], [0., 1.5, 0., .3, 0., .1],
                  [0., 0., 1., .1, .2, 0.], [0., 0., 0., 1., 0., .2],
                  [0., 0., 0., 0., .7, .1], [0., 0., 0., 0., 0., .8]])
    p, m = a @ a.T, np.arange(6) * .1
    hp, hv = lab["position_observation"], lab["velocity_observation"]
    rp, rv = lab["position_noise_covariance"](), lab["velocity_noise_covariance"]()
    assert rp[0, 1] != 0
    yp, yv = np.array([1.2, -.7]), np.array([.8, -.4])
    h = np.vstack([hv, hp])
    r = np.zeros((4, 4)); r[:2, :2] = rv; r[2:, 2:] = rp
    ref_m, ref_p = gaussian_condition(m, p, h, r, np.r_[yv, yp])
    actual_m, actual_p = m.copy(), p.copy()
    for observation, noise, value in [(hv, rv, yv), (hp, rp, yp)]:
        _, innovation, s, _ = lab["measurement_diagnostics"](actual_m, actual_p, value, observation, noise)
        actual_m, actual_p, _ = lab["correct_state"](actual_m, actual_p, innovation, s, observation, noise)
    assert_allclose(actual_m, ref_m, rtol=2e-12, atol=2e-13)
    assert_allclose(actual_p, ref_p, rtol=2e-12, atol=2e-13)
    print(f"Sequential/joint: max mean error {np.max(np.abs(actual_m-ref_m)):.3e}; "
          f"covariance {np.max(np.abs(actual_p-ref_p)):.3e}")
    # Exercise the actual run_filter wiring as well as its correction primitive.
    result = run(lab, [yp], [yv], dt=[.13], vs=[True],
                 method="Ordinary fusion", initial_state=m, initial_covariance=p)
    joint_m, joint_p = gaussian_condition(result["predicted"][0], result["P_pred"][0],
                                         h, r, np.r_[yv, yp])
    assert_allclose(result["updated"][0], joint_m, rtol=2e-12, atol=2e-13)
    assert_allclose(result["P_updated"][0], joint_p, rtol=2e-12, atol=2e-13)


def run(lab, positions, velocities=None, dt=None, ps=None, vs=None, **kwargs):
    positions = np.asarray(positions, float)
    n = len(positions)
    velocities = np.full((n, 2), np.nan) if velocities is None else np.asarray(velocities, float)
    return lab["run_filter"](
        positions, velocities, np.ones(n, bool) if ps is None else ps,
        np.zeros(n, bool) if vs is None else vs,
        np.full(n, .1) if dt is None else dt, **kwargs)


@pytest.mark.parametrize("innovation_scale", [.1, 30.], ids=["below-gate", "above-gate"])
def test_soft_gate_conditional_update(lab, innovation_scale):
    from scipy.stats import chi2
    value = np.array([innovation_scale, -.7 * innovation_scale])
    observations = dict(positions=[value], velocities=[[.3, -.1]], vs=[True])
    result = run(lab, **observations)
    ordinary = run(lab, **observations, method="Ordinary fusion")
    threshold = chi2.ppf(lab["CONFIG"]["gate_probability"], df=2)
    assert_allclose(result["gate_threshold"], threshold, rtol=2e-15)
    m, p = result["before_position"][0], result["P_before_position"][0]
    h, r = lab["position_observation"], lab["position_noise_covariance"]()
    innovation = value - h @ m
    s = h @ p @ h.T + r
    nis = innovation @ np.linalg.inv(s) @ innovation
    weight = min(1., threshold / nis)
    assert_allclose(result["position_nis"][0], nis, rtol=2e-12)
    assert_allclose(result["position_S"][0], s, rtol=2e-12)
    assert_allclose(result["position_weight"][0], weight, rtol=2e-12)
    ref_m, ref_p = gaussian_condition(m, p, h, r / weight, value)
    assert_allclose(result["updated"][0], ref_m, rtol=2e-12, atol=2e-13)
    assert_allclose(result["P_updated"][0], ref_p, rtol=2e-12, atol=2e-13)
    if innovation_scale < 1:
        assert result["position_status"][0] == "accepted"
        assert_array_equal(result["updated"], ordinary["updated"])
        assert_array_equal(result["P_updated"], ordinary["P_updated"])
    else:
        assert 0 < weight < 1
        assert result["position_status"][0] == "downweighted"
        assert np.linalg.norm(result["updated"][0] - m) > 0
        assert np.linalg.norm(result["updated"][0] - m) < np.linalg.norm(ordinary["updated"][0] - m)
        disabled = run(lab, **observations, config={"outlier_handling_enabled": False})
        assert disabled["position_status"][0] == "accepted"
        assert disabled["position_weight"][0] == 1
        assert_array_equal(disabled["updated"], ordinary["updated"])
        assert_array_equal(disabled["P_updated"], ordinary["P_updated"])
    print(f"Soft gate scale={innovation_scale:g}: NIS={nis:.12g}, weight={weight:.12g}, "
          f"max conditional covariance error={np.max(np.abs(result['P_updated'][0]-ref_p)):.3e}")


@pytest.mark.parametrize("model", ["singer", "cv_white_noise"])
def test_missing_observations_irregular_elapsed_times_and_status(lab, model):
    p = [[np.nan, np.nan], [np.nan, np.nan], [.1, -.2], [80., -60.]]
    v = [[np.nan, np.nan], [np.nan, np.nan], [.02, -.01], [.03, .01]]
    dt = [.07, .13, .31, .11]
    schedule = [False, True, True, True]
    result = run(lab, p, v, dt, schedule, schedule, motion_model=model)
    assert list(result["position_status"]) == ["not scheduled", "missing", "accepted", "downweighted"]
    assert list(result["velocity_status"]) == ["not scheduled", "missing", "accepted", "accepted"]
    assert_array_equal(result["updated"][:2], result["predicted"][:2])
    assert_array_equal(result["P_updated"][:2], result["P_pred"][:2])
    for i, elapsed in enumerate(dt):
        f, q = lab["motion_matrices"](elapsed, motion_model=model)
        assert_allclose(result["transitions"][i], f, rtol=0, atol=0)
        if i:
            assert_allclose(result["predicted"][i], f @ result["updated"][i-1], rtol=2e-12, atol=2e-13)
            assert_allclose(result["P_pred"][i], f @ result["P_updated"][i-1] @ f.T + q,
                            rtol=2e-12, atol=2e-13)
    for name in ["P_pred", "P_before_position", "P_updated"]:
        check_covariances(result[name])
    position_only = run(lab, p, v, dt, schedule, schedule, method="Position only", motion_model=model)
    velocity_only = run(lab, p, v, dt, schedule, schedule, method="Velocity only", motion_model=model)
    assert set(position_only["velocity_status"]) == {"disabled"}
    assert set(velocity_only["position_status"]) == {"disabled"}
    no_velocity = run(lab, p, v, dt, schedule, schedule, config={"velocity_enabled": False}, motion_model=model)
    assert set(no_velocity["velocity_status"]) == {"disabled"}


def test_compare_filters_causal_and_without_privileged_labels(lab):
    # A small valid sensor record; simulation/evaluation-only fields are traps.
    data = {"config": lab["CONFIG"], "position": np.array([[.2, -.1], [.4, .2], [3., -2.], [.8, .4]]),
            "velocity": np.array([[.1, -.2], [.2, .1], [.3, -.1], [.1, .2]]),
            "scheduled": np.ones(4, bool), "velocity_scheduled": np.ones(4, bool),
            "step_dt": np.array([.1, .17, .08, .2]), "truth": np.zeros((4, 4)),
            "spikes": np.zeros(4, bool), "initial_truth": np.zeros(4)}
    original = lab["compare_filters"](data)
    altered = deepcopy(data)
    altered["truth"][:] = 1e12
    altered["initial_truth"][:] = -1e12
    altered["spikes"][:] = True
    blinded = lab["compare_filters"](altered)
    altered["position"][2:] += 1000
    altered["velocity"][2:] -= 1000
    future_changed = lab["compare_filters"](altered)
    for method, result in original.items():
        for name in ["updated", "P_updated", "predicted", "P_pred"]:
            assert_array_equal(result[name], blinded[method][name])
            assert_array_equal(result[name][:2], future_changed[method][name][:2])
        assert not np.array_equal(result["updated"][2:], future_changed[method]["updated"][2:])
    disabled = lab["compare_filters"](data, config={"velocity_enabled": False})
    assert "Velocity only" not in disabled
    assert all(set(x["velocity_status"]) == {"disabled"} for x in disabled.values())
