"""Independent continuous-time references for the notebook motion models.

The Van Loan reference is deliberately separate from the notebook's quadrature
and closed forms. Bounded substeps avoid exponentiating the unstable auxiliary
block over large dt/tau; composition is the exact covariance semigroup identity.
"""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from decimal import Decimal, localcontext

from notebook_loader import load_notebook


@pytest.fixture(scope="module")
def engine():
    return load_notebook()


def singer_reference(dt, tau, sd):
    """Six-state SDE and Van Loan integral, independent of production formulas."""
    a = np.zeros((6, 6))
    a[0, 2] = a[1, 3] = a[2, 4] = a[3, 5] = 1
    a[4, 4] = a[5, 5] = -1 / tau
    diffusion = np.diag([0, 0, 0, 0, 2 * sd**2 / tau, 2 * sd**2 / tau])
    n = max(1, int(np.ceil(dt / tau)))
    step = dt / n
    # Balance physical state units before exponentiation. Direct expm is only
    # normwise accurate: Qpp=O(dt**5) can otherwise lose relative digits even
    # when the matrix exponential is excellent in norm (notably dt/tau=.001).
    units = np.array([step**2, step**2, step, step, 1., 1.])
    a_scaled = step * a * units[None, :] / units[:, None]
    d_scaled = step * diffusion / np.outer(units, units)
    block = np.block([[a_scaled, d_scaled], [np.zeros_like(a), -a_scaled.T]])
    e = expm(block)
    f_step = e[:6, :6] * units[:, None] / units[None, :]
    q_step = (e[:6, 6:] @ e[:6, :6].T) * np.outer(units, units)
    q = np.zeros((6, 6))
    for _ in range(n):
        q = f_step @ q @ f_step.T + q_step
    return expm(a * dt), (q + q.T) / 2


def assert_covariance(q):
    assert np.isfinite(q).all()
    assert_allclose(q, q.T, rtol=0, atol=0)
    # Backward-error allowance for a symmetric float64 eigensolver; allows only
    # roundoff-scale negative eigenvalues, including exactly singular CV slots.
    floor = -64 * np.finfo(float).eps * max(np.linalg.norm(q, 2), 1e-300)
    assert np.linalg.eigvalsh(q).min() >= floor


def test_cv_analytical_transition_covariance_and_state_order(engine):
    max_error = 0.
    for dt in (1e-4, .1, 1., 10.):
        for intensity in (.01, 2., 6., 18., 100.):
            f, q = engine['motion_matrices'](
                dt, motion_model='cv_white_noise',
                cv_acceleration_spectral_density_m2_s3=intensity)
            expected_f = np.diag([1., 1., 1., 1., 0., 0.])
            expected_f[0, 2] = expected_f[1, 3] = dt
            expected_q = np.zeros((6, 6))
            for p, v in ((0, 2), (1, 3)):
                expected_q[p, p] = intensity * dt**3 / 3
                expected_q[p, v] = expected_q[v, p] = intensity * dt**2 / 2
                expected_q[v, v] = intensity * dt
            assert_allclose(f, expected_f, rtol=0, atol=0)
            assert_allclose(q, expected_q, rtol=5e-15, atol=0)
            assert_allclose(f @ np.array([2., -3., 4., 5., 99., -99.]),
                            [2+4*dt, -3+5*dt, 4, 5, 0, 0], rtol=2e-15, atol=1e-15)
            assert np.count_nonzero(q[4:]) == np.count_nonzero(q[:, 4:]) == 0
            assert_covariance(q)
            max_error = max(max_error, np.max(np.abs(q-expected_q)))
    print('MOTION_CV ' + json.dumps({'max_absolute_Q_error': max_error}))


def test_singer_against_exponential_and_van_loan(engine):
    # Includes both covariance branches and adjacent representable values at 1.
    ratios = [1e-7, 1e-5, 1e-3, .1, .5, np.nextafter(1., 0.),
              1., np.nextafter(1., 2.), 2., 10., 100.]
    errors = dict(F_absolute=0., Q_absolute=0., F_scaled=0., Q_scaled=0.,
                  F_entry_relative=0., Q_entry_relative=0.,
                  F_scaled_relative_norm=0., Q_scaled_relative_norm=0.)
    worst_absolute_q = {}
    for tau in (.1, 1., 3., 10.):
        for sd in (.2, 1., 3.):
            scale = np.array([tau**2, tau**2, tau, tau, 1., 1.])
            for ratio in ratios:
                dt = tau * ratio
                f, q = engine['motion_matrices'](
                    dt, acceleration_sd_mps2=sd,
                    acceleration_correlation_s=tau, motion_model='singer')
                fr, qr = singer_reference(dt, tau, sd)
                # Entrywise comparisons retain sensitivity to tiny position
                # covariance terms (O(dt**5)) rather than hiding them under Qaa.
                # Ten times eps/z at the stable-response switch z=.001 is
                # about 2e-12; otherwise comparison is usually near machine
                # precision. No absolute floor masks tiny covariance entries.
                assert_allclose(f, fr, rtol=2e-12, atol=0)
                assert_allclose(q, qr, rtol=2e-12, atol=0)
                assert np.isfinite(f).all()
                assert_covariance(q)
                assert np.count_nonzero(q[np.ix_([0, 2, 4], [1, 3, 5])]) == 0
                for label, got, ref, units in (
                        ('F', f, fr, scale[:, None] / scale[None, :]),
                        ('Q', q, qr, sd**2 * np.outer(scale, scale))):
                    delta = np.abs(got-ref)
                    if label == 'Q' and float(delta.max()) > errors['Q_absolute']:
                        index = np.unravel_index(delta.argmax(), delta.shape)
                        worst_absolute_q = dict(tau=tau, sd=sd, ratio=float(ratio),
                                                index=[int(i) for i in index],
                                                reference_value=float(ref[index]))
                    errors[label+'_absolute'] = max(errors[label+'_absolute'], float(delta.max()))
                    errors[label+'_scaled'] = max(errors[label+'_scaled'], float((delta/units).max()))
                    errors[label+'_scaled_relative_norm'] = max(
                        errors[label+'_scaled_relative_norm'],
                        float(np.linalg.norm(delta/units) / np.linalg.norm(ref/units)))
                    mask = ref != 0
                    errors[label+'_entry_relative'] = max(
                        errors[label+'_entry_relative'], float((delta[mask]/np.abs(ref[mask])).max()))
    print('MOTION_SINGER ' + json.dumps(errors, sort_keys=True))
    print('MOTION_LARGEST_ABSOLUTE_Q_CASE ' + json.dumps(worst_absolute_q))


@pytest.mark.parametrize('model', ['cv_white_noise', 'singer'])
def test_covariance_scaling_and_successive_intervals(engine, model):
    kwargs = dict(motion_model=model, acceleration_correlation_s=3.)
    max_relative = 0.
    for t1, t2 in ((1e-6, 2e-6), (.1, .23), (1.4, 1.7), (3., 30.)):
        f1, q1 = engine['motion_matrices'](t1, **kwargs)
        f2, q2 = engine['motion_matrices'](t2, **kwargs)
        f, q = engine['motion_matrices'](t1+t2, **kwargs)
        fc, qc = f2 @ f1, f2 @ q1 @ f2.T + q2
        assert_allclose(f, fc, rtol=2e-12, atol=1e-15)
        assert_allclose(q, qc, rtol=2e-12, atol=0)
        mask = qc != 0
        max_relative = max(max_relative, float(np.max(np.abs((q-qc)[mask]/qc[mask]))))
        # Scaling q by four for CV, or SD by two for Singer, multiplies Q by 4.
        f_scaled, q_scaled = engine['motion_matrices'](
            t1+t2, **kwargs, acceleration_sd_mps2=2.,
            cv_acceleration_spectral_density_m2_s3=24.)
        assert_allclose(f_scaled, f, rtol=0, atol=0)
        assert_allclose(q_scaled, 4*q, rtol=0, atol=0)
    print('MOTION_COMPOSITION ' + json.dumps({'model': model, 'max_Q_entry_relative': max_relative}))


@pytest.mark.parametrize('dt', [0, -1, np.nan, np.inf])
def test_invalid_elapsed_time_rejected(engine, dt):
    for model in ('cv_white_noise', 'singer'):
        with pytest.raises(ValueError, match='positive and finite'):
            engine['motion_matrices'](dt, motion_model=model)


def test_van_loan_reference_resolves_small_position_variance():
    # Independent high-precision scalar integration identity checks the tiny
    # Qpp entry that exposes normwise/entrywise expm accuracy differences.
    with localcontext() as context:
        context.prec = 70
        z = Decimal('.001')
        integral = z**3/3-z*z+z-2*z*(-z).exp()+(1-(-2*z).exp())/2
        expected = float(2*integral)
    _, q = singer_reference(.001, 1., 1.)
    assert_allclose(q[0, 0], expected, rtol=5e-14, atol=0)
    print('MOTION_REFERENCE_CHECK ' + json.dumps({
        'Qpp_reference': float(q[0, 0]), 'Qpp_decimal': expected,
        'relative_error': float(abs(q[0, 0]-expected)/expected)}))
