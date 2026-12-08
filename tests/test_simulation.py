"""Reproducibility and pairing tests on the actual generator and comparison."""
import json
import pandas as pd
import numpy as np
from notebook_loader import ROOT, load_notebook


def test_seed_pairing_and_availability():
    ns = load_notebook()
    np.testing.assert_allclose(ns['position_noise_covariance'](),
                               [[2.56, 0.616], [0.616, 1.21]], rtol=1e-15, atol=0)
    np.testing.assert_allclose(ns['velocity_noise_covariance'](),
                               np.diag([0.0625, 0.1225]), rtol=1e-15, atol=0)
    route = ns['make_route']()
    for seed in (100, 101):
        a = ns['make_trial']('Continuous positions', seed, route=route)
        b = ns['make_trial']('Position outages', seed, route=route)
        repeat = ns['make_trial']('Position outages', seed, route=route)
        for key in ('truth', 'position', 'velocity', 'spikes', 'missing'):
            np.testing.assert_array_equal(b[key], repeat[key])
        np.testing.assert_array_equal(a['truth'], b['truth'])
        np.testing.assert_array_equal(a['velocity'], b['velocity'])
        available = np.isfinite(b['position']).all(axis=1)
        np.testing.assert_array_equal(a['position'][available], b['position'][available])
        np.testing.assert_array_equal(a['spikes'][available], b['spikes'][available])
        t = b['time']
        expected = ((t >= 44 - 1e-10) & (t < 56 - 1e-10)) | ((t >= 150 - 1e-10) & (t < 156 - 1e-10))
        np.testing.assert_array_equal(b['missing'], expected & b['scheduled'])
        assert b['missing'].sum() == 36 and available.sum() == 284
        assert a['scheduled'].sum() == b['velocity_scheduled'].sum() == 320
        assert np.isfinite(b['velocity']).all(axis=1).sum() == 320
        np.testing.assert_array_equal(available, b['scheduled'] & ~b['missing'])
    different = ns['make_trial']('Continuous positions', 101, route=route)
    first = ns['make_trial']('Continuous positions', 100, route=route)
    assert not np.array_equal(first['position'][first['scheduled']], different['position'][different['scheduled']])
    off = ns['make_trial'](config={**ns['CONFIG'], 'velocity_enabled': False}, route=route)
    assert not off['velocity_scheduled'].any() and np.isnan(off['velocity']).all()


def test_benchmark_reuses_recordings_and_common_prior():
    ns = load_notebook()
    original = ns['run_filter']
    calls = []
    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)
    ns['run_filter'] = spy
    assert json.loads(json.dumps(ns['CONFIG'])) == json.loads(
        (ROOT / 'docs/results/default-config.json').read_text())
    config = {**ns['CONFIG'], 'seed_count': 1}
    detail, _, paired = ns['paired_motion_model_comparison'](config)
    assert len(detail) == 8 and len(paired) == 6
    # Explicit float conversion round-trips CSV decimals without deprecated parser flags.
    converters = {c: lambda value: float(value) if value else np.nan
                  for c in detail.select_dtypes('number').columns}
    published = pd.read_csv(ROOT / 'docs/results/model-detail.csv', converters=converters)
    published = published[published.seed == config['seed_start']].reset_index(drop=True)
    # A cheap regression anchor: eight real default-seed runs, not a new benchmark.
    pd.testing.assert_frame_equal(detail, published, check_dtype=False, rtol=1e-11, atol=1e-12)
    for column in ('position_coverage', 'velocity_coverage'):
        np.testing.assert_array_equal(detail[column], published[column])
    for group in (calls[:4], calls[4:]):
        for args, kw in group:
            for i in range(5):
                assert args[i] is group[0][0][i]
            assert kw['method'] == 'Gated fusion'
            assert 'initial_state' not in kw and 'initial_covariance' not in kw
            for key in ('position_noise_sd_m', 'position_noise_correlation', 'velocity_noise_sd_mps',
                        'initial_position_sd_m', 'initial_velocity_sd_mps', 'gate_probability'):
                assert kw['config'][key] == config[key]
        assert [kw['motion_model'] for _, kw in group] == ['cv_white_noise'] * 3 + ['singer']
        assert [kw['config']['cv_acceleration_spectral_density_m2_s3'] for _, kw in group[:3]] == [2, 6, 18]
