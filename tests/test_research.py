"""Focused checks of the predeclared extension, not a second numerical engine."""
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from notebook_loader import ROOT, load_notebook


@pytest.fixture(scope='module')
def research():
    spec = importlib.util.spec_from_file_location('research_under_test', ROOT / 'research/run_experiment.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def protocol():
    return json.loads((ROOT / 'research/protocol.json').read_text())


@pytest.fixture(scope='module')
def engine():
    return load_notebook()


def test_protocol_separation_and_declared_run_counts(protocol):
    path = ROOT / 'research/protocol.json'
    expected = (ROOT / 'research/protocol.sha256').read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assert len(expected) == 64
    variants = protocol['trajectories']
    assert len({v['id'] for v in variants}) == 9
    calibration = [v for v in variants if v['split'] == 'calibration']
    heldout = [v for v in variants if v['split'] == 'heldout']
    assert len(calibration) == 3 and len(heldout) == 6
    for family in ('constant_velocity', 'smooth', 'abrupt'):
        assert sum(v['family'] == family for v in calibration) == 1
        assert sum(v['family'] == family for v in heldout) == 2
    assert protocol['seeds']['calibration'] == list(range(200, 210))
    assert protocol['seeds']['heldout'] == list(range(300, 320))
    assert set(protocol['seeds']['calibration']).isdisjoint(protocol['seeds']['heldout'])
    assert protocol['candidates']['cv_q'] == [.02, .06, .2, .6, 2, 6, 18, 54, 162]
    assert len(protocol['candidates']['singer_sd']) * len(protocol['candidates']['singer_tau']) == 9
    assert 3 * 2 * 10 * 18 == protocol['expected_runs']['calibration_logical']
    assert 6 * 3 * 20 * 5 == protocol['expected_runs']['heldout_logical']
    assert 6 * 2 * 20 * 2 * 2 * 2 == protocol['expected_runs']['ablation_logical']
    assert sum(protocol['expected_runs'][k] for k in
               ('calibration_logical', 'heldout_logical', 'ablation_logical')) == 4800
    assert protocol['duration_s'] / protocol['dt_s'] == 1000
    assert protocol['sensor_interval_s'] == .5


@pytest.mark.parametrize('family', ['constant_velocity', 'smooth', 'abrupt'])
def test_truth_kinematics_and_meaningful_variants(research, protocol, engine, family):
    h = 1e-4
    samples = np.array([.13, 11.23, 39.3, 40.25, 40.75, 41.25, 43.2, 55.13, 65.25, 71.25, 99.3])
    velocities = []
    max_position_derivative_error = max_velocity_derivative_error = 0.
    for variant in [v for v in protocol['trajectories'] if v['family'] == family]:
        position, velocity, acceleration = research.trajectory_truth(variant, samples)
        p_plus, v_plus, _ = research.trajectory_truth(variant, samples + h)
        p_minus, v_minus, _ = research.trajectory_truth(variant, samples - h)
        max_position_derivative_error = max(max_position_derivative_error, float(np.max(np.abs((p_plus-p_minus)/(2*h)-velocity))))
        max_velocity_derivative_error = max(max_velocity_derivative_error, float(np.max(np.abs((v_plus-v_minus)/(2*h)-acceleration))))
        # Central differences have O(h^2) truncation; chosen samples avoid ramp knots.
        np.testing.assert_allclose((p_plus - p_minus) / (2*h), velocity, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose((v_plus - v_minus) / (2*h), acceleration, rtol=2e-7, atol=2e-8)
        assert np.isfinite(position).all() and np.isfinite(acceleration).all()
        p0, _, _ = research.trajectory_truth(variant, np.array([0.]))
        np.testing.assert_array_equal(p0, [[0., 0.]])
        route = research.make_route(protocol, variant, engine['CONFIG'])
        np.testing.assert_array_equal(route['time'], np.arange(1, 1001) * .1)
        np.testing.assert_allclose(route['step_dt'], np.diff(np.r_[0., route['time']]), rtol=0, atol=2e-14)
        route_p, route_v, _ = research.trajectory_truth(variant, route['time'])
        np.testing.assert_array_equal(route['truth'], np.column_stack((route_p, route_v)))
        velocities.append(velocity)
        if family == 'abrupt':
            previous = np.asarray(variant['parameters']['initial_velocity'])
            for ramp in variant['parameters']['ramps']:
                start, end = ramp['start_s'], ramp['end_s']
                target = np.asarray(ramp['target_velocity'])
                eps = 1e-7
                _, vb, ab = research.trajectory_truth(variant, np.array([start-eps, start, start+eps, end-eps, end, end+eps]))
                np.testing.assert_allclose(vb[:3], np.broadcast_to(previous, (3, 2)), rtol=0, atol=1e-12)
                np.testing.assert_allclose(vb[3:], np.broadcast_to(target, (3, 2)), rtol=0, atol=1e-12)
                np.testing.assert_allclose(ab[[1, 4]], 0, rtol=0, atol=1e-14)
                _, _, mid_a = research.trajectory_truth(variant, np.array([(start+end)/2]))
                np.testing.assert_allclose(mid_a[0], 1.5*(target-previous)/(end-start), rtol=1e-14, atol=1e-14)
                previous = target
    assert all(not np.array_equal(velocities[i], velocities[j]) for i in range(3) for j in range(i))
    print(f'{family}: maximum finite-difference dp/dt error {max_position_derivative_error:.3e}; dv/dt error {max_velocity_derivative_error:.3e}')


def test_shared_recordings_outages_and_clean_contaminated_pairing(research, protocol, engine):
    variant = next(v for v in protocol['trajectories'] if v['id'] == 'smooth_cal')
    conditions = {c['id']: c for c in protocol['availability']}
    recordings = {name: research.make_recording(engine, protocol, variant, condition, 200, .01)
                  for name, condition in conditions.items()}
    continuous = recordings['continuous']
    for name, data in recordings.items():
        repeat = research.make_recording(engine, protocol, variant, conditions[name], 200, .01)
        for field in ('truth', 'position', 'velocity', 'scheduled', 'velocity_scheduled', 'spikes', 'missing'):
            np.testing.assert_array_equal(data[field], repeat[field])
        np.testing.assert_array_equal(data['truth'], continuous['truth'])
        np.testing.assert_array_equal(data['velocity'], continuous['velocity'])
        available = np.isfinite(data['position']).all(axis=1)
        np.testing.assert_array_equal(data['position'][available], continuous['position'][available])
        assert data['scheduled'].sum() == data['velocity_scheduled'].sum() == 200
        assert np.isfinite(data['velocity']).all(axis=1).sum() == 200
        time = data['time']
        end = {'continuous': 40, 'short': 46, 'extended': 60}[name]
        expected_window = (time >= 40-1e-10) & (time < end-1e-10)
        np.testing.assert_array_equal(data['missing'], expected_window & data['scheduled'])
        assert data['missing'].sum() == {'continuous': 0, 'short': 12, 'extended': 40}[name]
        clean = research.make_recording(engine, protocol, variant, conditions[name], 200, 0.)
        np.testing.assert_array_equal(data['velocity'], clean['velocity'])
        np.testing.assert_array_equal(data['truth'], clean['truth'])
        np.testing.assert_array_equal(data['position'][~data['spikes']], clean['position'][~data['spikes']])
        assert not clean['spikes'].any()
        # Simulator labels are checked only here in evaluation, not used by filtering.
        for event in data['spike_events']:
            i = np.flatnonzero(np.isclose(time, event['actual_time'], rtol=0, atol=1e-10))[0]
            np.testing.assert_allclose(data['position'][i] - clean['position'][i], event['offset'], rtol=1e-13, atol=2e-14)


def controlled_metrics_case():
    time = np.array([.1, .5, 1., 1.5, 2., 2.5])
    truth = np.column_stack((time, -.2*time, np.ones(6), -.2*np.ones(6)))
    ep = np.array([[1., 1.], [2., 0.], [0., 3.], [4., 0.], [0., 0.], [0., 2.]])
    ev = np.array([[0., .1], [.2, .3], [.4, .5], [.6, .7], [.8, .9], [1., 1.1]])
    state = np.column_stack((truth[:, :2]+ep, truth[:, 2:]+ev, np.zeros((6, 2))))
    covariance = np.broadcast_to(np.eye(6), (6, 6, 6)).copy()
    covariance[::2, :2, :2] = [[4., .5], [.5, 1.]]
    covariance[1::2, :2, :2] = [[1., -.2], [-.2, 2.]]
    result = dict(updated=state, P_updated=covariance, method='Gated fusion', uses_position=True,
                  position_flagged=np.array([False, False, False, True, True, False]),
                  position_status=np.array(['accepted', 'missing', 'missing', 'downweighted', 'downweighted', 'accepted']))
    data = dict(time=time, truth=truth, outage_windows=[(.5, 1.5)], scheduled=np.ones(6, bool),
                missing=np.array([False, True, True, False, False, False]),
                spikes=np.array([False, False, False, True, False, False]), scenario='controlled', seed=0,
                phases=[dict(name='first', start=0, end=1), dict(name='second', start=1, end=2.5)])
    return result, data, ep, ev


def test_metrics_independent_vector_errors_coverage_area_and_undefined(research, engine):
    result, data, ep, ev = controlled_metrics_case()
    actual = research.metrics(engine, result, data)
    magnitude = np.sqrt(ep[:, 0]**2 + ep[:, 1]**2)
    q = chi2.ppf(.95, 2)
    cov = result['P_updated'][:, :2, :2]
    determinant = cov[:, 0, 0]*cov[:, 1, 1] - cov[:, 0, 1]**2
    d2 = (cov[:, 1, 1]*ep[:, 0]**2 - 2*cov[:, 0, 1]*ep[:, 0]*ep[:, 1] + cov[:, 0, 0]*ep[:, 1]**2) / determinant
    area = np.pi*q*np.sqrt(determinant)
    assert actual['position_rmse'] == pytest.approx(np.sqrt(np.mean(magnitude**2)), rel=0, abs=1e-14)
    assert actual['velocity_rmse'] == pytest.approx(np.sqrt(np.mean(ev[:, 0]**2+ev[:, 1]**2)), rel=0, abs=1e-14)
    assert actual['outage_rmse'] == pytest.approx(np.sqrt(np.mean(magnitude[[1, 2]]**2)), rel=0, abs=1e-14)
    assert actual['position_coverage'] == np.mean(d2 <= q)
    assert actual['outage_coverage'] == np.mean(d2[[1, 2]] <= q)
    assert actual['mean_position_area'] == pytest.approx(area.mean(), rel=1e-14)
    assert actual['outage_mean_position_area'] == pytest.approx(area[[1, 2]].mean(), rel=1e-14)
    assert actual['p95_error'] == pytest.approx(np.quantile(magnitude, .95), rel=0, abs=1e-14)
    assert actual['p99_error'] == pytest.approx(np.quantile(magnitude, .99), rel=0, abs=1e-14)
    assert actual['nominal_downweighted_fraction'] == 1/3
    assert actual['spike_downweighted_fraction'] == 1
    undefined = research.metrics(engine, {**result, 'position_status': np.full(6, 'missing')},
        {**data, 'outage_windows': [], 'missing': np.ones(6, bool), 'spikes': np.zeros(6, bool)})
    for key in ('outage_rmse', 'outage_coverage', 'outage_mean_position_area',
                'nominal_downweighted_fraction', 'spike_downweighted_fraction'):
        assert np.isnan(undefined[key])


def test_estimator_adapter_excludes_truth_and_labels(research, protocol, engine):
    data = research.make_recording(engine, protocol, protocol['trajectories'][0], protocol['availability'][0], 200, .01)
    captured = []
    sentinel = object()
    def spy(**kwargs):
        captured.append(kwargs)
        return sentinel
    namespace = {**engine, 'run_filter': spy}
    configs = research.candidate_configs(protocol)
    for family in ('cv', 'singer'):
        model = next(c for c in configs if c['model_family'] == family)
        assert research.estimate(namespace, data, model, 'Gated fusion') is sentinel
        call = captured[-1]
        assert set(call) == {'position_readings', 'velocity_readings', 'position_scheduled',
                             'velocity_scheduled', 'step_dt', 'method', 'config', 'motion_model'}
        for key, source in [('position_readings', 'position'), ('velocity_readings', 'velocity'),
                            ('position_scheduled', 'scheduled'), ('velocity_scheduled', 'velocity_scheduled'),
                            ('step_dt', 'step_dt')]:
            assert call[key] is data[source]
        for key in ('initial_position_sd_m', 'initial_velocity_sd_mps', 'position_noise_sd_m',
                    'position_noise_correlation', 'velocity_noise_sd_mps', 'gate_probability'):
            assert call['config'][key] == engine['CONFIG'][key]
        poisoned = {**data, 'truth': object(), 'spikes': object(), 'outliers': object(),
                    'phases': object(), 'initial_truth': object()}
        assert research.estimate(namespace, poisoned, model, 'Gated fusion') is sentinel
        for key in call:
            if key not in ('config',):
                assert captured[-1][key] is call[key] or captured[-1][key] == call[key]
        assert captured[-1]['config'] == call['config']


def calibration_fixture(research, protocol):
    rows = []
    candidates = research.candidate_configs(protocol)
    for candidate in candidates:
        family_candidates = [c for c in candidates if c['model_family'] == candidate['model_family']]
        index = family_candidates.index(candidate)
        shift = 0 if index == 0 else -5e-13 if index == 1 else index + 100
        for j, (trajectory, condition) in enumerate((v, c) for v in protocol['trajectories']
                if v['split'] == 'calibration' for c in protocol['calibration_conditions']):
            base = [1., 2., 3., 4., 5., 60.][j] + shift
            for seed, offset in zip(protocol['seeds']['calibration'], [-.4, -.3, -.2, -.1, 0, 0, .1, .2, .3, 1000]):
                rows.append(dict(config_id=candidate['config_id'], trajectory=trajectory['id'],
                                 availability=condition, seed=seed, position_rmse=base+offset))
    return pd.DataFrame(rows)


def test_calibration_objective_ties_and_completeness(research, protocol):
    data = calibration_fixture(research, protocol)
    selected, scores = research.select_parameters(data.sample(frac=1, random_state=7), protocol)
    candidates = research.candidate_configs(protocol)
    for family in ('cv', 'singer'):
        first = next(c for c in candidates if c['model_family'] == family)
        assert selected[family]['config_id'] == first['config_id']
        assert selected[family]['selection_score'] == pytest.approx(12.5, rel=0, abs=1e-13)
        assert selected[family]['boundary_parameters']
    assert len(scores) == 18
    # Dropping a whole declared cell must never silently reweight selection.
    incomplete = data[~((data.config_id == candidates[0]['config_id']) &
                        (data.trajectory == 'cv_cal') & (data.availability == 'continuous'))]
    with pytest.raises(ValueError, match='incomplete'):
        research.select_parameters(incomplete, protocol)


def test_paired_aggregation_joins_before_differences_and_keeps_undefined(research):
    rows = []
    for label, values in [('reference', [1., 2., 100., 200.]), ('target', [3., 1., 80., 150.])]:
        for seed, value in zip(range(300, 304), values):
            rows.append(dict(label=label, trajectory='controlled', trajectory_family='controlled',
                             availability='continuous', seed=seed, spike_probability=.01,
                             position_rmse=value, outage_rmse=np.nan))
    frame = pd.DataFrame(rows).sample(frac=1, random_state=11)
    summary = research.paired_summary(frame, [('target', 'reference')], ['trajectory_family', 'availability'])
    row = summary.iloc[0]
    expected = np.array([2., -1., -20., -50.])
    assert row.pairs_total == row.pairs_defined == 4
    assert row.median_difference == np.median(expected)
    assert row.median_difference != np.median([3., 1., 80., 150.])-np.median([1., 2., 100., 200.])
    assert row.difference_q25 == np.quantile(expected, .25)
    assert row.difference_q75 == np.quantile(expected, .75)
    assert row.win_fraction == .75 and row.tie_fraction == 0
    undefined = research.paired_summary(frame, [('target', 'reference')], ['availability'], metric='outage_rmse').iloc[0]
    assert undefined.pairs_total == 4 and undefined.pairs_defined == 0
    assert np.isnan(undefined.median_difference) and np.isnan(undefined.win_fraction)
    with pytest.raises(ValueError, match='unmatched'):
        research.paired_summary(frame.iloc[1:], [('target', 'reference')], ['availability'])
    with pytest.raises(pd.errors.MergeError):
        research.paired_summary(pd.concat([frame, frame.iloc[:1]]), [('target', 'reference')], ['availability'])


def test_aggregation_uses_declared_medians_means_and_pooled_counts(research):
    rows = []
    for i in range(2):
        row = dict(label='calibrated_cv', model_family='cv', method='Gated fusion', availability='continuous',
                   spike_probability=.01, trajectory=f'variant_{i}', trajectory_family='controlled',
                   nominal_count=[2, 18][i], nominal_downweighted_count=1,
                   spike_count=[0, 5][i], spike_downweighted_count=[0, 2][i],
                   position_coverage=[.2, .8][i], outage_coverage=np.nan,
                   mean_position_area=[2., 6.][i], outage_mean_position_area=np.nan)
        for metric in ('position_rmse', 'velocity_rmse', 'p95_error', 'p99_error'):
            row[metric] = [1., 9.][i]
        row['outage_rmse'] = np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    summary = research.aggregate(frame).iloc[0]
    assert summary.runs == 2
    assert summary.position_rmse_median == 5
    assert summary.position_rmse_q25 == 3 and summary.position_rmse_q75 == 7
    assert summary.position_coverage_mean == .5 and summary.mean_position_area_mean == 4
    assert summary.nominal_downweighted_fraction_pooled == 2/20
    assert summary.spike_downweighted_fraction_pooled == 2/5
    assert np.isnan(summary.outage_rmse_median) and np.isnan(summary.outage_coverage_mean)
    assert len(research.aggregate(frame, trajectory_level=True)) == 2
    clean = frame.assign(spike_count=0, spike_downweighted_count=0)
    assert np.isnan(research.aggregate(clean).iloc[0].spike_downweighted_fraction_pooled)


@pytest.mark.parametrize('stage,count', [('calibration', 1080), ('heldout', 1800), ('ablation', 1920)])
def test_complete_declared_records_not_just_total_length(research, protocol, stage, count):
    if stage == 'calibration':
        trajectories = ['cv_cal', 'smooth_cal', 'abrupt_cal']
        conditions, seeds = ['continuous', 'extended'], list(range(200, 210))
        labels = [c['config_id'] for c in research.candidate_configs(protocol)]
        methods, probabilities = ['Gated fusion'], [.01]
    else:
        trajectories = ['cv_test_a', 'cv_test_b', 'smooth_test_a', 'smooth_test_b', 'abrupt_test_a', 'abrupt_test_b']
        seeds = list(range(300, 320))
        if stage == 'heldout':
            conditions = ['continuous', 'short', 'extended']
            labels = ['calibrated_cv', 'calibrated_singer', 'original_cv_q2', 'original_cv_q6', 'original_singer']
            methods, probabilities = ['Gated fusion'], [.01]
        else:
            conditions, labels = ['continuous', 'extended'], ['calibrated_cv', 'calibrated_singer']
            methods, probabilities = ['Ordinary fusion', 'Gated fusion'], [0., .01]
    columns = ['trajectory', 'availability', 'seed', 'label', 'method', 'spike_probability']
    frame = pd.MultiIndex.from_product([trajectories, conditions, seeds, labels, methods, probabilities],
                                       names=columns).to_frame(index=False)
    assert len(frame) == count
    assert research.validate_records(frame.sample(frac=1, random_state=5), stage, protocol) == count
    with pytest.raises(ValueError, match='Incomplete'):
        research.validate_records(frame.iloc[1:], stage, protocol)
    # A duplicate replacing a missing run preserves count, but is still incomplete.
    duplicate = pd.concat([frame.iloc[1:], frame.iloc[1:2]], ignore_index=True)
    assert len(duplicate) == count
    with pytest.raises(ValueError, match='duplicate'):
        research.validate_records(duplicate, stage, protocol)
    wrong_seed = frame.copy()
    wrong_seed.loc[0, 'seed'] = 999
    with pytest.raises(ValueError, match='mismatched'):
        research.validate_records(wrong_seed, stage, protocol)
