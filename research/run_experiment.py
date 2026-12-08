#!/usr/bin/env python3
"""Predeclared synthetic research extension using the notebook's numerical engine.

No explorer is launched. Calibration is frozen on disk before held-out runs.
A resumable metric cache lives outside the repository, never in public results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from notebook_loader import load_notebook


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    """Python float conversion preserves stored float64 values across resume."""
    import csv
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    frame = pd.DataFrame(rows)
    text_columns = {'stage', 'trajectory', 'trajectory_family', 'split', 'availability',
                    'config_id', 'label', 'model_family', 'motion_model', 'method',
                    'comparison', 'metric', 'left', 'right', 'recording_hash'}
    for column in frame:
        if column not in text_columns:
            frame[column] = [float(value) if value else np.nan for value in frame[column]]
    return frame


def save_csv(rows, path):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False, float_format='%.17g')
    return frame


def trajectory_truth(variant, time):
    """Analytic p, v and a; finite smoothstep ramps represent abrupt maneuvers."""
    t = np.asarray(time, float)
    p = variant['parameters']
    family = variant['family']
    if family == 'constant_velocity':
        velocity = np.broadcast_to(p['velocity'], (len(t), 2)).copy()
        return t[:, None] * velocity, velocity, np.zeros_like(velocity)
    if family == 'smooth':
        omega = 2 * np.pi / p['period_s']
        phase = p['phase_rad']
        theta = omega * t + phase
        ux, uy = p['drift']
        ax, ay = p['amplitude']
        position = np.column_stack((ux*t + ax*(np.cos(phase)-np.cos(theta))/omega,
                                    uy*t + ay*(np.sin(theta)-np.sin(phase))/omega))
        velocity = np.column_stack((ux + ax*np.sin(theta), uy + ay*np.cos(theta)))
        acceleration = np.column_stack((ax*omega*np.cos(theta), -ay*omega*np.sin(theta)))
        return position, velocity, acceleration
    if family == 'abrupt':
        initial = np.asarray(p['initial_velocity'], float)
        position = t[:, None] * initial
        velocity = np.broadcast_to(initial, (len(t), 2)).copy()
        acceleration = np.zeros_like(velocity)
        previous = initial
        for ramp in p['ramps']:
            start = ramp['start_s']
            duration = ramp['end_s'] - start
            target = np.asarray(ramp['target_velocity'], float)
            delta = target - previous
            u = np.clip((t-start)/duration, 0, 1)
            position += (duration*(u**3-.5*u**4) + np.maximum(t-start-duration, 0))[:, None] * delta
            velocity += (3*u**2-2*u**3)[:, None] * delta
            acceleration += (6*u*(1-u)/duration)[:, None] * delta
            previous = target
        return position, velocity, acceleration
    raise ValueError(f'Unknown trajectory family: {family}')


def make_route(spec, variant, baseconfig):
    dt = spec['dt_s']
    time_grid = np.arange(1, round(spec['duration_s']/dt)+1) * dt
    position, velocity, acceleration = trajectory_truth(variant, time_grid)
    p0, v0, _ = trajectory_truth(variant, np.array([0.]))
    return dict(dt=dt, time=time_grid, step_dt=np.full(len(time_grid), dt),
                truth=np.column_stack((position, velocity)), acceleration=acceleration,
                initial_truth=np.r_[p0[0], v0[0]], phases=spec['phases'],
                planned_outage_windows=[], speed_scale=1., duration=spec['duration_s'],
                config=dict(baseconfig))


def make_recording(ns, spec, variant, condition, seed, spike_probability):
    config = ns['validate_config']({**ns['CONFIG'], 'position_spike_probability': spike_probability})
    route = make_route(spec, variant, config)
    route['planned_outage_windows'] = condition['outage_windows']
    scenario = 'Position outages' if condition['outage_windows'] else 'Continuous positions'
    return ns['make_trial'](scenario, seed, config, route)


def metrics(ns, result, data):
    """Full-precision evaluation; simulator truth/labels enter only after filtering."""
    summary = ns['summarize'](result, data, mode='filtered')
    errors = result['updated'][:, :2] - data['truth'][:, :2]
    error = np.linalg.norm(errors, axis=1)
    covariance = result['P_updated'][:, :2, :2]
    distance = np.einsum('ni,ni->n', errors, np.linalg.solve(covariance, errors[..., None])[..., 0])
    covered = distance <= -2*np.log(.05)
    determinant = np.linalg.det(covariance)
    if np.any(determinant <= 0):
        raise ValueError('Position covariance must be positive definite for area evaluation')
    area = np.pi * (-2*np.log(.05)) * np.sqrt(determinant)
    outage = ns['interval_mask'](data['time'], data['outage_windows'])
    mean_or_nan = lambda values: float(np.mean(values)) if len(values) else np.nan
    fraction = lambda numerator, denominator: numerator/denominator if denominator else np.nan
    return dict(position_rmse=summary['rmse'], velocity_rmse=summary['velocity_rmse'],
                outage_rmse=summary['outage_rmse'], position_coverage=summary['coverage95'],
                outage_coverage=mean_or_nan(covered[outage]), mean_position_area=float(area.mean()),
                outage_mean_position_area=mean_or_nan(area[outage]),
                p95_error=summary['p95_error'], p99_error=float(np.quantile(error, .99)),
                nominal_count=summary['gaussian_total'], spike_count=summary['spike_total'],
                nominal_downweighted_count=summary['gaussian_downweighted'],
                spike_downweighted_count=summary['spike_downweighted'],
                nominal_downweighted_fraction=fraction(summary['gaussian_downweighted'], summary['gaussian_total']),
                spike_downweighted_fraction=fraction(summary['spike_downweighted'], summary['spike_total']))


def candidate_configs(spec):
    candidates = []
    for q in spec['candidates']['cv_q']:
        candidates.append(dict(config_id=f'cv_q{q:g}', model_family='cv', motion_model='cv_white_noise',
                               q=q, acceleration_sd=np.nan, correlation_time=np.nan))
    for sd in spec['candidates']['singer_sd']:
        for tau in spec['candidates']['singer_tau']:
            candidates.append(dict(config_id=f'singer_sd{sd:g}_tau{tau:g}', model_family='singer',
                                   motion_model='singer', q=np.nan,
                                   acceleration_sd=sd, correlation_time=tau))
    return candidates


def estimate(ns, data, model_config, method):
    """The estimator boundary deliberately excludes truth, phases and spike labels."""
    config = dict(data['config'])
    if model_config['model_family'] == 'cv':
        config['cv_acceleration_spectral_density_m2_s3'] = model_config['q']
    else:
        config['acceleration_sd_mps2'] = model_config['acceleration_sd']
        config['acceleration_correlation_s'] = model_config['correlation_time']
    return ns['run_filter'](position_readings=data['position'], velocity_readings=data['velocity'],
                            position_scheduled=data['scheduled'], velocity_scheduled=data['velocity_scheduled'],
                            step_dt=data['step_dt'], method=method, config=config,
                            motion_model=model_config['motion_model'])


def select_parameters(calibration, spec):
    """Equal cell weights; near ties use the predeclared candidate ordering."""
    candidates = candidate_configs(spec)
    rows = []
    for order, config in enumerate(candidates):
        sub = calibration[calibration.config_id == config['config_id']]
        cells = sub.groupby(['trajectory', 'availability'], sort=True).position_rmse.median()
        expected = len([v for v in spec['trajectories'] if v['split'] == 'calibration']) * len(spec['calibration_conditions'])
        if len(cells) != expected:
            raise ValueError('Calibration candidate has incomplete trajectory/condition cells')
        rows.append({**config, 'candidate_order': order, 'selection_score': float(cells.mean()), 'cells': len(cells)})
    scores = pd.DataFrame(rows)
    selected = {}
    for family in ('cv', 'singer'):
        options = scores[scores.model_family == family]
        minimum = options.selection_score.min()
        row = options[options.selection_score <= minimum + spec['calibration']['tie_tolerance_m']].iloc[0]
        config = next(c for c in candidates if c['config_id'] == row.config_id)
        selected[family] = {**config, 'selection_score': float(row.selection_score)}
        if family == 'cv':
            selected[family]['boundary_parameters'] = ['q'] if config['q'] in (min(spec['candidates']['cv_q']), max(spec['candidates']['cv_q'])) else []
        else:
            selected[family]['boundary_parameters'] = [name for name, grid in [('acceleration_sd', 'singer_sd'), ('correlation_time', 'singer_tau')]
                                                       if config[name] in (min(spec['candidates'][grid]), max(spec['candidates'][grid]))]
    return selected, scores


def paired_summary(frame, pairs, group_columns, metric='position_rmse', label_column='label'):
    """Pair recordings before subtraction; never pair aggregate medians."""
    rows = []
    pair_keys = ['trajectory', 'availability', 'seed', 'spike_probability']
    for left_label, right_label in pairs:
        left = frame[frame[label_column] == left_label]
        right = frame[frame[label_column] == right_label]
        keys = list(dict.fromkeys(pair_keys + group_columns))
        merged = left[keys + [metric]].merge(right[keys + [metric]], on=keys,
                                             suffixes=('_left', '_right'), validate='one_to_one', how='outer', indicator=True)
        if not merged['_merge'].eq('both').all():
            raise ValueError('Paired comparison has unmatched recordings')
        groups = merged.groupby(group_columns, dropna=False, sort=True) if group_columns else [((), merged)]
        for values, group in groups:
            values = values if isinstance(values, tuple) else (values,)
            d = (group[metric+'_left'] - group[metric+'_right']).dropna().to_numpy()
            row = dict(zip(group_columns, values))
            row.update(left=left_label, right=right_label, metric=metric, pairs_total=len(group), pairs_defined=len(d),
                       median_difference=float(np.median(d)) if len(d) else np.nan,
                       difference_q25=float(np.quantile(d, .25)) if len(d) else np.nan,
                       difference_q75=float(np.quantile(d, .75)) if len(d) else np.nan,
                       win_fraction=float(np.mean(d < -1e-12)) if len(d) else np.nan,
                       tie_fraction=float(np.mean(np.abs(d) <= 1e-12)) if len(d) else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate(frame, trajectory_level=False):
    groups = ['label', 'model_family', 'method', 'availability', 'spike_probability',
              'trajectory' if trajectory_level else 'trajectory_family']
    rows = []
    for values, group in frame.groupby(groups, sort=False, dropna=False):
        row = dict(zip(groups, values)); row['runs'] = len(group)
        for metric in ('position_rmse', 'velocity_rmse', 'outage_rmse', 'p95_error', 'p99_error'):
            x = group[metric].dropna()
            for name, quantile in [('median', .5), ('q25', .25), ('q75', .75)]:
                row[metric+'_'+name] = float(x.quantile(quantile)) if len(x) else np.nan
        for metric in ('position_coverage', 'outage_coverage', 'mean_position_area', 'outage_mean_position_area'):
            x = group[metric].dropna(); row[metric+'_mean'] = float(x.mean()) if len(x) else np.nan
        for kind in ('nominal', 'spike'):
            denominator = int(group[kind+'_count'].sum())
            numerator = int(group[kind+'_downweighted_count'].sum())
            row[kind+'_count'] = denominator
            row[kind+'_downweighted_count'] = numerator
            row[kind+'_downweighted_fraction_pooled'] = numerator/denominator if denominator else np.nan
        rows.append(row)
    return pd.DataFrame(rows)



def validate_records(frame, stage, spec):
    """Require the complete declared Cartesian product, not merely its row count."""
    if stage == 'calibration':
        split, conditions, seeds = 'calibration', spec['calibration_conditions'], spec['seeds']['calibration']
        labels = [c['config_id'] for c in candidate_configs(spec)]
        methods, probabilities = [spec['calibration']['method']], [spec['calibration']['spike_probability']]
    elif stage == 'heldout':
        split, conditions, seeds = 'heldout', [c['id'] for c in spec['availability']], spec['seeds']['heldout']
        labels = spec['primary_configurations']
        methods, probabilities = [spec['primary_method']], [spec['primary_spike_probability']]
    elif stage == 'ablation':
        split, conditions, seeds = 'heldout', spec['ablation_conditions'], spec['seeds']['heldout']
        labels, methods, probabilities = (spec['ablation'][key] for key in ('configurations','methods','spike_probabilities'))
    else:
        raise ValueError('Unknown result stage')
    expected = {(v['id'], condition, seed, label, method, probability)
                for v in spec['trajectories'] if v['split'] == split
                for condition in conditions for seed in seeds for label in labels
                for method in methods for probability in probabilities}
    columns = ['trajectory','availability','seed','label','method','spike_probability']
    actual = list(frame[columns].itertuples(index=False, name=None))
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Incomplete, duplicate, extra or mismatched result records')
    return len(actual)

def write_json(path, data):
    """Public JSON uses null for undefined values, never nonstandard NaN."""
    def portable(item):
        if isinstance(item, dict): return {k: portable(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)): return [portable(v) for v in item]
        if isinstance(item, (float, np.floating)): return float(item) if np.isfinite(item) else None
        if isinstance(item, np.integer): return int(item)
        return item
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(portable(data), indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def recording_hash(data):
    digest = hashlib.sha256()
    for name in ('truth', 'position', 'velocity', 'scheduled', 'velocity_scheduled', 'step_dt'):
        array = np.ascontiguousarray(data[name])
        digest.update(name.encode()); digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode()); digest.update(array.tobytes())
    return digest.hexdigest()


class Experiment:
    """Metric-only memoization; no filtering, smoothing or simulation reimplementation."""
    def __init__(self, ns, spec, protocol_hash, cache_dir):
        self.ns, self.spec = ns, spec
        self.path = Path(cache_dir) / 'cache.json'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'protocol_sha256': protocol_hash, 'notebook_sha256': spec['notebook_sha256'],
            'runner_sha256': sha256(__file__), 'invocations': [],
            'runs': {}, 'examples': {}, 'filter_evaluations': 0, 'filter_seconds': 0., 'completed_stages': []}
        if (self.state['protocol_sha256'] != protocol_hash
                or self.state['notebook_sha256'] != sha256(ROOT / 'kalman_filter_interactive_lab.ipynb')
                or self.state.get('runner_sha256') != sha256(__file__)):
            raise ValueError('Cache protocol/notebook/runner mismatch; refusing resume')
        self.started = time.perf_counter()
        self.new_runs = 0

    def checkpoint(self):
        write_json(self.path, self.state)

    def evaluate(self, variant, condition, seed, model, label, probability, method, data=None):
        data = make_recording(self.ns, self.spec, variant, condition, seed, probability) if data is None else data
        key = '|'.join(map(str, [variant['id'], condition['id'], seed, probability, model['config_id'], method]))
        is_example = any(e['trajectory'] == variant['id'] and e['availability'] == condition['id']
                         and e['seed'] == seed and label in e['configurations']
                         and e['method'] == method and e['spike_probability'] == probability
                         for e in self.spec['examples'])
        example_key = key+'|'+label
        if key not in self.state['runs'] or (is_example and example_key not in self.state['examples']):
            started = time.perf_counter()
            result = estimate(self.ns, data, model, method)
            self.state['runs'][key] = {**metrics(self.ns, result, data), 'recording_hash': recording_hash(data)}
            self.state['filter_seconds'] += time.perf_counter() - started
            self.state['filter_evaluations'] += 1; self.new_runs += 1
            if is_example:
                errors = result['updated'][:, :2]-data['truth'][:, :2]
                covariance = result['P_updated'][:, :2, :2]
                distance = np.einsum('ni,ni->n', errors, np.linalg.solve(covariance, errors[..., None])[..., 0])
                self.state['examples'][example_key] = [dict(
                    trajectory=variant['id'], trajectory_family=variant['family'], label=label,
                    model_family=model['model_family'], availability=condition['id'], seed=seed,
                    spike_probability=probability, method=method, time=float(t),
                    position_error=float(error), position_area=float(area), covered95=bool(covered), outage=bool(outage))
                    for t, error, area, covered, outage in zip(data['time'], np.linalg.norm(errors, axis=1),
                        np.pi*(-2*np.log(.05))*np.sqrt(np.linalg.det(covariance)), distance <= -2*np.log(.05),
                        self.ns['interval_mask'](data['time'], data['outage_windows']))]
            if self.new_runs % 50 == 0:
                self.checkpoint()
                print(f"Completed {self.new_runs} new filters; {len(self.state['runs'])} unique cached runs; "
                      f"{time.perf_counter()-self.started:.1f} s this invocation", flush=True)
        cached = {k: np.nan if v is None else v for k, v in self.state['runs'][key].items()}
        return dict(trajectory=variant['id'], trajectory_family=variant['family'], split=variant['split'],
                    availability=condition['id'], seed=seed, **{k:model[k] for k in
                    ('config_id','model_family','motion_model','q','acceleration_sd','correlation_time')},
                    label=label, method=method, spike_probability=probability, **cached)


def calibrated_and_original(spec, selection):
    candidates = candidate_configs(spec)
    configs = {'calibrated_'+family: next(c for c in candidates if c['config_id'] == selection['selected'][family]['config_id'])
               for family in ('cv', 'singer')}
    for label, original in spec['original_configurations'].items():
        configs[label] = next(c for c in candidates if c['motion_model'] == original['model'] and
                             (c['q'] == original.get('q') if original['model']=='cv_white_noise' else
                              c['acceleration_sd'] == original['sd'] and c['correlation_time'] == original['tau']))
    return configs


def run(args):
    start = time.perf_counter()
    protocol_path = Path(args.protocol).resolve()
    spec = json.loads(protocol_path.read_text()); protocol_hash = sha256(protocol_path)
    expected_hash = protocol_path.with_suffix('.sha256').read_text().split()[0]
    if protocol_hash != expected_hash:
        raise ValueError('Protocol hash differs from predeclared lock')
    if sha256(ROOT / 'kalman_filter_interactive_lab.ipynb') != spec['notebook_sha256']:
        raise ValueError('Validated notebook hash mismatch')
    cache_dir = Path(args.cache_dir).resolve()
    if cache_dir == ROOT or ROOT in cache_dir.parents:
        raise ValueError('Keep the resumable cache outside the public repository')
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    lock_path = output / 'protocol-lock.json'
    lock = dict(protocol_sha256=protocol_hash, notebook_sha256=spec['notebook_sha256'], baseline_commit=spec['baseline_commit'])
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('Output directory belongs to another protocol')
    write_json(lock_path, lock)
    ns = load_notebook()
    if (ns['CONFIG']['dt'] != spec['dt_s'] or ns['CONFIG']['position_interval_s'] != spec['sensor_interval_s']
            or ns['CONFIG']['velocity_interval_s'] != spec['sensor_interval_s']
            or ns['CONFIG']['gate_probability'] != spec['ablation']['gate_probability']):
        raise ValueError('Notebook schedules/gate do not match the declared protocol')
    experiment = Experiment(ns, spec, protocol_hash, cache_dir)
    conditions = {x['id']: x for x in spec['availability']}
    selection_path = output / 'selection.json'
    calibration_path = output / 'calibration.csv'
    if args.stage in ('calibration', 'all'):
        if any('heldout' in v['split'] for v in spec['trajectories'] if any(k.startswith(v['id']+'|') for k in experiment.state['runs'])) and not selection_path.exists():
            raise ValueError('Held-out cache exists without a frozen selection')
        rows = []
        for variant in (v for v in spec['trajectories'] if v['split'] == 'calibration'):
            for condition_id in spec['calibration_conditions']:
                condition = conditions[condition_id]
                for seed in spec['seeds']['calibration']:
                    data = make_recording(ns, spec, variant, condition, seed, spec['calibration']['spike_probability'])
                    for model in candidate_configs(spec):
                        rows.append(experiment.evaluate(variant, condition, seed, model, model['config_id'],
                            spec['calibration']['spike_probability'], spec['calibration']['method'], data))
        calibration = pd.DataFrame(rows)
        validate_records(calibration, 'calibration', spec)
        save_csv(calibration, calibration_path)
        assert len(calibration) == spec['expected_runs']['calibration_logical']
        selected, scores = select_parameters(calibration, spec)
        save_csv(scores, output / 'calibration-scores.csv')
        frozen = dict(protocol_sha256=protocol_hash, calibration_sha256=sha256(calibration_path),
                      selected=selected, scores=scores.to_dict('records'))
        if selection_path.exists():
            check_path = cache_dir / 'selection-check.json'; write_json(check_path, frozen)
            if json.loads(check_path.read_text()) != json.loads(selection_path.read_text()):
                raise ValueError('Existing selection differs; refusing to replace a frozen selection')
        else:
            write_json(selection_path, frozen)
        if 'calibration' not in experiment.state['completed_stages']: experiment.state['completed_stages'].append('calibration')
        experiment.checkpoint()
        print('Calibration selection frozen:', json.dumps(selected), flush=True)
    if args.stage in ('evaluation', 'all'):
        if not selection_path.exists() or not calibration_path.exists():
            raise ValueError('Run calibration and freeze selection before held-out evaluation')
        selection = json.loads(selection_path.read_text())
        if selection['protocol_sha256'] != protocol_hash or selection['calibration_sha256'] != sha256(calibration_path):
            raise ValueError('Frozen selection no longer matches protocol/calibration')
        configs = calibrated_and_original(spec, selection)
        heldout = []
        for variant in (v for v in spec['trajectories'] if v['split'] == 'heldout'):
            for condition in spec['availability']:
                for seed in spec['seeds']['heldout']:
                    data = make_recording(ns, spec, variant, condition, seed, spec['primary_spike_probability'])
                    for label in spec['primary_configurations']:
                        heldout.append(experiment.evaluate(variant, condition, seed, configs[label], label,
                            spec['primary_spike_probability'], spec['primary_method'], data))
        heldout = pd.DataFrame(heldout)
        validate_records(heldout, 'heldout', spec)
        save_csv(heldout, output / 'heldout.csv')
        assert len(heldout) == spec['expected_runs']['heldout_logical']
        experiment.checkpoint()
        ablation = []
        for variant in (v for v in spec['trajectories'] if v['split'] == 'heldout'):
            for condition_id in spec['ablation_conditions']:
                condition = conditions[condition_id]
                for seed in spec['seeds']['heldout']:
                    for probability in spec['ablation']['spike_probabilities']:
                        data = make_recording(ns, spec, variant, condition, seed, probability)
                        for label in spec['ablation']['configurations']:
                            for method in spec['ablation']['methods']:
                                ablation.append(experiment.evaluate(variant, condition, seed, configs[label], label,
                                                                     probability, method, data))
        ablation = pd.DataFrame(ablation)
        validate_records(ablation, 'ablation', spec)
        save_csv(ablation, output / 'ablation.csv')
        assert len(ablation) == spec['expected_runs']['ablation_logical']
        for name, frame in [('heldout', heldout), ('ablation', ablation)]:
            save_csv(aggregate(frame), output / f'{name}-summary.csv')
            save_csv(aggregate(frame, trajectory_level=True), output / f'{name}-trajectory-summary.csv')
        overall = (heldout.groupby(['label','trajectory','availability']).position_rmse.median()
                   .groupby('label').mean().rename('selection_style_score').reset_index())
        save_csv(overall, output / 'heldout-overall.csv')
        paired = [paired_summary(heldout, spec['aggregation']['primary_pairs'],
                   ['trajectory_family','availability'], metric) for metric in ('position_rmse','outage_rmse','velocity_rmse')]
        save_csv(pd.concat(paired, ignore_index=True), output / 'paired-summary.csv')
        ablation_pairs = [paired_summary(ablation, [('Gated fusion','Ordinary fusion')],
                          ['label','model_family','trajectory_family','availability','spike_probability'], metric,
                          label_column='method') for metric in ('position_rmse','p95_error','p99_error')]
        save_csv(pd.concat(ablation_pairs, ignore_index=True), output / 'ablation-paired-summary.csv')
        examples = [row for values in experiment.state['examples'].values() for row in values]
        assert len(examples) == spec['expected_runs']['example_time_rows']
        save_csv(examples, output / 'outage-timeseries.csv')
        if 'evaluation' not in experiment.state['completed_stages']: experiment.state['completed_stages'].append('evaluation')
        experiment.checkpoint()
    import importlib.metadata, platform
    experiment.state['invocations'].append(dict(stage=args.stage, wall_seconds=time.perf_counter()-start,
                                               new_filter_evaluations=experiment.new_runs))
    experiment.checkpoint()
    provenance = dict(protocol_sha256=protocol_hash, notebook_sha256=spec['notebook_sha256'],
                      runner_sha256=sha256(__file__), python=platform.python_version(), packages={p:importlib.metadata.version(p) for p in ('numpy','pandas')},
                      completed_stages=experiment.state['completed_stages'], unique_filter_runs=len(experiment.state['runs']),
                      actual_filter_evaluations=experiment.state['filter_evaluations'], filter_seconds=experiment.state['filter_seconds'],
                      invocations=experiment.state['invocations'],
                      total_completed_invocation_seconds=sum(x['wall_seconds'] for x in experiment.state['invocations']),
                      new_filters_this_invocation=experiment.new_runs,
                      last_stage=args.stage, files={p.name:sha256(p) for p in output.glob('*.csv')})
    if 'evaluation' in experiment.state['completed_stages']:
        provenance['logical_result_rows'] = spec['expected_runs']['total_logical']
        provenance['reused_filter_results'] = spec['expected_runs']['total_logical']-len(experiment.state['runs'])
        assert spec['expected_runs']['unique_filter_runs_min'] <= len(experiment.state['runs']) <= spec['expected_runs']['unique_filter_runs_max']
    write_json(output / 'provenance.json', provenance)
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT/'research/protocol.json')
    parser.add_argument('--output', type=Path, default=ROOT/'research/results')
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=('calibration','evaluation','all'), default='all')
    run(parser.parse_args())
