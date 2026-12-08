#!/usr/bin/env python3
"""Render the frozen research protocol and computed results; never fit models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILY_TITLES = {'constant_velocity': 'Constant velocity', 'smooth': 'Smooth maneuvers',
                 'abrupt': 'Abrupt finite maneuvers'}
COLORS = ['#0072B2', '#009E73', '#56B4E9', '#8B6BB1', '#D55E00']
LABEL_TITLES = {'calibrated_cv': 'Calibrated CV-WNA', 'calibrated_singer': 'Calibrated Singer',
                'original_cv_q2': 'Original CV-WNA q=2', 'original_cv_q6': 'Original CV-WNA q=6',
                'original_singer': 'Original Singer'}


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.titlesize': 11, 'axes.labelsize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'text.color': '#243746', 'axes.labelcolor': '#243746',
                         'xtick.color': '#243746', 'ytick.color': '#243746',
                         'savefig.facecolor': 'white'})


def save(fig, output, name):
    fig.savefig(output / name, dpi=150, bbox_inches='tight')
    plt.close(fig)


def title_family(name):
    return FAMILY_TITLES.get(name, name.replace('_', ' ').capitalize())


def legend_models(labels, open_original=False):
    return [Line2D([], [], color=COLORS[i], marker='o', linestyle='none',
                   label=label, markersize=6,
                   markerfacecolor='none' if open_original and i >= 2 else COLORS[i])
            for i, label in enumerate(labels)]


def accuracy(frame, families, conditions, condition_titles, labels, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    offsets = np.linspace(-.28, .28, len(labels))
    for ax, family in zip(axes, families):
        for index, label in enumerate(labels):
            values = []
            for condition in conditions:
                x = frame[(frame.trajectory_family == family) &
                          (frame.availability == condition) & (frame.label == label)].position_rmse
                assert len(x) == 40
                values.append(np.quantile(x, [.25, .5, .75]))
            q = np.array(values).T
            ax.errorbar(np.arange(len(conditions)) + offsets[index], q[1],
                        yerr=[q[1] - q[0], q[2] - q[1]], color=COLORS[index],
                        marker='o', markersize=4, linestyle='none', capsize=3, linewidth=1.2)
        ax.set(title=title_family(family), xticks=range(len(conditions)),
               xticklabels=condition_titles, xlabel='Position availability')
        ax.grid(axis='y', color='#e4e8ec'); ax.set_axisbelow(True)
    axes[0].set_ylabel('Full-route position RMSE [m]')
    fig.suptitle('Held-out accuracy · median and IQR across 2 variants × 20 sensor draws', y=1.02)
    fig.legend(handles=legend_models(labels), loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, -.08), fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, 1))
    save(fig, output, 'heldout-model-comparison.png')


def uncertainty(frame, families, conditions, condition_titles, labels, output):
    grouped = frame.groupby(['trajectory_family', 'availability', 'label']).agg(
        error=('position_rmse', 'median'), coverage=('position_coverage', 'mean'),
        area=('mean_position_area', 'mean'))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), sharex='col')
    markers = ['o', 's', '^']
    for col, family in enumerate(families):
        for index, label in enumerate(labels):
            for j, condition in enumerate(conditions):
                row = grouped.loc[(family, condition, label)]
                kwargs = dict(marker=markers[j], edgecolors=COLORS[index],
                              facecolors=COLORS[index] if index < 2 else 'none',
                              s=38 if index < 2 else 74, linewidths=1.3, zorder=3)
                axes[0, col].scatter(row.error, row.coverage * 100, **kwargs)
                axes[1, col].scatter(row.error, row.area, **kwargs)
        axes[0, col].axhline(95, color='#555555', linestyle='--', linewidth=1)
        axes[0, col].set_title(title_family(family))
        axes[1, col].set(xlabel='Median full-route position RMSE [m]', yscale='log')
        for ax in axes[:, col]:
            ax.grid(color='#e4e8ec'); ax.set_axisbelow(True)
    axes[0, 0].set_ylabel('Mean joint position coverage [%]')
    axes[1, 0].set_ylabel('Mean 95% position-region area [m²]\n(log scale)')
    handles = legend_models(labels, open_original=True) + [Line2D([], [], marker=m, color='#555555', linestyle='none',
                                             label=t, markersize=6)
                                      for m, t in zip(markers, condition_titles)]
    handles += [Line2D([], [], color='#555555', linestyle='--',
                       label='Nominal 95% coverage', linewidth=1)]
    fig.suptitle('Accuracy, calibration and sharpness · held-out runs', y=1.01)
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, -.055), fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, 1))
    save(fig, output, 'heldout-uncertainty-and-sharpness.png')


def ablation(frame, families, conditions, condition_titles, output):
    keys = ['trajectory', 'trajectory_family', 'availability', 'seed', 'model_family', 'spike_probability']
    paired = frame.pivot(index=keys, columns='method', values='position_rmse')
    assert paired.notna().all().all()
    paired['difference'] = paired['Gated fusion'] - paired['Ordinary fusion']
    paired = paired.reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), sharey=True)
    models = ['cv', 'singer']
    for row, condition in enumerate(conditions):
        for col, family in enumerate(families):
            ax = axes[row, col]
            worse = {0.: [], .01: []}
            for index, model in enumerate(models):
                q = []
                for probability in [0., .01]:
                    x = paired[(paired.trajectory_family == family) &
                               (paired.availability == condition) &
                               (paired.model_family == model) &
                               (paired.spike_probability == probability)].difference
                    assert len(x) == 40
                    q.append(np.quantile(x, [.25, .5, .75]))
                    worse[probability].append(float((x > 0).mean()) * 100)
                q = np.array(q).T
                ax.errorbar(np.arange(2) + (index-.5)*.18, q[1],
                            yerr=[q[1]-q[0], q[2]-q[1]], color=COLORS[index],
                            marker='o', markersize=5, capsize=4, linestyle='none')
            ax.axhline(0, color='#555555', linewidth=1)
            ticklabels = [f'{name}\nGating worse (CV / Singer)\n{worse[p][0]:.1f}% / {worse[p][1]:.1f}%'
                          for p, name in [(0., 'No injected spikes'), (.01, '1% spike probability')]]
            ax.set(xticks=[0, 1], xticklabels=ticklabels,
                   title=f'{title_family(family)} · {condition_titles[row]}')
            ax.tick_params(axis='x', labelsize=8.5)
            ax.grid(axis='y', color='#e4e8ec'); ax.set_axisbelow(True)
        axes[row, 0].set_ylabel('Gated − ordinary position RMSE [m]')
    fig.suptitle('Soft-gating ablation · median and IQR of paired differences\nNegative: gating helps; positive: gating worsens error', y=1.03)
    fig.legend(handles=legend_models(['Calibrated CV-WNA', 'Calibrated Singer']),
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.025))
    fig.tight_layout(rect=(0, .055, 1, 1))
    save(fig, output, 'soft-gating-ablation.png')


def outage_evolution(frame, families, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharex=True)
    for col, family in enumerate(families):
        selected = frame[frame.trajectory_family == family]
        for index, model in enumerate(['cv', 'singer']):
            run = selected[selected.model_family == model].sort_values('time')
            assert len(run) == 1000
            axes[0, col].plot(run.time, run.position_error, color=COLORS[index], linewidth=1.2)
            axes[1, col].plot(run.time, run.position_area, color=COLORS[index], linewidth=1.2)
        start, end = selected.loc[selected.outage.astype(bool), 'time'].agg(['min', 'max'])
        for ax in axes[:, col]:
            ax.axvspan(start, end + .1, color='#edd99a', alpha=.4, zorder=0)
            ax.set_xlim(start-10, end+10)
            ax.grid(axis='y', color='#e4e8ec'); ax.set_axisbelow(True)
        axes[0, col].set_title(title_family(family))
        axes[1, col].set(xlabel='Time [s]', yscale='log')
    axes[0, 0].set_ylabel('Position error [m]')
    axes[1, 0].set_ylabel('95% position-region area [m²]\n(log scale)')
    fig.suptitle('Predeclared outage examples · first held-out variant, seed 300\nExtended position outage; velocity readings continue', y=1.03)
    fig.legend(handles=legend_models(['Calibrated CV-WNA', 'Calibrated Singer']),
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.025))
    fig.tight_layout(rect=(0, .055, 1, 1))
    save(fig, output, 'predefined-outage-evolution.png')


def trajectories(protocol, output):
    from run_experiment import make_route
    base = json.loads((ROOT / 'docs/results/default-config.json').read_text())
    families = list(dict.fromkeys(v['family'] for v in protocol['trajectories']))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3))
    variant_colors = ['#677684', '#0072B2', '#009E73']
    variant_names = ['Calibration variant', 'Held-out variant A', 'Held-out variant B']
    for col, family in enumerate(families):
        variants = [v for v in protocol['trajectories'] if v['family'] == family]
        for index, variant in enumerate(variants):
            route = make_route(protocol, variant, base)
            t, truth = route['time'], route['truth']
            axes[0, col].plot(truth[:, 0], truth[:, 1], color=variant_colors[index],
                              linestyle='--' if index == 0 else '-', linewidth=1.6)
            axes[1, col].plot(t, np.linalg.norm(truth[:, 2:4], axis=1),
                              color=variant_colors[index], linestyle='--' if index == 0 else '-', linewidth=1.4)
        axes[0, col].set(title=title_family(family), xlabel='x [m]', ylabel='y [m]')
        axes[0, col].set_aspect('equal', adjustable='datalim')
        axes[1, col].axvspan(40, 60, color='#edd99a', alpha=.35, zorder=0)
        axes[1, col].axvspan(40, 46, color='#c5a34b', alpha=.35, zorder=0)
        axes[1, col].set(xlabel='Time [s]', ylabel='Speed [m/s]', xlim=(0, 100))
        for ax in axes[:, col]:
            ax.grid(color='#e4e8ec'); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, linestyle='--' if i == 0 else '-', label=n)
               for i, (c, n) in enumerate(zip(variant_colors, variant_names))]
    handles += [Line2D([], [], color='#c5a34b', linewidth=7, alpha=.6, label='Short position outage: 40–46 s'),
                Line2D([], [], color='#edd99a', linewidth=7, alpha=.8, label='Extended position outage: 40–60 s')]
    fig.suptitle('Predeclared motion families · one calibration and two held-out variants per family', y=1.01)
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, -.045), fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, output, 'trajectory-families.png')


def calibration(frame, selection, output):
    # Candidate scores already apply the frozen equal-cell median objective.
    cv = frame[frame.model_family == 'cv'].sort_values('q')
    singer = frame[frame.model_family == 'singer']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={'width_ratios': [1.15, 1]})
    axes[0].plot(cv.q, cv.score, color=COLORS[0], marker='o', linewidth=1.6)
    axes[0].set(xscale='log', xticks=cv.q, xticklabels=[f'{v:g}' for v in cv.q],
                xlabel='CV-WNA q [m²/s³] · log scale', ylabel='Calibration score [m]', title='CV-WNA · nine candidates')
    axes[0].grid(color='#e4e8ec'); axes[0].set_axisbelow(True)
    optimum = cv[cv.config_id == selection['selected']['cv']['config_id']].iloc[0]
    axes[0].scatter([optimum.q], [optimum.score], s=125, facecolors='none', edgecolors='#202a33', linewidths=1.8, zorder=4)
    values = singer.pivot(index='acceleration_sd', columns='correlation_time', values='score').sort_index().sort_index(axis=1)
    im = axes[1].imshow(values.to_numpy(), cmap='Blues_r', aspect='auto')
    axes[1].set(xticks=range(len(values.columns)), xticklabels=[f'{v:g}' for v in values.columns],
                yticks=range(len(values.index)), yticklabels=[f'{v:g}' for v in values.index],
                xlabel='Singer correlation time [s]', ylabel='Acceleration SD [m/s²]', title='Singer · nine candidates')
    low, high = values.to_numpy().min(), values.to_numpy().max()
    for row in range(len(values.index)):
        for col in range(len(values.columns)):
            score = values.iloc[row, col]
            color = 'white' if score < low + .48 * (high-low) else '#172b3a'
            axes[1].text(col, row, f'{score:.4f}', ha='center', va='center', color=color, fontsize=12)
    best = singer[singer.config_id == selection['selected']['singer']['config_id']].iloc[0]
    bx = list(values.columns).index(best.correlation_time)
    by = list(values.index).index(best.acceleration_sd)
    axes[1].add_patch(plt.Rectangle((bx-.48, by-.48), .96, .96, fill=False, edgecolor='#e69f00', linewidth=3))
    fig.colorbar(im, ax=axes[1], label='Calibration score [m]', shrink=.9)
    fig.suptitle('Calibration sensitivity · lower score is better', y=1.03)
    fig.text(.5, -.015, 'Score: equal mean of six trajectory/availability cells, each a 10-seed median. Outlines identify the frozen global selections.',
             ha='center', fontsize=9)
    fig.tight_layout()
    save(fig, output, 'calibration-sensitivity.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'research/protocol.json')
    parser.add_argument('--results', type=Path, default=ROOT / 'research/results')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/assets/research')
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    selection = json.loads((args.results / 'selection.json').read_text())
    assert selection['protocol_sha256'] == hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    heldout = pd.read_csv(args.results / 'heldout.csv')
    gate = pd.read_csv(args.results / 'ablation.csv')
    scores = pd.read_csv(args.results / 'calibration-scores.csv').rename(columns={'selection_score': 'score'})
    times = pd.read_csv(args.results / 'outage-timeseries.csv')
    families = list(dict.fromkeys(v['family'] for v in protocol['trajectories']))
    conditions = [x['id'] for x in protocol['availability']]
    condition_titles = ['Continuous', '6 s outage', '20 s outage']
    assert set(heldout.label) == set(protocol['primary_configurations'])
    heldout['label'] = heldout.label.map(LABEL_TITLES)
    labels = [LABEL_TITLES[x] for x in protocol['primary_configurations']]
    assert len(labels) == 5 and len(families) == 3 and len(conditions) == 3
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    trajectories(protocol, args.output)
    accuracy(heldout, families, conditions, condition_titles, labels, args.output)
    calibration(scores, selection, args.output)
    uncertainty(heldout, families, conditions, condition_titles, labels, args.output)
    ablation(gate, families, protocol['ablation_conditions'], ['Continuous', '20 s outage'], args.output)
    outage_evolution(times, families, args.output)
    for file in sorted(args.output.glob('*.png')):
        print(f'{file.name}: {file.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
