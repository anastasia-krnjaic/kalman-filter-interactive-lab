#!/usr/bin/env python3
"""Plot two README summaries from published CSVs; no estimation or tuning.

Gating comparisons pool both frozen models, six held-out paths, two position-
availability conditions and 20 seeds. Pair methods before aggregating errors.
These shared-recording comparisons are descriptive, not independent samples.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CV, SINGER, REFERENCE = '#0072B2', '#009E73', '#56B4E9'
WORSE, TIED, INK = '#D55E00', '#A7B0B8', '#243746'
TIE_TOLERANCE_M = 1e-12


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def read_scores(path):
    rows = read_rows(path)
    scores = {row['label']: float(row['selection_style_score']) for row in rows}
    expected = {'original_cv_q2', 'original_cv_q6', 'calibrated_cv',
                'original_singer', 'calibrated_singer'}
    if len(rows) != 5 or set(scores) != expected:
        raise ValueError('Expected exactly the five published model scores')
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError('Model scores must be finite')
    return scores


def gating_summary(path):
    pairs = {}
    keys = ('trajectory', 'availability', 'seed', 'config_id', 'label', 'spike_probability')
    for row in read_rows(path):
        key = tuple(row[name] for name in keys)
        methods = pairs.setdefault(key, {})
        if row['method'] in methods:
            raise ValueError(f'Duplicate method for pair {key}')
        methods[row['method']] = row
    differences = {0.0: [], 0.01: []}
    for key, methods in pairs.items():
        if set(methods) != {'Ordinary fusion', 'Gated fusion'}:
            raise ValueError(f'Missing or unexpected method for pair {key}')
        ordinary, gated = methods['Ordinary fusion'], methods['Gated fusion']
        if ordinary['recording_hash'] != gated['recording_hash']:
            raise ValueError(f'Recording mismatch for pair {key}')
        difference = float(gated['position_rmse']) - float(ordinary['position_rmse'])
        if not np.isfinite(difference):
            raise ValueError(f'Undefined position RMSE for pair {key}')
        differences[float(gated['spike_probability'])].append(difference)
    summaries = []
    for probability, values in differences.items():
        d = np.asarray(values)
        if len(d) != 480:
            raise ValueError('Expected 480 paired model comparisons per condition')
        counts = [int(np.sum(d < -TIE_TOLERANCE_M)),
                  int(np.sum(d > TIE_TOLERANCE_M)),
                  int(np.sum(np.abs(d) <= TIE_TOLERANCE_M))]
        summaries.append(dict(spike_probability=probability, pairs=len(d),
                              median_change_m=float(np.median(d)),
                              improved=counts[0], worsened=counts[1], tied=counts[2],
                              percentages=[100 * count / len(d) for count in counts]))
    return summaries


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white'})


def tuning_figure(scores, path):
    fig, ax = plt.subplots(figsize=(9, 4.9))
    configurations = [('original_cv_q6', 'calibrated_cv', 'CV q=6 reference', REFERENCE, '--'),
                      ('original_cv_q2', 'calibrated_cv', 'CV q=2', CV, '-'),
                      ('original_singer', 'calibrated_singer', 'Singer', SINGER, '-')]
    for original, tuned, label, color, linestyle in configurations:
        ax.plot([0, 1], [scores[original], scores[tuned]], color=color,
                linestyle=linestyle, linewidth=1.8, marker='o', markersize=6)
        offset = 10 if original == 'original_cv_q2' else -10 if original == 'original_singer' else 0
        ax.annotate(f'{label}\n{scores[original]:.6f} m', (0, scores[original]),
                    xytext=(-15, offset), textcoords='offset points', ha='right', va='center',
                    color=INK if original == 'original_cv_q6' else color)
    for label, title, color, offset in [('calibrated_cv', 'Tuned CV', CV, -8),
                                       ('calibrated_singer', 'Tuned Singer', SINGER, 8)]:
        ax.annotate(f'{title}: {scores[label]:.6f} m', (1, scores[label]),
                    xytext=(15, offset), textcoords='offset points', va='center', color=color)
    gap_mm = 1000 * abs(scores['calibrated_singer'] - scores['calibrated_cv'])
    ax.set(xlim=(-.75, 2.0), ylim=(.645, .738), xticks=[0, 1],
           xticklabels=['Original parameters', 'After parameter tuning'],
           ylabel='Held-out score [m] · lower is better')
    ax.set_yticks(np.arange(.65, .74, .02))
    ax.grid(axis='y', color='#e4e8ec'); ax.set_axisbelow(True)
    ax.spines['bottom'].set_visible(False); ax.tick_params(axis='x', length=0, pad=12)
    fig.suptitle('Parameter tuning narrows the model difference', fontsize=15, y=.98)
    ax.set_title(f'Tuned scores differ by only {gap_mm:.1f} mm on the same held-out dataset',
                 fontsize=11, pad=18)
    fig.text(.5, .025, 'Score = equal mean of 18 path/availability median position RMSEs; not a pooled timestamp RMSE.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.10, right=.99, bottom=.17, top=.80)
    fig.savefig(path, dpi=160); plt.close(fig)


def gating_figure(summaries, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.1),
                                     gridspec_kw={'width_ratios': [1, 1.35]}, sharey=True)
    positions = [1, 0]
    for y, row in zip(positions, summaries):
        change_mm = 1000 * row['median_change_m']
        color = CV if change_mm < 0 else WORSE
        left.plot([0, change_mm], [y, y], color=color, linewidth=3)
        left.scatter([change_mm], [y], color=color, s=45, zorder=3)
        label = f'{change_mm:+.3f} mm' if abs(change_mm) < .1 else f'{change_mm:+.1f} mm'
        left.annotate(label, (change_mm, y), xytext=(0, 13),
                      textcoords='offset points', ha='center', fontsize=11)
        start = 0
        for value, color in zip(row['percentages'], [CV, WORSE, TIED]):
            right.barh(y, value, left=start, height=.32, color=color)
            if value:
                right.text(start + value / 2, y, f'{value:.1f}%', ha='center', va='center',
                           color=INK if color == TIED else 'white', fontsize=10)
            start += value
        if row['tied'] == 0:
            right.text(100, y - .27, 'Tied: 0%', ha='right', fontsize=9)
    left.axvline(0, color='#7a8590', linewidth=1, zorder=0)
    left.set(xlim=(-88, 23), ylim=(-.55, 1.65), xticks=[-80, -40, 0],
             yticks=positions, yticklabels=['No injected spikes', '1% spike probability'],
             xlabel='Gated − ordinary RMSE [mm]')
    right.set(xlim=(0, 100), xticks=[0, 50, 100], xlabel='Share of paired comparisons [%]')
    for ax in (left, right):
        ax.grid(axis='x', color='#e4e8ec'); ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    left.set_title('Median paired error change', fontsize=12)
    right.set_title('Improved, worsened, or tied', fontsize=12)
    right.legend(handles=[Patch(color=c, label=s) for c, s in zip([CV, WORSE, TIED],
                  ['Improved', 'Worsened', 'Tied'])], loc='upper center',
                  bbox_to_anchor=(.5, 1.03), ncol=3, fontsize=9, frameon=False)
    fig.suptitle('Soft gating helps with spikes, but not every comparison', fontsize=14, y=.98)
    fig.text(.5, .055, '480 pairs per condition: 2 tuned models × 6 paths × 2 position-availability conditions × 20 seeds.',
             ha='center', fontsize=9)
    fig.text(.5, .012, 'Negative change means lower error. Shared recordings make these correlated, descriptive comparisons.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.20, right=.98, bottom=.24, top=.79, wspace=.23)
    fig.savefig(path, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'research/results')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/assets/research')
    args = parser.parse_args()
    scores = read_scores(args.results / 'heldout-overall.csv')
    gating = gating_summary(args.results / 'ablation.csv')
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    tuning_figure(scores, args.output / 'model-tuning-summary.png')
    gating_figure(gating, args.output / 'gating-summary.png')
    print(json.dumps({'heldout_scores_m': scores, 'gating_pairs': gating}, indent=2))


if __name__ == '__main__':
    main()
