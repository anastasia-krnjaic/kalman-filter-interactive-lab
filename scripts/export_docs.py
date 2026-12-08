#!/usr/bin/env python3
"""Execute the unchanged notebook and export documentation from its live results.

Usage: python scripts/export_docs.py [--work-dir /tmp/kalman-docs]
Only docs/assets and docs/results are written in the repository. A working
copy of the executed notebook and the standalone explorer stay outside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'kalman_filter_interactive_lab.ipynb'


def export_results(ns, work_dir):
    """Presentation only: consume notebook functions and full-precision tables."""
    import importlib.metadata
    import platform
    import matplotlib.pyplot as plt
    import numpy as np

    assets, results = ROOT / 'docs/assets', ROOT / 'docs/results'
    assets.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    detail, summary, paired = (ns[k] for k in ('model_detail', 'model_summary', 'paired_summary'))
    for name, frame in [('model-detail', detail), ('model-summary', summary), ('paired-summary', paired)]:
        frame.to_csv(results / f'{name}.csv', index=False, float_format='%.17g')
    settings = ns['CONFIG']
    (results / 'default-config.json').write_text(json.dumps(settings, indent=2) + '\n')

    # Cross-check independently constructed explorer and comparison results.
    assert len(detail) == 2 * settings['seed_count'] * 4
    for record in ns['lab']['experiment']['benchmark']:
        if record['method'] == 'Gated fusion' and record['mode'] == 'filtered':
            row = detail[(detail.scenario == record['scenario']) &
                         (detail.seed == record['seed']) & (detail.model == 'Singer')].iloc[0]
            for a, b in [('position_rmse', 'rmse'), ('position_coverage', 'coverage95'),
                         ('velocity_rmse', 'velocity_rmse'), ('outage_rmse', 'outage_rmse')]:
                np.testing.assert_allclose(row[a], record[b], rtol=0, atol=0, equal_nan=True)
    for seed in range(settings['seed_start'], settings['seed_start'] + settings['seed_count']):
        continuous, outage = [ns['make_trial'](scenario, seed, settings) for scenario in ns['SCENARIOS']]
        available = np.isfinite(outage['position']).all(axis=1)
        np.testing.assert_array_equal(continuous['position'][available], outage['position'][available])
        np.testing.assert_array_equal(continuous['velocity'], outage['velocity'])
        np.testing.assert_array_equal(continuous['truth'], outage['truth'])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 12, 'axes.labelsize': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'text.color': '#243746', 'axes.labelcolor': '#243746',
                         'xtick.color': '#243746', 'ytick.color': '#243746'})

    def save(fig, name):
        fig.savefig(assets / name, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    # Reuse the notebook's two complementary input figures. Neither changes data.
    save(ns['plot_course_inputs'](settings, seed=settings['seed_start']), 'course-and-outages.png')
    sensor_figure = ns['plot_scenario_inputs'](settings, seed=settings['seed_start'])
    sensor_figure.set_size_inches(14, 5.3)
    save(sensor_figure, 'sensor-inputs.png')
    order = ns['model_order']
    labels = ['CV-WNA\nq = 2', 'CV-WNA\nq = 6 (ref.)', 'CV-WNA\nq = 18', 'Singer']
    colors = ['#4878a8', '#4878a8', '#4878a8', '#008578']
    lookup = summary.set_index(['scenario', 'model'])
    scenarios = ns['SCENARIOS']

    def axis_style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e2e8ed', linewidth=.8)
        ax.tick_params(axis='x', length=0, labelsize=10)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout='constrained')
    ymax = summary.position_rmse.max() * 1.22
    for ax, scenario in zip(axes, scenarios):
        values = [lookup.loc[(scenario, m), 'position_rmse'] for m in order]
        bars = ax.bar(labels, values, color=colors, width=.65)
        ax.bar_label(bars, fmt='%.3f', padding=5, fontsize=10)
        ax.set(title=scenario, ylim=(0, ymax), ylabel='Median full-trajectory position RMSE [m]')
        axis_style(ax)
    fig.suptitle('Position accuracy · causal gated fusion · 30 paired sensor realizations', fontsize=13)
    save(fig, 'model-position-rmse.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout='constrained')
    for ax, scenario in zip(axes, scenarios):
        values = [100 * lookup.loc[(scenario, m), 'position_coverage'] for m in order]
        ax.axhline(95, color='#555555', linestyle='--', linewidth=1.3, label='Nominal 95%')
        ax.scatter(range(4), values, c=colors, s=65, zorder=3)
        for x, y in enumerate(values):
            ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=10)
        ax.set(xticks=range(4), xticklabels=labels, title=scenario, ylim=(92, 100.8), xlim=(-.4, 3.4), yticks=[92, 94, 96, 98, 100],
               ylabel='Mean empirical joint 2D position coverage [%]')
        ax.legend(loc='lower right', frameon=False, fontsize=10)
        axis_style(ax)
    fig.suptitle('Pointwise uncertainty calibration · 95% is a reference, not an accuracy score', fontsize=13)
    save(fig, 'position-uncertainty-coverage.png')

    fig, ax = plt.subplots(figsize=(8, 4.1), layout='constrained')
    values = [lookup.loc[('Position outages', m), 'outage_rmse'] for m in order]
    bars = ax.bar(labels, values, color=colors, width=.6)
    ax.bar_label(bars, fmt='%.3f', padding=5, fontsize=11)
    ax.set(title='Position error during outages only · [44, 56) s and [150, 156) s',
           ylabel='Median outage-specific position RMSE [m]', ylim=(0, max(values) * 1.22))
    axis_style(ax)
    save(fig, 'outage-position-rmse.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout='constrained')
    for ax, scenario in zip(axes, scenarios):
        selected = paired[paired.scenario == scenario]
        wins = np.rint(selected.singer_win_fraction.to_numpy() * settings['seed_count']).astype(int)
        bars = ax.bar(['vs q = 2', 'vs q = 6 (ref.)', 'vs q = 18'], wins, color='#008578', width=.6)
        ax.bar_label(bars, labels=[f'{w} / {settings["seed_count"]}' for w in wins], padding=5)
        ax.set(title=scenario, ylabel='Singer wins [seeds]',
               ylim=(0, settings['seed_count'] * 1.18), yticks=[0, 10, 20, 30])
        axis_style(ax)
    fig.suptitle('Paired consistency on one route · descriptive counts, no significance test', fontsize=13)
    save(fig, 'paired-seed-consistency.png')

    ns['lab']['export'](str(work_dir / 'standalone'))
    html_path = work_dir / 'standalone/kalman_explorer.html'
    metadata = {
        'python': platform.python_version(),
        'packages': {p: importlib.metadata.version(p) for p in
                     ['numpy', 'matplotlib', 'pandas', 'ipython', 'jupyterlab', 'nbclient', 'nbformat']},
        'notebook_sha256': hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        'model_detail_rows': len(detail),
        'explorer_metric_records': len(ns['lab']['experiment']['benchmark']),
        'standalone_html_bytes': html_path.stat().st_size,
        'checks': ['60 Singer rows equal explorer gated-filter metrics exactly',
                   '30 seeds: shared available positions, all velocities and truth agree across scenarios'],
    }
    (results / 'reproduction.json').write_text(json.dumps(metadata, indent=2) + '\n')
    # Reuse the existing harness verbatim; a known failure is documented separately.
    (work_dir / 'original-interaction-harness.js').write_text(ns['_INTERACTION_HARNESS'])
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(json.dumps(metadata, indent=2))


def execute(work_dir):
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    before = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    kernel_dir = work_dir / 'kernels/phase1'
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Phase 1 isolated Python', 'language': 'python'}))
    manager = KernelManager(kernel_name='phase1',
                            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_dir.parent)]))
    notebook.cells.append(nbformat.v4.new_code_cell(
        'import runpy\n'
        f'_export = runpy.run_path({str(Path(__file__).resolve())!r})\n'
        f'_export["export_results"](globals(), _export["Path"]({str(work_dir)!r}))'))
    print('Executing every notebook code cell with its unchanged CONFIG...', flush=True)
    client = NotebookClient(notebook, km=manager, timeout=900,
                            resources={'metadata': {'path': str(ROOT)}})
    client.execute()
    nbformat.write(notebook, work_dir / 'executed-notebook.ipynb')
    assert hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() == before
    for output in notebook.cells[-1].outputs:
        if output.output_type == 'stream':
            print(output.text)
    print(f'Completed. Temporary execution and standalone export: {work_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, help='Keep execution artifacts outside the repository')
    args = parser.parse_args()
    if args.work_dir:
        destination = args.work_dir.expanduser().resolve()
        if destination == ROOT or ROOT in destination.parents:
            parser.error('--work-dir must be outside the repository')
        destination.mkdir(parents=True, exist_ok=True)
        execute(destination)
    else:
        with tempfile.TemporaryDirectory(prefix='kalman-docs-') as directory:
            execute(Path(directory))
