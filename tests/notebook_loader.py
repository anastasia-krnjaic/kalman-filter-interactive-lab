"""Load the notebook's definitions without running its experiment or display cells."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_notebook():
    notebook = json.loads((ROOT / 'kalman_filter_interactive_lab.ipynb').read_text())
    namespace = {'__name__': 'notebook_under_test'}
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        # IPython's plotting magic is presentation-only, and invalid plain Python.
        source = '\n'.join(line for line in source.splitlines()
                           if not line.startswith('%matplotlib '))
        tree = ast.parse(source)
        for node in tree.body:
            keep = isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom))
            if isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                # Definitions only. Never execute lab launch or benchmark results.
                keep = bool(names) and all(n.isupper() or n in
                    ('position_observation', 'velocity_observation') for n in names)
            if keep:
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             f'notebook-cell-{index}', 'exec'), namespace)
    required = {'CONFIG', 'motion_matrices', 'run_filter', 'conditional_rts_smooth',
                'summarize', 'paired_motion_model_comparison', 'build_dashboard'}
    assert required <= namespace.keys(), 'Notebook definition loader needs updating'
    return namespace
