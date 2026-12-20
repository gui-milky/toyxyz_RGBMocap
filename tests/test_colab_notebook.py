"""Validate Colab notebook JSON structure and Python syntax of all code cells."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_notebook_valid_schema_and_syntax():
    nb_path = ROOT / 'colab' / 'RGBMoCap_Colab_Worker.ipynb'
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    assert isinstance(nb['cells'], list) and len(nb['cells']) >= 4
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 4
    for idx, cell in enumerate(code_cells, start=1):
        source = ''.join(cell['source'])
        # Strip IPython `!` shell-escape lines and line-continuation lines for AST check.
        filtered_lines = []
        skip_cont = False
        for line in source.splitlines():
            if skip_cont:
                skip_cont = line.rstrip().endswith('\\')
                continue
            if line.lstrip().startswith('!'):
                skip_cont = line.rstrip().endswith('\\')
                continue
            filtered_lines.append(line)
        ast.parse('\n'.join(filtered_lines), filename=f'cell_{idx}.py')
