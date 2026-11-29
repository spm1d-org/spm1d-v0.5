'''
Library code does not import matplotlib eagerly or close the caller's figures.
'''

import ast
import io
import os
import subprocess
import sys

import pytest

import spm1d


SRC = os.path.dirname( os.path.dirname( os.path.abspath(spm1d.__file__) ) )
PKG = os.path.join(SRC, 'spm1d')


def _python(code):
    '''Run code in a fresh interpreter.'''
    env = dict(os.environ)
    env['PYTHONPATH'] = SRC + os.pathsep + env.get('PYTHONPATH', '')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [ln for ln in out.stdout.strip().split('\n') if ln.strip()]
    return lines[-1].strip() if lines else ''


def test_importing_spm1d_does_not_import_matplotlib():
    assert _python(
        'import sys, spm1d;'
        ' print("matplotlib" in sys.modules or "matplotlib.pyplot" in sys.modules)'
    ) == 'False'


def test_fitting_and_inference_do_not_import_matplotlib():
    assert _python(
        'import sys, numpy as np, spm1d;'
        ' y = np.random.RandomState(0).randn(12, 25);'
        ' spm1d.stats.ttest(y).inference(0.05);'
        ' print("matplotlib.pyplot" in sys.modules)'
    ) == 'False'


def test_permutation_inference_needs_only_the_runtime_dependencies():
    assert _python(
        'import sys; sys.modules["rich"] = None;'
        ' import numpy as np, spm1d;'
        ' y = np.random.RandomState(0).randn(12, 25);'
        ' ti = spm1d.stats.ttest(y).inference(0.05, method="perm", nperm=50);'
        ' print(ti.method, "rich.progress" in sys.modules)'
    ) == 'perm False'


def test_a_validation_run_does_not_import_matplotlib():
    assert _python(
        'import sys, warnings; warnings.simplefilter("ignore");'
        ' from spm1d.util._val._ui import *;'
        ' val_ttest(8, niter=20, valtype="z");'
        ' print("matplotlib.pyplot" in sys.modules)'
    ) == 'False'


def _library_files():
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            if f.endswith('.py'):
                yield os.path.join(root, f)


def _main_block_lines(tree):
    '''Line numbers inside "if __name__ == '__main__':".'''
    out = set()
    for node in tree.body:
        if isinstance(node, ast.If) and ('__main__' in ast.dump(node.test)):
            for x in ast.walk(node):
                if hasattr(x, 'lineno'):
                    out.add(x.lineno)
    return out


FORBIDDEN = ("plt.close('all')", 'plt.close("all")',
             "pyplot.close('all')", 'pyplot.close("all")')


def test_library_code_does_not_seize_the_figure_state():
    offenders = []
    for path in _library_files():
        with io.open(path, encoding='utf-8') as fh:
            src = fh.read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        skip = _main_block_lines(tree)
        for i, line in enumerate(src.split('\n'), 1):
            s = line.strip()
            if s.startswith('#') or (i in skip):
                continue
            for bad in FORBIDDEN:
                if bad in s:
                    offenders.append('%s:%d  %s'
                                     % (os.path.relpath(path, SRC), i, s[:60]))
    assert not offenders, (
        'library code outside a __main__ demo block calls into the global '
        'figure state:\n  ' + '\n  '.join(offenders))


def test_this_file_would_notice():
    src  = ("import matplotlib.pyplot as plt\ndef f():\n"
            "    plt.close('all')\n")
    tree = ast.parse(src)
    skip = _main_block_lines(tree)
    hits = [i for i, line in enumerate(src.split('\n'), 1)
            if (i not in skip) and any(b in line for b in FORBIDDEN)
            and not line.strip().startswith('#')]
    assert hits == [3]
    src2  = ("import matplotlib.pyplot as plt\nif __name__ == '__main__':\n"
             "    plt.close('all')\n")
    skip2 = _main_block_lines( ast.parse(src2) )
    assert 3 in skip2


def _imports_matplotlib(node):
    if isinstance(node, ast.Import):
        return any( a.name.split('.')[0] == 'matplotlib' for a in node.names )
    if isinstance(node, ast.ImportFrom):
        return (node.module or '').split('.')[0] == 'matplotlib'
    return False


def test_matplotlib_is_imported_only_inside_the_plot_subpackage():
    plotdir   = os.path.join(PKG, 'plot')
    offenders = []
    for path in _library_files():
        if os.path.commonpath([path, plotdir]) == plotdir:
            continue
        with io.open(path, encoding='utf-8') as fh:
            src = fh.read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        skip = _main_block_lines(tree)
        for node in ast.walk(tree):
            if _imports_matplotlib(node) and (node.lineno not in skip):
                offenders.append('%s:%d' % (os.path.relpath(path, SRC), node.lineno))
    assert not offenders, (
        'matplotlib imported outside spm1d/plot (and outside a __main__ demo '
        'block):\n  ' + '\n  '.join(offenders))


def test_the_import_rule_would_notice():
    src  = "def f():\n    from matplotlib.patches import Polygon\n    return Polygon\n"
    tree = ast.parse(src)
    hits = [n.lineno for n in ast.walk(tree) if _imports_matplotlib(n)]
    assert hits == [2]
