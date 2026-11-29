'''
The progress bar adapts to where its output is going.
'''

import numpy as np
import pytest

import spm1d
from spm1d.util import _prog as prog


def test_factory_returns_null_when_output_is_not_a_terminal():
    bar = prog.ProgressBar(50, 100, 'Permuting')
    assert isinstance(bar, prog.NullProgressBar)


def test_factory_honours_the_config_switch():
    spm1d.settings.enable_progress(False)
    try:
        assert isinstance(prog.ProgressBar(50, 100, 'x'), prog.NullProgressBar)
    finally:
        spm1d.settings.enable_progress(True)
    assert spm1d.settings.progress_on is True


def test_factory_returns_terminal_bar_on_a_tty(monkeypatch):
    monkeypatch.setattr(prog, '_isatty', lambda: True)
    monkeypatch.setattr(prog, 'in_notebook', lambda: False)
    bar = prog.ProgressBar(50, 100, 'Permuting')
    assert isinstance(bar, prog.TerminalProgressBar)
    bar.update(1)
    bar.destroy()


def test_factory_returns_notebook_bar_under_a_kernel(monkeypatch):
    monkeypatch.setattr(prog, 'in_notebook', lambda: True)
    bar = prog.ProgressBar(50, 100, 'Permuting')
    assert isinstance(bar, prog.NotebookProgressBar)


def test_notebook_bar_throttles_and_completes(monkeypatch):
    drawn = []

    class _Handle:
        def update(self, html):
            drawn.append(html)

    monkeypatch.setattr(prog, 'in_notebook', lambda: True)
    monkeypatch.setattr('IPython.display.display',
                        lambda *a, **k: _Handle())
    bar = prog.ProgressBar(width=10, iterations=1000, label='Permuting')
    for i in range(1000):
        bar.update(i)
    n_during = len(drawn)
    bar.destroy()
    assert n_during <= 12, n_during          # ~width redraws, not 1000
    assert 'value="1000"' in drawn[-1].data


def test_all_implementations_share_the_interface():
    for cls in (prog.TerminalProgressBar, prog.NullProgressBar):
        assert hasattr(cls, 'update') and hasattr(cls, 'destroy')
    assert hasattr(prog.NotebookProgressBar, 'update')
    assert hasattr(prog.NotebookProgressBar, 'destroy')


def test_in_notebook_is_false_under_pytest():
    assert prog.in_notebook() is False


def test_permutation_inference_runs_with_progress_suppressed():
    y = np.random.default_rng(0).normal(size=(10, 21))
    y[:, 5:15] += 1.5
    spm = spm1d.stats.ttest(y)
    spmi = spm.inference(0.05, method='perm', nperm=100)
    assert spmi.method == 'perm'
    assert np.isfinite(float(spmi.zc))
