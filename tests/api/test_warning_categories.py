'''
Warning categories and attribution.
'''

import ast, os, pathlib, warnings
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DDeprecationWarning, SPM1DUserWarning

SRC = pathlib.Path(spm1d.__file__).parent


def _warn_categories():
    out = []
    for path in SRC.rglob('*.py'):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'warn' \
               and isinstance(node.func.value, ast.Name) and node.func.value.id in ('warnings', '_warnings'):
                cat = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == 'category'), None)
                name = cat.id if isinstance(cat, ast.Name) else ast.dump(cat) if cat is not None else None
                out.append((str(path.relative_to(SRC)), node.lineno, name))
    return out


def test_every_warning_uses_a_package_category():
    allowed = {'SPM1DDeprecationWarning', '_SPM1DDeprecationWarning', 'SPM1DUserWarning', 'SPM1DDimensionWarning', 'SPM1DNonSphericityWarning', 'SPM1DUncorrWarning', 'SPM1DDeveloperWarning', 'category'}
    bad = [(f, l, c) for f, l, c in _warn_categories() if c not in allowed]
    assert bad == [], bad


def test_deprecations_point_at_the_caller():
    spm1d.settings.reset_warnings()
    y0, y1 = np.random.randn(8, 101), np.random.randn(8, 101)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        spm = spm1d.stats.ttest2(y1, y0, equal_var=False)
        spm.inference(0.05, two_tailed=True)
    assert [x.category for x in w] == [SPM1DDeprecationWarning, SPM1DDeprecationWarning]
    assert all(x.filename == __file__ for x in w)


def test_advisory_warnings_point_at_the_caller():
    y = np.random.randn(8, 101)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        spm1d.stats.anova1(y, np.array([0] * 4 + [1] * 4))
    assert [x.category for x in w] == [SPM1DUserWarning]
    assert w[0].filename == __file__


def test_keyword_deprecations_warn_once_per_session():
    spm1d.settings.reset_warnings()
    y0, y1 = np.random.randn(8, 101), np.random.randn(8, 101)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        for _ in range(2):
            t = spm1d.stats.ttest2(y1, y0, equal_var=False)
            t.inference(0.05, two_tailed=True)
            t.inference(0.05, method='perm', iterations=20)
            t.inference(0.05, method='perm', nperm=20, force_iterations=True)
    assert [x.category for x in w] == [SPM1DDeprecationWarning] * 4
    assert all(x.filename == __file__ for x in w)
    spm1d.settings.reset_warnings()


def test_enable_warnings_false_silences_every_category():
    y = np.random.randn(8, 101)
    try:
        spm1d.settings.enable_warnings(False)
        with warnings.catch_warnings(record=True) as w:
            spm1d.stats.ttest2(y, y + 1, equal_var=True)
            spm1d.stats.anova1(y, np.array([0] * 4 + [1] * 4))
        assert w == []
    finally:
        spm1d.settings.enable_warnings(True)


def test_uncorr_inference_warns_on_every_call():
    import warnings
    import numpy as np, rft1d, spm1d
    from spm1d.exceptions import SPM1DUncorrWarning, SPM1DUserWarning
    assert issubclass(SPM1DUncorrWarning, SPM1DUserWarning)
    t = spm1d.stats.ttest(rft1d.randn1d(8, 41, 10, pad=True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t.inference(0.05, method='uncorr')
        t.inference(0.05, method='uncorr')
        t.inference(0.05, method='rft')
    kinds = [type(x.message) for x in w if isinstance(x.message, SPM1DUncorrWarning)]
    assert kinds == [SPM1DUncorrWarning, SPM1DUncorrWarning]
    assert all(x.filename == __file__ for x in w if isinstance(x.message, SPM1DUncorrWarning))   # attributed to the caller
    with warnings.catch_warnings(record=True) as w:
        warnings.filterwarnings('ignore', category=SPM1DUncorrWarning)
        t.inference(0.05, method='uncorr')
    assert not [x for x in w if isinstance(x.message, SPM1DUncorrWarning)]
