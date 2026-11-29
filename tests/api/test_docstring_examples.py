'''
Docstring examples of the spm1d.stats procedures print what the docstrings
show.
'''

import doctest
import warnings
import pytest
import matplotlib
import matplotlib.pyplot
import spm1d

jd = pytest.importorskip( 'jikudata' )


PROCEDURES = [
    'ttest', 'ttest_paired', 'ttest2', 'regress',
    'anova1', 'anova1rm', 'anova2', 'anova2nested', 'anova2onerm', 'anova2rm',
    'anova3', 'anova3nested', 'anova3onerm', 'anova3rm', 'anova3tworm', 'ancova', 'glm',
    'ci_onesample', 'ci_pairedsample', 'ci_twosample',
    'eqvartest',
    'cca', 'hotellings', 'hotellings_paired', 'hotellings2',
    'manova1', 'manova2', 'manova3', 'mancova',
]

OTHER = [
    'plot.plot_mean_sd', 'plot.plot_ci', 'plot.plot_ci_0d', 'plot.plot_ci_multisample', 'plot.plot_ci_multisample_0d',
    'plot.plot_spm', 'plot.plot_spmi', 'plot.plot_spmi_threshold_label', 'plot.plot_spmi_p_values',
    'plot.plot_cluster_patches', 'plot.plot_cluster_bars', 'plot.plot_cluster_barh',
    'plot.plot_effects', 'plot.plot_effect', 'plot.plot_effectsize',
    'plot.plot_design', 'plot.plot_spm_design', 'plot.plot_variance_components',
    'io.save', 'io.load',
    'rng.ttest', 'rng.ttest_paired', 'rng.ttest2', 'rng.regress',
    'rng.anova1', 'rng.anova1rm', 'rng.anova2', 'rng.anova2onerm', 'rng.anova2rm',
    'rng.anova3', 'rng.anova3onerm', 'rng.anova3rm', 'rng.anova3tworm', 'rng.ancova',
    'rng.hotellings', 'rng.hotellings_paired', 'rng.hotellings2',
    'rng.manova1', 'rng.manova2', 'rng.manova3', 'rng.mancova', 'rng.cca',
    'rng.compound_symmetry', 'rng.ar1', 'rng.epsilon', 'rng.from_epsilon',
    'rng.estimate_fwhm', 'rng.estimate_lkc', 'rng.fwhm2lkc', 'rng.lkc2fwhm',
]


def _resolve(root, name):
    obj = root
    for a in name.split('.'):
        obj = getattr( obj, a )
    return obj


def _run(fn, name):
    matplotlib.use( 'Agg' )
    finder = doctest.DocTestFinder( recurse=False )
    tests  = finder.find( fn, name, globs={} )
    assert tests and tests[0].examples, f'{name} has no docstring example'
    runner = doctest.DocTestRunner( optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS )
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        for t in tests:
            runner.run( t )
    assert runner.failures == 0, f'{name}: {runner.failures} failing example(s)'


@pytest.mark.parametrize( 'name', PROCEDURES )
def test_stats_docstring_example_runs_and_matches(name):
    _run( _resolve( spm1d.stats, name ), name )


@pytest.mark.parametrize( 'name', OTHER )
def test_other_docstring_example_runs_and_matches(name, tmp_path, monkeypatch):
    monkeypatch.chdir( tmp_path )   # the io examples write a file
    _run( _resolve( spm1d, name ), name )
    matplotlib.pyplot.close( 'all' )
