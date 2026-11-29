'''
The installed data package matches this test suite.
'''

import pytest

import jikudata as jd


REQUIRED = 'jiku-data>=0.2.1'

HOWTO = ('\n\nThe installed jiku-data predates what this suite needs.  Install '
         'the required version:\n\n    pip install --upgrade --no-deps "%s"'
         '\n\nIf jikudata is being imported from a CHECKOUT rather than from '
         'site-packages, pip will not change what is read -- update that '
         'checkout instead.  Its location:\n    %%s' % REQUIRED)


def _dataset(name):
    for d in jd.datasets.iter_all():
        if d.name == name:
            return d
    pytest.fail('%s is not in this jiku-data build.%s' % (name, HOWTO % _where()))


def _where():
    import os
    return os.path.dirname( jd.__file__ )


def test_expected_results_are_per_effect():
    d      = _dataset('SPM1D_ANOVA3RM_2x2x2')
    fwhms  = [float(e.fwhm)  for e in d.expected]
    assert len(fwhms) > 1, \
        ('SPM1D_ANOVA3RM_2x2x2 has %d expected result(s);  it has seven effects.%s'
         % (len(fwhms), HOWTO % _where()))
    assert len(set(fwhms)) > 1, \
        ('every effect of SPM1D_ANOVA3RM_2x2x2 carries the same FWHM (%.5f), so '
         'these are dataset-level expectations from before the per-effect '
         'regeneration.%s' % (fwhms[0], HOWTO % _where()))


def test_the_fwhm_estimator_is_pinned():
    d = _dataset('SPM1D_ANOVA2RM_2x3')
    m = getattr(d.params, 'fwhm_method', None)
    assert m == 'spm1d-v04', \
        ('the 1D parameters declare fwhm_method=%r, expected "spm1d-v04".%s'
         % (m, HOWTO % _where()))


def test_the_pin_in_requirements_matches_this_file():
    import os
    root = os.path.dirname( os.path.dirname( os.path.dirname(
                            os.path.abspath(__file__) ) ) )
    for name in ('requirements.txt', 'pyproject.toml'):
        path = os.path.join( root, name )
        if not os.path.isfile( path ):
            pytest.skip('%s not found beside the test tree' % name)
        with open( path ) as fh:
            text = fh.read()
        assert REQUIRED in text, \
            ('%s no longer holds the requirement this file expects.\n'
             'Expected to find:\n    %s\nUpdate all three, in the same commit.' % (name, REQUIRED))


def test_the_rohwer_expectation_is_a_single_result():
    d = _dataset('Rohwer')
    assert not isinstance(d.expected, list), \
        ('Rohwer carries a list of %d expected result(s);  the pinned build stores a '
         'single result.%s' % (len(d.expected), HOWTO % _where()))


def test_the_anova3_datasets_are_present():
    for name in ('R_Npk', 'R_CO2', 'DatariumPerformance', 'Gen0D_anova3tworm'):
        _dataset( name )
