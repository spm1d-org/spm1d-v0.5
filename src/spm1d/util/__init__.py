
'''
Utility functions.
'''

# Copyright (C) 2026  Todd Pataky


from . _eq import isequal
from . _proc import interp, smooth
from . import _val
from . import _normality


def p_corrected_bonf(p, n):
    '''
    Deprecated v0.4 name for :func:`spm1d.prob.p_corrected_bonf` to be removed
    in v0.6.

    :Parameters:

    - *p* --- probability value computed from one of multiple tests
    - *n* --- number of tests

    :Returns:

    - Bonferroni-corrected *p* value min(1, n * p) with a
      ``SPM1DDeprecationWarning``
    '''
    import warnings
    from .. exceptions import SPM1DDeprecationWarning
    from .. prob import p_corrected_bonf as f
    warnings.warn( '"spm1d.util.p_corrected_bonf" is deprecated and will be removed in v0.6. Please use "spm1d.prob.p_corrected_bonf".', SPM1DDeprecationWarning, stacklevel=2 )
    return f( p, n )


def p_critical_bonf(alpha, n):
    '''
    Deprecated v0.4 name for :func:`spm1d.prob.p_critical_bonf` to be removed
    in v0.6.

    :Parameters:

    - *alpha* --- original Type I error rate
    - *n* --- number of tests

    :Returns:

    - Bonferroni-corrected critical *p* value alpha / n with a
      ``SPM1DDeprecationWarning``
    '''
    import warnings
    from .. exceptions import SPM1DDeprecationWarning
    from .. prob import p_critical_bonf as f
    warnings.warn( '"spm1d.util.p_critical_bonf" is deprecated and will be removed in v0.6. Please use "spm1d.prob.p_critical_bonf".', SPM1DDeprecationWarning, stacklevel=2 )
    return f( alpha, n )


def get_dataset(*args):
    '''
    .. warning:: No longer available

        The example datasets are in the jiku-data package. It can be installed
        with ``pip install "spm1d[data]"``.

    :Parameters:

    - Any arguments are accepted and ignored

    :Returns:

    - Nothing. Raises ``SPM1DNotImplementedError``
    '''
    from .. exceptions import SPM1DNotImplementedError
    raise SPM1DNotImplementedError( '"get_dataset" is no longer available. The example datasets are in the jiku-data package. Install it with pip install "spm1d[data]".' )


#  an unknown public name raises SPM1DAttributeError with a suggestion (see spm1d._attr)
from .. _attr import module_getattr as _module_getattr
__getattr__ = _module_getattr( __name__, globals(), hints={
    'threshold_table' : 'The critical heights of inference results are compared with the "print_zc_comparison" method of a result: spm1d.stats.ttest2(...).inference(0.05).print_zc_comparison(other).',
} )
