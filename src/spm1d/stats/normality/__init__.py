
'''
Deprecated v0.4 normality functions to be removed in v0.6. Use the
``test_normality`` result method instead.
'''

# Copyright (C) 2026  Todd Pataky

import warnings as _warnings
from ... exceptions import SPM1DDeprecationWarning as _SPM1DDeprecationWarning

from . import k2, sw


_V04_PROCEDURES = (
    'ttest', 'ttest_paired', 'ttest2', 'regress',
    'anova1', 'anova1rm',
    'anova2', 'anova2nested', 'anova2onerm', 'anova2rm',
    'anova3', 'anova3nested', 'anova3onerm', 'anova3rm', 'anova3tworm',
)

_warnings.filterwarnings('always', category=DeprecationWarning,
                         module=r'spm1d\.stats\.normality.*')


def _v04_deprecation(qualname, procedure=None):
    if procedure is None:
        return (f'"{qualname}" is deprecated and will be removed in v0.6. '
                f'Please use the "spm.test_normality" method.')
    return (f'"{qualname}" is deprecated and will be removed in v0.6. Please use:\n\n'
            f'spm = spm1d.stats.{procedure}(...).test_normality()')


def _residuals_k2(y):
    from .. _diag.normality import residuals
    return residuals( y )


def _residuals_sw(y):
    from ... util._normality import sw as _sw
    return _sw.residuals( y )


def _make_v04_shim(name, backend, backend_name):
    '''
    Build one v0.4 normality function.
    '''
    def _shim(*args, **kwargs):
        from .. import __dict__ as _stats_ns
        _warnings.warn( _v04_deprecation( f'spm1d.stats.normality.{backend_name}{name}', name ),
                        _SPM1DDeprecationWarning, stacklevel=2 )
        spm  = _stats_ns[name](*args, **kwargs)
        spm  = spm[0] if isinstance(spm, (list, tuple)) else spm   # v0.4 used the first effect
        return backend( spm.residuals )
    _shim.__name__ = name
    _shim.__qualname__ = name
    _shim.__doc__ = (f'Deprecated v0.4 entry point, removed in v0.6. Fits "spm1d.stats.{name}" '
                     'and tests the normality of its residuals. Use the "test_normality" '
                     'method of the result instead.')
    return _shim


def _install_v04_shims():
    import sys
    here = sys.modules[__name__]
    for name in _V04_PROCEDURES:
        setattr(here, name, _make_v04_shim(name, _residuals_k2, ''))
        setattr(k2,   name, _make_v04_shim(name, _residuals_k2, 'k2.'))
        setattr(sw,   name, _make_v04_shim(name, _residuals_sw, 'sw.'))


def residuals(r):
    '''
    Deprecated. To be removed in v0.6. Use the ``test_normality`` result method
    instead.
    '''
    _warnings.warn( _v04_deprecation('spm1d.stats.normality.residuals'), _SPM1DDeprecationWarning, stacklevel=2 )
    return _residuals_k2( r )


def dagostinoK2(r):
    '''
    Deprecated. To be removed in v0.6. Use the ``test_normality`` result method
    instead.
    '''
    _warnings.warn( _v04_deprecation('spm1d.stats.normality.dagostinoK2'), _SPM1DDeprecationWarning, stacklevel=2 )
    return _residuals_k2( r )


def shapirowilk(r):
    '''
    Deprecated. To be removed in v0.6. Use the ``test_normality`` result method
    instead.
    '''
    _warnings.warn( _v04_deprecation('spm1d.stats.normality.shapirowilk'), _SPM1DDeprecationWarning, stacklevel=2 )
    return _residuals_sw( r )


_install_v04_shims()


__all__ = ['k2', 'sw', 'residuals', 'dagostinoK2', 'shapirowilk'] + list(_V04_PROCEDURES)
