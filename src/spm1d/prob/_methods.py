'''
Inference methods available for 0D and 1D data.

    0D    param, perm
    1D    rft, perm, fdr, bonf, uncorr
'''

# Copyright (C) 2026  Todd Pataky


METHODS_0D = ('param', 'perm')
METHODS_1D = ('rft', 'perm', 'fdr', 'bonf', 'uncorr')

ALL_METHODS = tuple( sorted( set(METHODS_0D) | set(METHODS_1D) ) )


#  Replacement to suggest, keyed by the dimensionality the wrong method was requested for.
_INSTEAD = {0: 'method="param" or "perm"', 1: 'method="rft" (or "perm", "fdr", "bonf", "uncorr")'}


#  Keywords each 1D method accepts beyond alpha and roi. "_zc" is private: the
#  post hoc lists use it to fix a critical height derived from the omnibus
#  critical value.
KWARGS_1D = {
    'rft':    ('dirn', 'circular', 'withBonf', '_zc'),
    'perm':   ('dirn', 'nperm', 'circular', 'cluster_metric'),
    'fdr':    ('dirn', 'circular', 'approach'),
    'bonf':   ('dirn', 'circular'),
    'uncorr': ('dirn', 'circular'),
}

#  v0.4 names still accepted. check_kwargs translates them with a deprecation
#  warning.
_DEPRECATED_1D = ('two_tailed', 'iterations', 'force_iterations')


def _isnumber(x):
    import numpy as np
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)

def _isint(x):
    import numpy as np
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def check_alpha(alpha):
    from .. exceptions import SPM1DError, SPM1DTypeError
    if not _isnumber( alpha ):
        raise SPM1DTypeError( f'"alpha" must be a number in the open interval (0, 1); the given value is {alpha!r}.' )
    if not (0 < alpha < 1):
        raise SPM1DError( f'"alpha" must lie in the open interval (0, 1); the given value is {alpha!r}.' )


def check_kwargs(method, kwargs, STAT='T'):
    '''
    Validate keyword arguments for the chosen 1D inference method. Returns a
    new dictionary.
    '''
    from .. exceptions import SPM1DError, SPM1DTypeError, SPM1DKeywordError, SPM1DDeprecationWarning
    from .. _settings import settings, _user_stacklevel
    kw = dict( kwargs )

    #  deprecated names
    if 'two_tailed' in kw:
        if STAT != 'T':
            raise SPM1DError( f'"two_tailed" applies only to t statistics; this is an {STAT} statistic. Use "dirn=1".' )
        tt = kw.pop( 'two_tailed' )
        if not isinstance(tt, bool):
            raise SPM1DTypeError( f'"two_tailed" must be True or False; the given value is {tt!r}.' )
        if 'dirn' in kw:
            raise SPM1DError( 'Specify either "dirn" or the deprecated "two_tailed", not both.' )
        kw['dirn'] = 0 if tt else 1
        from .. stats._argparsers import _two_tailed_deprecation_msg
        settings._warn_once( _two_tailed_deprecation_msg(), SPM1DDeprecationWarning, stacklevel=_user_stacklevel() + 1 )
    if 'iterations' in kw:
        if method != 'perm':
            raise SPM1DKeywordError( f'Keyword argument "iterations" (deprecated, use "nperm") applies to method="perm", not method="{method}".' )
        if 'nperm' in kw:
            raise SPM1DKeywordError( '"iterations" and "nperm" are equivalent keywords. Only one can be used.' )
        kw['nperm'] = kw.pop( 'iterations' )
        from .. stats._argparsers import _iterations_deprecation_msg
        settings._warn_once( _iterations_deprecation_msg(), SPM1DDeprecationWarning, stacklevel=_user_stacklevel() + 1 )
    if 'force_iterations' in kw:
        if method != 'perm':
            raise SPM1DKeywordError( f'Keyword argument "force_iterations" (deprecated) applies to method="perm", not method="{method}".' )
        kw.pop( 'force_iterations' )
        from .. stats._argparsers import _force_iterations_deprecation_msg
        settings._warn_once( _force_iterations_deprecation_msg(), SPM1DDeprecationWarning, stacklevel=_user_stacklevel() + 1 )

    #  Private keywords (underscore) are plumbing and are not listed.
    accepted = KWARGS_1D[method]
    listed   = ', '.join( k  for k in accepted  if not k.startswith('_') )
    if (STAT != 'T') and ('dirn' in kw):
        #  direction has no meaning for a one-sided statistic
        raise SPM1DKeywordError( f'"dirn" does not apply to an {STAT} statistic; it applies to t statistics only.' )
    for key in kw:
        if key in accepted:
            continue
        others = [ m  for m, kk in KWARGS_1D.items()  if key in kk ]
        if others:
            raise SPM1DKeywordError(
                f'Keyword argument "{key}" does not apply to method="{method}". It applies to '
                + ', '.join( f'method="{m}"'  for m in others ) + '.\n'
                f'Keyword arguments for method="{method}": {listed}.' )
        raise SPM1DKeywordError(
            f'Unknown keyword argument "{key}" for inference with method="{method}".\n'
            f'Keyword arguments for method="{method}": {listed}  (plus alpha and roi).' )

    #  values
    if 'dirn' in kw:
        d = kw['dirn']
        if isinstance(d, bool) or (d not in (-1, 0, 1)):
            raise SPM1DError( f'"dirn" must be -1, 0 or 1, not {d!r}.' )
    for key in ('circular', 'withBonf'):
        if (key in kw) and not isinstance(kw[key], bool):
            raise SPM1DTypeError( f'"{key}" must be True or False; the given value is {kw[key]!r}.' )
    if '_zc' in kw:
        v = kw['_zc']
        if not _isnumber( v ):
            raise SPM1DTypeError( f'"_zc" must be a positive number; the given value is {v!r}.' )
        if not (v > 0):
            raise SPM1DError( f'"_zc" must be positive; the given value is {v!r}.' )
    if 'nperm' in kw:
        v = kw['nperm']
        if not _isint( v ):
            raise SPM1DTypeError( f'"nperm" must be an integer (or -1 for all unique permutations); the given value is {v!r}.' )
        if (v != -1) and (v < 10):
            raise SPM1DError( f'"nperm" must be at least 10, or -1 for all unique permutations; the given value is {v!r}.' )
    if 'cluster_metric' in kw:
        from . _perm.metrics import metric_dict
        if kw['cluster_metric'] not in metric_dict:
            raise SPM1DError( f'Unknown cluster_metric {kw["cluster_metric"]!r}; must be one of: {list(metric_dict.keys())}.' )
    if 'approach' in kw:
        if kw['approach'] not in ('bh', 'by'):
            raise SPM1DError( f'Unknown FDR approach {kw["approach"]!r}; must be "bh" (Benjamini-Hochberg) or "by" (Benjamini-Yekutieli).' )
    return kw


def check_method(method, dim):
    '''
    Raise if ``method`` is not a valid inference method for the data
    dimensionality.
    '''
    valid = METHODS_0D if (dim == 0) else METHODS_1D
    if method in valid:
        return
    from .. exceptions import SPM1DError
    if not isinstance(method, str):
        raise SPM1DError( f'"method" must be a string naming an inference method; the given value is {method!r}. Valid methods for {dim}D data are: {list(valid)}.' )
    if method in ALL_METHODS:
        raise SPM1DError(
            f'Inference method "{method}" cannot be used for {dim}D data. '
            f'For {dim}D data use {_INSTEAD[dim]}.' )
    raise SPM1DError(
        f'Unknown inference method "{method}". '
        f'Valid methods for {dim}D data are: {list(valid)}.' )
