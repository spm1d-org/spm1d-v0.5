'''
Covariance component modeling and estimation.

References:

Friston, K. J., Penny, W. D., Ashburner, J. T., Kiebel, S. J., & Nichols, T. E.
(Eds.). (2011). Statistical parametric mapping: the analysis of functional
brain images. Elsevier.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


#--- covariance model names -------------------------------------------------


COV_MODELS = ('iid', 'unstructured')


class _Unset(object):
    """Sentinel for a missing argument."""
    def __repr__(self):
        return '<unset>'

UNSET = _Unset()


def resolve_cov_model(cov_model=UNSET, equal_var=None, default='unstructured'):
    '''
    Resolve covariance model from ``cov_model`` and ``equal_var``.
    '''
    from ... exceptions import SPM1DDeprecationWarning, SPM1DError, SPM1DTypeError

    #  cov_model equal to the procedure's default counts as not given.
    #  equal_var None is its v0.4 default.
    given_cm = not ( isinstance(cov_model, _Unset) or (isinstance(cov_model, str) and cov_model == default) )
    given_ev = not ( isinstance(equal_var, _Unset) or (equal_var is None) )

    if given_cm and given_ev:
        raise SPM1DError('Specify either "cov_model" or the deprecated "equal_var", not both.')

    if given_ev or (given_cm and isinstance(cov_model, (bool, np.bool_))):
        b   = equal_var if given_ev else cov_model
        if not isinstance(b, (bool, np.bool_)):
            raise SPM1DTypeError(f'"equal_var" must be True or False; the given value is {b!r}.')
        name = 'iid' if b else 'unstructured'
        msg  = ('"equal_var" is deprecated. Use cov_model="unstructured" instead of '
                'equal_var=False, or cov_model="iid" instead of equal_var=True.')
        from ... _settings import settings, _user_stacklevel
        settings._warn_once( msg, SPM1DDeprecationWarning, stacklevel=_user_stacklevel() + 1 )
        return name

    if not given_cm:
        return default

    if isinstance(cov_model, str):
        if cov_model not in COV_MODELS:
            raise SPM1DError(f'Unknown cov_model {cov_model!r}. Must be one of: {list(COV_MODELS)}, '
                             'or a list of covariance component matrices.')
        return cov_model

    # an explicit list of covariance components
    if not isinstance(cov_model, (list, tuple)):
        raise SPM1DTypeError(f'"cov_model" must be one of {list(COV_MODELS)} or a list of covariance component matrices; the given value is of type {type(cov_model).__name__}.')
    return cov_model
