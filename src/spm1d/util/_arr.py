
'''
Array utilities.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np


def isvector(y):
    return (np.ndim(y)==1) or (y.shape[1]==1)


def asarray(y):
    '''
    Flatten an array if it is not 2D.
    '''
    y = np.asarray(y)
    if isvector(y):
        y = y.flatten()
    return y

def as_numeric_array(x, name=None):
    """
    Convert array-like input to a numeric array. Returns arrays, scalars and
    None unchanged.
    """
    from .. exceptions import SPM1DError
    if isinstance(x, np.ndarray):            # ndarray subclasses included
        return x
    if not isinstance(x, (list, tuple)):
        return x                              # scalars, None, ...
    label = 'argument' if (name is None) else f'"{name}"'
    try:
        a = np.asarray( x )
    except Exception as e:
        raise SPM1DError( f'Could not interpret {label} as a numeric array: {e}. '
                          'Submit a numpy array, or a list or tuple that can be '
                          'converted to one.' ) from None
    if a.dtype == object:
        raise SPM1DError( f'Could not interpret {label} as a numeric array: the '
                          'result has dtype "object". That usually means the '
                          'rows have unequal lengths. Submit a rectangular '
                          'array, list or tuple.' )
    return a


def validate_design_matrix(X, name='X'):
    """
    Design matrix as a finite 2D float array.
    """
    from .. exceptions import SPM1DError

    if isinstance(X, (list, tuple)):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError):
            raise SPM1DError(
                f'"{name}" could not be read as a numeric array. Pass a '
                f'(J,ncolumns) numpy array of numbers, where J is the number of observations, or a nested list of '
                f'numbers.' )
    if not isinstance(X, np.ndarray):
        raise SPM1DError(
            f'"{name}" must be a numpy array (or a nested list of numbers); '
            f'the given value is of type {type(X).__name__}.' )
    if X.dtype.kind not in 'fiub':
        raise SPM1DError(
            f'"{name}" must hold numbers; its dtype is {X.dtype}.' )
    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        raise SPM1DError(
            f'"{name}" must be two-dimensional (J,ncolumns); the given array is '
            f'one-dimensional, with length {X.size}. For a single '
            f'regressor pass X[:, None].' )
    if X.ndim != 2:
        raise SPM1DError(
            f'"{name}" must be two-dimensional (J,ncolumns); the given array has '
            f'{X.ndim} dimensions, with shape {X.shape}.' )
    if X.shape[0] == 0:
        raise SPM1DError( f'"{name}" has no rows.' )
    if X.shape[1] == 0:
        raise SPM1DError(
            f'"{name}" has no columns. A '
            f'model with only an intercept is X = np.ones((J, 1)).' )

    bad = ~np.isfinite(X)
    if bad.any():
        n    = int( bad.sum() )
        i, j = (int(v[0]) for v in np.nonzero(bad))
        kind = ('NaN' if np.isnan(X[i, j]) else 'inf')
        #  The wording matches the check on y (stats/_argchecks.py).
        raise SPM1DError(
            f'"{name}" contains {n} non-finite values; the first is {kind} '
            f'at row {i}, column {j}.' )
    return X
