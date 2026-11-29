'''
Argument checks for user-facing functions.
'''

# Copyright (C) 2026  Todd Pataky


import warnings
import numpy as np


#  Re-exported here because the design layer needs both and must not import
#  spm1d.stats.
from .. exceptions import SPM1DError, SPM1DSingleObservationError, SPM1DDimensionWarning, SPM1DUserWarning
from .. _settings import _user_stacklevel
from .. util._arr import as_numeric_array as asarray


#  Array-like arguments that must not be coerced. cov_model may be an explicit
#  list of covariance component matrices.
NO_COERCE = ('cov_model',)


def asarray_args(args, kwargs):
    """
    Convert all array-like arguments to arrays.
    """
    args   = tuple( asarray(a) for a in args )
    kwargs = { k : (v if k in NO_COERCE else asarray(v, k))
               for k,v in kwargs.items() }
    return args, kwargs


#  0D / 1D discrimination by the roughness var(diff(y))/var(y). Independent
#  observations give about 2 and a continuum falls toward 0.

#  Below this ratio the array is treated as a continuum.
_ROUGHNESS_CUT = 0.75

#  Shorter arrays are not scored.
_MIN_LENGTH    = 6


def _roughness(y):
    """
    Roughness of y as var(diff(r)) / var(r) where r is y with its linear trend
    removed. Returns None if undefined.
    """
    y = np.asarray(y, dtype=float).ravel()
    if y.size < _MIN_LENGTH:
        return None
    t = np.linspace(-1, 1, y.size)
    #  Cubic rather than linear because ordered scalar data can carry a curved
    #  trend that would read as smoothness.
    X = np.column_stack( [t ** k for k in range(4)] )
    r  = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    v  = r.var()
    vy = y.var()
    #  Exactly linear and constant arrays are not scored.
    if (not (vy > 0)) or (not (v > 0)) or (v < 1.0e-20 * vy):
        return None
    return float( np.diff(r).var() / v )


def _is_monotone(y):
    """True if non-decreasing or non-increasing."""
    d = np.diff( np.asarray(y, dtype=float).ravel() )
    return bool( np.all(d >= 0) or np.all(d <= 0) )


class Checker(object):
    def _check_dvdim_mv(self, Y, name):
        """
        check_dvdim for multivariate procedures.
        """
        if Y.ndim not in (2, 3):
            return

        if Y.shape[0] == 1:
            raise SPM1DSingleObservationError(
                '"%s" has shape %s. This is a multivariate procedure. It '
                'requires "%s" with shape (J,I) for 0D data and (J,Q,I) for 1D '
                'data where J, Q and I are the numbers of observations, '
                'domain points and vector components respectively and '
                'where J>1.'
                % (name, tuple(Y.shape), name) )

        if Y.ndim != 2:
            return

        #  Each component is scored down the first axis. Every component must
        #  look like a continuum and none may be monotone.
        r = [ _roughness( Y[:, i] ) for i in range(Y.shape[1]) ]
        if any( v is None for v in r ):
            return
        if max(r) >= _ROUGHNESS_CUT:
            return
        if any( _is_monotone( Y[:, i] ) for i in range(Y.shape[1]) ):
            return
        warnings.warn(
            '"%s" has shape %s with smooth columns. That makes it appear as '
            'if these data are 1D where "%d" represents domain points (such as '
            'time points). This is a multivariate procedure. For '
            'multivariate procedures "%s" must be shaped either (J,I) for 0D '
            'data or (J,Q,I) for 1D data, where J, Q, and I represent the '
            'numbers of observations, domain points and vector components, '
            'respectively.\n\n'
            'If "%s" is indeed 1D it must be reshaped into a (J,Q,I) array for '
            'multivariate analysis. If it is instead 0D you may ignore this '
            'warning, or optionally silence it with:\n\n'
            'warnings.filterwarnings("ignore", '
            'category=spm1d.exceptions.SPM1DDimensionWarning).'
            % (name, tuple(Y.shape), Y.shape[0], name, name),
            SPM1DDimensionWarning, stacklevel=_user_stacklevel() )


    def check(self):
        pass

    def check_1d(self, x, argnum, label):
        """
        Check that label and covariate arguments are one-dimensional.
        """
        ndim = np.ndim(x)
        if ndim == 1:
            return
        raise SPM1DError(
            '"%s" must be one-dimensional, with one value per observation. '
            'The given array is %d-dimensional, with shape %s.'
            % (label, ndim, tuple(np.shape(x))) )

    def check_2d(self, Y):
        pass

    def check_array(self, Y, name='y'):
        # Coercion happens in the checkargs decorator. What remains to reject
        # is input that is not array-like at all.
        if not isinstance(Y, np.ndarray):
            raise SPM1DError(
                '"%s" must be a numpy array-like. The given value is a %s and cannot be converted to an array.' % (name, type(Y).__name__) )
        if not np.issubdtype(Y.dtype, np.number):
            msg   = ('Array of dtype "%s" detected. The data must be numeric.'
                     % Y.dtype)
            raise SPM1DError(msg)
        self.check_finite(Y, name)

    def check_cov_model(self, cov_model):
        from . _glm.cov import COV_MODELS
        if isinstance(cov_model, str):
            if cov_model not in COV_MODELS:
                msg   = 'Unknown cov_model %r. Must be one of: %s, or a list of covariance component matrices.' % (cov_model, list(COV_MODELS))
                raise SPM1DError(msg)
        elif not isinstance(cov_model, (list, tuple, bool, np.bool_)):
            from .. exceptions import SPM1DTypeError
            raise SPM1DTypeError('"cov_model" must be one of %s or a list of covariance component matrices. The given value is of type %s.' % (list(COV_MODELS), type(cov_model).__name__))

    def check_mu(self, mu, Y):
        """Check the datum of a one-sample test."""
        from .. exceptions import SPM1DTypeError
        if isinstance(mu, bool) or not isinstance(mu, (int, float, np.integer, np.floating, np.ndarray)):
            raise SPM1DTypeError('"mu" must be a number (0D) or a (Q,) array (1D). The given value is of type %s.' % type(mu).__name__)
        if isinstance(mu, np.ndarray):
            if mu.dtype.kind not in 'iuf':
                raise SPM1DTypeError('"mu" must be numeric. The given array has dtype %s.' % mu.dtype)
            Q = Y.shape[1] if (Y.ndim == 2) else 1
            if (mu.ndim > 1) or (mu.size not in (1, Q)):
                raise SPM1DError('"mu" must be a scalar or a (Q,) array matching the %d nodes of "y". The given array has shape %s.' % (Q, mu.shape))

    def check_datum(self, datum):
        """
        Check confidence interval datum.
        """
        if datum in ('difference', 'meanA'):
            return
        raise SPM1DError(
            'Unknown datum %r. Must be "difference" (the default) or "meanA".' % (datum,) )

    def check_ci_mu(self, datum, mu, Y):
        """
        Check ``mu`` for a two-sample or paired confidence interval.
        """
        if mu is None:
            return
        if datum == 'meanA':
            if mu in ('meanB', 'tailB'):
                return
            raise SPM1DError(
                'Unknown mu %r for datum="meanA". Must be "meanB" (the default) or "tailB".' % (mu,) )
        self.check_mu( mu, Y )

    def check_dvdim(self, Y, name='y', mv=False):
        """
        Check dependent variable shape. Raises an error for a single
        observation and a warning for a 1D array resembling a continuum.
        """
        Y = np.asarray(Y)
        if mv:
            return self._check_dvdim_mv(Y, name)

        if (Y.ndim == 2) and (Y.shape[0] == 1) and (Y.shape[1] > 1):
            raise SPM1DSingleObservationError(
                '"%s" has shape %s. This is a univariate procedure. It '
                'requires "%s" with shape (J,) for 0D data and (J,Q) for 1D '
                'data where J and Q are the numbers of observations and '
                'domain points respectively and where J>1.'
                % (name, tuple(Y.shape), name) )

        if Y.ndim != 1:
            return
        r = _roughness( Y )
        if (r is None) or (r >= _ROUGHNESS_CUT) or _is_monotone( Y ):
            return
        warnings.warn(
            '"%s" is a (%d,) array containing smoothly varying values. This is '
            'a univariate procedure, and for univariate procedures "%s" must '
            'be shaped either (J,) for 0D data or (J,Q) for 1D data, where J '
            'and Q are the numbers of observations and domain points, '
            'respectively.\n\n'
            'If "%s" is a single 1D observation, then more observations must '
            'be added to make it a (J,%d) array. If it is instead 0D you may '
            'ignore this warning, or optionally silence it with:\n\n'
            'warnings.filterwarnings("ignore", '
            'category=spm1d.exceptions.SPM1DDimensionWarning).'
            % (name, Y.size, name, name, Y.size),
            SPM1DDimensionWarning, stacklevel=_user_stacklevel() )

    def check_equal_J(self, Y0, Y1, name0, name1):
        """
        Check that two arguments have the same number of observations.
        """
        J0, J1 = Y0.shape[0], Y1.shape[0]
        if J0 == J1:
            return
        raise SPM1DError(
            '"%s" has %d observations but "%s" has %d. These must agree: '
            'each is one value per observation, in the same order.'
            % (name0, J0, name1, J1) )

    def check_equal_Q(self, Y0, Y1):
        if Y0.ndim != Y1.ndim:
            raise SPM1DError('The two samples must have the same dimensionality: one is %dD (shape %s) and the other %dD (shape %s). Both must be (J,) arrays of scalars or both (J,Q) arrays of continua, where J and Q are the numbers of observations and domain points, respectively.' % (Y0.ndim, Y0.shape, Y1.ndim, Y1.shape))
        if (Y0.ndim > 1) and (Y1.ndim > 1):
            Q0,Q1     = Y0.shape[1], Y1.shape[1]
            if Q0!=Q1:
                msg   = 'Unequal number of nodes in (J,Q) arrays (Q1=%d, Q2=%d), where J and Q are the numbers of observations and domain points, respectively. Q1 must equal Q2.' %(Q0,Q1)
                raise SPM1DError(msg)

    def check_factor_levels(self, x, label):
        """
        Check that a factor has at least two levels.
        """
        if np.unique(x).size >= 2:
            return
        if label == 'SUBJ':
            raise SPM1DError(
                'Only one subject was found in "%s". A repeated-measures '
                'design needs at least two subjects.' % label )
        raise SPM1DError(
            'Factor "%s" has only one level. An ANOVA needs at least two '
            'levels per factor.' % label )

    def check_finite(self, Y, name='y'):
        """
        Raise if the data contain NaN or inf. Only unmasked entries of a masked
        array are checked.
        """
        if np.ma.isMaskedArray(Y):
            v = Y.compressed()
        else:
            v = np.asarray(Y)
        if v.size == 0:
            return
        bad = ~np.isfinite(v)
        if not bad.any():
            return
        n     = int( bad.sum() )
        first = np.asarray(Y)[ tuple(i[0] for i in np.nonzero(~np.isfinite(np.asarray(Y)))) ]
        kind  = 'NaN' if np.isnan(first) else 'inf'
        loc   = tuple( int(i[0]) for i in np.nonzero(~np.isfinite(np.asarray(Y))) )
        raise SPM1DError(
            '"%s" contains %d non-finite values. The first is %s at index '
            '%s. Remove or impute the affected observations before '
            'fitting.' % (name, n, kind, loc) )

    def check_size(self, Y):
        pass

    def check_zero_variance(self, Y, only_warning=False):
        """
        Does nothing (zero variance is checked at inference).
        """
        return


#  Fit-time note that a two-level one-way design is a two-sample design in
#  disguise.
_TWO_LEVEL = {
    'anova1'  : ('A one-way ANOVA with two levels is equivalent to a two-sample t test '
                 '(ttest2) under the same assumptions. The F statistic is equal to the '
                 'square of the t statistic. The simpler test (spm1d.stats.ttest2) is recommended.'),
    'anova1rm': ('A one-way repeated-measures ANOVA with two levels is equivalent to a '
                 'paired t test (ttest_paired) under the same assumptions. The F '
                 'statistic is equal to the square of the t statistic. The simpler test '
                 '(spm1d.stats.ttest_paired) is recommended.'),
    'manova1' : ("A one-way MANOVA with two groups is equivalent to a two-sample "
                 "Hotelling's T2 test (hotellings2) under the same assumptions. The simpler "
                 "test (spm1d.stats.hotellings2) is recommended."),
}

def warn_two_levels(testname, A):
    '''
    Warn if a one-way design's factor has two levels.
    '''
    if (testname in _TWO_LEVEL) and (np.unique( A ).size == 2):
        warnings.warn( _TWO_LEVEL[testname], SPM1DUserWarning, stacklevel=_user_stacklevel() )


class _CheckerANOVA(Checker):
    """
    Argument checks shared by ANOVA procedures.
    """

    #  (attribute name, the argument's position, its user-facing name)
    _factors = ()


    def check(self):
        named = [(self.Y, 'y')] + [(getattr(self, a), l) for a, _, l in self._factors]
        [self.check_array(x, n) for x, n in named]
        self.check_2d(self.Y)
        self.check_dvdim(self.Y)
        for attr, argnum, label in self._factors:
            self.check_1d( getattr(self, attr), argnum, label )
            self.check_equal_J( self.Y, getattr(self, attr), 'y', label )
            self.check_factor_levels( getattr(self, attr), label )
        self.check_size(self.Y)

class CheckerANOVA1(_CheckerANOVA):
    _factors = (('A', 2, 'A'),)
    def __init__(self, y, A, roi=None):
        self.Y    = y
        self.A    = A
        self.roi  = roi
    def check(self):
        _CheckerANOVA.check(self)
        warn_two_levels( 'anova1', self.A )


class CheckerANOVA1RM(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('SUBJ', 3, 'SUBJ'))
    def __init__(self, y, A, SUBJ, roi=None):
        self.Y, self.A, self.SUBJ, self.roi = y, A, SUBJ, roi
    def check(self):
        _CheckerANOVA.check(self)
        warn_two_levels( 'anova1rm', self.A )


class CheckerANOVA2(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'))
    def __init__(self, y, A, B, roi=None):
        self.Y, self.A, self.B, self.roi = y, A, B, roi


class CheckerANOVA2NESTED(CheckerANOVA2):
    pass


class CheckerANOVA2RM(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'), ('SUBJ', 4, 'SUBJ'))
    def __init__(self, y, A, B, SUBJ, roi=None):
        self.Y, self.A, self.B, self.SUBJ, self.roi = y, A, B, SUBJ, roi


class CheckerANOVA2ONERM(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'), ('SUBJ', 4, 'SUBJ'))
    def __init__(self, y, A, B, SUBJ, roi=None):
        self.Y, self.A, self.B, self.SUBJ, self.roi = y, A, B, SUBJ, roi


class CheckerANOVA3(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'), ('C', 4, 'C'))
    def __init__(self, y, A, B, C, roi=None):
        self.Y, self.A, self.B, self.C, self.roi = y, A, B, C, roi


class CheckerANOVA3NESTED(CheckerANOVA3):
    pass


class CheckerANOVA3RM(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'), ('C', 4, 'C'), ('SUBJ', 5, 'SUBJ'))
    def __init__(self, y, A, B, C, SUBJ, roi=None):
        self.Y, self.A, self.B, self.C, self.SUBJ, self.roi = y, A, B, C, SUBJ, roi


class CheckerANOVA3ONERM(_CheckerANOVA):
    _factors = (('A', 2, 'A'), ('B', 3, 'B'), ('C', 4, 'C'), ('SUBJ', 5, 'SUBJ'))
    def __init__(self, y, A, B, C, SUBJ, roi=None):
        self.Y, self.A, self.B, self.C, self.SUBJ, self.roi = y, A, B, C, SUBJ, roi


class CheckerANOVA3TWORM(CheckerANOVA3ONERM):
    pass


class CheckerREGRESS(Checker):
    def __init__(self, y, x, roi=None):
        self.Y    = y
        self.x    = x
        self.roi  = roi
    def check(self):
        self.check_array(self.Y)
        self.check_array(self.x, 'x')
        self.check_2d(self.Y)
        self.check_dvdim(self.Y)
        self.check_1d(self.x, 2, 'x')
        self.check_size(self.Y)
        self.check_zero_variance(self.Y)
        self.check_equal_J(self.Y, self.x, 'y', 'x')


class CheckerANCOVA(Checker):
    """
    Argument checks for ``ancova``.
    """
    def __init__(self, y, A, x, cov_model='unstructured', roi=None, equal_var=None):
        self.Y         = y
        self.A         = A
        self.x         = x
        self.cov_model = cov_model
        self.roi       = roi
        self.equal_var = equal_var

    def check(self):
        for a, n in ((self.Y, 'y'), (self.A, 'A'), (self.x, 'x')):
            self.check_array( a, n )
        self.check_2d( self.Y )
        self.check_dvdim( self.Y )
        self.check_1d( self.A, 2, 'A' )
        if np.ndim( self.x ) > 2:                   # (J,) for one covariate, (J,k) for k covariates
            raise SPM1DError( f'"x" must be a (J,) array of one covariate or a (J,k) array of k covariates, where J is the number of observations; '
                              f'the given array has shape {np.shape(self.x)}.' )
        if np.ndim( self.x ) != 2:
            self.check_1d( self.x, 3, 'x' )
        self.check_factor_levels( self.A, 'A' )
        self.check_equal_J( self.Y, self.A, 'y', 'A' )
        self.check_equal_J( self.Y, self.x, 'y', 'x' )
        self.check_size( self.Y )
        self.check_zero_variance( self.Y )
        self.check_cov_model( self.cov_model )


class CheckerTTEST(Checker):
    def __init__(self, y, mu=0, roi=None):
        self.Y    = y
        self.mu   = mu
        self.roi  = roi
    def check(self):
        self.check_array(self.Y)
        self.check_2d(self.Y)
        self.check_dvdim(self.Y)
        self.check_size(self.Y)
        self.check_zero_variance(self.Y)
        self.check_mu(self.mu, self.Y)

class CheckerTTEST2(Checker):
    #  Parameter names match the procedure's (y0, y1) so that a keyword call
    #  reaches the checker.
    def __init__(self, y0, y1, cov_model='unstructured', roi=None):
        self.YA        = y0
        self.YB        = y1
        self.cov_model = cov_model
        self.roi       = roi
    def check(self):
        YY        = self.YA, self.YB
        [self.check_array(Y, n)  for Y, n in zip(YY, ('y0', 'y1'))]
        [self.check_2d(Y) for Y in YY]
        [self.check_dvdim(Y, n) for Y, n in zip(YY, ('y0', 'y1'))]
        [self.check_size(Y) for Y in YY]
        self.check_equal_Q(self.YA, self.YB)
        [self.check_zero_variance(Y) for Y in YY]
        self.check_cov_model( self.cov_model )

class CheckerTTEST_PAIRED(CheckerTTEST2):
    def check(self):
        super().check()
        self.check_equal_J(self.YA, self.YB, 'y0', 'y1')


#  ---------------------------------------------------------------------------
#  Multivariate procedures
#
#  These checks confirm that the array is an array, that its values are
#  finite and that its first axis holds observations. The rest of the
#  multivariate contract is checked by design/designs_mv.py::validate.
#  ---------------------------------------------------------------------------

class _CheckerMV(Checker):
    """Argument checks shared by multivariate procedures."""

    #  (attribute name, the argument's user-facing name)
    _dvs = ()

    def check(self):
        for attr, name in self._dvs:
            Y = getattr(self, attr)
            self.check_array( Y, name )
            self.check_dvdim( Y, name, mv=True )


class CheckerHOTELLINGS(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, mu=None, roi=None):
        self.y   = y
        self.mu  = mu
        self.roi = roi


class CheckerHOTELLINGS_PAIRED(_CheckerMV):
    _dvs = (('y0', 'y0'), ('y1', 'y1'))
    def __init__(self, y0, y1, roi=None):
        self.y0  = y0
        self.y1  = y1
        self.roi = roi


class CheckerHOTELLINGS2(_CheckerMV):
    _dvs = (('y0', 'y0'), ('y1', 'y1'))
    def __init__(self, y0, y1, cov_model=None, roi=None, equal_var=None):
        self.y0        = y0
        self.y1        = y1
        self.cov_model = cov_model
        self.roi       = roi
        self.equal_var = equal_var
    def check(self):
        super().check()
        a, b = self.y0, self.y1
        if (a.ndim != b.ndim) or (a.shape[1:] != b.shape[1:]):
            raise SPM1DError('"y0" and "y1" must have the same number of nodes and vector components (the same Q and I in (J,Q,I), where J, Q, and I are the numbers of observations, domain points, and vector components, respectively). The given arrays have shapes %s and %s.' % (a.shape, b.shape))


class CheckerMANOVA1(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, A, cov_model=None, roi=None, equal_var=None):
        self.y         = y
        self.A         = A
        self.cov_model = cov_model
        self.roi       = roi
        self.equal_var = equal_var
    def check(self):
        _CheckerMV.check(self)
        self.check_array( self.A, 'A' )
        self.check_1d( self.A, 2, 'A' )
        self.check_factor_levels( self.A, 'A' )
        warn_two_levels( 'manova1', self.A )


class CheckerMANOVA2(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, A, B, cov_model=None, roi=None, equal_var=None):
        self.y, self.A, self.B = y, A, B
        self.cov_model, self.roi, self.equal_var = cov_model, roi, equal_var
    def check(self):
        _CheckerMV.check(self)
        for i, (a, n) in enumerate( ((self.A, 'A'), (self.B, 'B')) ):
            self.check_array( a, n )
            self.check_1d( a, i + 2, n )
            self.check_factor_levels( a, n )


class CheckerMANOVA3(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, A, B, C, cov_model=None, roi=None, equal_var=None):
        self.y, self.A, self.B, self.C = y, A, B, C
        self.cov_model, self.roi, self.equal_var = cov_model, roi, equal_var
    def check(self):
        _CheckerMV.check(self)
        for i, (a, n) in enumerate( ((self.A, 'A'), (self.B, 'B'), (self.C, 'C')) ):
            self.check_array( a, n )
            self.check_1d( a, i + 2, n )
            self.check_factor_levels( a, n )


class CheckerMANCOVA(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, A, x, cov_model=None, roi=None, equal_var=None):
        self.y, self.A, self.x = y, A, x
        self.cov_model, self.roi, self.equal_var = cov_model, roi, equal_var
    def check(self):
        _CheckerMV.check(self)
        self.check_array( self.A, 'A' )
        self.check_1d( self.A, 2, 'A' )
        self.check_factor_levels( self.A, 'A' )
        self.check_array( self.x, 'x' )
        if np.ndim( self.x ) > 2:                   # (J,) for one covariate, (J,k) for k covariates
            raise SPM1DError( f'"x" must be a (J,) array of one covariate or a (J,k) array of k covariates, where J is the number of observations; '
                              f'the given array has shape {np.shape(self.x)}.' )
        if np.ndim( self.x ) != 2:
            self.check_1d( self.x, 3, 'x' )


class CheckerGLM(Checker):
    '''
    Argument checks for ``glm``.
    '''
    _no_coerce = ('C', 'QQ')

    def __init__(self, y, X, C, QQ=None, roi=None):
        self.Y, self.X, self.C, self.QQ, self.roi = y, X, C, QQ, roi

    def check(self):
        from .. exceptions import SPM1DTypeError
        self.check_array( self.Y )
        self.check_2d( self.Y )
        self.check_dvdim( self.Y )
        self.check_size( self.Y )
        C = self.C
        items = list( C ) if ( isinstance( C, (list, tuple) ) and len( C ) and not all( np.ndim(c) == 0 for c in C ) ) else [ C ]
        for c in items:
            a = np.asarray( c )
            if a.dtype.kind not in 'iufb':
                raise SPM1DTypeError( f'glm(): the contrast "C" must be numeric; the given array has dtype {a.dtype}.' )
            if a.ndim not in (1, 2):
                raise SPM1DError( f'glm(): a contrast must be a vector (a t contrast) or a 2D matrix (an F contrast). The given array is {a.ndim}D.' )
        if (self.QQ is not None) and not isinstance( self.QQ, (list, tuple) ):
            raise SPM1DTypeError( f'glm(): "QQ" must be a list of (J, J) covariance component matrices. The given value is of type {type(self.QQ).__name__}.' )


class CheckerFORMULA(Checker):
    '''
    Argument checks for ``formula``.
    '''
    _no_coerce = ('formula', 'data', 'subject', 'multivariate')

    def __init__(self, formula, data, subject=None, cov_model=None, roi=None, multivariate=None):
        self.formula, self.data, self.subject = formula, data, subject
        self.cov_model, self.roi, self.multivariate = cov_model, roi, multivariate

    def check(self):
        from .. exceptions import SPM1DTypeError
        if not isinstance( self.formula, str ):
            raise SPM1DTypeError( f'formula(): the first argument is the model formula, a string such as "y ~ A * B". The given value is of type {type(self.formula).__name__}.' )
        if self.data is None:
            raise SPM1DError( 'formula(): a formula needs "data", a mapping from variable name to array (a dict).' )
        if not ( hasattr( self.data, 'keys' ) and hasattr( self.data, '__getitem__' ) ):
            raise SPM1DTypeError( f'formula(): "data" must map variable names to arrays (a dict). The given value is of type {type(self.data).__name__}.' )
        if (self.subject is not None) and not isinstance( self.subject, (str, list, tuple, np.ndarray) ):
            raise SPM1DTypeError( f'formula(): "subject" must be the name of the subject variable in data (a string) or the subject array itself. The given value is of type {type(self.subject).__name__}.' )
        if (self.multivariate is not None) and not isinstance( self.multivariate, (bool, np.bool_) ):
            raise SPM1DTypeError( f'formula(): "multivariate" must be True or False. The given value is of type {type(self.multivariate).__name__}.' )
        if self.cov_model is not None:
            self.check_cov_model( self.cov_model )


class CheckerCCA(_CheckerMV):
    _dvs = (('y', 'y'),)
    def __init__(self, y, x, roi=None):
        self.y   = y
        self.x   = x
        self.roi = roi
    def check(self):
        _CheckerMV.check(self)
        self.check_array( self.x, 'x' )
        self.check_1d( self.x, 2, 'x' )


#  ---------------------------------------------------------------------------
#  Confidence intervals and the normality test
#  ---------------------------------------------------------------------------

class CheckerCI_ONESAMPLE(Checker):
    def __init__(self, y, alpha=0.05, mu=None):
        self.Y     = y
        self.alpha = alpha
        self.mu    = mu
    def check(self):
        self.check_array( self.Y )
        self.check_dvdim( self.Y )


class CheckerCI_PAIREDSAMPLE(Checker):
    def __init__(self, yA, yB, alpha=0.05, datum='difference', mu=None):
        self.YA    = yA
        self.YB    = yB
        self.alpha = alpha
        self.datum = datum
        self.mu    = mu
    def check(self):
        YY = self.YA, self.YB
        [self.check_array(Y, n) for Y, n in zip(YY, ('yA', 'yB'))]
        [self.check_dvdim(Y, n) for Y, n in zip(YY, ('yA', 'yB'))]
        self.check_equal_Q( self.YA, self.YB )
        self.check_equal_J( self.YA, self.YB, 'yA', 'yB' )
        self.check_datum( self.datum )
        self.check_ci_mu( self.datum, self.mu, self.YA )


class CheckerCI_TWOSAMPLE(Checker):
    def __init__(self, yA, yB, alpha=0.05, datum='difference', mu=None,
                 cov_model='iid', equal_var=None):
        self.YA        = yA
        self.YB        = yB
        self.alpha     = alpha
        self.cov_model = cov_model
        self.datum     = datum
        self.mu        = mu
        self.equal_var = equal_var
    def check(self):
        YY = self.YA, self.YB
        [self.check_array(Y, n) for Y, n in zip(YY, ('yA', 'yB'))]
        [self.check_dvdim(Y, n) for Y, n in zip(YY, ('yA', 'yB'))]
        #  J may differ between groups here. Only Q must agree.
        self.check_equal_Q( self.YA, self.YB )
        self.check_datum( self.datum )
        self.check_ci_mu( self.datum, self.mu, self.YA )
        self.check_cov_model( self.cov_model )


class CheckerNORMALITY_RESIDUALS(Checker):
    """
    Argument checks for residual normality tests.
    """
    def __init__(self, r):
        self.R = r
    def check(self):
        self.check_array( self.R, 'r' )
        if np.ndim( self.R ) not in (1, 2):
            raise SPM1DError(
                '"r" has shape %s. The normality test requires "r" with shape '
                '(J,) for 0D data and (J,Q) for 1D data, where J and Q are the '
                'numbers of observations and domain points, respectively.'
                % (tuple(np.shape(self.R)),) )
        self.check_dvdim( self.R, 'r' )
