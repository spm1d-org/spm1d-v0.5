
# Copyright (C) 2026  Todd Pataky


import numpy as np

from ... util._arr import validate_design_matrix
from ... util._serial import DictSerial


def _validate_observations(y, J, name='y'):
    """
    Raise if the observations contain NaN or inf.
    """
    from ... exceptions import SPM1DError
    bad = ~np.isfinite(y)
    if bad.any():
        n    = int( bad.sum() )
        loc  = tuple( int(v[0]) for v in np.nonzero(bad) )
        kind = 'NaN' if np.isnan( y[loc] ) else 'inf'
        raise SPM1DError(
            '"%s" contains %d non-finite values. The first is %s at index '
            '%s. Remove or impute the affected observations before '
            'fitting.' % (name, n, kind, loc) )
    return y


class GeneralLinearModel(DictSerial):
    '''
    General linear model of a univariate fit.
    '''

    def __init__(self, X, df0, QQ=None):
        self.QQ   = QQ
        self.X    = validate_design_matrix( X )
        self.df0  = df0

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from ... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'X' , dp.fmt['array2shortstr'] )
        dp.add( 'df0' , dp.fmt['dflist2str'] )
        dp.add( 'QQ' , dp.fmt['arraylist2strnone'] )
        return dp.asstr()


    @classmethod
    def _pinv(cls, X):
        """
        Pseudo-inverse of the design matrix.
        """
        X   = np.asarray( X, dtype=float )
        nrm = np.linalg.norm( X, axis=0 )
        nrm = np.where( nrm > 0, nrm, 1.0 )     # an all-zero column scales by 1
        return np.linalg.pinv( X / nrm, rcond=cls._RCOND ) / nrm[:, None]


    @property
    def df0list(self):
        '''
        List of unadjusted degrees of freedom with one ``(df1, df2)`` tuple per
        contrast.
        '''
        return [self.df0] if isinstance(self.df0,tuple) else self.df0

    @property
    def dfe0(self):
        '''Unadjusted error degrees of freedom.'''
        return self.df0[0][1] if isinstance(self.df0, list) else self.df0[1]

    def fit(self, y):
        '''Least-squares fit to ``y``. Returns a ``GLMFit``.'''
        from . fit import GLMFit
        y      = np.asarray(y, dtype=float)
        y      = y if (y.ndim==2) else np.array([y]).T
        _validate_observations( y, self.J )
        Xi     = self._pinv( self.X )
        b      = Xi @ y
        e      = y - self.X @ b
        return GLMFit(self, y, b, e, Xi)

    @staticmethod
    def from_h5group(group):
        '''
        Load a model from an open HDF5 group.
        '''
        X    = group.attrs['X']
        df0  = np.asarray( group.attrs['df0'] )
        df0  = tuple( map(int, df0) ) if (df0.ndim == 1) else [ tuple( map(int, row) )  for row in df0 ]
        QQ   = None
        if 'QQ' in group.attrs.keys():
            from . design.varcomp import VarianceComponents
            labels = list( group.attrs['QQ_labels'] ) if ('QQ_labels' in group.attrs.keys()) else None
            QQ     = VarianceComponents( list( group.attrs['QQ'] ), labels )
        return GeneralLinearModel(X, df0, QQ)

    def isequal(self, other, verbose=False):
        '''
        True if the other model has identical design matrix, degrees of freedom
        and variance components.
        '''
        if type(self) != type(other):
            return False

        if (self.QQ is not None) and (other.QQ is not None):
            for Q0,Q1 in zip(self.QQ, other.QQ):
                if not np.all(Q0 == Q1):
                    return False

        if not np.all(self.X == other.X):
            return False

        if not np.all(self.df0 == other.df0):
            return False

        return True

    @property
    def J(self):
        '''Number of observations (rows of ``X``).'''
        return None if (self.X is None) else self.X.shape[0]

    def write_to_h5group(self, group):
        '''
        Write the model to an open HDF5 group (see :func:`spm1d.io.save`).
        '''
        group.attrs['X']    = self.X
        group.attrs['df0']  = np.asarray( self.df0 )
        if self.QQ is not None:
            group.attrs['QQ'] = list( self.QQ )
            if hasattr( self.QQ, 'labels' ):
                group.attrs['QQ_labels'] = list( self.QQ.labels )

    #  Relative singular-value cutoff for the pseudo-inverse. Repeated-measures
    #  design matrices are rank deficient and carry singular values at the
    #  machine-precision floor. This matches _la.orth.
    _RCOND = 1.0e-07

