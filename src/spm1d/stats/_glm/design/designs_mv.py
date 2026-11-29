

'''
Multivariate designs.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np

from . designs import _Design
from . contrasts import ContrastList, ContrastT, ContrastF
from .... _la import rank


__all__ = ['HOTELLINGS', 'HOTELLINGS_PAIRED', 'HOTELLINGS2', 'MANOVA1', 'MANOVA2',
           'MANOVA3', 'MANCOVA', 'MVFORMULA', 'CCA']


def rao_df(c, I, df_e):
    '''
    Rao's F degrees of freedom for Wilks' lambda as a ``(df1, df2, s)`` tuple.
    '''
    p, q = float(I), float(c)
    s    = np.sqrt( (p*p*q*q - 4.0) / (p*p + q*q - 5.0) ) if (p*p + q*q - 5.0) > 0 else 1.0
    m    = df_e - (p - q + 1.0) / 2.0
    df1  = int( round(p * q) )
    df2  = float( m * s - p * q / 2.0 + 1.0 )
    return df1, df2, s


class _DesignMV(_Design):
    '''Base class of multivariate designs.'''

    ismultivariate = True

    def _validate(self, y):
        pass


    def get_df0(self, I):
        '''Hotelling's T2 degrees of freedom (I, J - rank(X)).'''
        return int(I), int(self.J - rank( self.X ))

    @property
    def I(self):
        '''
        Number of vector components. None before data validation.
        '''
        return getattr(self, '_I', None)

    def validate(self, y):
        from .... exceptions import SPM1DError
        from .... util._arr import as_numeric_array
        y = as_numeric_array( y, 'the dependent variable' )
        if not np.issubdtype(y.dtype, np.number):
            raise SPM1DError( f'The dependent variable must be numeric; the given array has dtype "{y.dtype}".' )
        if y.ndim not in (2, 3):
            raise SPM1DError(
                f'"y" is a {y.ndim}D array. "{self._testname}" is a multivariate procedure, '
                f'which requires "y" with shape (J,I) for 0D data and (J,Q,I) for 1D data, '
                f'where J, Q, and I are the numbers of observations, domain points, and '
                f'vector components, respectively. For scalar data use the univariate procedure.' )
        if y.shape[0] != self.J:
            raise SPM1DError( f'The dependent variable has {y.shape[0]} observations but the "{self._testname}" design has {self.J}. These must agree.' )
        I = y.shape[-1]
        if I < 2:
            raise SPM1DError(
                f'"{self._testname}" needs at least two vector components; the '
                f'dependent variable has {I}. Use the univariate counterpart instead.' )
        dfe = self.J - rank( self.X )
        if dfe < I:
            raise SPM1DError(
                f'"{self._testname}" needs at least as many residual degrees of '
                f'freedom as vector components: {self.J} observations and a design '
                f'matrix of rank {rank(self.X)} give {dfe} residual degrees of freedom, but there are I = {I} vector components. '
                f'More observations are needed.' )
        self._I = I
        self._validate( y )
        return y


class HOTELLINGS(_DesignMV):
    '''One-sample Hotelling's T2.'''
    def _init(self, n):
        self.X         = np.ones( (n, 1) )
        self.contrasts = ContrastList( [ContrastT( [1,], name='Mean' )] )
        self.df0       = (None, n - 1)


class HOTELLINGS_PAIRED(HOTELLINGS):
    '''
    Paired Hotelling's T2 (the one-sample model on the paired differences).
    '''
    pass


class HOTELLINGS2(_DesignMV):
    '''Two-sample Hotelling's T2.'''
    def _init(self, n0, n1):
        self.X         = np.zeros( (n0 + n1, 2) )
        self.X[:n0, 0] = 1
        self.X[n0:, 1] = 1
        self.contrasts = ContrastList( [ContrastT( [1, -1], name='Main A' )] )
        self.df0       = (None, n0 + n1 - 2)


class MANOVA1(_DesignMV):
    '''
    One-way MANOVA.
    '''

    A = None
    k = None

    def _init(self, A):
        from . factors import Factor
        A              = np.asarray(A).ravel()
        self.A         = A
        self.factors   = [ Factor(A, name='A') ]
        u              = np.unique(A)
        self.k         = u.size
        n              = A.size
        X              = np.zeros( (n, self.k) )
        for i, uu in enumerate(u):
            X[A == uu, i] = 1
        self.X         = X
        #  the k-1 successive group differences with one column each
        C              = np.zeros( (self.k, self.k - 1) )
        for i in range(self.k - 1):
            C[i, i], C[i + 1, i] = 1.0, -1.0
        self.contrasts = ContrastList( [ContrastF( C, name='Main A' )] )
        self.df0       = (1, None)

    def _rename_factors(self, names):
        from .... exceptions import SPM1DError
        names = tuple( str(s) for s in names )
        if len( names ) != 1:
            raise SPM1DError( f'The "manova1" design has 1 factor to label but {len(names)} labels were given: {names}.' )
        self.factors[0].set_name( names[0] )
        self.contrasts[0].name = 'Main %s' % names[0]

    def _validate(self, y):
        from .... exceptions import SPM1DError
        if self.k < 2:
            raise SPM1DError( f'"manova1" needs at least two groups; the labels '
                              f'given describe {self.k}.' )


    def get_df0(self, I):
        df1, df2, _ = rao_df( self.k - 1, I, self.J - self.k )
        return df1, df2


class _DesignMVFactorial(_DesignMV):
    '''
    Base class of multivariate factorial designs.
    '''

    _inner_cls = None

    def _column_blocks(self):
        return self._inner._column_blocks()

    def _init(self, *args, **kwargs):
        inner          = self._inner_cls( *args, **kwargs )
        self._inner    = inner
        self.X         = inner.X
        self.contrasts = inner.contrasts
        self.factors   = list( getattr( inner, 'factors', [] ) or [] )
        self.df0       = inner.df0            # univariate pairs, the multivariate df come from the engine
        for name in ('x', 'formula', 'variables', 'covariates', '_blocks'):
            if hasattr( inner, name ):
                setattr( self, name, getattr( inner, name ) )


    def get_df0(self, I):
        #  The numerator df of each effect's Rao's F is I * c. The engine
        #  supplies the full (df1, df2) pair when it fits.
        return [ (int(I * c.rank), None) for c in self.contrasts ]

    @property
    def nfactors(self):
        return len( self.factors )

    def _rename_factors(self, names):
        '''
        Rename factors and relabel effects.
        '''
        self._inner._rename_factors( names )
        self.contrasts = self._inner.contrasts


class MANOVA2(_DesignMVFactorial):
    '''Two-way MANOVA.'''
    from . designs import ANOVA2 as _inner_cls


class MANOVA3(_DesignMVFactorial):
    '''Three-way MANOVA.'''
    from . designs import ANOVA3 as _inner_cls


class MANCOVA(_DesignMVFactorial):
    '''
    One-way MANCOVA. ``x`` is a (J,) or (J,k) array.
    '''
    from . designs import ANCOVA as _inner_cls

    def _init(self, A, x):
        #  A (J,Q) covariate is a field. It would otherwise be read as Q
        #  covariates and refused for their linear dependence.
        from .... exceptions import SPM1DError
        A = np.asarray( A ).ravel()
        x = np.asarray( x, dtype=float )
        k = 1 if (x.ndim < 2) else x.shape[1]
        if k >= A.size - 1:
            raise SPM1DError(
                f'The "x" argument of "mancova" contains {k} covariates for {A.size} observations. '
                f'A covariate must be a (J,) array, or (J,k) for k covariates, where J is the number of observations.' )
        _DesignMVFactorial._init( self, A, x )


class MVFORMULA(_DesignMVFactorial):
    '''
    General fixed-effects multivariate design built from a formula.
    '''
    def _init(self, formula, data):
        from . formula import _parse, _Variables, _general_design
        terms, _     = _parse( formula )
        vars_        = _Variables( terms, data )
        inner        = _general_design( vars_, formula )
        self._inner  = inner
        self.X       = inner.X
        self.contrasts = inner.contrasts
        self.factors = list( getattr( inner, 'factors', [] ) or [] )
        self.df0     = inner.df0
        for name in ('formula', 'variables', 'covariates', '_blocks'):
            if hasattr( inner, name ):
                setattr( self, name, getattr( inner, name ) )

    @property
    def _testname(self):
        return 'formula'

    def write_to_h5group(self, group):
        _Design.write_to_h5group( self, group )
        group.attrs['formula'] = self.formula
        for i, f in enumerate( self.factors ):
            group.attrs[f'A{i}']    = np.asarray( f.A )
            group.attrs[f'name{i}'] = f.name
        for k, (n, x) in enumerate( self.covariates.items() ):
            group.attrs[f'cov{k}']     = np.asarray( x )
            group.attrs[f'covname{k}'] = n


class CCA(_DesignMV):
    '''
    Canonical correlation analysis.
    '''

    x = None

    def _init(self, x):
        x              = np.asarray(x, dtype=float).ravel()
        self.x         = x
        n              = x.size
        #  Centering keeps the two columns well conditioned and leaves the test
        #  of x unchanged.
        self.X         = np.column_stack( [np.ones(n), x - x.mean()] )
        self.contrasts = ContrastList( [ContrastT( [0, 1], name='x' )] )
        self.df0       = (1, None)

    def _validate(self, y):
        from .... exceptions import SPM1DError
        if np.ptp(self.x) == 0:
            raise SPM1DError( '"cca" needs the independent variable to vary. '
                              'every value given is the same.' )


    def get_df0(self, I):
        return int(I), int(self.J - 1 - I)
