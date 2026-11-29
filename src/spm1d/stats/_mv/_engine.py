
'''
Multivariate general linear model engine.

    Y = X B + E where each row of E ~ N(0, Sigma)

    B   = X+ Y                                   least-squares coefficients
    E   = (Y - X B)' (Y - X B)                   error SSCP        (I,I)
    H   = (C B)' [ C (X'X)+ C' ]^-1 (C B)        hypothesis SSCP   (I,I)

Reports Hotelling's T2 for one-row contrasts and Wilks' lambda transformed to
Rao's F otherwise.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


_RCOND = 1e-12


def _as_3d(Y):
    '''
    Reshape (J,I) to (1,J,I) and (J,Q,I) to (Q,J,I). Returns the array and a 0D
    flag.
    '''
    Y = np.asarray( Y, dtype=float )
    if Y.ndim == 2:
        return Y[None], True
    if Y.ndim == 3:
        return np.transpose( Y, (1, 0, 2) ), False
    from ... exceptions import SPM1DInternalError
    raise SPM1DInternalError( f'the dependent variable must be (J,I) or (J,Q,I). The given array has shape {Y.shape}.' )


class MVGLM:
    '''
    Multivariate GLM for one design matrix.
    '''

    def __init__(self, X):
        from ... _la import rank
        self.X     = np.asarray( X, dtype=float )
        self.J     = self.X.shape[0]
        self.rank  = int( rank( self.X ) )
        self.df_e  = self.J - self.rank
        self.Xi    = np.linalg.pinv( self.X )              # X+
        self.XtXi  = self.Xi @ self.Xi.T                   # (X'X)+


    def contrast_rows(self, C):
        '''
        Contrast as (c, r) rows.
        '''
        C = np.asarray( C, dtype=float )
        if C.ndim == 1:
            return C[None, :]
        if C.shape[0] != self.X.shape[1]:
            from ... exceptions import SPM1DInternalError
            raise SPM1DInternalError( f'the contrast has {C.shape[0]} rows but the design matrix has {self.X.shape[1]} columns' )
        return C.T

    @staticmethod
    def eigenvalues(H, E):
        '''
        Eigenvalues of E^-1 H in descending order at each node. NaN where E is
        singular.
        '''
        Q, I, _ = E.shape
        out     = np.full( (Q, I), np.nan )
        scale   = np.abs( np.diagonal(E, axis1=1, axis2=2) ).max( axis=1 )
        with np.errstate( all='ignore' ):
            cond = np.array( [ np.linalg.cond(e) if np.all(np.isfinite(e)) else np.inf  for e in E ] )
        ok = np.isfinite( scale ) & (scale > 0) & (cond < 1.0 / np.finfo(float).eps)
        if ok.any():
            A    = np.linalg.solve( E[ok], H[ok] )         # E^-1 H, batched
            lam  = np.linalg.eigvals( A ).real
            lam  = np.sort( lam, axis=1 )[:, ::-1]
            out[ok] = np.where( lam > 0, lam, 0.0 )       # rounding noise below zero is zero
        return out

    def fit(self, Y):
        '''
        Fit Y at each node. Returns B, e, E and a 0D flag.
        '''
        Y3, is0d = _as_3d( Y )                            # (Q,J,I)
        B   = np.einsum( 'rj,qji->qri', self.Xi, Y3 )      # (Q,r,I)
        R   = Y3 - np.einsum( 'jr,qri->qji', self.X, B )   # residuals (Q,J,I)
        E   = np.einsum( 'qji,qjk->qik', R, R )            # (Q,I,I)
        e   = R[0] if is0d else np.transpose( R, (1, 0, 2) )
        return B, e, E, is0d

    @staticmethod
    def hotelling_lawley(lam):
        return np.sum( lam, axis=1 )

    def hypothesis_sscp(self, B, C):
        '''Hypothesis SSCP matrix H (Q,I,I) for contrast C.'''
        C   = self.contrast_rows( C )
        CB  = np.einsum( 'cr,qri->qci', C, B )             # (Q,c,I)
        M   = C @ self.XtXi @ C.T                          # (c,c)
        Mi  = np.linalg.pinv( M, rcond=_RCOND )
        return np.einsum( 'qci,cd,qdk->qik', CB, Mi, CB ), C

    @staticmethod
    def pillai(lam):
        return np.sum( lam / (1.0 + lam), axis=1 )

    @staticmethod
    def rao_df(c, I, df_e):
        '''
        Rao's F degrees of freedom for Wilks' lambda as a ``(df1, df2, s)``
        tuple.
        '''
        from .. _glm.design.designs_mv import rao_df
        return rao_df( c, I, df_e )

    def rao_f(self, lam, c, I):
        '''Wilks' lambda as Rao's F. NaN where lambda is not in (0, 1].'''
        lamb = self.wilks( lam )
        df1, df2, s = self.rao_df( c, I, self.df_e )
        with np.errstate( all='ignore' ):
            ls = lamb ** (1.0 / s)
            f  = (1.0 - ls) / ls * df2 / df1
        f[ ~(lamb > 0) ] = np.nan
        return f

    @staticmethod
    def roy(lam):
        return lam[:, 0]

    def T2(self, lam):
        '''Hotelling's T2 for a one-row contrast.'''
        return self.df_e * lam[:, 0]

    def test(self, Y, C):
        '''
        Fit Y and test contrast C. Returns a dictionary.
        '''
        B, e, E, is0d = self.fit( Y )
        H, C          = self.hypothesis_sscp( B, C )
        lam           = self.eigenvalues( H, E )
        I             = E.shape[-1]
        c             = int( np.linalg.matrix_rank( C ) )
        df1, df2, _   = self.rao_df( c, I, self.df_e )
        out = dict( B=B, e=e, E=E, H=H, C=C, lam=lam, df_e=self.df_e, c=c, I=I,
                    wilks=self.wilks(lam), pillai=self.pillai(lam),
                    hotelling_lawley=self.hotelling_lawley(lam), roy=self.roy(lam),
                    wilks_x2=self.wilks_x2(lam, c, I),
                    rao_f=self.rao_f(lam, c, I), rao_df=(int(df1), float(df2)),
                    T2=( self.T2(lam) if c == 1 else None ) )
        if is0d:
            for k in ('lam', 'wilks', 'pillai', 'hotelling_lawley', 'roy', 'wilks_x2', 'rao_f', 'T2', 'E', 'H', 'B'):
                if out[k] is not None:
                    out[k] = out[k][0]
                    if np.ndim( out[k] ) == 0:
                        out[k] = float( out[k] )
        return out

    @staticmethod
    def wilks(lam):
        return np.prod( 1.0 / (1.0 + lam), axis=1 )

    def wilks_x2(self, lam, c, I):
        '''
        Wilks' lambda as Bartlett's chi-square. NaN where lambda is not in (0,
        1].
        '''
        lamb = self.wilks( lam )
        with np.errstate( all='ignore' ):
            x2 = -( self.df_e - 0.5 * (I - c + 1) ) * np.log( lamb )
        x2[ ~(lamb > 0) ] = np.nan
        return x2
