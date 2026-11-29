
# Copyright (C) 2026  Todd Pataky

import numpy as np


eps    = np.finfo(float).eps   # smallest float, used to avoid divide-by-zero errors


#---------------------------------------------------------------------------------
#  ONE-SAMPLE TEST STATISTIC CALCULATORS
#---------------------------------------------------------------------------------

class _CalculatorOneSample(object):
    def __init__(self, nResponses, mu=None):
        self.J     = nResponses
        self.mu    = 0 if mu is None else mu
    def get_test_stat(self, y):
        return self.get_test_stat_mu_subtracted( y - self.mu )
    def get_test_stat_mu_subtracted(self, y):
        pass


class CalculatorTtest(_CalculatorOneSample):
    def __init__(self, nResponses, mu=None):
        super(CalculatorTtest, self).__init__(nResponses, mu)
        self.sqrtN       = int(self.J)**0.5
    def get_test_stat_mu_subtracted(self, y):
        return y.mean(axis=0) / (  y.std(axis=0, ddof=1) / self.sqrtN  )


class CalculatorHotellings0D(_CalculatorOneSample):
    def get_test_stat_mu_subtracted(self, y):
        m       = y.mean(axis=0)
        W       = np.cov(y.T, ddof=1)
        T2      = self.J * m @ np.linalg.inv(W) @ m.T
        return float(T2)

class CalculatorHotellings1D(_CalculatorOneSample):
    def _T2_onesample_singlenode(self, y):
        if np.ma.is_masked(y):
            T2   = 0
        else:
            n    = y.shape[0]
            m    = y.mean(axis=0)
            W    = np.cov(y.T) + eps
            T2   = n * m @ np.linalg.inv(W) @ m.T
        return float(T2)

    def get_test_stat_mu_subtracted(self, y):
        T2      = [self._T2_onesample_singlenode( y[:,i,:] )   for i in range(y.shape[1])]
        return np.asarray(T2)


#---------------------------------------------------------------------------------
#  TWO-SAMPLE TEST STATISTIC CALCULATORS
#---------------------------------------------------------------------------------

class _CalculatorTwoSample(object):
    def __init__(self, nA, nB):
        self.nA1         = nA - 1
        self.nB1         = nB - 1
        self.df          = nA + nB - 2
    def get_test_stat(self, yA, yB):
        pass


class CalculatorTtest2( _CalculatorTwoSample ):
    def __init__(self, nA, nB):
        super(CalculatorTtest2, self).__init__(nA, nB)
        self.sqrtAB      = (1.0/nA + 1.0/nB)**0.5
    def get_test_stat(self, yA, yB):
        mA,mB  = yA.mean(axis=0), yB.mean(axis=0)
        sA,sB  = yA.std(axis=0, ddof=1), yB.std(axis=0, ddof=1)
        s      = (   (  self.nA1*sA*sA + self.nB1*sB*sB  )  /  self.df   )**0.5
        return (mA-mB) / s / self.sqrtAB


class CalculatorTtest2Studentized( _CalculatorTwoSample ):
    """
    Two-sample t statistic for cov_model="unstructured" recomputed for each
    permutation (Welch's t in 0D).
    """
    def __init__(self, nA, nB):
        super(CalculatorTtest2Studentized, self).__init__(nA, nB)
        self.nA, self.nB = int(nA), int(nB)
        self.J           = self.nA + self.nB

    def get_test_stat(self, yA, yB):
        #  Group sizes are read from the arrays because a permutation hands the
        #  relabeled observations over as the second group and the statistic is
        #  not symmetric in nA and nB.
        nA, nB    = yA.shape[0], yB.shape[0]
        J         = nA + nB
        mA, mB    = yA.mean(axis=0), yB.mean(axis=0)
        eA, eB    = yA - mA, yB - mB
        #  Variances are pooled over every node as the fit pools them, so the
        #  unmasked data are used.
        rA, rB    = np.ma.getdata(yA), np.ma.getdata(yB)
        dA, dB    = rA - rA.mean(axis=0), rB - rB.mean(axis=0)
        s         = 1 if (dA.ndim == 1) else dA.shape[1]
        hA        = float( (dA * dA).sum() ) / ( (nA - 1) * s )
        hB        = float( (dB * dB).sum() ) / ( (nB - 1) * s )
        #  V = diag(hA .., hB ..) rescaled to trace J. With X the two group
        #  indicators,  tr(RV) = (nA - 1) vA + (nB - 1) vB  and
        #  c' Xi V Xi' c = vA / nA + vB / nB,  vA = hA k, vB = hB k,
        #  k = J / (nA hA + nB hB).
        k         = J / ( nA * hA + nB * hB + eps )
        vA, vB    = hA * k, hB * k
        trRV      = (nA - 1) * vA + (nB - 1) * vB
        sse       = (eA * eA).sum(axis=0) + (eB * eB).sum(axis=0)
        se        = np.sqrt( sse / trRV * (vA / nA + vB / nB) )
        return (mA - mB) / ( se + eps )


class CalculatorHotellings20D( _CalculatorTwoSample ):
    def __init__(self, nA, nB):
        super(CalculatorHotellings20D, self).__init__(nA, nB)
        self.nABAB       = (nA * nB) / float( nA + nB )
    def get_test_stat(self, yA, yB):
        mA,mB     = yA.mean(axis=0), yB.mean(axis=0)
        WA,WB     = np.cov(yA.T), np.cov(yB.T)
        W         = (self.nA1*WA + self.nB1*WB) / self.df + eps
        T2        = self.nABAB  * (mB-mA) @ np.linalg.inv(W) @ (mB-mA).T
        return float(T2)

class CalculatorHotellings21D( _CalculatorTwoSample ):
    def __init__(self, nA, nB):
        super(CalculatorHotellings21D, self).__init__(nA, nB)
        self.nABAB       = (nA * nB) / float( nA + nB )

    def _T2_twosample_singlenode(self, yA, yB):
        if np.ma.is_masked(yA):
            T2   = 0
        else:
            mA,mB    = yA.mean(axis=0), yB.mean(axis=0)
            WA,WB    = np.cov(yA.T), np.cov(yB.T)
            W        = (self.nA1*WA + self.nB1*WB) / self.df + eps
            T2       = self.nABAB  * (mB-mA) @ np.linalg.inv(W) @ (mB-mA).T
        return float(T2)

    def get_test_stat(self, yA, yB):
        T2      = [self._T2_twosample_singlenode( yA[:,i,:], yB[:,i,:] )   for i in range(yA.shape[1])]
        return np.asarray(T2)


class CalculatorMANOVA10D( object ):
    def __init__(self, A, I):
        from ... stats._mv._engine import MVGLM
        J           = A.size
        u           = np.unique(A)
        nGroups     = u.size
        #  Rao's F as in stats._mv._engine. Any monotone transform of lambda
        #  gives the same permutation p value.
        df1, df2, s = MVGLM.rao_df( nGroups - 1, I, J - nGroups )
        self.rao    = (df1, df2, s)
        self.X      = np.zeros((J, nGroups))
        for i,uu in enumerate(u):
            self.X[A==uu, i] = 1
        self.Xi     = np.linalg.pinv( self.X )
        self.X0     = np.ones((J,1))
        self.X0i    = np.linalg.pinv( self.X0 )

    def get_test_stat(self, Y):
        b     = self.Xi @ Y
        R     = Y - self.X @ b
        R     = R.T @ R
        b0    = self.X0i @ Y
        R0    = Y - self.X0 @ b0
        R0    = R0.T @ R0
        # Wilks' lambda as Rao's F
        lam   = np.linalg.det(R) / (np.linalg.det(R0) + eps)
        df1, df2, s = self.rao
        ls    = max(lam, eps) ** (1.0 / s)
        return (1.0 - ls) / ls * df2 / df1


class CalculatorMANOVA11D( CalculatorMANOVA10D ):
    def get_test_stat(self, Y):
        f     = [CalculatorMANOVA10D.get_test_stat(self, Y[:,i,:])   for i in range(Y.shape[1])]
        return np.array(f)


#---------------------------------------------------------------------------------
#  REGRESSION TEST STATISTIC CALCULATORS
#---------------------------------------------------------------------------------


class CalculatorRegress0D(object):
    def __init__(self, x):
        #  Centering keeps [x, 1] well conditioned and leaves the slope and its
        #  t value unchanged.
        x                = np.asarray(x, dtype=float)
        self.x           = x - x.mean()
        self.J           = self.x.size
        self.df          = self.J - 2
        X                = np.ones( (self.J, 2) )
        X[:,0]           = self.x
        self.X           = np.array(X)
        self.Xi          = np.linalg.pinv(X)
        self.c           = [1,0]
        self.cXXc        = float(  self.c @ np.linalg.inv(self.X.T @ self.X) @ self.c  )

    def get_test_stat(self, y):
        b      = self.Xi @ y
        eij    = y - self.X @ b
        R      = eij.T @ eij
        sigma2 = float(R) / self.df
        t      = float(self.c @ b)  /   (sigma2*self.cXXc)**0.5
        return t


class CalculatorRegress1D(CalculatorRegress0D):
    def get_test_stat(self, y):
        b      = self.Xi @ y
        eij    = y - self.X @ b
        R      = eij.T @ eij
        sigma2 = np.diag(R) / self.df
        t      = np.array(self.c @ b).flatten()  /   ((sigma2*self.cXXc)**0.5 + eps)
        return t


class CalculatorCCA0D(object):
    def __init__(self, x):
        x                = np.asarray(x, dtype=float)
        x                = x - x.mean(axis=0)
        self.x           = x
        self.J           = x.shape[0]
        self.X           = x[:,np.newaxis] if x.ndim==1 else x
        Z                = np.ones((self.J,1))
        self.Rz          = np.eye(self.J) - Z @ np.linalg.inv(Z.T@Z) @ Z.T
        XStar            = self.Rz @ self.X
        self.XXXiX       = XStar  @  np.linalg.inv( XStar.T @ XStar  )  @ XStar.T
        self.p           = 1.0   # nContrasts
        self.r           = 1.0   # nNuisanceFactors
        self.m           = self.J - self.p - self.r

    def get_test_stat(self, y):
        if np.ma.is_masked(y):
            f      = 0
        else:
            # estimate the maximum canonical correlation
            YStar      = self.Rz @ y
            H          = YStar.T @ self.XXXiX @ YStar / self.p
            W          = YStar.T  @ (np.eye(self.J)  -  self.XXXiX) @ YStar  / self.m
            F          = np.linalg.inv(W) @ H
            ff         = np.linalg.eigvals( F )
            fmax       = float( np.real(ff.max()) )
            r2max      = fmax * self.p  / (self.m + fmax*self.p)
            # Rao's F of Wilks' lambda = 1 - r2, exact with one predictor
            #   F = r2 / (1 - r2) * (J - 1 - I) / I,   df = (I, J - 1 - I)
            I          = y.shape[1]
            f          = r2max / max(1.0 - r2max, eps) * (self.J - 1 - I) / I
        return f


class CalculatorCCA1D(CalculatorCCA0D):

    def get_test_stat(self, y):
        f          = [super(CalculatorCCA1D, self).get_test_stat(y[:,i,:])   for i in range(y.shape[1])]
        return np.array(f)


#---------------------------------------------------------------------------------
#  ANOVA TEST STATISTIC CALCULATORS
#---------------------------------------------------------------------------------

class _CalculatorANOVAv5(object):
    """
    Recompute an ANOVA F statistic for each permutation.
    """

    DESIGN = None          # class name in spm1d.stats._glm.design.designs
    MULTI  = False         # True when the design carries more than one contrast

    def __init__(self, *args):
        from ... stats._glm.design import designs as _designs
        from ... stats._glm.models import GeneralLinearModel
        cls         = getattr( _designs, self.DESIGN, None )
        if cls is None:
            from ... exceptions import SPM1DNotImplementedError
            raise SPM1DNotImplementedError(
                f'Permutation inference needs a "{self.DESIGN}" design, and '
                f'spm1d.stats._glm.design.designs does not define one.' )
        self.design = cls( *args )
        self.C      = self.design.get_contrast_matrices()
        #  Nested and mixed designs test some effects against another effect
        #  rather than the residual. The error terms are therefore needed.
        self.E      = self.design.get_error_terms()
        self.model  = GeneralLinearModel( self.design.X, self.design.df0, None )

    def get_test_stat(self, y):
        fit = self.model.fit( y )
        z   = [ ts.z  for ts in fit.calculate_teststats( self.C, E=self.E ) ]
        return z if self.MULTI else z[0]


class _CalculatorANOVAsingleF(_CalculatorANOVAv5):
    MULTI = False

class _CalculatorANOVAmultiF(_CalculatorANOVAv5):
    MULTI = True


class CalculatorANOVA1(_CalculatorANOVAsingleF):
    DESIGN = 'ANOVA1'
class CalculatorANOVA1rm(_CalculatorANOVAsingleF):
    DESIGN = 'ANOVA1RM'

class CalculatorANOVA1Studentized(_CalculatorANOVAsingleF):
    """
    One-way ANOVA F statistic for cov_model="unstructured" recomputed for each
    permutation.
    """
    DESIGN = 'ANOVA1'

    def __init__(self, A, QQ):
        from ... _la import orth
        super().__init__( A )
        self.QQ    = QQ
        X          = np.asarray( self.design.X, dtype=float )
        self.X     = X
        self.Xi    = np.linalg.pinv( X )
        self.ind   = [ np.flatnonzero( np.diag(np.asarray(Q)) > 0 )  for Q in QQ ]
        self.n     = np.array( [i.size  for i in self.ind], dtype=float )
        self.PH    = self._projector( X, self.C[0] if isinstance(self.C, list) else self.C )
        #  With V = diag(v) block constant per group and X the group indicators
        #  (orthonormal basis u = indicators / sqrt n) tr(RV) = sum_g (n_g - 1)
        #  v_g. The contrast-space traces are formed from u and the contrast
        #  basis below.
        self.u     = orth( X )
        self.Hb    = self._contrast_basis( X, self.C[0] if isinstance(self.C, list) else self.C )

    @staticmethod
    def _projector(X, c):
        U, sv, Vt = np.linalg.svd( X, full_matrices=False )
        r  = int( (sv > sv.max() * 1e-7).sum() )
        H  = U[:, :r] @ ( (Vt[:r] @ c).T / sv[:r] ).T
        H  = H if (H.ndim == 2) else H[:, None]
        Q, _ = np.linalg.qr( H )
        return Q @ Q.T

    @staticmethod
    def _contrast_basis(X, c):
        from ... _la import orth
        Xi = np.linalg.pinv( X )
        H  = Xi.T @ c
        H  = H if (H.ndim == 2) else H[:, None]
        return orth( H )

    def get_test_stat(self, y):
        y    = np.asarray( y, dtype=float )
        y2   = y if (y.ndim == 2) else y[:, None]
        s    = y2.shape[1]
        b    = self.Xi @ y2
        e    = y2 - self.X @ b
        sse  = (e * e).sum(axis=0)
        h    = np.array( [ (e[i] * e[i]).sum() / ((i.size - 1) * s)  for i in self.ind ] )
        v    = np.empty( self.X.shape[0] )
        for i, hh in zip( self.ind, h ):
            v[i] = hh
        v   *= v.size / v.sum()                       # V rescaled to trace J
        V    = np.diag( v )
        #  traces (la.traceRV / la.traceMV, inlined for the diagonal V)
        u    = self.u
        trRV = float( v.sum() - np.sum( u * (V @ u) ) )
        Hb   = self.Hb
        trMVc = float( np.sum( Hb * (V @ Hb) ) )       # tr(M_c V), the contrast space
        ss   = np.einsum( 'qj,jk,kq->q', y2.T, self.PH, y2 )
        f    = ( ss / trMVc ) / ( sse / trRV )
        return float(f[0]) if (y.ndim == 1) else f


class CalculatorANOVA2(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA2'
class CalculatorANOVA2rm(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA2RM'

class CalculatorANOVA2nested(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA2NESTED'
class CalculatorANOVA2onerm(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA2ONERM'
class CalculatorANOVA3(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA3'
class CalculatorANOVA3nested(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA3NESTED'
class CalculatorANOVA3onerm(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA3ONERM'
class CalculatorANOVA3tworm(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA3TWORM'
class CalculatorANOVA3rm(_CalculatorANOVAmultiF):
    DESIGN = 'ANOVA3RM'


