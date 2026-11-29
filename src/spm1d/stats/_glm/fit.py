

# Copyright (C) 2026  Todd Pataky

import numpy as np
eps = np.finfo(float).eps   # smallest float, used to avoid divide-by-zero errors


from ... util._serial import DictSerial


class GLMFit(DictSerial):
    '''
    Fitted general linear model of a univariate result.
    '''

    YY = None

    df_rule = None

    #  Relative singular-value cutoff for the contrast projector. It matches
    #  la.orth's tolerance.
    _RANK_TOL = 1.0e-07

    def __init__(self, model, y, b, e, Xi):
        self.model  = model
        self.b      = b
        self.e      = e
        self.Xi     = Xi
        self.y      = y
        self.V      = None
        self.h      = None
        self.sse    = (self.e ** 2).sum(axis=0)
        self.mse    = self.sse / self.dfe0

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from ... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'y' , dp.fmt['array2shortstr'] )
        dp.add( 'dvdim' )
        dp.add( 'b', dp.fmt['array2shortstr'] )
        dp.add( 'e', dp.fmt['array2shortstr'] )
        dp.add( 'V', dp.fmt['array2shortstr'] )
        dp.add( 'h', dp.fmt['scalarlist2string'] )
        if self.dvdim == 0:
            dp.add( 'mse' )
            dp.add( 'sse' )
        else:
            dp.add( 'mse', dp.fmt['array2shortstr'] )
            dp.add( 'sse', dp.fmt['array2shortstr'] )
        return dp.asstr()


    def _calculate_effective_df_f(self, V, C, X=None):
        from ... _la import traceRV, traceMV
        X             = self.model.X if (X is None) else X
        self._check_variance_estimate( V )
        trRV,trRVRV   = traceRV(V, X)
        trMV,trMVMV   = traceMV(V, self.model.X, C)
        self._check_variance_scales( trMV, trRV )
        dfa           = max(trMV**2 / trMVMV, 1.0), trRV**2 / trRVRV # adjusted df (Eqns.9.15-16, p.135 Friston)
        v             = trMV, trRV    # variance scales for the MS terms (Eqn.9.14, p.135 Friston), equal to dfa when equal variance is assumed
        return dfa, v

    def _calculate_effective_df_t(self, X, V, c=None):
        """
        Effective degrees of freedom of a t statistic. Returns ``(df, trRV)``.
        """
        from ... _la import traceRV
        trRV,trRVRV   = traceRV(V, X)
        df            = 1, float(trRV**2 / trRVRV)
        self.df_rule  = 'residual field'
        if (self.dvdim == 0) and (c is not None):
            from ... _settings import settings
            if not settings.spm12_on:
                w = self._welch_df(X, V, c)
                if w is not None:
                    df           = 1, w
                    self.df_rule = 'welch'
        return df, float(trRV)

    def _calculate_f_stat_fterm(self, c, c_err, ind, df0, xcols=None, xcols_err=None, df_err=None):
        """
        F statistic for an effect tested against another effect (nested and
        mixed designs).
        """
        from . teststats import TestStatisticF
        import numpy.linalg as _la
        from ... _la import rank
        dfn   = int( _la.matrix_rank(c) )
        ss    = self._ss( c )  if (xcols is None) else self._ss_seq( *xcols )
        if (c_err is None) and (xcols_err is None):
            #  The effect uses sequential SS but the ordinary residual as its
            #  error just as the last effect of a nested chain does.
            dfd = int( self.J - rank(self.model.X) )
            sse = self.sse
        elif c_err is None:
            #  This error term is not a reported effect.
            dfd = int( df_err )
            sse = self._ss_seq( *xcols_err )
        else:
            dfd = int( _la.matrix_rank(c_err) ) if (df_err is None) else int(df_err)
            sse = self._ss( c_err )  if (xcols_err is None) else self._ss_seq( *xcols_err )
        _dim0 = self.dvdim == 0
        #  Both are reduced to (Q,) before dividing so that the two shapes
        #  cannot broadcast against each other.
        ss    = float(np.ravel(ss)[0])  if _dim0 else np.diag(ss)
        sse   = float(np.ravel(sse)[0]) if _dim0 else (np.diag(sse) if (np.ndim(sse) == 2) else np.asarray(sse))
        ms    = ss / dfn
        mse   = sse / dfd
        f     = ms / mse
        return TestStatisticF(f, (dfn, dfd), ss, sse, ms, mse, c, ind=ind, df0=df0)

    def _calculate_single_teststat(self, c, _Xeff=None, ind=None, _use_reml_sc=False, _whiten=False, eterm=None):
        if c.ndim==1:
            ts = self.calculate_t_stat( c, _use_reml_sc=_use_reml_sc, _whiten=_whiten )
        else:
            ts = self.calculate_f_stat( c, _Xeff, ind, _use_reml_sc=_use_reml_sc, _whiten=_whiten, eterm=eterm )
        return ts

    def _check_estimable(self, c):
        """
        Raise if the contrast is not estimable.
        """
        from ... exceptions import SPM1DError
        c   = np.asarray(c, dtype=float)
        X   = np.asarray(self.model.X, dtype=float)
        nrm = np.linalg.norm(X, axis=0)
        nrm = np.where(nrm > 0, nrm, 1.0)        # an all-zero column scales by 1
        #  Rank is decided on the column-normalized design as in GLM._pinv.
        Xn        = X / nrm
        _, sv, Vt = np.linalg.svd( Xn, full_matrices=False )
        rank = int( (sv > sv.max() * self._RANK_TOL).sum() )  if sv.size else 0
        cn   = c / nrm                           # row(X @ D) = row(X) @ D
        n    = np.linalg.norm( cn )
        if rank == 0:
            r = n
        else:
            B    = Vt[:rank]                     # already in normalized coordinates
            Q, _ = np.linalg.qr( B.T )
            r    = np.linalg.norm( cn - Q @ (Q.T @ cn) )
        if (n > 0) and (r > self._RANK_TOL * n):
            raise SPM1DError(
                'This contrast is not estimable: it does not lie in the row '
                'space available to the fit. That space is rank '
                f'{rank} of the design matrix\'s {X.shape[1]} columns at the '
                'rank cutoff. Check for redundant or constant design columns. '
                'If a column is a covariate with a large offset (i.e., mean +- SD '
                'is far from zero) it should be centered with (x - x.mean()).' )

    def _check_variance_estimate(self, V):
        from ... exceptions import SPM1DError
        if not np.all( np.isfinite(V) ):
            raise SPM1DError(
                'The covariance estimate did not converge: it contains '
                'non-finite values. Pass cov_model="iid" or '
                'use more observations.' )

    def _check_variance_scales(self, trMV, trRV):
        from ... exceptions import SPM1DError
        if (trMV <= 0) or (trRV <= 0):
            raise SPM1DError(
                f'The covariance estimate is not positive semi-definite '
                f'(variance scales: effect {float(trMV):.4g}, error {float(trRV):.4g}). Pass '
                f'cov_model="iid" or use more observations.' )

    def _contrast_projector(self, c, X=None):
        """
        Projector onto the contrast subspace (Friston 2007, p.136).
        """
        X       = self.model.X if (X is None) else X
        U,sv,Vt = np.linalg.svd( X, full_matrices=False )
        r       = int( (sv > sv.max() * self._RANK_TOL).sum() )
        #  H = (X^+).T @ c where X^+ is truncated to rank r
        H       = U[:, :r] @ ( (Vt[:r] @ c).T / sv[:r] ).T
        if H.ndim == 1:
            H = H[:, None]
        Q,_     = np.linalg.qr( H )
        return Q @ Q.T

    def _check_exact_fit(self):
        #  Zero residuals are measured against the total sum of squares so that
        #  the scale of y does not matter.
        from ... exceptions import SPM1DError
        sst = ((self.y - self.y.mean(axis=0)) ** 2).sum(axis=0)
        if np.all( self.sse <= 1e-12 * sst ):
            raise SPM1DError( 'The model fits the data exactly (the residuals are zero). No variance can be estimated.' )

    def _estimate_var(self, QQ, _use_reml_sc=False):
        from ... _la import rank
        self._check_exact_fit()
        if _use_reml_sc:
            from . reml import reml_sc as reml
        else:
             from . reml import reml
        n,s           = self.y.shape
        trRV          = n - rank(self.model.X)
        from ... _settings import settings
        if settings.spm12_on:
            #  Translated from SPM12 spm_est_non_sphericity.m:
            #  Copyright (C) 1994-2019 Wellcome Trust Centre for Neuroimaging
            #  Karl Friston & Guillaume Flandin
            #  SPM12 scales each node to unit residual variance before pooling.
            #  That biases the variance ratio toward one and is therefore not
            #  the default.
            q         = np.diag(  np.sqrt( trRV / self.sse )  ).T
            Ym        = self.y @ q
        else:
            #  Pooling the nodes as they are estimates the shape of V without
            #  bias. Only the shape is used because V is rescaled to trace n
            #  below.
            Ym        = self.y
        self.YY       = Ym @ Ym.T / s
        #  A diverging fit can make the working covariance singular. It is
        #  reported as in _check_variance_estimate.
        try:
            V,h       = reml(self.YY, self.model.X, QQ)
        except np.linalg.LinAlgError as exc:
            from ... exceptions import SPM1DError
            raise SPM1DError(
                'The covariance estimate did not converge: the iteration '
                f'reached a singular matrix ({exc}). '
                'Pass cov_model="iid" or use more observations.'
                ) from exc
        V            *= (n / np.trace(V))
        self.V        = V
        self.h        = h
        return V,h

    def _ss(self, c):
        """
        Sum of squares for one contrast.
        """
        return self.y.T @ self._contrast_projector( c ) @ self.y

    def _ss_seq(self, cols_full, cols_reduced):
        """
        Sequential sum of squares.
        """
        from ... _la import orth
        X, y = self.model.X, self.y
        if not len(cols_full):
            return y.T @ np.zeros( (X.shape[0], X.shape[0]) ) @ y
        Xf = X[:, list(cols_full)]
        if len(cols_reduced):
            Qr = orth( X[:, list(cols_reduced)], tol=self._RANK_TOL )
            Xf = Xf - Qr @ ( Qr.T @ Xf )
        Q  = orth( Xf, tol=self._RANK_TOL )
        if Q.shape[1] == 0:
            return y.T @ np.zeros( (X.shape[0], X.shape[0]) ) @ y
        z = Q.T @ y
        return z.T @ z

    def _welch_df(self, X, V, c):
        """
        Welch's degrees of freedom for ``ttest2`` with
        cov_model="unstructured". None for all other designs.
        """
        QQ = self.model.QQ
        if (QQ is None) or (len(QQ) != 2) or (X.shape[1] != 2):
            return None
        ind = []
        for Q in QQ:
            Q = np.asarray(Q, dtype=float)
            d = np.diag(Q)
            if not np.allclose(Q, np.diag(d)):          # diagonal
                return None
            if not np.all( (d == 0) | (d == 1) ):       # an indicator
                return None
            ind.append(d)
        i0, i1 = [np.where(d == 1)[0]  for d in ind]
        n0, n1 = i0.size, i1.size
        if (n0 < 2) or (n1 < 2):                        # each group needs a df
            return None
        if np.intersect1d(i0, i1).size or (n0 + n1 != X.shape[0]):
            return None                                 # disjoint and a partition
        if not (np.array_equal(X[:, 0], ind[0]) and np.array_equal(X[:, 1], ind[1])):
            return None                                 # the columns are the indicators
        c = np.asarray(c, dtype=float).ravel()
        if (c.size != 2) or not np.isclose(c[0], -c[1]) or np.isclose(c[0], 0):
            return None                                 # a difference contrast
        d      = np.diag(V)
        a0, a1 = d[i0].mean() / n0, d[i1].mean() / n1
        return float( (a0 + a1) ** 2
                      / (a0 ** 2 / (n0 - 1) + a1 ** 2 / (n1 - 1)) )

    def _whiten_policy(self, _whiten):
        """
        Whitening policy from ``_whiten`` (see _glm/whiten.py).
        """
        if not _whiten:
            return None
        return 'clip' if (_whiten is True) else _whiten


    def calculate_f_stat(self, c, _Xeff=None, ind=0, _use_reml_sc=False, _whiten=False, eterm=None):
        '''
        F statistic of contrast matrix ``c``.
        '''
        from . teststats import TestStatisticF

        from copy import copy
        from ... _la import rank as _rank
        df0   = self.df0list[ind]  # original (pre-adjusted) degrees of freedom
        #  The numerator df belongs to the contrast rather than to the effect
        #  slot.
        _c    = np.asarray( c )
        _r    = _rank( _c ) if (_c.ndim == 2) else 1
        if _r != df0[0]:
            df0 = ( _r, df0[1] )
        dfa   = copy( df0 )        # adjusted degrees of freedom

        psd   = self._whiten_policy( _whiten )
        if (psd is not None) and (self.model.QQ is not None):
            return self.calculate_f_stat_whitened( c, ind=ind, psd=psd )

        if eterm is not None:
            return self._calculate_f_stat_fterm( c, eterm['c_err'], ind, df0,
                                                 xcols=eterm.get('xcols'),
                                                 xcols_err=eterm.get('xcols_err'),
                                                 df_err=eterm.get('df_err') )

        if self.model.QQ is None:  # equal variance assumed
            dfa   = copy( df0 )  # use unadjusted degrees of freedom
            v0,v1 = df0          # scales for numerator and denominator
        else:
            V,_         = self._estimate_var( self.model.QQ, _use_reml_sc=_use_reml_sc )
            dfa,(v0,v1) = self._calculate_effective_df_f( V, c, _Xeff )
    
        y,X      = self.y, self.model.X
        PH       = self._contrast_projector( c, X )      # H projector
        YPHYY   = y.T @ PH @ y               # eqn.9.18 (Friston 2007, p.136)
        vv0,vv1 = (v0,v1)       # eqn.9.14 variance scales (Friston 2007, p.135)
        ss      = YPHYY         # ss effect
        sse     = self.sse      # ss error
        ms      = ss / vv0      # ms effect
        mse     = sse / vv1     # ms error
        f       = ms / mse      # f-stat eqn.9.13 (Friston 2007, p.135)
        _dim0   = self.dvdim==0
        f       = float(f.ravel()[0])  if _dim0 else np.diag(f)
        ss      = float(ss.ravel()[0]) if _dim0 else np.diag(ss)
        sse     = float(sse.ravel()[0]) if _dim0 else sse
        ms      = float(ms.ravel()[0]) if _dim0 else np.diag(ms)
        mse     = float(mse.ravel()[0]) if _dim0 else mse
        return TestStatisticF(f, dfa, ss, sse, ms, mse, c, ind=ind, df0=df0)

    def calculate_f_stat_whitened(self, c, ind=0, psd='clip', threshold=False):
        '''
        F statistic computed using SPM12 whitening (see _glm/whiten.py).
        '''
        from . teststats import TestStatisticF
        from . whiten import whiten_fit
        from ... _la import traceRV, traceMV
        df0         = self.df0list[ind]
        V,_         = self._estimate_var( self.model.QQ )
        wf          = whiten_fit( self.y, self.model.X, V, psd=psd, threshold=threshold )
        self._whiten_diagnostics = wf['diag']
        Xw, yw, Vw  = wf['Xw'], wf['yw'], wf['Vw']
        trRV,trRVRV = traceRV(Vw, Xw)
        trMV,trMVMV = traceMV(Vw, Xw, c)
        dfa         = max(trMV**2 / trMVMV, 1.0), trRV**2 / trRVRV
        #  Xw inherits the design's rank deficiency. The cutoff matches
        #  _contrast_projector and GLM._RCOND.
        H           = np.linalg.pinv( Xw.T, rcond=self._RANK_TOL ) @ c
        PH          = H @ np.linalg.inv(H.T @ H) @ H.T
        ss          = yw.T @ PH @ yw
        sse         = wf['sse']
        ms          = ss / trMV
        mse         = sse / trRV
        f           = ms / mse
        _dim0       = self.dvdim == 0
        f           = float(f.ravel()[0])   if _dim0 else np.diag(f)
        ss          = float(ss.ravel()[0])  if _dim0 else np.diag(ss)
        sse         = float(np.ravel(sse)[0]) if _dim0 else sse
        ms          = float(ms.ravel()[0])  if _dim0 else np.diag(ms)
        mse         = float(np.ravel(mse)[0]) if _dim0 else mse
        return TestStatisticF(f, dfa, ss, sse, ms, mse, c, ind=ind, df0=df0)

    def calculate_t_stat(self, c, _use_reml_sc=False, _whiten=False):
        '''t statistic of contrast vector ``c``.'''
        from . teststats import TestStatisticT
        self._check_estimable( c )
        psd = self._whiten_policy( _whiten )
        if (psd is not None) and (self.model.QQ is not None):
            return self.calculate_t_stat_whitened( c, psd=psd )
        if self.model.QQ is None:
            #  The contrast variance c'(X'X)^+ c is written as ||Xi' c||**2
            #  with the rank-truncated pseudo-inverse the fit already holds. It
            #  is the V = I case of the correlated branch below.
            b,s2,Xi  = self.b, self.mse, self.Xi
            cXi      = Xi.T @ c
            cb       = c @ b
            se       = np.sqrt( s2 * float(cXi @ cXi) )
            t        = cb  /   ( se + eps )
            #  A t contrast has one numerator degree of freedom, whatever the
            #  design's own df0 says.
            df       = (1, self.dfe0)
        else:
            #  The residual variance is scaled by trRV as in the F path. This
            #  agrees with Welch's unequal-variance t.
            V,_      = self._estimate_var( self.model.QQ, _use_reml_sc=_use_reml_sc )
            df,trRV  = self._calculate_effective_df_t(self.model.X, V, c)
            b,Xi     = self.b, self.Xi
            s2       = self.sse / trRV
            cb       = c @ b
            se       = np.sqrt( s2 * (c @ Xi @ V @ Xi.T @ c) )
            t        = cb  /   ( se + eps )
        t            = float(t[0])  if (self.dvdim==0) else t.flatten()
        ts           = TestStatisticT(t, df, c, df0=self.df0)
        ts.set_estimated_contrast( cb, se )
        return ts

    def calculate_t_stat_fterm(self, c, eterm):
        """
        t statistic for a contrast tested against another effect (nested and
        mixed designs).
        """
        from . teststats import TestStatisticT
        self._check_estimable( c )
        c    = np.asarray( c, dtype=float )
        ts   = self._calculate_f_stat_fterm( c, eterm['c_err'], None, self.df0,
                                             xcols=None,
                                             xcols_err=eterm.get('xcols_err'),
                                             df_err=eterm.get('df_err') )
        cb   = c @ self.b
        sgn  = np.sign( cb )
        t    = sgn * np.sqrt( ts.z )
        t    = float(np.ravel(t)[0]) if (self.dvdim == 0) else np.ravel(t)
        tst  = TestStatisticT( t, (1, ts.df[1]), c, df0=self.df0 )
        #  the standard error implied by the error term, |cb| / |t|
        with np.errstate( divide='ignore', invalid='ignore' ):
            se = np.abs( cb ) / np.abs( t )
        tst.set_estimated_contrast( cb, se )
        return tst

    def calculate_t_stat_whitened(self, c, psd='clip', threshold=False):
        '''t statistic computed using SPM12 whitening.'''
        from . teststats import TestStatisticT
        from . whiten import whiten_fit
        from ... _la import traceRV
        V,_         = self._estimate_var( self.model.QQ )
        wf          = whiten_fit( self.y, self.model.X, V, psd=psd, threshold=threshold )
        self._whiten_diagnostics = wf['diag']
        Xw, Xwi, Vw = wf['Xw'], wf['Xwi'], wf['Vw']
        trRV,trRVRV = traceRV(Vw, Xw)
        b           = wf['b']
        s2          = wf['sse'] / trRV
        cb          = c @ b
        se          = np.sqrt( s2 * (c @ Xwi @ Vw @ Xwi.T @ c) )
        t           = cb / ( se + eps )
        df          = 1, float(trRV**2 / trRVRV)
        t           = float(np.ravel(t)[0])  if (self.dvdim==0) else np.ravel(t)
        ts          = TestStatisticT(t, df, c, df0=self.df0)
        ts.set_estimated_contrast( cb, se )
        return ts

    def calculate_teststats(self, C, _Xeff=None, _use_reml_sc=False, _whiten=False, E=None):
        '''
        Test statistics for contrasts ``C``. ``E``: optional error terms for
        nested and mixed designs.
        '''
        if isinstance(C, list):
            E  = [None] * len(C)  if (E is None) else E
            ts = [self._calculate_single_teststat(c, _Xeff, ind=i, _use_reml_sc=_use_reml_sc, _whiten=_whiten, eterm=e)  for i,(c,e) in enumerate(zip(C,E)) ]
        else:
            e  = E[0] if isinstance(E, list) else E
            ts = [self._calculate_single_teststat(C, _Xeff, _use_reml_sc=_use_reml_sc, _whiten=_whiten, eterm=e)]
        return ts

    @property
    def df0(self):   # unadjusted degrees of freedom under the equal-variance assumption
        '''
        Unadjusted degrees of freedom.
        '''
        return self.model.df0

    @property
    def df0list(self):   # unadjusted degrees of freedom under the equal-variance assumption
        '''
        List of unadjusted degrees of freedom with one ``(df1, df2)`` tuple per
        contrast.
        '''
        return self.model.df0list

    @property
    def dfe0(self):   # unadjusted error degrees of freedom
        '''Unadjusted error degrees of freedom ``J - rank(X)``.'''
        return self.model.dfe0

    @property
    def dvdim(self):   # dependent variable domain dimensionality
        '''Dimensionality of the dependent variable (0 or 1).'''
        return 0 if ((self.y.ndim==1) or (1 in self.y.shape)) else 1

    @staticmethod
    def from_h5group(group):
        '''
        Load a fit from an open HDF5 group.
        '''
        from . models import GeneralLinearModel
        model = GeneralLinearModel.from_h5group( group['model'] )
        y     = group.attrs['y']
        b     = group.attrs['b']
        Xi    = group.attrs['Xi']
        #  Files written before residuals stopped being stored still carry
        #  them.
        e     = group.attrs['e'] if ('e' in group.attrs.keys()) else (y - model.X @ b)
        model = GLMFit(model, y, b, e, Xi)
        if 'V' in group.attrs.keys():
            model.V = group.attrs['V']
        if 'h' in group.attrs.keys():
            model.h = group.attrs['h']
        return model

    def isequal(self, other, verbose=False):
        '''
        True if the other fit has identical model, estimates and residuals.
        '''
        from ... util._eq import _equal
        if type(self) != type(other):
            return False

        if self.model != other.model:
            return False


        for s in ['b', 'e', 'Xi', 'sse', 'mse', 'y']:
            x0,x1  = getattr(self, s), getattr(other, s)
            if not _equal(x0, x1, approx=True):
                return False

        return True

    @property
    def J(self):
        '''Number of observations.'''
        return self.model.J

    def write_to_h5group(self, group):
        '''Write the fit to an open HDF5 group (see :func:`spm1d.io.save`).'''
        #  Only what cannot be recomputed is stored. from_h5group rebuilds the
        #  residuals, sse and mse.
        self.model.write_to_h5group(  group.create_group('model')  )
        group.attrs['b']     = self.b
        group.attrs['Xi']    = self.Xi
        group.attrs['y']     = self.y
        if self.V is not None:
            group.attrs['V'] = self.V
        if self.h is not None:
            group.attrs['h'] = self.h
