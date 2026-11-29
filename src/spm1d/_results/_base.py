'''
Base classes for results.
'''

# Copyright (C) 2026  Todd Pataky

import warnings
import numpy as np
from .. exceptions import SPM1DDeprecationWarning, SPM1DUserWarning


def _adjusted_contrast(design, c):
    """
    Pairwise contrast with the covariate columns set to zero so that groups are
    compared at the same covariate value.
    """
    covnames = set( getattr( design, 'covariates', {} ).keys() )
    if hasattr( design, 'x' ):
        covnames.add( 'x' )
    blocks = getattr( design, '_column_blocks', None )
    if not covnames or blocks is None:
        return c
    mask = []
    for name, w in blocks():
        iscov = any( part in covnames for part in str(name).split(':') )
        mask += [iscov] * int(w)
    c = np.array( c, dtype=float, copy=True )
    if len( mask ) == c.size:
        c[ np.asarray( mask ) ] = 0.0
    return c


def perm_args(spm):
    """
    Recorded call as positional arguments for the permuter.
    """
    import inspect
    from .. stats import __dict__ as _stats_ns
    ia   = spm._args
    proc = _stats_ns.get( spm._testname )
    if proc is None:
        return ia.args
    try:
        bound = inspect.signature( proc ).bind( *ia.args, **ia.kwargs )
    except TypeError:
        return ia.args
    bound.apply_defaults()
    #  Procedures list data and design parameters before options such as
    #  cov_model and roi.
    out = []
    for name, par in inspect.signature( proc ).parameters.items():
        if par.default is not inspect.Parameter.empty:
            break
        out.append( bound.arguments[name] )
    return tuple( out )


#  Procedures whose covariance-corrected statistic has a closed form the
#  permuters recompute exactly (one variance per group, see
#  prob/_perm/calculators.py).
_PERM_STUDENTIZED = ('ttest2', 'anova1')


def check_perm_applicable(spm):
    """
    Variance model for permutation inference. Returns None for an iid fit and
    raises for non-permutable fits.
    """
    from .. exceptions import SPM1DError, SPM1DNotImplementedError
    from .. prob._perm.permuters import check_permuter_available
    if not spm._has_args:
        #  glm and formula results record no call for a permuter to rebuild.
        raise SPM1DNotImplementedError(
            f'Permutation inference is not implemented for "{spm._testname}" results of '
            'spm1d.stats.glm or spm1d.stats.formula. It is available for the named procedures '
            '(ttest, ttest2, ..., anova1, ...) only.' )
    check_permuter_available( spm._testname )
    model = getattr(spm, '_model', None)
    QQ    = getattr(model, 'QQ', None) if (model is not None) else None
    if QQ is None:
        return None
    if spm._testname in _PERM_STUDENTIZED:
        return QQ
    raise SPM1DError(
        f'Permutation inference is not available for "{spm._testname}" with a '
        f'covariance model.\n\nEither pass cov_model="iid" to get a '
        f'permutation test of the uncorrected statistic, or keep the '
        f'correction and use parametric inference.' )


from .. geom._smoothness import nodes_str
from .. _attr import AttrHints


class _SPM(AttrHints):
    #: Dimensionality of the dependent variable. 0 for scalar data and 1 for
    #: continuum (1D) data.
    dim            = 0

    _formula       = None

    @property
    def formula(self):
        '''(**Results of spm1d.stats.formula only**) Formula string.'''
        if self._formula is None:
            from .. exceptions import SPM1DAttributeError
            raise SPM1DAttributeError( f'{type(self).__name__} object has no attribute "formula". Only the results of spm1d.stats.formula carry one.', name='formula', obj=self )
        return self._formula

    #  posthoc() is defined on inference results only.
    _attr_hints    = { 'posthoc': ( 'inference', 'posthoc() is defined on inference results. Call inference(alpha) first, then posthoc() on what it returns.' ) }

    #: True for an inference result (``SPMi1D`` or ``SPMi0D``) and False for a
    #: test statistic (``SPM1D`` or ``SPM0D``).
    isinference    = False

    _isinlist      = False

    def __init__(self, design, model, fit, teststat, roi=None, _fwhm_method='taylor2007'):
        self._args          = None   # kept so the call can be re-executed
        self._name          = None   # explicit name such as a post hoc pair label, otherwise the contrast's name is used
        self._fwhm_method   = _fwhm_method  # see geom.estimate_fwhm
        #: Design object (design matrix, contrasts and factors) from which the
        #: statistic was computed.
        self.design         = design
        #: Name of the ``spm1d.stats`` function that produced the result
        #: (``"ttest2"``, ``"anova1"``, ...). ``"formula"`` for formula
        #: results.
        self.fn_name        = design._testname
        self._model          = model
        #: Fitted model with parameter estimates, residuals and variance
        #: estimates.
        self.fit            = fit
        self._teststat       = teststat
        if self.dim == 1:
            self._sm         = None  # smoothness estimates
            #: Region of interest (a boolean ``(Q,)`` array) if present,
            #: otherwise None (whole domain).
            self.roi        = roi
            self._estimate_smoothness()
            if roi is not None:
                # roi is applied at the inference stage only in version 0.5
                msg = ('Passing "roi" to a test statistic function is deprecated. '
                       'Use spm.inference(alpha, roi=roi) instead.')
                from .. _settings import _user_stacklevel
                warnings.warn( msg, SPM1DDeprecationWarning, stacklevel=_user_stacklevel() )
        if self.isregress:
            #: Correlation coefficient (``regress`` results only).
            self.r          = self.z / (  (self.design.J - 2 + self.z**2)**0.5)

    def __eq__(self, other):
        return self._isequal(other, verbose=False)


    def _as_spmi(self, iresults, kwargs):
        from copy import deepcopy
        from .. stats._args import InputArguments
        if self.dim==0:
            from . spmi import SPMi0D as SPMiClass
        else:
            from . spmi import SPMi1D as SPMiClass
        spmi             = deepcopy( self )
        spmi.__class__   = SPMiClass
        spmi._iresults    = iresults
        kwargs_          = dict(method=iresults.method)
        kwargs_.update( kwargs )
        spmi._iargs      = InputArguments( *(iresults.alpha,), **kwargs_)
        return spmi

    def _check_statistic_defined(self, roi=None):
        """
        Check that the test statistic is defined inside the search region
        before computing p values.
        """
        from .. exceptions import SPM1DError
        self._check_zero_variance( roi )
        bad = self._nonfinite_nodes()
        if (bad is None) or (not np.any(bad)):
            return
        inside = self._inside( bad, roi )
        if not np.any(inside):
            return
        raise SPM1DError(
            'The test statistic is not finite %s, inside the region being '
            'tested. The usual cause is two vector components that are exact '
            'linear functions of one another, or a design that leaves nothing '
            'to test against. Drop the redundant component, or restrict the '
            'search region with "roi".' % nodes_str( inside ) )

    def _check_zero_variance(self, roi=None):
        """
        Raise if a constant node lies inside the search region. ``roi=None``
        implies that the ROI spans the whole domain.
        """
        from .. exceptions import SPM1DZeroVarianceError
        zv = self._zero_variance_nodes()
        if (zv is None) or (not zv.any()):
            return
        inside = self._inside( zv, roi )
        if not inside.any():
            return
        raise SPM1DZeroVarianceError(
            'The variance is zero %s, inside the region being tested. '
            'Pass an "roi" that excludes these nodes, or remove them.'
            % nodes_str( inside ) )

    @property
    def _class_str(self):
        ss     = 'n' if (self.isinference and not self.isparametric) else ''
        stat   = 't' if (self.STAT=='T') else self.STAT
        s      = f'S{ss}PM{{{stat}}}'
        if self.iswilks:
            s += " (Wilks' \u039b)"            # this F is Rao's F of Wilks' lambda
        s     += f' ({self.dim}D)'
        if self.isinference:
            s += ' inference'
        return s

    def _design_uses_residual(self):
        """
        True if at least one effect is tested against the overall residual.
        """
        d = getattr(self, 'design', None)
        f = getattr(d, '_uses_residual', None)
        if f is None:
            return True
        try:
            return bool( f() )
        except Exception:
            return True

    @staticmethod
    def _from_dict(d):
        '''
        Rebuild an SPM object from its dictionary form.
        '''
        from .. util._serial import MemGroup
        from .. io import _load_from_h5group
        return _load_from_h5group( MemGroup.from_dict(d) )

    def _inside(self, flags, roi):
        """Subset of ``flags`` inside the region being tested."""
        if roi is None:
            return flags
        m = np.asarray( np.ma.getmaskarray(roi) if np.ma.isMaskedArray(roi)
                        else ~np.asarray(roi, dtype=bool) )
        return (flags & ~m) if (m.shape == flags.shape) else flags

    @staticmethod
    def _level_indicators(f):
        A     = np.asarray( f.A )
        u     = list( f.u )
        names = list( getattr(f, 'unames', None) or [ (str(v) if isinstance(v, str) else '%s%s' % (f.name, v)) for v in u ] )
        aa    = [ (A == v).astype(float) / float( np.sum(A == v) ) for v in u ]
        return u, names, aa

    def _nonfinite_nodes(self):
        """
        Nodes where the test statistic is not finite.
        """
        z = np.asarray( getattr(self, 'z', None), dtype=float )
        if z.ndim == 0:
            return np.asarray( [not np.isfinite(z)] )
        return ~np.isfinite( np.ma.getdata(z) )

    @property
    def _perm_effect(self):
        """
        Index of this SPM among the design's contrasts; None for
        single-contrast designs.
        """
        cc = getattr( self.design, 'contrasts', None )
        if (cc is None) or (len(cc) < 2):
            return None
        return int( getattr(self._teststat, 'ind', 0) )

    #  A normality test result has no model or fit. Its residual array is saved
    #  and the test is recomputed on loading.
    def _write_normality_h5group(self, group):
        y = getattr( self, '_normality_residuals', None )
        if y is None:
            return False
        group.attrs['normality_residuals'] = np.asarray( y )   # stored as a dataset when large (see util._serial)
        return True

    @staticmethod
    def _normality_from_h5group(group):
        from .. stats._diag.normality import residuals
        spm = residuals( np.asarray( group.attrs['normality_residuals'] ) )
        if 'fwhm_method' in group.attrs:
            spm._fwhm_method = str( group.attrs['fwhm_method'] )
        return spm

    def _reexec(self):
        '''
        Re-execute the call that generated this object.

        Example:

        spm  = spm1d.stats.ttest2(y1, y0)
        spm1 = spm._reexec()
        print( spm == spm1 )
        '''
        from .. import stats
        fn  = getattr( stats, self.fn_name )
        return fn( *self._args.args, **self._args.kwargs )

    def _set_args(self, args):
        self._args = args

    def _set_fn_name(self, fn_name, formula=None):
        '''
        Record the name of the procedure that produced this result.
        '''
        self.fn_name = str( fn_name )
        if formula is not None:
            self._formula = str( formula )

    def _write_names_h5group(self, group):
        group.attrs['fn_name'] = str( self.fn_name )
        if hasattr( self, 'formula' ):
            group.attrs['formula'] = str( self.formula )
        if getattr( self, '_name', None ) is not None:
            group.attrs['name'] = str( self._name )

    def _read_names_h5group(self, group):
        #  Files written before the rename carry neither attribute.
        if 'fn_name' in group.attrs:
            self.fn_name = str( group.attrs['fn_name'] )
        if 'formula' in group.attrs:
            self._formula = str( group.attrs['formula'] )
        if 'name' in group.attrs:
            self._name = str( group.attrs['name'] )

    def _to_dict(self):
        '''
        Dictionary form of this object with the same content as
        ``write_to_h5group``.
        '''
        from .. util._serial import to_dict
        return to_dict( self, with_args=(self._args is not None) )

    def _univariate_design(self):
        """
        Univariate design from which this design is derived.
        """
        design = self.design
        inner  = getattr( design, '_inner', None )
        if inner is not None:
            return inner
        from .. stats._glm.design.designs import ANOVA1
        return ANOVA1( np.asarray( design.factors[0].A ) )

    def _zero_variance_nodes(self):
        """
        Nodes with zero residual variance. Returns a boolean array over nodes.
        """
        fit = getattr(self, 'fit', None)
        y   = None if (fit is None) else getattr(fit, 'y', None)
        if y is None:
            return None
        y  = np.asarray(y, dtype=float)
        e  = getattr(fit, 'e', None)
        e  = None if (e is None) else np.asarray(e, dtype=float)
        if (e is not None) and (e.shape != y.shape):
            e = None
        if (e is not None) and not self._design_uses_residual():
            e = None
        if y.ndim == 1:
            y = y[:, None]
            e = None if (e is None) else e.reshape(y.shape)
        vy = y.var(axis=0)
        if e is None:
            flat = ( vy == 0 )
        else:
            ve   = e.var(axis=0)
            flat = ( vy == 0 ) | ( ve <= self._ZV_TOL * vy )
        #  A node is degenerate as soon as any component is degenerate.
        if (getattr(self, 'dim', None) == 0) or (flat.ndim == 0):
            return np.asarray( [bool( np.any(flat) )] )
        return np.asarray( flat.reshape( flat.shape[0], -1 ).any(axis=1) )


    @property
    def contrast(self):
        '''
        Tested contrast: ``ContrastT`` for t statistics or ``ContrastF`` for F
        statistics.
        '''
        ind = getattr( self._teststat, 'ind', None )
        if (self.STAT == 'F') or (ind is not None):
            return self.design.contrasts[ int(ind or 0) ]
        return self.design.contrasts[0]

    @property
    def df(self):
        '''
        Degrees of freedom as a two-tuple ``(df1, df2)``. ``df1`` is 1 for t
        statistics. Inference results with a non-sphericity or unequal-variance
        correction hold corrected values (uncorrected values: ``df_adjusted``).
        '''
        return self._teststat.df

    @property
    def dfs(self):
        '''Degrees of freedom ``df`` as a string such as ``"(1, 21)"``.'''
        from .. util._str import dflist2str
        return dflist2str( self.df )

    @property
    def _df0(self):
        return self._teststat.df0

    def get_estimated_contrast_and_se(self):
        '''
        (**T statistics only**) Estimated contrast and its standard error.

        The estimated contrast is the contrast applied to the fitted model
        coefficients (``c @ b``): mean minus datum (one-sample test), mean
        paired difference (paired test), difference of group means (two-sample
        test) or slope (regression). The standard error is that of the t
        statistic under its covariance model so that ``t = estimated_contrast /
        se``.

        Confidence intervals (:doc:`/theory/confidence_intervals`) are built
        from these two quantities.

        :Returns:

        - *estimated_contrast* --- float for 0D data or (Q,) array for 1D data
        - *se* --- its standard error with the same shape

        :Example:

        >>> spm = spm1d.stats.ttest2( yA, yB )
        >>> cb, se = spm.get_estimated_contrast_and_se()
        '''
        from .. exceptions import SPM1DError
        if self.STAT != 'T':
            raise SPM1DError(
                f'get_estimated_contrast_and_se is defined for T statistics only; '
                f'this is a {self.STAT} statistic.' )
        ts   = self._teststat
        if getattr( ts, 'cb', None ) is None:            # result saved before these attributes were recorded
            c    = np.asarray( ts.c, dtype=float )
            cb   = c @ self.fit.b
            with np.errstate( divide='ignore', invalid='ignore' ):
                se = cb / self.z
            return cb, se
        return ts.cb, ts.se

    def effect_size(self, from_model=False, **kwargs):
        '''
        Standardized effect size for this contrast.

        Descriptive effect size computed before inference and ignoring the ROI.

        - T contrasts: Cohen's d and Hedges' g.
        - F contrasts: partial eta squared v0*F/(v0*F + v1) plus eta squared
          and omega squared where sums of squares are available.
        - Hotelling's T2: Mahalanobis distance D between the compared means
          (multivariate Cohen's d) and multivariate partial eta squared T2 /
          (T2 + df_e).
        - Wilks' lambda (MANOVA, MANCOVA, CCA): multivariate partial eta
          squared 1 - lambda^(1/s) with s from Rao's approximation. Lambda is
          stored as ``wilks``.

        :Parameters:

        - *from_model* --- if True, use the fitted-model standardizer instead
          of the classical one (default False)

        :Returns:

        - **EffectSize** object with the measure name, standardizer and values

        :Example:

            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.ttest2( y0, y1 )
            >>> es  = spm.effect_size()
            >>> print( es.name, es.d.shape )
            Cohen's d (101,)

        :Note:

        - Paired tests are fitted as one-sample tests on the differences. d is
          therefore standardized by the SD of the differences (``d_z``) and
          exceeds ``d_av`` when the two conditions are correlated.
        - Effect size confidence intervals are not supported.
        '''
        from . effectsize import effect_size as _es
        return _es( self, from_model=from_model, **kwargs )

    @property
    def _has_args(self):
        return self._args is not None

    @property
    def isanova(self):
        '''
        True for a univariate F statistic (ANOVA, ANCOVA or regression F) and
        False for t, Hotelling's T2 and the multivariate F of Wilks' lambda.
        '''
        return (self.STAT == 'F') and (not self.ismultivariate)

    def _isequal(self, other, verbose=False):
        if type(self)!=type(other):
            return False

        if self.design != other.design:
            return False

        if self._model != other._model:
            return False

        if self.fit != other.fit:
            return False

        if self._teststat != other._teststat:
            return False

        return True

    @property
    def ismultigroup(self):
        '''
        True for designs comparing two or more independent groups (``ttest2``,
        ``anova1`` and two- and three-way designs). ``test_eqvar`` applies to
        these designs.
        '''
        h = self._testname in ['ttest2', 'anova1']
        if not h:
            h = self._testname.startswith( ('anova2', 'anova3') ) and not self._testname.endswith( 'rm' )
        return h

    @property
    def ismultivariate(self):
        '''
        True for a vector-valued dependent variable (Hotelling's, MANOVA,
        MANCOVA, CCA).
        '''
        return bool( getattr( self.design, 'ismultivariate', False ) )

    @property
    def isregress(self):
        '''True for a ``regress`` result.'''
        return self._testname == 'regress'

    @property
    def iswilks(self):
        '''
        True when the F statistic is Rao's F of Wilks' lambda (MANOVA, MANCOVA,
        CCA).
        '''
        return self.ismultivariate and (self.STAT == 'F')

    @property
    def ms(self):
        '''
        (**ANOVA F statistics only**) Effect mean square: float (0D) or
        ``(Q,)`` array (1D).
        '''
        return self._teststat.ms if self.isanova else None

    @property
    def mse(self):
        '''
        (**ANOVA F statistics only**) Error mean square: float (0D) or ``(Q,)``
        array (1D).
        '''
        return self._teststat.mse if self.isanova else None

    @property
    def name(self):
        '''
        Effect or comparison name (e.g., "Main A", "contrast 0" or post hoc
        label "A0 - A1").
        '''
        n = getattr( self, '_name', None )
        return self.contrast.name if (n is None) else n

    @property
    def _name_s(self):
        n = getattr( self, '_name', None )
        return self.contrast.name_s if (n is None) else n

    @property
    def _name_short(self):
        return self._name_s

    def normality_test(self, alpha=0.05):
        '''
        Deprecated name of :meth:`test_normality`.

        :Parameters:

        - *alpha* --- Type I error rate (default 0.05)

        :Returns:

        - As :meth:`test_normality` with a ``SPM1DDeprecationWarning``
        '''
        import warnings
        from .. exceptions import SPM1DDeprecationWarning
        from .. _settings import _user_stacklevel
        warnings.warn( '"normality_test" is deprecated. Please use "test_normality".', SPM1DDeprecationWarning, stacklevel=_user_stacklevel() )
        return self.test_normality( alpha=alpha )

    def test_normality(self, alpha=0.05):
        '''
        Test residual normality.

        Saturated designs: reduced-model residuals (without subject-condition
        interactions) are tested instead.

        :Parameters:

        - *alpha* --- Type I error rate (default 0.05)

        :Returns:

        - **SPMi0D** or **SPMi1D** object of the D'Agostino-Pearson K2
          statistic.

        :Example:

            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.ttest2( y0, y1 )
            >>> print( spm.test_normality().h0reject )
            False
        '''
        from .. stats._diag.normality import normality_residuals
        r = None
        if (self.fit is not None) and self.design.issaturated:
            r = self.design.reduced_residuals( self.fit.y )
        r = self.residuals if (r is None) else r
        return normality_residuals( r ).inference( alpha )

    @property
    def residuals(self):
        '''
        Fitted model residuals: ``(J,)`` array (0D) or ``(J,Q)`` array (1D).
        '''
        return self.fit.e

    def save_h5(self, fpath, with_args=False):
        '''
        Save to an HDF5 file (read with :func:`spm1d.io.load`).

        :Parameters:

        - *fpath* --- HDF5 file path
        - *with_args* --- if True, also save procedure input arguments (default
          False)

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.ttest2( y0, y1 )
            >>> spm.save_h5( 'ttest2.h5' )
            >>> loaded = spm1d.io.load( 'ttest2.h5' )
        '''
        import h5py
        from .. util._serial import H5Group
        with h5py.File(fpath, 'w') as f:
            self.write_to_h5group( H5Group( f.create_group('spm') ), with_args=with_args )

    @property
    def ss(self):
        '''
        (**ANOVA F statistics only**) Effect sum of squares.
        '''
        return self._teststat.ss if self.isanova else None

    @property
    def sse(self):
        '''
        (**ANOVA F statistics only**) Error sum of squares.
        '''
        return self._teststat.sse if self.isanova else None

    @property
    def STAT(self):
        '''
        Test statistic type: ``"T"``, ``"F"``, ``"T2"`` (Hotelling's T2) or
        ``"X2"`` (chi-squared).
        '''
        return self._teststat.STAT

    def test_eqvar(self):
        '''
        Test of equal error variance across between-subject groups.

        - Between-subject designs, Bartlett's test.
        - Mixed designs: Box's M test of the within-subject covariance matrices
          of between-subject groups.
        - Designs without between-subject groups are unsupported and raise an
          SPM1DError.

        :Returns:

        - **EqVarResults0D** or **EqVarResults1D** object.

        :Example:

            >>> spm = spm1d.stats.anova1(y, A)
            >>> print( spm.test_eqvar() )

        :Note:

        - The test uses the SPM data.
        - Bartlett's test generalizes the two-sample F test of variances
          (spm1d.stats.eqvartest) to any number of cells.
        - 1D data: statistic continuum thresholded using random field theory.
        '''
        from .. stats._diag import eqvar
        return eqvar.from_design( self.design, self._diag_y() )

    def test_sphericity(self):
        '''
        (**Repeated-measures designs only**) Mauchly's sphericity test.

        :Returns:

        - **SphericityResults0D** or **SphericityResults1D** object. Mixed
          designs: within-cell covariance pooled across between-subject groups.

        :Example:

            >>> spm = spm1d.stats.anova1rm(y, A, S)
            >>> print( spm.test_sphericity() )

        :Note:

        - For 1D sphericity tests there should be at least 8 subjects.
        '''
        from .. stats._diag import spher
        return spher.from_design( self.design, self._diag_y() )

    def _diag_y(self):
        '''
        Data used by the equal-variance and sphericity tests.
        '''
        if self.fit is None:
            from .. exceptions import SPM1DError
            raise SPM1DError( f'A "{self._testname}" result has no fitted data. There is therefore no design to test.' )
        y = np.asarray( self.fit.y )
        return y.ravel() if ((self.dim == 0) and (y.ndim == 2) and (y.shape[1] == 1)) else y

    @property
    def _testname(self):
        '''
        Internal design name (``anova1``, ``formula``, etc.).
        '''
        return self.design._testname

    @property
    def z(self):
        '''
        Test statistic: float (0D) or ``(Q,)`` array (1D). Masked array for ROI
        analyses.
        '''
        return self._teststat.z

    #  A var(e) below this fraction of var(y) means that the fit explains the
    #  node exactly and leaves only rounding noise.
    _ZV_TOL = 1.0e-20


def _fit_from_h5group(group, design):
    '''
    Rebuild the fit of a stored SPM.
    '''
    if 'multivariate' in group.attrs.keys():
        from .. stats._mv._mvfit import MVFit
        return MVFit.from_h5group( group, design )
    from .. stats._glm.fit import GLMFit
    return GLMFit.from_h5group( group )


class _SPM0DBase(_SPM):
    '''
    Base class of SPM0D and SPMi0D.
    '''
    

    #: Dependent variable dimensionality; 0 for scalar data.
    dim         =  0

    def __repr__(self):
        from .. util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_header( self._class_str )
        dp.add( 'fn_name' )
        if hasattr( self, 'formula' ):
            dp.add( 'formula' )
        dp.add( 'STAT' )
        if (self._testname == 'glm') or (getattr( self, '_name', None ) is not None):
            dp.add( 'name' )
        dp.add( 'z', fmt='%.5f' )
        if self.isregress:
            dp.add('r', fmt='%.5f')
        if self.df != self._df0:
            dp.add( 'df0', fmt=dp.fmt['dflist2str'], attr='_df0' )
        dp.add( 'df', fmt=dp.fmt['dflist2str'] )
        if self.isanova:
            dp.add( 'ss', fmt='%.5f' )
            dp.add( 'sse', fmt='%.5f' )
            dp.add( 'ms', fmt='%.5f' )
            dp.add( 'mse', fmt='%.5f' )
            dp.add( 'name' )
            dp.add( 'name_short', attr='_name_short' )

        return dp.asstr()


    def _repr_summ(self, n=5):  # used only by ANOVA lists
        from .. util._str import dflist2str
        fmts = '{:<%s}   {} = {:<8} df = {}\n' %n
        return fmts.format( self._name_s, self.STAT, '%.3f'%self.z, dflist2str(self.df) )

    def _repr_teststat_short(self):
        return '%.3f' %self.z


    @staticmethod
    def _from_h5group(group):
        from .. stats._glm.design.designs import _Design
        from .. stats._glm.models import GeneralLinearModel
        from .. stats._glm.teststats import _TestStatistic
        from . spm import SPM0D
        if 'normality_residuals' in group.attrs.keys():
            return SPM0D._normality_from_h5group( group )
        design   = _Design.from_h5group( group['design'] )
        model    = GeneralLinearModel.from_h5group( group['model'] ) if ('model' in group.keys()) else None
        fit      = _fit_from_h5group( group['fit'], design )
        teststat = _TestStatistic.from_h5group( group['teststat'] )
        spm      = SPM0D(design, model, fit, teststat, roi=None)
        spm._read_names_h5group( group )
        if '_args' in group.keys():
            from .. stats._args import InputArguments
            spm._set_args(   InputArguments.from_h5group( group['_args'] )   )
        return spm

    def plot_design(self, **kwdargs):
        '''
        Plot the design matrix of this statistic (see
        :func:`spm1d.plot.plot_spm_design`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_spm_design`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_spm_design`

        :Example:

            >>> import spm1d
            >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, seed=0 )
            >>> spm  = spm1d.stats.anova1( y, A )
            >>> h = spm.plot_design()
        '''
        from .. plot import plot_spm_design
        return plot_spm_design(self, **kwdargs)

    def write_to_h5group(self, group, with_args=False):
        '''
        Write to an open HDF5 group.

        :Parameters:

        - *group* --- open ``h5py`` group
        - *with_args* --- write input arguments if True (default False)

        :Returns:

        - None (read with ``SPM0D._from_h5group``)

        :Example:

            >>> import h5py
            >>> import spm1d
            >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, seed=0 )
            >>> spm  = spm1d.stats.anova1( y, A )
            >>> with h5py.File( 'anova1.h5', 'w' ) as f:
            ...     spm.write_to_h5group( f.create_group( 'spm' ) )
        '''
        group.attrs['dim']          = 0
        group.attrs['isinference']  = False
        self._write_names_h5group( group )
        if with_args:
            self._args.write_to_h5group( group.create_group('_args') )
        if self._write_normality_h5group( group ):
            return
        self.design.write_to_h5group(  group.create_group('design')  )
        if self._model is not None:                 # None for multivariate results
            self._model.write_to_h5group(  group.create_group('model')  )
        self.fit.write_to_h5group(  group.create_group('fit')  )
        self._teststat.write_to_h5group(  group.create_group('teststat')  )


class _SPM1DBase(_SPM):
    '''
    Base class of SPM1D and SPMi1D.
    '''
    
    dim                     = 1

    _smoothness_source      = None   # set by _estimate_smoothness

    _isnormality            = False  # set by stats._diag.normality.residuals

    def __repr__(self):
        from .. util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_header( self._class_str )
        dp.add( 'fn_name' )
        if hasattr( self, 'formula' ):
            dp.add( 'formula' )
        dp.add( 'STAT' )
        if (self._testname == 'glm') or (getattr( self, '_name', None ) is not None):
            dp.add( 'name' )
        if self.isanova:
            dp.add( 'name' )
            dp.add( 'ss' , dp.fmt['array2shortstr'] )
            dp.add( 'sse' , dp.fmt['array2shortstr'] )
            dp.add( 'ms' , dp.fmt['array2shortstr'] )
            dp.add( 'mse' , dp.fmt['array2shortstr'] )
        dp.add( 'z', fmt=dp.fmt['array2shortstr'] )
        if self.isregress:
            dp.add('r', fmt=dp.fmt['array2shortstr'] )
        if self.df != self._df0:
            dp.add( 'df0', fmt=dp.fmt['dflist2str'], attr='_df0' )
        dp.add( 'df', fmt=dp.fmt['dflist2str'] )
        dp.add_header( 'Smoothness (known):' if (getattr(self._sm, 'method', None) == 'known') else 'Smoothness estimates:' )
        if self._smoothness_source == 'error stratum':
            dp.add( '_smoothness_source' )
        dp.add( 'fwhm', fmt='%.3f' )
        dp.add( 'lkc', fmt='%.3f' )
        dp.add( 'resels', fmt=dp.fmt['resels2str'] )
        return dp.asstr()


    def _estimate_smoothness(self):
        # whole-field estimate: roi is applied at the inference stage only
        if self.fit is None:
            pass
        else:
            #  Saturated repeated-measures designs have no full-model residual.
            #  Their smoothness comes from the stratum the effect is tested
            #  against.
            from .. geom._smoothness import SmoothnessEstimates
            e           = self.design.smoothness_residuals( self.fit.y, self.contrast )
            if e is None:
                e, src  = self.residuals, 'model residual'
            else:
                src     = 'error stratum'
            self._smoothness_source = src
            self._sm     = SmoothnessEstimates( e, method=self._fwhm_method, roi=None )

    # private repr methods follow
    def _repr_corrcoeff(self):
        return '(%d,) correlation coefficient field' %self.Q

    def _repr_summ(self, n=5):  # used by F lists
        from .. util._str import dflist2str
        return ('{:<%d} z = {:<18} df = {}\n' % n).format(self._name_s,  self._repr_teststat_short(), dflist2str(self.df))

    def _repr_teststat(self):
        return '(%d,) test stat field' %self.Q

    def _repr_teststat_short(self):
        return '(%d,) array' %self.Q

    def _resolve_roi(self, roi):
        """
        Resolve the search region. Returns a boolean (Q,) array or None.
        """
        if roi is None:
            roi = self.roi
            if roi is None:
                return None
        elif self.roi is not None:
            msg = ('You have submitted "roi" twice. In spm1d 0.4 "roi" was specified at the test level '
                   '(e.g. spm1d.stats.ttest(y, roi=a) ), but in spm1d 0.5 and future versions it must be '
                   'specified at the inference level (e.g. spm1d.stats.ttest(y).inference(0.05, roi=a) ). '
                   'Test-level roi is deprecated so please update your code to use only the inference-level '
                   'roi. Doubly specifying roi ( e.g. spm1d.stats.ttest(y, roi=a).inference(0.05, roi=b) ) '
                   'causes the test-level roi to be ignored. Only the inference level roi is used.')
            from .. _settings import _user_stacklevel
            warnings.warn( msg, SPM1DUserWarning, stacklevel=_user_stacklevel() )
        from .. exceptions import SPM1DError, SPM1DTypeError
        try:
            r = np.asarray( roi )
        except Exception:
            raise SPM1DTypeError( f'"roi" must be a boolean array of shape ({self.Q},); the given value is of type {type(roi).__name__}.' )
        if r.dtype != bool:
            #  Integers and floats equal to 0 or 1 are accepted as booleans.
            if (r.dtype.kind not in 'iuf') or not np.isin( r, (0, 1) ).all():
                raise SPM1DTypeError( f'"roi" must be a boolean array of shape ({self.Q},) (True inside the search region); the given array has dtype {r.dtype} and its values are not all True/False or 0/1.' )
            r = r.astype( bool )
        roi = r
        if roi.shape != (self.Q,):
            raise SPM1DError( f'"roi" must be a boolean array of shape ({self.Q},); the given array has shape {roi.shape}.' )
        if not roi.any():
            raise SPM1DError( '"roi" excludes every node. At least one node must be inside the search region.' )
        if roi.all():
            return None
        return roi

    def _roi_view(self, roi):
        """
        Test statistic and smoothness restricted to ``roi``.
        """
        if roi is None:
            return self.z, self._sm
        z = np.ma.masked_array( self.z, np.logical_not(roi) )
        return z, self._sm.as_roi( roi )


    @staticmethod
    def _from_h5group(group):
        from .. stats._glm.design.designs import _Design
        from .. stats._glm.models import GeneralLinearModel
        from .. stats._glm.teststats import _TestStatistic
        from . spm import SPM1D
        if 'normality_residuals' in group.attrs.keys():
            spm = SPM1D._normality_from_h5group( group )
            if 'roi' in group.attrs:
                spm.roi = group.attrs['roi']
            return spm
        design   = _Design.from_h5group( group['design'] )
        model    = GeneralLinearModel.from_h5group( group['model'] ) if ('model' in group.keys()) else None
        fit      = _fit_from_h5group( group['fit'], design )
        teststat = _TestStatistic.from_h5group( group['teststat'] )
        kw       = {}
        if 'fwhm_method' in group.attrs:
            kw['_fwhm_method'] = str( group.attrs['fwhm_method'] )
        spm      = SPM1D(design, model, fit, teststat, **kw)
        if 'roi' in group.attrs:
            spm.roi = group.attrs['roi']      # stored for inference() to consume (see __init__)
        spm._read_names_h5group( group )
        if '_args' in group.keys():
            from .. stats._args import InputArguments
            spm._set_args(   InputArguments.from_h5group( group['_args'] )   )
        return spm

    # smoothness parameters follow
    @property
    def fwhm(self):
        '''
        Estimated residual smoothness as the full width at half maximum of a
        Gaussian kernel.
        '''
        return self._sm.fwhm

    @property
    def lkc(self):
        '''
        Estimated residual Lipschitz-Killing curvature (smoothness measure for
        RFT inference described in
        :doc:`../theory/smoothness`).
        '''
        return self._sm.lkc

    def plot(self, **kwdargs):
        '''
        Plot test statistic continuum (see :func:`spm1d.plot.plot_spm`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_spm`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_spm`

        :Example:

            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spm  = spm1d.stats.ttest2( y0, y1 )
            >>> line = spm.plot( color='r' )
        '''
        from .. plot import plot_spm
        return plot_spm(self, **kwdargs)

    def plot_design(self, **kwdargs):
        '''
        Plot the design matrix and contrast (see
        :func:`spm1d.plot.plot_spm_design`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_spm_design`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_spm_design`

        :Example:

            >>> import spm1d
            >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, mu=[0, 0, 2], seed=0 )
            >>> spm = spm1d.stats.anova1( y, A )
            >>> h = spm.plot_design()
        '''
        from .. plot import plot_spm_design
        return plot_spm_design(self, **kwdargs)

    def plot_effect(self, **kwdargs):
        '''
        Plot ANOVA effect data and clusters (see
        :func:`spm1d.plot.plot_effect`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_effect`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_effect`

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> h = spm[0].plot_effect()
        '''
        from .. plot import plot_effect
        return plot_effect(self, **kwdargs)

    @property
    def Q(self):
        '''Number of domain nodes (length of ``z``).'''
        return self.z.size

    @property
    def _Qmasked(self):
        return self.z.size if (self.roi is None) else self.z.count()

    @property
    def resels(self):
        '''
        Resolution element counts ``(resels0, resels1)``.
        '''
        return self._sm.resels

    def _set_smoothness_estimates(self, sm):
        self._sm = sm

    def _toarray(self):
        return self.z.copy()

    def write_to_h5group(self, group, with_args=False):
        '''
        Write to an open HDF5 group.

        :Parameters:

        - *group* --- open ``h5py`` group
        - *with_args* --- write input arguments if True (default False)

        :Returns:

        - None (read with ``SPM1D._from_h5group``)

        :Example:

            >>> import h5py
            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.ttest2( y0, y1 )
            >>> with h5py.File( 'ttest2.h5', 'w' ) as f:
            ...     spm.write_to_h5group( f.create_group( 'spm' ) )
        '''
        group.attrs['dim']          = 1
        group.attrs['isinference']  = False
        self._write_names_h5group( group )
        if with_args:
            self._args.write_to_h5group( group.create_group('_args') )
        group.attrs['fwhm_method']  = self._fwhm_method   # smoothness is re-estimated on reading
        if (self.roi is not None):
            group.attrs['roi']  = self.roi
        if self._write_normality_h5group( group ):
            return
        self.design.write_to_h5group(  group.create_group('design')  )
        if self._model is not None:                 # None for multivariate results
            self._model.write_to_h5group(  group.create_group('model')  )
        self.fit.write_to_h5group(  group.create_group('fit')  )
        self._teststat.write_to_h5group(  group.create_group('teststat')  )


#  Hint given when an inference result is asked for inference().
INFERRED_HINT = ( None, "If you wish to conduct inference with different options inference must restart from the test statistic object like this:\n\n    t   = spm1d.stats.ttest(y)\n    ti0 = t.inference(0.05, method='rft')\n    ti1 = t.inference(0.05, method='perm', nperm=10000)" )


class _SPMi(_SPM):
    '''Base class of inference SPM classes.'''

    #: Always True.
    isinference = True

    _attr_hints = { 'inference': INFERRED_HINT }

    def __repr__(self):
        s0      = super().__repr__()
        s1      = self._iresults.__repr__()
        return s0 + s1


    @property
    def _dirn_str(self):
        s     = '0 (two-tailed)' if self.dirn==0 else f'{self.dirn} (one-tailed)'
        return s

    def _reexec(self):
        from .. import stats
        fn   = getattr( stats, self.fn_name )
        spm  = fn( *self._args.args, **self._args.kwargs )
        if '_nprandstate' in self._extras.keys():
            import numpy as np
            state0 = np.random.get_state()
            np.random.set_state( self._extras['_nprandstate'] )
            spmi = spm.inference( *self._iargs.args, **self._iargs.kwargs )
            np.random.set_state( state0 )
        else:
            spmi = spm.inference( *self._iargs.args, **self._iargs.kwargs )
        return spmi

    def _repr_summ(self):  # abstract method implemented by every subclass
        pass


    # properties of inference results follow
    @property
    def alpha(self):
        '''Type I error rate.'''
        return self._iresults.alpha

    @property
    def df_adjusted(self):
        '''
        Inference degrees of freedom (adjusted for non-sphericity or unequal
        variance).
        '''
        return self._iresults.df

    @property
    def dirn(self):
        '''
        Tested direction: 0 (two-tailed), 1 (positive) or -1 (negative).
        '''
        return self._iresults.dirn

    @property
    def _extras(self):
        return self._iresults.extras

    @property
    def Z(self):
        '''
        (**Permutation inference only**) Test statistic permutation
        distribution as a ``(nperm,)`` array.
        '''
        return self._iresults.extras.get( 'Z' )

    @property
    def Z2(self):
        '''
        (**1D permutation inference only**) Cluster metric permutation
        distribution as a ``(nperm,)`` array.
        '''
        return self._iresults.extras.get( 'Z2' )

    def delete_perms(self):
        '''
        Remove permutation distributions ``Z`` and ``Z2``.

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
            >>> spmi = spm1d.stats.ttest2( y0, y1 ).inference( 0.05, method='perm', nperm=200 )
            >>> spmi.delete_perms()
            >>> print( spmi.Z )
            None
        '''
        self._iresults.delete_perms()

    @property
    def h0reject(self):
        '''
        True if the test statistic exceeds ``zc``.
        '''
        return self._iresults.h0reject

    def _isequal(self, other, verbose=False):
        from .. util._eq import _equal
        if not super()._isequal(other, verbose=verbose):
            return False
        if self._iresults != other._iresults:
            return False
        if not _equal(self.df_adjusted, other.df_adjusted, approx=True):
            return False
        return True

    @property
    def isparametric(self):
        '''
        True for parametric inference.
        '''
        return self._iresults.isparametric

    @property
    def method(self):
        '''
        Inference method: ``"rft"``, ``"perm"``, ``"bonf"``, ``"uncorr"`` or
        ``"fdr"`` (1D) and ``"param"`` or ``"perm"`` (0D).
        '''
        return self._iresults.method

    @property
    def p(self):
        '''
        (**0D results only**) p value. Deprecated name of ``p_cluster`` for 1D
        results.
        '''
        return self._iresults.p

    @property
    def _two_tailed(self):
        return self.dirn == 0

    def print_zc_comparison(self, *others, labels=None):
        '''
        Print critical heights ``zc`` of this and other inference results.

        :Parameters:

        - *others* --- inference results or lists of inference results
        - *labels* --- row labels (default None)

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, mu=[0, 0, 2], seed=0 )
            >>> Fi = spm1d.stats.anova1( y, A ).inference( 0.05 )
            >>> ti = spm1d.stats.ttest2( y[A==2], y[A==0] ).inference( 0.05 )
            >>> Fi.print_zc_comparison( ti, labels=['ANOVA', 'ttest2: A2 - A0'] )
            analysis         STAT  df               FWHM     resels  zc
            ---------------  ----  ---------------  -------  ------  ------
            ANOVA            F     (1.971, 20.395)  20.7814  4.8120  7.4168
            ttest2: A2 - A0  T     (1, 13.444)      19.9770  5.0058  3.5029
            ...
        '''
        from . util import _print_zc_comparison
        _print_zc_comparison( (self,) + others, labels )

    @property
    def zc(self):
        '''
        Critical test statistic value (negative for ``dirn=-1``).
        '''
        return self._iresults.zc

    @property
    def zstar(self):   # legacy name ("zc" was "zstar" before spm1d 0.5)
        '''Deprecated name of ``zc``.'''
        from .. _settings import _user_stacklevel
        msg = 'Use of "zstar" is deprecated. Use "zc" to avoid this warning.'
        warnings.warn( msg , SPM1DDeprecationWarning , stacklevel=_user_stacklevel() )
        return self.zc

    #  ---- post hoc --- The refusals come in a fixed order: permanent
    #  properties of the call, then the data-dependent gate, then the factor
    #  questions.

    _POSTHOC_METHODS      = ('rft', 'param')      # post hoc tests follow these omnibus inferences only
    _POSTHOC_INHERITED    = ('roi', 'circular', 'withBonf')
    _POSTHOC_CORRECTIONS  = ('bonf', 'scheffe')

    def _posthoc_check_result(self, where='item'):
        '''
        Raise if post hoc tests are not available for this result.
        '''
        from .. exceptions import SPM1DPostHocError
        fn = str( getattr( self, 'fn_name', '' ) )
        if fn in ('glm', 'formula'):
            raise SPM1DPostHocError(
                'posthoc() is not available for results of spm1d.stats.%s. Post hoc '
                'comparisons are available for the named procedures (anova1, anova2, '
                '..., manova1, ...) only.' % fn )
        m = str( getattr( self, 'method', '' ) )
        if m not in self._POSTHOC_METHODS:
            raise SPM1DPostHocError(
                'posthoc() follows inference with method="rft" (1D) or method="param" (0D) '
                'only. This result was inferred with method="%s". Run inference(alpha) '
                'without that method and call posthoc() on what it returns.' % m )
        if getattr( self._teststat, 'terminal', False ):
            raise SPM1DPostHocError(
                'posthoc() is not available on this comparison ("%s"):  '
                'no further post hoc comparisons exist.' % self.name )
        if ( where == 'item' ) and ( getattr( self._teststat, 'pair', None ) is None ) and ( len( self._posthoc_experimental_factors() ) > 1 ):
            names = [f.name for f in self._posthoc_experimental_factors()]
            raise SPM1DPostHocError(
                'posthoc() on one effect of the "%s" design is not available. Post hoc '
                'comparisons for a multi-factor design are made at the list level. Call posthoc() on '
                'the inferred list with the factor to compare:  FFi.posthoc("%s"), where the factor is one of %s.'
                % (self._testname, names[0], ', '.join(names)) )

    def _posthoc_experimental_factors(self):
        '''
        Experimental factors (excluding the subject factor).
        '''
        factors = list( getattr( self.design, 'factors', None ) or [] )
        return [ f for f in factors if getattr( f, 'name', '' ) != 'SUBJ' ]

    @classmethod
    def _posthoc_parse_call(cls, args, kwargs, multivariate, where):
        '''
        Parse posthoc arguments. Returns (factor, correction).
        '''
        from .. exceptions import SPM1DError, SPM1DKeywordError
        kw     = dict( kwargs )
        factor = kw.pop( 'factor', None )
        if where == 'list':
            if len( args ) > 1:
                raise SPM1DError(
                    'posthoc() takes one positional argument, the factor to compare:  '
                    'FFi.posthoc("A")  (plus correction= for univariate results).' )
            if args:
                if factor is not None:
                    raise SPM1DError( 'The factor was given to posthoc() twice, positionally and as factor=.' )
                factor = args[0]
        elif args and multivariate:
            raise SPM1DError( 'posthoc() takes no positional arguments on a multivariate result.' )
        elif len( args ) > 1:
            raise SPM1DError( 'posthoc() requires one argument:  Fi.posthoc("bonf") or Fi.posthoc("scheffe").' )
        correction = None
        if args and (where == 'item'):
            if 'correction' in kw:
                raise SPM1DError( '"%s" must be specified as either posthoc("%s") or posthoc(correction="%s").' % ((args[0],) * 3) )
            correction = args[0]
        if 'correction' in kw:
            correction = kw.pop( 'correction' )
            if multivariate:
                raise SPM1DKeywordError(
                    'posthoc() on a multivariate result takes no "correction".' )
            if correction is None:
                raise SPM1DError(
                    'Unknown correction None. Use "bonf" (the default) or "scheffe".' )
        if kw:
            k = sorted( kw )[0]
            if k in ('alpha',) + cls._POSTHOC_INHERITED:
                raise SPM1DKeywordError(
                    'posthoc() takes no "%s". The comparisons inherit alpha and every '
                    'inference setting (%s) of the omnibus inference result.'
                    % ( k, ', '.join( cls._POSTHOC_INHERITED ) ) )
            if k == 'method':
                raise SPM1DKeywordError(
                    'posthoc() takes no "method". The comparisons use the omnibus '
                    'inference method (rft for 1D results, param for 0D results).' )
            accepted = ( 'factor' if where == 'list' else '' )
            if not multivariate:
                accepted += ( ', ' if accepted else '' ) + 'correction'
            raise SPM1DKeywordError(
                'Unknown keyword argument "%s" for posthoc().%s'
                % ( k, ( '  posthoc() accepts:  %s.' % accepted ) if accepted else '  posthoc() takes no keyword arguments here.' ) )
        if (not multivariate) and (correction is not None) and (correction not in cls._POSTHOC_CORRECTIONS):
            raise SPM1DError(
                'Unknown correction %r. Use "bonf" (the default) or "scheffe".' % (correction,) )
        return factor, correction

    def _posthoc_check_two_levels(self, f):
        '''
        Raise if a one-way design's factor has only two levels because the
        single comparison would repeat the omnibus test.
        '''
        from .. exceptions import SPM1DPostHocError
        tn = self._testname
        if ( tn not in ('anova1', 'anova1rm', 'manova1', 'ancova', 'mancova') ) or ( len( f.u ) != 2 ):
            return
        if tn == 'mancova':
            raise SPM1DPostHocError(
                'posthoc() is not available for a two-level mancova. With two levels the '
                'single comparison would repeat the mancova result itself.' )
        if tn == 'ancova':
            a, b  = f.u
            A     = f.name
            ncov  = int( getattr( self.design, 'ncov', 1 ) )
            cov   = ['x'] if (ncov == 1) else [ 'x[:, %d]' % k for k in range( ncov ) ]
            xs    = ', '.join( cov )
            zeros = ', '.join( ['0'] * len( cov ) )
            raise SPM1DPostHocError(
                'posthoc() is not available for a two-level ancova. '
                'The signed, covariate-adjusted comparison is '
                'the glm route, with the design matrix and contrast written in terms of %s and %s:\n'
                '    X = np.array( [%s==%s, %s==%s, %s], dtype=float ).T\n'
                '    c = np.array( [1, -1, %s] )\n'
                '    spm1d.stats.glm( y, X, c )'
                % ( A, xs, A, a, A, b, xs, zeros ) )
        equiv = { 'anova1': 'ttest2', 'anova1rm': 'ttest_paired', 'manova1': 'hotellings2' }[ tn ]
        raise SPM1DPostHocError(
            'posthoc() is not available for a two-level %s. '
            'Use spm1d.stats.%s for the signed comparison.' % ( tn, equiv ) )

    def _posthoc_check_permitted(self):
        '''
        Raise unless the omnibus null hypothesis was rejected.
        '''
        if not bool( getattr( self, 'h0reject', False ) ):
            from .. exceptions import SPM1DPostHocError
            raise SPM1DPostHocError( 'The main test failed to reach significance. Post hoc tests are therefore disabled.' )

    def _posthoc_resolve_factor(self, factor, where):
        '''
        Factor whose levels are compared.
        '''
        from .. exceptions import SPM1DPostHocError
        design  = self.design
        factors = list( getattr( design, 'factors', None ) or [] )
        names   = [ f.name for f in factors ]
        choices = self._posthoc_experimental_factors()
        if where == 'item':
            if factor is not None:
                raise SPM1DPostHocError(
                    '"factor" is not selectable in this design because there is only one '
                    'factor (%s). Call posthoc() without it.' % choices[0].name )
            return choices[0]
        if factor is None:
            raise SPM1DPostHocError(
                'posthoc() needs a factor to compare. Choose one of %s. FFi.posthoc("%s") is one example.'
                % ( ', '.join( f.name for f in choices ), choices[0].name ) )
        if factor == 'SUBJ' or ( factor in names and factor not in [f.name for f in choices] ):
            raise SPM1DPostHocError(
                'posthoc() is not defined for the subject factor "%s". '
                'Compare one of these factors instead: %s.'
                % ( factor, ', '.join( f.name for f in choices ) ) )
        if factor not in names:
            raise SPM1DPostHocError(
                'Unknown factor %r. The "%s" design has: %s.'
                % ( factor, design._testname, ', '.join( f.name for f in choices ) ) )
        f = factors[ names.index( factor ) ]
        #  A nested factor's levels exist only inside one parent level, so a
        #  comparison across parents has no meaning.
        if hasattr( f, 'NEST' ) or hasattr( f, 'NEST0' ):
            raise SPM1DPostHocError(
                'posthoc() is not defined for the nested factor "%s" of the "%s" design. '
                'Compare the nesting factor instead, or analyze each level of the nesting factor separately.'
                % ( f.name, design._testname ) )
        return f

    def _posthoc_inherited(self):
        '''
        Omnibus inference settings inherited by post hoc comparisons.
        '''
        kw = getattr( getattr( self, '_iargs', None ), 'kwargs', None ) or {}
        return { k: kw[k]  for k in self._POSTHOC_INHERITED  if k in kw }

    def posthoc(self, *args, **kwargs):
        '''
        Pairwise comparisons of factor levels inferred at this result's alpha.

        For multi-factor designs use ``SPMiList.posthoc``.

        Labels such as "A0 - A1" denote first minus second.

        Comparisons inherit the omnibus inference settings.

        :Parameters:

        - *correction* --- (**Univariate results only**) ``'bonf'`` (default)
          or ``'scheffe'``

        :Returns:

        - **SPMPostHocList** (or **SPMPostHocListMV**) of inferred comparisons

        :Example:

            >>> import spm1d
            >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, mu=[0, 0, 2], seed=0 )
            >>> Fi  = spm1d.stats.anova1( y, A, ).inference( 0.05 )
            >>> phi = Fi.posthoc()
            >>> print( len( phi ), phi[0].name )
            3 A0 - A1

        :Note:

        - ``SPM1DPostHocError`` is raised for glm and formula results, for
          methods "uncorr", "bonf", "fdr" and "perm", for post hoc comparisons,
          for one-way designs with two levels and when the omnibus null
          hypothesis is not rejected.
        '''
        self._posthoc_check_result()
        mv   = bool( getattr( self.design, 'ismultivariate', False ) )
        factor, correction = self._posthoc_parse_call( args, kwargs, mv, 'item' )
        if mv:
            return self._posthoc_mv( factor )
        correction = 'bonf' if (correction is None) else correction
        factors    = self._posthoc_experimental_factors()
        if not factors:
            from .. exceptions import SPM1DPostHocError
            raise SPM1DPostHocError(
                'posthoc() needs a design with factors. The "%s" design has none.'
                % self._testname )
        self._posthoc_check_two_levels( factors[0] )
        self._posthoc_check_permitted()
        f = self._posthoc_resolve_factor( factor, 'item' )
        return self._posthoc_run( f, correction )

    def _posthoc_run(self, f, correction):
        '''
        Pairwise comparisons of factor ``f`` as an inferred SPMPostHocList.
        '''
        import itertools
        from . lists import SPMPostHocList
        design = self.design
        u      = list( f.u )
        unames = list( getattr(f, 'unames', None) or [str(v) for v in u] )
        pairs  = list( itertools.combinations( range(len(u)), 2 ) )

        #  Same error term as the factor's omnibus effect. None means the
        #  residual.
        eterm = self._posthoc_error_term( f )

        #  c'b is the difference of the two level means under any coding.
        X      = np.asarray( design.X, dtype=float )
        A      = np.asarray( f.A )
        aa     = []
        for v in u:
            m  = ( A == v ).astype( float )
            aa.append( m / m.sum() )
        CC, labels = [], []
        for i, j in pairs:
            CC.append( _adjusted_contrast( design, X.T @ ( aa[i] - aa[j] ) ) )
            labels.append( '%s - %s' % (unames[i], unames[j]) )
        if eterm is None:
            ts = self.fit.calculate_teststats( CC )
        else:
            ts = [ self.fit.calculate_t_stat_fterm( c, eterm ) for c in CC ]
        spms = self._assemble_posthoc( ts, labels, terminal=True )
        ph   = SPMPostHocList( spms, labels, factor=f.name, alpha_omnibus=float( self.alpha ),
                               omnibus=self._posthoc_omnibus( f ) )
        return ph._infer( float( self.alpha ), correction=correction, inherited=self._posthoc_inherited() )

    def _assemble_posthoc(self, teststats, labels=None, terminal=False):
        '''
        One SPM per pairwise comparison.
        '''
        from . spm import SPM0D, SPM1D
        if self.dim == 0:
            spms = [ SPM0D( self.design, self._model, self.fit, s ) for s in teststats ]
        else:
            spms = [ SPM1D( self.design, self._model, self.fit, s, None,
                            _fwhm_method=getattr( self, '_fwhm_method', 'taylor2007' ) )
                     for s in teststats ]
        for k, spm in enumerate( spms ):
            if labels is not None:
                spm._name = str( labels[k] )
            if terminal:
                spm._teststat.terminal = True
        return spms

    def _posthoc_error_term(self, f):
        """
        Error term of the main effect of factor ``f``. None when that effect is
        tested against the residual.
        """
        from .. exceptions import SPM1DPostHocError
        design = self.design
        eterms = getattr(design, 'get_error_terms', lambda: None)()
        if not eterms or all( e is None for e in eterms ):
            return None
        names  = [getattr(c, 'name', None) for c in design.contrasts]
        target = 'Main %s' % f.name
        if target not in names:
            raise SPM1DPostHocError(
                'posthoc() cannot find the main effect of factor "%s" among '
                'the "%s" design\'s effects (%s).'
                % (f.name, design._testname, ', '.join(map(str, names))) )
        return eterms[ names.index(target) ]

    def _posthoc_omnibus(self, f):
        """
        Omnibus F result for factor ``f``. Scheffe post hoc thresholds are
        derived from it.
        """
        return self if (self.STAT == 'F') else None

    #  ------------------------------------------------ multivariate post hoc ---

    def _posthoc_mv(self, factor=None):
        """
        Post hoc tests for a multivariate result.

        - Hotelling's T2 and CCA results give one univariate t test per vector
          component.
        - MANOVA and MANCOVA factor effects give one Hotelling's T2 test per
          pair of levels.

        Returns an inferred SPMPostHocListMV.
        """
        from .. exceptions import SPM1DPostHocError
        from . lists import SPMPostHocListMV
        design = self.design
        tn     = design._testname
        y      = np.asarray( self.fit.y, dtype=float )
        inh    = self._posthoc_inherited()
        if tn in ('hotellings', 'hotellings_paired', 'hotellings2', 'cca'):
            self._posthoc_check_permitted()
            if factor is not None:
                raise SPM1DPostHocError(
                    '"factor" is not selectable for a "%s" result. There is no factor to compare.' % tn )
            spms   = self._posthoc_mv_components( y )
            labels = [ 'component %d' % (i + 1) for i in range(len(spms)) ]
            self._posthoc_mv_name( spms, labels, terminal=True )
            return SPMPostHocListMV( spms, labels, factor='component', omnibus=self )._infer( inherited=inh )
        if getattr( self._teststat, 'pair', None ) is not None:
            #  A pairwise T2 from the list: its post hoc tests are its
            #  components.
            self._posthoc_check_permitted()
            if factor is not None:
                raise SPM1DPostHocError(
                    '"factor" is not selectable on a pairwise comparison ("%s").' % self.name )
            spms   = self._posthoc_mv_pair_components( y )
            labels = [ 'component %d' % (i + 1) for i in range(len(spms)) ]
            self._posthoc_mv_name( spms, labels, terminal=True )
            return SPMPostHocListMV( spms, labels, factor='component', omnibus=self )._infer( inherited=inh )
        factors = self._posthoc_experimental_factors()
        self._posthoc_check_two_levels( factors[0] )
        self._posthoc_check_permitted()
        f = self._posthoc_resolve_factor( factor, 'item' )
        return self._posthoc_mv_run( f )

    def _posthoc_mv_run(self, f):
        '''
        Pairwise Hotelling's T2 tests of factor ``f`` on this fit as an
        inferred SPMPostHocListMV.
        '''
        from . lists import SPMPostHocListMV
        y            = np.asarray( self.fit.y, dtype=float )
        spms, labels = self._posthoc_mv_pairs( y, f )
        self._posthoc_mv_name( spms, labels, terminal=False )
        omni = self._posthoc_omnibus_mv( f )
        return SPMPostHocListMV( spms, labels, factor=f.name, omnibus=omni )._infer( inherited=self._posthoc_inherited() )

    @staticmethod
    def _posthoc_mv_name(spms, labels, terminal):
        for spm, lab in zip( spms, labels ):
            spm._name = str( lab )
            if terminal:
                spm._teststat.terminal = True

    def _posthoc_mv_components(self, y):
        """
        One univariate t test per vector component.
        """
        from .. stats._glm.design.designs import TTEST, TTEST2, REGRESS
        from .. stats._glm.ui import _glm_via_design
        design = self.design
        tn     = design._testname
        if tn in ('hotellings', 'hotellings_paired'):
            make = lambda: TTEST( design.J )
        elif tn == 'hotellings2':
            n0   = int( round( float( np.sum( design.X[:, 0] ) ) ) )
            make = lambda: TTEST2( n0, design.J - n0 )
        else:
            make = lambda: REGRESS( np.asarray( design.x, dtype=float ) )
        #  Component tests are univariate, so their smoothness uses the
        #  univariate estimator.
        return [ _glm_via_design( y[..., i], make(), cov_model='iid', _fwhm_method='taylor2007' )
                 for i in range( y.shape[-1] ) ]

    def _posthoc_mv_pair_components(self, y):
        """
        Component t tests for one pairwise Hotelling's T2 test.
        """
        from .. stats._glm.models import GeneralLinearModel
        from . spm import SPM0D, SPM1D
        fname, i, j = self._teststat.pair
        f      = [ff for ff in self.design.factors if ff.name == fname][0]
        u, names, aa = self._level_indicators( f )
        design = self._univariate_design()
        X      = np.asarray( design.X, dtype=float )
        cc     = _adjusted_contrast( design, X.T @ ( aa[i] - aa[j] ) )
        out    = []
        for k in range( y.shape[-1] ):
            yk     = design.validate( y[..., k] )
            model  = GeneralLinearModel( design.X, design.df0, None )
            fit    = model.fit( yk )
            ts     = fit.calculate_teststats( [cc] )
            if fit.dvdim == 0:
                out.append( SPM0D( design, model, fit, ts[0] ) )
            else:
                out.append( SPM1D( design, model, fit, ts[0], None, _fwhm_method='taylor2007' ) )
        return out

    def _posthoc_mv_pairs(self, y, f):
        """
        One Hotelling's T2 test per pair of levels of factor ``f``.
        """
        import itertools
        from .. stats._mv._mvfit import run_glm
        u, names, aa = self._level_indicators( f )
        X      = np.asarray( self.design.X, dtype=float )
        spms, labels = [], []
        for i, j in itertools.combinations( range(len(u)), 2 ):
            c    = _adjusted_contrast( self.design, X.T @ ( aa[i] - aa[j] ) )   # difference of the two levels' marginal means with covariates held fixed
            spm  = run_glm( self.design, y, c, stat='T2',
                            _fwhm_method=getattr( self, '_fwhm_method', 'taylor2008' ) )
            spm._teststat.pair = ( f.name, int(i), int(j) )            # kept for posthoc() on the pair
            spms.append( spm )
            labels.append( '%s - %s' % (names[i], names[j]) )
        return spms, labels

    def _posthoc_omnibus_mv(self, f):
        """
        Omnibus Wilks' lambda result for factor ``f``.
        """
        return self


class _SPMListBase(AttrHints, list):
    '''
    Base class of SPMList and SPMiList.
    '''

    #: List type as printed: ``"SPM list"`` or ``"SPM inference list"``.
    name          = 'SPM list'

    #  posthoc() is defined on the inferred list only.
    _attr_hints   = { 'posthoc': ( 'inference', 'posthoc() is defined on the inferred list. Call inference(alpha) first, then posthoc(factor) on what it returns.' ) }

    #: True for parametric inference (``rft`` or ``param``).
    isparametric  = True

    _effect_labels = None       # explicit override set by set_effect_labels

    def __getitem__(self, i):
        from .. exceptions import SPM1DError, SPM1DKeyError
        if isinstance(i, slice):
            raise SPM1DError( f'Slicing is not supported for {self.__class__.__name__}; index one item by position ({self.__class__.__name__}[0]) or by label ({self.__class__.__name__}["Main A"]).' )
        if isinstance(i, (int, np.integer)):
            return super().__getitem__(i)
        #  Both the full label ("Main A") and the short printed label ("A") are
        #  accepted.
        labels = self.effect_labels
        if labels is None:
            raise SPM1DKeyError(f'this list has no effect labels. {i!r} therefore cannot be resolved')
        if i in labels:
            return super().__getitem__( labels.index(i) )
        short = self.effect_labels_short
        if (short is not None) and (i in short):
            return super().__getitem__( short.index(i) )
        raise SPM1DKeyError(f'{i!r} is not an effect of this design. The effects are {list(labels)}' +
                       (f' (or {list(short)})' if short else ''))

    def __repr__(self):
        return self._repr_summ()


    def _check_perm_applicable(self):
        from . _base import check_perm_applicable
        check_perm_applicable( self[0] )

    @staticmethod
    def _from_dict(d):
        from .. util._serial import from_dict
        from . lists import SPMList
        return from_dict( SPMList._from_h5group, d )

    def _repr_get_header(self):
        s        = '%s\n'  %self.name
        s       += '   fn_name   :  %s\n'      %self.fn_name
        if self._isglm:
            s   += '   ncontrasts:  %d\n'      %self.ncontrasts
        else:
            s   += '   nfactors  :  %d\n'      %self.nfactors
            s   += '   neffects  :  %d\n'      %self.neffects
        return s

    def _repr_summ(self):
        from .. util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'STAT', fmt=lambda x: self._stat_str )
        dp.add( 'fn_name' )
        if hasattr( self[0], 'formula' ):
            dp.add( 'formula' )
        if self._isglm:
            #  A glm list holds contrasts rather than factor effects.
            dp.add( 'ncontrasts' )
            dp.add_header('Contrasts')
        else:
            dp.add( 'nfactors' )
            dp.add( 'neffects' )
            dp.add_header('Effects')
        s = dp.asstr()
        n = max( [len(str(f._name_s)) for f in self] + [5] )
        for f in self:
            s    += '    %s' %f._repr_summ( n=n )
        return s

    def _repr_verbose(self):
        s        = self._repr_get_header()
        s       += '\n'
        for f in self:
            s   += f.__repr__()
            s   += '\n'
        return s

    def _set_args(self, args):
        """
        Record the input arguments on the list and on every member.
        """
        self._args = args
        for spm in self:
            spm._args = args

    def _set_fn_name(self, fn_name, formula=None):
        '''Record the procedure name on every member.'''
        for f in self:
            f._set_fn_name( fn_name, formula )

    @property
    def _isglm(self):
        return len(self) > 0 and (self[0]._testname == 'glm')

    @property
    def _stat_str(self):
        '''
        Name of the test statistic as printed.
        '''
        if len(self) and getattr( self[0], 'iswilks', False ):
            return "F (Wilks' \u039b)"
        stats = [ f.STAT for f in self ]
        if len( set(stats) ) > 1:
            return ' and '.join( [st for st in ('T', 'F', 'T2', 'X2') if st in stats] )
        return self.STAT

    def _to_dict(self):
        '''
        Dictionary form of this list with the same content as
        ``write_to_h5group``.
        '''
        from .. util._serial import to_dict
        return to_dict( self, with_args=True )


    @property
    def contrasts(self):
        '''
        Design contrasts (``ContrastF`` objects) in list order.
        '''
        return self[0].design.contrasts

    @property
    def design(self):
        '''Design object shared by all effects.'''
        return self[0].design

    @property
    def dfe(self):
        '''
        Error degrees of freedom of the first effect.
        '''
        return self[0].df[1]

    @property
    def dim(self):
        '''Dependent variable dimensionality (0 or 1).'''
        return self[0].dim

    @property
    def effect_labels_short(self):
        '''
        Short labels (``A``, ``B``, ``A:B``) in list order if available,
        otherwise None.
        '''
        try:
            return tuple( [f._name_s for f in self] )
        except AttributeError:
            return None

    @property
    def effect_labels(self):
        '''
        Effect labels in list order.

        '''
        if self._effect_labels is not None:
            return self._effect_labels
        contrasts = getattr( getattr(self, 'design', None), 'contrasts', None )
        if contrasts is None:
            return None
        return tuple( [c.name for c in contrasts] )

    @property
    def fit(self):
        '''Fitted model shared by all effects.'''
        return self[0].fit

    @staticmethod
    def _from_h5group(group):
        from .. io import _load_from_h5group
        from . lists import SPMList, SPMiList
        name = str( group.attrs['class'] )
        cls  = {'SPMList': SPMList, 'SPMiList': SPMiList}[ name ]
        out  = cls( [ _load_from_h5group( group[f'spm{i}'] )  for i in range( int(group.attrs['n']) ) ] )
        labels = group.attrs['effect_labels']
        if not (isinstance(labels, str) and labels == 'None'):
            out.set_effect_labels( [str(x) for x in labels] )
        return out

    def get_df_values(self):
        '''
        Degrees of freedom of all effects.

        :Returns:

        - List of ``(df1, df2)`` tuples in list order

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B, cov_model='iid' )
            >>> print( spm.get_df_values() )
            [(1, 24), (2, 24), (2, 24)]
        '''
        return [f.df for f in self]

    def get_effect_labels(self):
        '''
        Effect labels (same as ``effect_labels``).

        :Returns:

        - Tuple of labels in list order

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> print( spm.get_effect_labels() )
            ('Main A', 'Main B', 'Interaction A:B')
        '''
        return self.effect_labels

    def get_f_values(self):
        '''
        Test statistics of all effects.

        :Returns:

        - Tuple of statistics (``z``) in list order

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> print( [z.shape for z in spm.get_f_values()] )
            [(101,), (101,), (101,)]
        '''
        return tuple( [f.z for f in self] )

    @property
    def mse(self):
        '''
        Fitted model error mean square: float (0D) or ``(Q,)`` array (1D).
        '''
        x = self.fit.mse
        if isinstance(x, np.ndarray) and x.size==1:
            x = float( x.item() )
        return x

    @property
    def neffects(self):
        '''Number of effects (list length).'''
        return len(self)

    @property
    def nfactors(self):
        '''
        Number of experimental factors (excluding the subject factor).
        '''
        design = self[0].design
        if hasattr( design, 'nfactors' ):
            return design.nfactors
        return len( getattr(design, 'factors', []) or [] )     # only formula designs carry factors

    def normality_test(self, alpha=0.05):
        '''
        Deprecated name of :meth:`test_normality`.

        :Parameters:

        - *alpha* --- Type I error rate (default 0.05)

        :Returns:

        - As :meth:`test_normality` with a ``SPM1DDeprecationWarning``
        '''
        import warnings
        from .. exceptions import SPM1DDeprecationWarning
        from .. _settings import _user_stacklevel
        warnings.warn( '"normality_test" is deprecated. Please use "test_normality".', SPM1DDeprecationWarning, stacklevel=_user_stacklevel() )
        return self.test_normality( alpha=alpha )

    def test_normality(self, alpha=0.05):
        '''
        Model residual normality test (one test for all effects).

        :Parameters:

        - *alpha* --- Type I error rate (default 0.05)

        :Returns:

        - **SPMi0D** or **SPMi1D** object of the D'Agostino-Pearson K2
          statistic

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> print( spm.test_normality().h0reject )
            False
        '''
        # All F objects share one model and therefore one set of residuals.
        return self[0].test_normality(alpha=alpha)

    def test_eqvar(self):
        '''
        Test of equal error variance across between-subject groups.

        :Returns:

        - **EqVarResults0D** or **EqVarResults1D** object

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> print( type( spm.test_eqvar() ).__name__ )
            EqVarResults1D
        '''
        return self[0].test_eqvar()

    def test_sphericity(self):
        '''
        Mauchly's sphericity test (one result per within-subject effect).

        :Returns:

        - **SphericityResultsList** keyed by effect name

        :Example:

            >>> import spm1d
            >>> y, A, B, SUBJ = spm1d.rng.anova2rm( nlevels=(2, 3), nsubj=8, Q=1, seed=0 )
            >>> spm = spm1d.stats.anova2rm( y, A, B, SUBJ )
            >>> print( type( spm.test_sphericity() ).__name__ )
            SphericityResultsList
        '''
        return self[0].test_sphericity()

    def plot(self, plot_threshold_label=True, plot_p_values=True, autoset_ylim=True):
        '''
        Plot each effect in its own panel of a new figure.

        :Parameters:

        - *plot_threshold_label* --- if True (default), label inferred effect
          threshold lines
        - *plot_p_values* --- if True (default), write cluster p values
        - *autoset_ylim* --- if True (default), set y limits to show all
          plotted elements

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spmi = spm1d.stats.anova2( y, A, B ).inference( 0.05 )
            >>> h = spmi.plot()
        '''
        from .. plot._anova import _plot_F_list
        _plot_F_list(self, plot_threshold_label, plot_p_values, autoset_ylim)

    def plot_cluster_bars(self, **kwdargs):
        '''
        One row of cluster bars per effect (see
        :func:`spm1d.plot.plot_cluster_bars`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_cluster_bars`

        :Returns:

        - Axes

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spmi = spm1d.stats.anova2( y, A, B ).inference( 0.05 )
            >>> ax   = spmi.plot_cluster_bars()
        '''
        from .. plot import plot_cluster_bars
        return plot_cluster_bars(self, **kwdargs)

    def plot_cluster_patches(self, **kwdargs):
        '''
        One color of cluster bands per effect (see
        :func:`spm1d.plot.plot_cluster_patches`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_cluster_patches`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_cluster_patches`

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spmi = spm1d.stats.anova2( y, A, B ).inference( 0.05 )
            >>> h = spmi.plot_cluster_patches()
        '''
        from .. plot import plot_cluster_patches
        return plot_cluster_patches(self, **kwdargs)

    def plot_effects(self, **kwdargs):
        '''
        One panel per effect with its clusters (see
        :func:`spm1d.plot.plot_effects`).

        :Parameters:

        - Keyword arguments of :func:`spm1d.plot.plot_effects`

        :Returns:

        - Return value of :func:`spm1d.plot.plot_effects`

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spmi = spm1d.stats.anova2( y, A, B ).inference( 0.05 )
            >>> h = spmi.plot_effects()
        '''
        from .. plot import plot_effects
        return plot_effects(self, **kwdargs)

    def print_summary(self):
        '''
        Print a summary with one line per effect.

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B, cov_model='iid' )
            >>> spm.print_summary()
            SPMList
                STAT     : F
                fn_name  : anova2
                nfactors : 2
                neffects : 3
            Effects
                A     z = (101,) array       df = (1, 24)
                B     z = (101,) array       df = (2, 24)
                A:B   z = (101,) array       df = (2, 24)
        '''
        print( self._repr_summ() )

    def _print_verbose(self):
        print( self._repr_verbose() )

    def set_effect_labels(self, labels):
        '''
        Override design effect labels.

        :Parameters:

        - *labels* --- one label per effect in list order

        :Returns:

        - None

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> spm.set_effect_labels( ['Group', 'Speed', 'Group x Speed'] )
            >>> print( spm.effect_labels )
            ('Group', 'Speed', 'Group x Speed')
        '''
        labels = tuple( [str(s) for s in labels] )
        if len(labels) != len(self):
            from .. exceptions import SPM1DError
            raise SPM1DError(f'expected {len(self)} labels, got {len(labels)}')
        self._effect_labels = labels

    @property
    def sse(self):
        '''
        Fitted model error sum of squares: float (0D) or ``(Q,)`` array (1D).
        '''
        x = self.fit.sse
        if isinstance(x, np.ndarray) and x.size==1:
            x = float( x.item() )
        return x

    @property
    def STAT(self):
        '''
        Effect statistic type (``F``).
        '''
        return self[0].STAT if len(self) else 'F'

    @property
    def fn_name(self):
        '''
        Name of the ``spm1d.stats`` function.
        '''
        return self[0].fn_name

    @property
    def formula(self):
        '''(**Lists produced by spm1d.stats.formula only**) Formula string.'''
        from .. exceptions import SPM1DAttributeError
        if len(self) and hasattr( self[0], 'formula' ):
            return self[0].formula
        raise SPM1DAttributeError( f'{type(self).__name__} object has no attribute "formula". Only the results of spm1d.stats.formula carry one.', name='formula', obj=self )

    @property
    def _testname(self):
        return self[0]._testname

    @property
    def ncontrasts(self):
        '''Number of contrasts (same as ``neffects``).'''
        return len(self)

    def write_to_h5group(self, group, with_args=False):
        '''
        Write to an open HDF5 group.

        :Parameters:

        - *group* --- open ``h5py`` group
        - *with_args* --- write input arguments if True (default False)

        :Returns:

        - None

        :Example:

            >>> import h5py
            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> with h5py.File( 'anova2.h5', 'w' ) as f:
            ...     spm.write_to_h5group( f.create_group( 'spm' ) )
        '''
        group.attrs['islist']        = True
        group.attrs['class']         = type(self).__name__
        group.attrs['n']             = len( self )
        group.attrs['effect_labels'] = 'None' if (self._effect_labels is None) else [str(x) for x in self._effect_labels]
        for i, f in enumerate( self ):
            f.write_to_h5group( group.create_group( f'spm{i}' ), with_args=(with_args and (f._args is not None)) )

    def effect_size(self, from_model=False, **kwargs):
        '''
        Standardized effect size of all effects.

        :Parameters:

        - *from_model* --- as for ``effect_size`` of a single result (default
          False)

        :Returns:

        - List of **EffectSize** objects in list order

        :Example:

            >>> import spm1d
            >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
            >>> spm = spm1d.stats.anova2( y, A, B )
            >>> ess = spm.effect_size()
            >>> print( len( ess ), ess[0].name )
            3 partial eta squared
        '''
        return [s.effect_size(from_model=from_model, **kwargs) for s in self]


