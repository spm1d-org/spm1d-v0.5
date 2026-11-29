

'''
Multivariate fit object.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


__all__ = ['MVFit', 'assemble', 'run_glm', 'run_glm_list']


class MVFit(object):
    '''
    Fit of a multivariate design.
    '''

    def __init__(self, design, y, e, result=None):
        self.design = design
        self.y      = y
        self.e      = e
        self._r     = result or {}

    def __eq__(self, other):
        return self.isequal( other )

    def __ne__(self, other):
        return not self.isequal( other )

    def __repr__(self):
        from ... util._rpr import DisplayParams
        dp = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'y', dp.fmt['array2shortstr'] )
        dp.add( 'e', dp.fmt['array2shortstr'] )
        dp.add( 'dvdim' )
        dp.add( 'I' )
        return dp.asstr()


    @property
    def B(self):
        '''
        Coefficient matrix if present, otherwise None.
        '''
        return self._r.get( 'B' )

    @property
    def df_e(self):
        '''
        Error degrees of freedom of the multivariate GLM if present, otherwise
        None.
        '''
        return self._r.get( 'df_e' )

    @property
    def discriminant(self):
        '''
        Unit-length loadings of maximal separation for one-row contrasts. None
        for multi-row contrasts.
        '''
        B, E, C = self.B, self.E, self._r.get( 'C' )
        if (B is None) or (C is None) or (np.asarray(C).shape[0] != 1):
            return None
        C   = np.asarray( C, dtype=float )
        d   = np.einsum( 'cr,...ri->...i', C, B )            # (I,) or (Q,I)
        try:
            a = np.linalg.solve( E, d[..., None] )[..., 0]
        except np.linalg.LinAlgError:
            return np.full( d.shape, np.nan )
        m   = np.sqrt( np.sum( a**2, axis=-1, keepdims=True ) )
        m[ m == 0 ] = 1.0
        return a / m

    @property
    def dvdim(self):
        '''Dimensionality of the dependent variable (0 or 1).'''
        return 0 if (self.y.ndim == 2) else 1

    @property
    def E(self):
        '''
        Error SSCP matrix if present, otherwise None.
        '''
        return self._r.get( 'E' )

    @property
    def eigenvalues(self):
        '''Eigenvalues of ``E^-1 H`` if present, otherwise None.'''
        return self._r.get( 'lam' )

    @staticmethod
    def from_h5group(group, design):
        '''
        Load a fit from an open HDF5 group.
        '''
        y, e = group.attrs['y'], group.attrs['e']
        if y.ndim == 2:
            y, e = np.asarray( y, dtype=float ), np.asarray( e, dtype=float )
        r    = {}
        for k in MVFit._RESULT_KEYS:
            if k in group.attrs.keys():
                v = group.attrs[k]
                if k in ('c', 'I', 'df_e'):
                    v = int( v )
                elif k == 'rao_df':
                    v = ( int(round(float(v[0]))), float(v[1]) )
                elif np.ndim( v ) == 0:
                    v = float( v )
                r[k] = v
        r['e'] = e
        return MVFit( design, y, e, r or None )

    @property
    def H(self):
        '''
        Hypothesis SSCP matrix if present, otherwise None.
        '''
        return self._r.get( 'H' )

    @property
    def hotelling_lawley(self):
        '''Hotelling-Lawley trace if present, otherwise None.'''
        return self._r.get( 'hotelling_lawley' )

    @property
    def I(self):
        '''Number of vector components of the dependent variable.'''
        return self.y.shape[-1]

    def isequal(self, other, verbose=False):
        '''
        True if the other fit has identical design, data and residuals.
        '''
        if type(self) != type(other):
            return False
        if self.design != other.design:
            return False
        for s in ('y', 'e'):
            if not np.allclose( getattr(self, s), getattr(other, s) ):
                return False
        for k in self._RESULT_KEYS:
            a, b = self._r.get( k ), other._r.get( k )
            if (a is None) != (b is None):
                return False
            if (a is not None) and not np.allclose( a, b ):
                return False
        return True

    @property
    def J(self):
        '''Number of observations.'''
        return self.y.shape[0]

    @property
    def pillai(self):
        '''Pillai's trace if present, otherwise None.'''
        return self._r.get( 'pillai' )

    @property
    def rao_df(self):
        '''Rao's F degrees of freedom (df1, df2).'''
        return self._r.get( 'rao_df' )

    @property
    def rao_f(self):
        '''
        Wilks' lambda as Rao's F.
        '''
        return self._r.get( 'rao_f' )

    @property
    def roy(self):
        '''Roy's largest root if present, otherwise None.'''
        return self._r.get( 'roy' )

    @property
    def wilks(self):
        '''Wilks' lambda if present, otherwise None.'''
        return self._r.get( 'wilks' )

    @property
    def wilks_x2(self):
        '''
        Wilks' lambda as Bartlett's chi-square.
        '''
        return self._r.get( 'wilks_x2' )

    def write_to_h5group(self, group):
        '''Write the fit to an open HDF5 group (see :func:`spm1d.io.save`).'''
        #  The design belongs to the SPM and is written by it. "from_h5group"
        #  takes it back as an argument.
        group.attrs['multivariate'] = True
        group.attrs['y']            = self.y
        group.attrs['e']            = self.e
        for k in self._RESULT_KEYS:
            v = self._r.get( k )
            if v is not None:
                group.attrs[k] = v

    #  Every entry is a number, a numeric array or None. e is held above and
    #  not stored twice.
    _RESULT_KEYS = ('B', 'E', 'H', 'C', 'lam', 'df_e', 'c', 'I', 'wilks', 'pillai',
                    'hotelling_lawley', 'roy', 'wilks_x2', 'rao_f', 'rao_df', 'T2')


def run_glm(design, y, C, roi=None, _fwhm_method='taylor2008', stat='auto'):
    '''
    Fit ``design`` to ``y``. Test contrast C and build the SPM. ``stat`` is
    ``'T2'``, ``'F'`` or ``'auto'``.
    '''
    from .. _glm.teststats import TestStatisticT2, TestStatisticFWilks
    from . _engine import MVGLM
    res = MVGLM( design.X ).test( y, C )
    if stat == 'auto':
        stat = 'T2' if (res['c'] == 1) else 'F'
    if stat == 'T2':
        if res['c'] != 1:
            from ... exceptions import SPM1DInternalError
            raise SPM1DInternalError( "Hotelling's T2 needs a one-row contrast" )
        z, ts_class, kw = res['T2'], TestStatisticT2, dict( c=np.asarray(C, dtype=float).ravel() )
    elif stat == 'F':
        z, ts_class, kw = res['rao_f'], TestStatisticFWilks, {}
    else:
        from ... exceptions import SPM1DInternalError
        raise SPM1DInternalError( f'unknown statistic "{stat}". Use "T2", "F" or "auto".' )
    return assemble( design, y, res['e'], z, ts_class, roi=roi, _fwhm_method=_fwhm_method,
                     result=res, **kw )


def run_glm_list(design, y, roi=None, _fwhm_method='taylor2008'):
    '''
    One SPM (Wilks' lambda as Rao's F) per multivariate design contrast.
    Returns an SPMList (one SPM for single-effect designs).
    '''
    from ... _results import SPMList
    spms = []
    for k, c in enumerate( design.contrasts ):
        spm = run_glm( design, y, c.c, roi=roi, _fwhm_method=_fwhm_method, stat='F' )
        spm._teststat.ind = k                  # index of this effect, used by posthoc()
        spms.append( spm )
    #  Mancova and a one-term formula return the object rather than a one-item
    #  list.
    if len( spms ) == 1:
        return spms[0]
    return SPMList( spms )


def assemble(design, y, e, z, ts_class, roi=None, _fwhm_method='taylor2008', result=None, **ts_kwargs):
    '''
    Build the SPM object for a multivariate result.
    '''
    from ... _results import SPM0D, SPM1D
    fit = MVFit( design, y, e, result )
    #  Hotelling's T2 has (I, df_e) whatever the design. A pairwise T2 on a
    #  MANOVA design must not take that design's Wilks degrees of freedom.
    if (result is not None) and (ts_class.__name__ == 'TestStatisticT2'):
        df = ( int(result['I']), int(result['df_e']) )
    elif result is not None:
        #  Rao's F for Wilks' lambda has (I * c, df2) degrees of freedom per
        #  effect.
        df = tuple( result['rao_df'] )
    else:
        df = design.get_df0( fit.I )
    ts  = ts_class( z, df, **ts_kwargs )
    if fit.dvdim == 0:
        return SPM0D( design, None, fit, ts )
    return SPM1D( design, None, fit, ts, roi, _fwhm_method=_fwhm_method )
