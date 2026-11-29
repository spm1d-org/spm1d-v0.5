
# Copyright (C) 2026  Todd Pataky

import numpy as np
from ... util._serial import DictSerial


def _tuple_or_none(x):
    '''
    Degrees of freedom as a tuple of ints or floats.
    '''
    if isinstance(x, str) and x == 'None':
        return None
    x = np.asarray( x )
    if x.dtype.kind in 'iu':
        return tuple( map(int, x) )
    return tuple( map(float, x) )


def clean_df(df):
    '''
    Degrees of freedom as a tuple of Python ints or floats.
    '''
    if df is None:
        return None
    if isinstance(df, list):
        return [ clean_df(d) for d in df ]
    out = []
    for v in df:
        if v is None:
            out.append( None )
            continue
        f = float( v )
        out.append( int(round(f)) if (abs(f - round(f)) < 1e-9) else f )
    return tuple( out )


class _TestStatistic(DictSerial):

    @property
    def df(self):
        return self._df
    @df.setter
    def df(self, v):
        self._df = clean_df( v )

    @property
    def df0(self):
        return self._df0
    @df0.setter
    def df0(self, v):
        self._df0 = clean_df( v )


    _attrs2test    = ['STAT', 'c', 'z', 'df']

    def __init__(self, z, df, c, df0=None):
        self.STAT  = 'T'
        self.c     = c
        self.z     = z
        self.df    = df
        self.df0   = df0   # unadjusted degrees of freedom
        self.cb    = None  # estimated contrast (c @ b), T statistics only
        self.se    = None  # its standard error (the statistic's denominator)

    def set_estimated_contrast(self, cb, se):
        f        = (lambda x: float( np.ravel(x)[0] )) if (self.dvdim == 0) else (lambda x: np.ravel( np.asarray(x, dtype=float) ))
        self.cb  = f( cb )
        self.se  = f( se )

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from ... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'STAT' )
        dp.add( 'c', dp.fmt['array2shortstr'] )
        _astr      = dp.fmt['array2shortstr'] if self.dvdim==1 else '%.5f'
        dp.add( 'z', _astr )
        if self.df0 is not None:
            dp.add( 'df0', dp.fmt['dflist2str'] )
        dp.add( 'df', dp.fmt['dflist2str'] )
        return dp.asstr()

    @property
    def dvdim(self):
        return 0 if isinstance(self.z, float) else 1

    @staticmethod
    def from_h5group(group):
        STAT         = group.attrs['STAT']
        c            = group.attrs['c']
        c            = None if (isinstance(c, str) and c == 'None') else c
        z            = group.attrs['z']
        df0          = _tuple_or_none( group.attrs['df0'] )
        df           = _tuple_or_none( group.attrs['df'] )
        if STAT == 'T':
            obj      = TestStatisticT(z, df, c, df0)
        elif STAT == 'T2':
            obj      = TestStatisticT2(z, df, c, df0)
        elif STAT == 'X2':
            obj      = TestStatisticX2(z, df)
        elif STAT == 'F':
            a        = group.attrs
            if 'wilks' in a.keys():
                obj  = TestStatisticFWilks(z, df, ind=int(a['ind']))
            else:
                obj  = TestStatisticF(z, df, a['ss'], a['sse'], a['ms'], a['mse'], c, ind=int(a['ind']), df0=df0)
        else:
            from ... exceptions import SPM1DFileError
            raise SPM1DFileError( f'unknown test statistic: {STAT}' )
        if (STAT != 'F') and ('ind' in group.attrs.keys()):
            obj.ind  = int( group.attrs['ind'] )
        if (STAT == 'T') and ('cb' in group.attrs.keys()):
            obj.cb   = group.attrs['cb']
            obj.se   = group.attrs['se']
            if obj.dvdim == 0:
                obj.cb, obj.se = float( obj.cb ), float( obj.se )
        #  Post hoc marks: the pair of levels a pairwise T2 compares and
        #  whether this is a base-level comparison.
        if 'pair_factor' in group.attrs.keys():
            obj.pair = ( str( group.attrs['pair_factor'] ), int( group.attrs['pair_i'] ), int( group.attrs['pair_j'] ) )
        if ('terminal' in group.attrs.keys()) and bool( group.attrs['terminal'] ):
            obj.terminal = True
        return obj
    
    def isequal(self, other, verbose=False):
        from ... util._eq import _equal
        if type(self) != type(other):
            return False
        for s in self._attrs2test:
            #  A masked field (an ROI) compares through its mask as well as its
            #  data.
            if not _equal( getattr(self, s), getattr(other, s), approx=True ):
                return False
        return True

    def write_to_h5group(self, group):
        group.attrs['STAT']  = self.STAT
        group.attrs['c']     = 'None' if (self.c is None) else self.c
        group.attrs['z']     = self.z
        group.attrs['df0']   = 'None' if (self.df0 is None) else self.df0
        group.attrs['df']    = 'None' if (self.df is None) else self.df
        if isinstance( self, TestStatisticFWilks ):
            group.attrs['wilks'] = True
            group.attrs['ind']   = int( self.ind )
        elif self.STAT == 'F':
            for k in ('ss', 'sse', 'ms', 'mse', 'ind'):
                group.attrs[k] = getattr( self, k )
        elif getattr( self, 'ind', None ) is not None:   # which effect of a multivariate list
            group.attrs['ind'] = int( self.ind )
        if (self.STAT == 'T') and (getattr( self, 'cb', None ) is not None):
            group.attrs['cb'] = self.cb
            group.attrs['se'] = self.se
        pair = getattr( self, 'pair', None )
        if pair is not None:
            group.attrs['pair_factor'] = str( pair[0] )
            group.attrs['pair_i']      = int( pair[1] )
            group.attrs['pair_j']      = int( pair[2] )
        if getattr( self, 'terminal', False ):
            group.attrs['terminal'] = True


class TestStatisticT(_TestStatistic):
    pass

class TestStatisticX2(_TestStatistic):
    def __init__(self, z, df):
        self.STAT  = 'X2'
        self.c     = None
        self.z     = z
        self.df    = df
        self.df0   = df   # unadjusted degrees of freedom
    

class TestStatisticT2(_TestStatistic):
    '''
    Hotelling's T2 test statistic with degrees of freedom (I, J - rank(X)).
    '''

    def __init__(self, z, df, c, df0=None):
        self.STAT  = 'T2'
        self.c     = c
        self.z     = z
        self.df    = df
        self.df0   = df if (df0 is None) else df0


class TestStatisticF(_TestStatistic):

    _attrs2test    = ['STAT', 'c', 'z', 'df', 'df0', 'ss', 'ms', 'ind']

    def __init__(self, f, df, ss, sse, ms, mse, c, ind=0, df0=None):
        self.STAT  = 'F'
        self.c     = c
        self.z     = f
        self.df0   = df0   # unadjusted degrees of freedom
        self.df    = df
        self.ss    = ss
        self.sse   = sse
        self.ms    = ms
        self.mse   = mse
        self.ind   = ind

    def __repr__(self):
        from ... util._rpr import DisplayParams
        s0      = super().__repr__()
        dp      = DisplayParams( self )
        _astr   = dp.fmt['array2shortstr'] if self.dvdim==1 else None
        dp.add( 'ss', _astr )
        dp.add( 'sse', _astr )
        dp.add( 'ms', _astr )
        dp.add( 'mse', _astr )
        dp.add( 'ind' )
        return s0 + dp.asstr()


class TestStatisticFWilks(TestStatisticF):
    '''
    Wilks' lambda as Rao's F.
    '''

    _attrs2test    = ['STAT', 'z', 'df', 'df0', 'ind']

    def __init__(self, f, df, ind=0):
        TestStatisticF.__init__( self, f, df, None, None, None, None, None, ind=ind, df0=df )

    def __repr__(self):
        from ... util._rpr import DisplayParams
        s0      = _TestStatistic.__repr__( self )
        dp      = DisplayParams( self )
        dp.add( 'ind' )
        return s0 + dp.asstr()

