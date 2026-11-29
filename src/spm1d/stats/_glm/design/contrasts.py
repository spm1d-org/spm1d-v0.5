
# Copyright (C) 2026  Todd Pataky

import numpy as np
from .... util._serial import DictSerial


def nlevels2contrasts(k):
    '''
    Translated from SPM12 spm_make_contrasts.m:
    Copyright (C) 2005-2012 Wellcome Trust Centre for Neuroimaging
    Will Penny
    '''
    k  = list(k)
    nf = len(k)
    if nf == 1:
        k += [1,1]
    elif nf == 2:
        k += [1]
    elif nf > 3:
        from .... exceptions import SPM1DNotImplementedError
        raise SPM1DNotImplementedError('Automatic contrast generation is supported only for 1-, 2- and 3-way ANOVA')

    # common and differential vectors
    k0,k1,k2 = k
    C0   = np.ones((k0,1))
    C1   = np.ones((k1,1))
    C2   = np.ones((k2,1))
    D0   = -(  np.diff( np.eye(k0), axis=0 ).T  )
    D1   = -(  np.diff( np.eye(k1), axis=0 ).T  )
    D2   = -(  np.diff( np.eye(k2), axis=0 ).T  )

    def kronkron(aa, b):
        c = np.kron( np.kron(*aa), b ).T
        c[np.abs(c)<1e-9] = 0
        return c

    c0     = kronkron( (D0,C1), C2 )
    c_main = [c0]
    c_intr = None

    if nf > 1:
        c1     = kronkron( (C0,D1), C2 )
        c01    = kronkron( (D0,D1), C2 )
        c_main.append( c1 )
        c_intr = [c01]

    if nf > 2:
        c2   = kronkron( (C0,C1), D2 )
        c02  = kronkron( (D0,C1), D2 )
        c12  = kronkron( (C0,D1), D2 )
        c012 = kronkron( (D0,D1), D2 )
        c_main.append( c2 )
        c_intr += [c02, c12, c012]

    return c_main, c_intr


def factors2contrasts(F):
    if isinstance(F, tuple):
        F = np.vstack( F ).T
    else:
        F = np.asarray(F)
    if F.ndim==1:
        k  = [np.unique(F).size]
    else:
        k  = [np.unique(f).size for f in F.T]
    return nlevels2contrasts(k)


class ContrastList(list, DictSerial):
    '''
    List of ``ContrastT`` or ``ContrastF`` objects.
    '''
    
    @staticmethod
    def from_h5group(group):
        '''
        Load contrast list from an open HDF5 group.
        '''
        n = group.attrs['ncontrasts']
        c = []
        for i in range(n):
            g = group[ f'contrast{i}' ]
            c.append(  _Contrast.from_h5group( g )  )
        return ContrastList( c )

    def toarraylist(self):
        '''One array of contrast weights per contrast.'''
        return [c.toarray()  for c in self]

    def write_to_h5group(self, group):
        '''Write the list to an open HDF5 group (see :func:`spm1d.io.save`).'''
        group.attrs['ncontrasts'] = len(self)
        for i,c in enumerate(self):
            g = group.create_group( f'contrast{i}' )
            c.write_to_h5group( g )


def _none2str(x):
    return 'None' if (x is None) else x

def _str2none(x, dtype=None):
    if isinstance(x, str) and x == 'None':
        return None
    return x if (dtype is None) else dtype( x )


class _Contrast(DictSerial):
    '''Base class of ``ContrastT`` and ``ContrastF``.'''

    #  explicit short label, derived from the name when None (see name_s)
    _name_s = None

    def __init__(self, c, name=None, name_s=None):
        self.c       = np.asarray(c)
        self.name    = name
        self._name_s = name_s
        self.type    = 'T'

    @property
    def name_s(self):
        '''
        Short contrast label (e.g., ``A:B`` for ``Interaction A:B``).
        '''
        if self._name_s is not None:
            return self._name_s
        if self.name is None:
            return 'UnnamedContrast'
        name = str( self.name )
        return name.split( ' ', 1 )[1] if (' ' in name) else name

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from .... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        _afmt   = None if self.type=='T' else dp.fmt['array2shortstr']
        dp.add_default_header()
        dp.add( 'name' )
        dp.add( 'c', _afmt )
        return dp.asstr()

    @property
    def _namestr(self):
        return '' if (self.name is None) else self.name
    
    @staticmethod
    def from_h5group(group):
        '''
        Load a contrast from an open HDF5 group.
        '''
        c            = group.attrs['c']
        name         = group.attrs['name']
        type         = group.attrs['type']
        name         = None if (len(name)==0) else name
        name_s       = str( group.attrs['name_s'] ) if ('name_s' in group.attrs) else None
        if type=='T':
            obj      = ContrastT(c, name, name_s=name_s)
        elif type=='F':
            a        = group.attrs
            obj      = ContrastF(c, name, name_s=name_s, ind=int(a['ind']), isrm=bool(a['isrm']))
            obj.fterm    = _str2none( a['fterm'], int )
            obj.fterm_df = _str2none( a['fterm_df'], int )
            for k in ('xcols', 'fterm_xcols'):
                if (k + '_full') in a:
                    setattr( obj, k, ( [int(i) for i in a[k + '_full']], [int(i) for i in a[k + '_reduced']] ) )
        return obj

    def isequal(self, other, verbose=False):
        '''
        True if the other contrast has identical type and weights.
        '''
        if type(self) != type(other):
            return False
        if not np.array_equal(self.c, other.c):
            return False
        return True

    def toarray(self):
        '''Transposed contrast weights.'''
        return self.c.T
    
    def write_to_h5group(self, group):
        '''
        Write the contrast to an open HDF5 group (see :func:`spm1d.io.save`).
        '''
        group.attrs['c']         = self.c
        group.attrs['name']      = self._namestr
        group.attrs['type']      = self.type
        if self._name_s is not None:
            group.attrs['name_s'] = self._name_s
        if self.type == 'F':
            group.attrs['ind']   = self.ind
            group.attrs['isrm']  = self.isrm
            group.attrs['fterm'] = _none2str( self.fterm )
            group.attrs['fterm_df'] = _none2str( self.fterm_df )
            for k in ('xcols', 'fterm_xcols'):
                v = getattr( self, k )
                if v is None:
                    group.attrs[k] = 'None'
                else:
                    group.attrs[k + '_full']    = list( v[0] )
                    group.attrs[k + '_reduced'] = list( v[1] )


class ContrastT(_Contrast):
    '''
    t contrast defined by weight vector ``c``.
    '''

    def __init__(self, c, name=None, name_s=None):
        self.c       = np.asarray(c)
        self.name    = name
        self._name_s = name_s
        self.type    = 'T'

    def __repr__(self):
        from .... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'name' )
        dp.add( 'c' )
        return dp.asstr()

    @property
    def rank(self):
        '''
        Rank of the contrast (always 1).
        '''
        return 1


class ContrastF(_Contrast):
    '''
    F contrast defined by weight matrix ``c`` with one row per degree of
    freedom.
    '''
    def __init__(self, c, name=None, ind=0, isrm=False, fterm=None, name_s=None):
        """
        :Parameters:

        - *c* --- weight matrix with one row per degree of freedom
        - *name* --- effect name
        - *ind* --- index of the effect in its design
        - *isrm* --- True for a repeated-measures effect
        - *fterm* --- index of the error-term contrast if present, otherwise
          None (residual)
        - *name_s* --- short effect name
        """
        #  Most designs test every effect against the residual. Nested and
        #  mixed designs do not. In a two-way nested design the main effect of
        #  A is tested against B-within-A because B's levels are a random
        #  sample within each level of A and the residual carries no
        #  information about that variability.
        self.fterm = fterm
        #  A nested effect needs sequential columns because B-within-A spans A.
        self.xcols = None
        #  A mixed design tests A against subject-within-A. That term is never
        #  reported and cannot be indexed by fterm.
        self.fterm_xcols = None
        self.fterm_df    = None
        self.c       = c
        self.ind     = ind
        self.isrm    = isrm
        self.name    = name
        self._name_s = name_s
        self.type    = 'F'

    def __repr__(self):
        from .... util._rpr import DisplayParams
        s       = super().__repr__()
        dp      = DisplayParams( self )
        dp.add( 'ind' )
        return s + dp.asstr()

    @property
    def rank(self):
        '''
        Rank of the contrast matrix (the numerator degrees of freedom).
        '''
        return np.linalg.matrix_rank( self.c )


