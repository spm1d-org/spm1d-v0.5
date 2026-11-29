


# Copyright (C) 2026  Todd Pataky

import numpy as np
from . contrasts import ContrastList, ContrastF, ContrastT
from . factors import Factor
from .... _la import rank


def unadjusted_df(X, c):
    df  = np.linalg.matrix_rank( c )
    dfe = X.shape[0] - rank(X)
    return df,dfe


def factors2design(F):
    # replicates functionality of spm_DesMat.m
    if isinstance(F, tuple):
        F = np.vstack( F ).T
    from itertools import product
    us   = [np.unique(f) for f in F.T]
    X    = []
    for u in product(*us, repeat=1):
        b = np.logical_and.reduce( [f==uu  for uu,f in zip(u,F.T)] )
        X.append( b )
    return np.asarray(X, dtype=float).T


from .... util._serial import DictSerial


from .... _attr import AttrHints


class _Design(AttrHints, DictSerial):
    '''
    Base class of design classes.
    '''
    
    isrm = False

    def __init__(self, *args, **kwargs):
        self.X             = None
        self.contrasts     = None
        self.df0           = None
        self._init(*args, **kwargs)

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from .... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_header( f'Design ({self.__class__.__name__})' )
        dp.add( '_testname' )
        dp.add( 'X' , dp.fmt['array2shortstr'] )
        dp.add( 'contrasts' , dp.fmt['objectlist2str'] )
        dp.add( 'df0' , dp.fmt['dflist2str'] )
        return dp.asstr()


    def _calculate_unadjusted_df(self):
        dfe0 = self.J - rank(self.X)
        df0  = []
        for c in self.contrasts:
            #  An effect tested against another effect takes that effect's df
            #  as its error df (ContrastF.fterm).
            ft   = getattr(c, 'fterm', None)
            ftdf = getattr(c, 'fterm_df', None)
            if ft is not None:
                dfe = self.contrasts[ft].rank
            elif ftdf is not None:
                dfe = ftdf
            else:
                dfe = dfe0
            df0.append( (c.rank, dfe) )
        if len(df0)==1:
            df0 = df0[0]
        return df0

    def _column_blocks(self):
        """
        Column blocks as ``[(name, ncols), ...]``.
        """
        blocks = self._term_blocks()
        if blocks is not None:
            return blocks + [('intercept', 1)]
        return [('X', self.X.shape[1])]

    def _init(self):
        pass

    def _proj(self, cols):
        """
        Projector onto the span of a set of design matrix columns.
        """
        from .... _la import orth
        X = np.asarray(self.X, dtype=float)[:, cols]
        Q = orth( X, tol=self._RANK_TOL )
        if Q.shape[1] == 0:
            return np.zeros( (X.shape[0], X.shape[0]) )
        return Q @ Q.T

    def _term_blocks(self):
        """
        Term blocks as ``[(name, ncols), ...]`` if declared, otherwise None.
        """
        f = getattr(self, '_terms', None) or getattr(self, '_blocks_raw', None)
        if f is None:
            return None
        try:
            return [(name, x.shape[1])  for name, x in f()]
        except NotImplementedError:
            return None

    def _uses_residual(self):
        '''True when at least one effect is tested against the residual.'''
        for c in (self.contrasts or []):
            if (getattr(c, 'fterm', None) is None) and (getattr(c, 'fterm_df', None) is None):
                return True
        return not self.contrasts

    def _validate(self, y):
        '''Design-specific checks.'''
        pass


    @property
    def df0list(self):
        '''
        Unadjusted degrees of freedom as a list with one ``(df1, df2)`` tuple
        per contrast.
        '''
        return [self.df0] if self.ncontrasts==1 else self.df0

    @staticmethod
    def from_h5group(group):
        '''
        Load a design from an open HDF5 group.
        '''
        from . contrasts import ContrastList
        cls = _design_class( str(group.attrs['name']) )
        if 'formula' in group.attrs:
            data = {}
            i = 0
            while f'A{i}' in group.attrs:
                data[ str(group.attrs[f'name{i}']) ] = group.attrs[f'A{i}']
                i += 1
            k = 0
            while f'cov{k}' in group.attrs:
                data[ str(group.attrs[f'covname{k}']) ] = group.attrs[f'cov{k}']
                k += 1
            design = cls( str(group.attrs['formula']), data )
            if not np.allclose( design.X, group.attrs['X'] ):
                from .... exceptions import SPM1DFileError
                raise SPM1DFileError( f'{cls.__name__}: the rebuilt design matrix does not match the stored one' )
            return design
        if ('x' in group.attrs) and ('factors' not in group.keys()):
            #  CCA designs are built from a covariate alone
            design = cls( group.attrs['x'] )
            if not np.allclose( design.X, group.attrs['X'] ):
                from .... exceptions import SPM1DFileError
                raise SPM1DFileError( f'{cls.__name__}: the rebuilt design matrix does not match the stored one' )
            return design
        if 'factors' in group.keys():
            #  A factorial design is rebuilt from its factor level vectors
            #  because that is what its constructor takes.
            g      = group['factors']
            args   = [ g.attrs[f'A{i}']  for i in range( int(g.attrs['nfactors']) ) ]
            if 'x' in group.attrs:
                args.append( group.attrs['x'] )
            design = cls( *args )
            if not np.allclose( design.X, group.attrs['X'] ):
                from .... exceptions import SPM1DFileError
                raise SPM1DFileError( f'{cls.__name__}: the rebuilt design matrix does not match the stored one' )
            names = [ str( g.attrs[f'name{i}'] )  for i in range( int(g.attrs['nfactors']) ) ]
            names = [ s for s in names if s != 'SUBJ' ]
            if hasattr( design, '_rename_factors' ) and (names != [f.name for f in design.factors if f.name != 'SUBJ']):
                design._rename_factors( names )
            return design
        design           = _Design()
        design.X         = group.attrs['X']
        design.contrasts = ContrastList.from_h5group( group['contrasts'] )
        design.df0       = _df0_from_array( group.attrs['df0'] )
        design.__class__ = cls
        return design

    def get_contrast_matrices(self):
        '''
        Contrast vectors or matrices.
        '''
        return [c.c  for c in self.contrasts]

    def get_error_terms(self):
        """
        Error term specification for each contrast. None: residual.
        """
        cc  = self.get_contrast_matrices()
        out = []
        for c in self.contrasts:
            ft   = getattr(c, 'fterm', None)
            xc   = getattr(c, 'xcols', None)
            ftx  = getattr(c, 'fterm_xcols', None)
            ftdf = getattr(c, 'fterm_df', None)
            if (ft is None) and (xc is None) and (ftx is None):
                out.append( None )
                continue
            if ft is not None:                       # the error term is itself a reported effect
                c_err     = cc[ft]
                xcols_err = getattr(self.contrasts[ft], 'xcols', None)
                df_err    = self.contrasts[ft].rank
            else:                                    # the error term is given directly
                c_err     = None
                xcols_err = ftx
                df_err    = ftdf
            out.append( dict(c_err=c_err, xcols=xc,
                             xcols_err=xcols_err, df_err=df_err) )
        return out

    def get_variance_model(self, cov_model='unstructured'):  # abstract method
        '''
        Variance components for ``cov_model``. Returns None for ``"iid"``,
        otherwise a list of ``(J, J)`` covariance basis matrices.
        '''
        pass

    def isequal(self, other, verbose=False):
        """
        True if the other design has the same class, design matrix, contrasts,
        degrees of freedom and terms.
        """
        if type(self) != type(other):
            return False
        if not np.array_equal(self.X, other.X):
            return False
        if self.contrasts != other.contrasts:
            return False
        if self.df0 != other.df0:
            return False
        if self._column_blocks() != other._column_blocks():
            return False
        return True

    @property
    def issaturated(self):
        """
        True if the rank of ``X`` equals ``J`` (zero residuals).
        """
        if getattr(self, '_issaturated', None) is None:
            self._issaturated = bool( rank(self.X) == self.J )
        return self._issaturated

    @property
    def J(self):
        '''Number of observations (rows of ``X``).'''
        return self.X.shape[0]

    @property
    def name(self):
        '''Design class name (e.g., ``"TTEST2"``).'''
        return self.__class__.__name__

    @property
    def ncontrasts(self):
        '''Number of contrasts.'''
        return len(self.contrasts)

    def plot(self, ax=None, **kwdargs):
        '''
        Plot the design matrix (see spm1d.plot.plot_design).
        '''
        from .... plot import plot_design
        return plot_design( self, ax=ax, **kwdargs )

    def reduced_residuals(self, y):
        """
        Residuals of the model without subject-by-treatment terms. None if
        terms are undeclared.
        """
        blocks = self._term_blocks()
        if blocks is None:
            return None
        ntot   = self.X.shape[1]
        sel, i = [ntot - 1], 0                      # the intercept is last
        for name, w in blocks:
            if (name == 'S') or ('S' not in name):
                sel += list(range(i, i + w))
            i += w
        y = np.asarray(y, dtype=float)
        return y - self._proj(sorted(sel)) @ y

    def smoothness_residuals(self, y, contrast=None):
        """
        Residuals of the contrast's own error stratum for a saturated design,
        otherwise None.
        """
        if not self.issaturated:
            return None
        cols = getattr(contrast, 'fterm_xcols', None)
        if cols is None:
            return None
        full, red = cols
        return (self._proj(full) - self._proj(red)) @ np.asarray(y, dtype=float)

    @property
    def terms(self):
        """
        Dictionary mapping term names to design matrix column slices.
        """
        blocks = self._column_blocks()
        out, i = {}, 0
        for name, w in blocks:
            out[name] = slice( i, i + w )
            i += w
        if i != self.X.shape[1]:
            from .... exceptions import SPM1DInternalError
            raise SPM1DInternalError( f'{self.name}: term blocks cover {i} columns but X has {self.X.shape[1]}' )
        return out

    @property
    def _testname(self):
        '''
        Internal design name (e.g., ``anova1``).
        '''
        return self.__class__.__name__.lower()

    def validate(self, y):
        '''
        Check the dependent variable against this design. Returns an array.
        '''
        from .... exceptions import SPM1DError
        from .... util._arr import as_numeric_array
        # The coerced array is returned so that the caller fits on it. The
        # ANOVA procedures carry no Checker. This is therefore the only place
        # coercion can happen.
        y = as_numeric_array( y, 'the dependent variable' )
        if not isinstance(y, np.ndarray):
            raise SPM1DError( f'The dependent variable must be a numpy array, or a list or tuple that can be converted to one; the given value is of type {type(y).__name__}.' )
        if not np.issubdtype(y.dtype, np.number):
            raise SPM1DError( f'The dependent variable must be numeric; the given array has dtype "{y.dtype}".' )
        if y.ndim not in (1,2):
            raise SPM1DError( f'"y" is a {y.ndim}D array. This is a univariate procedure. It requires "y" with shape (J,) for 0D data and (J,Q) for 1D data where J and Q are the numbers of observations and domain points respectively.' )
        if y.shape[0] != self.J:
            raise SPM1DError( f'The dependent variable has {y.shape[0]} observations but the "{self._testname}" design has {self.J}. These must agree.' )
        rankX = rank( self.X )
        #  A mixed repeated-measures design is saturated by construction
        #  because every effect has its own error term. An empty residual is
        #  then correct.
        if self._uses_residual() and ((self.J - rankX) < 1):
            raise SPM1DError( f'The "{self._testname}" design has no residual degrees of freedom: there are {self.J} observations and the design matrix has rank {rankX}. More observations are needed.' )
        for c in (self.contrasts or []):
            dfe = None
            if getattr(c, 'fterm', None) is not None:
                dfe = self.contrasts[c.fterm].rank
            elif getattr(c, 'fterm_df', None) is not None:
                dfe = c.fterm_df
            if (dfe is not None) and (dfe < 1):
                raise SPM1DError( f'The "{self._testname}" design gives the effect "{c.name}" no error degrees of freedom. More observations, or more levels of the nesting factor, are needed.' )
        self._validate( y )
        return y

    def write_to_h5group(self, group):
        '''
        Write the design to an open HDF5 group (see :func:`spm1d.io.save`).
        '''
        from . contrasts import ContrastList
        group.attrs['name'] = self.name
        group.attrs['X']    = self.X
        ContrastList( self.contrasts ).write_to_h5group( group.create_group('contrasts') )
        group.attrs['df0']  = _df0_to_array( self.df0 )
        factors = getattr( self, 'factors', None )
        if (not factors) and getattr( self, 'ismultivariate', False ) and hasattr( self, 'x' ):
            group.attrs['x'] = np.asarray( self.x )      # CCA designs are rebuilt from the covariate
        if factors and not hasattr( self, 'formula' ):
            g = group.create_group( 'factors' )
            g.attrs['nfactors'] = len( factors )
            for i,f in enumerate( factors ):
                g.attrs[f'A{i}']    = np.asarray( f.A )
                g.attrs[f'name{i}'] = f.name
            if hasattr( self, 'x' ):                # the ANCOVA covariate
                group.attrs['x'] = np.asarray( self.x )

    #  Relative singular-value cutoff for the projectors below, matching
    #  la.orth, GLM._RCOND and GLMFit._RANK_TOL.
    _RANK_TOL = 1.0e-07


def _df0_to_array(df0):
    '''
    Degrees of freedom as an integer array with None stored as -1.
    '''
    def _i(v):
        return -1 if (v is None) else int( v )
    if isinstance( df0, list ):
        return np.asarray( [ [_i(v) for v in row] for row in df0 ], dtype=int )
    return np.asarray( [_i(v) for v in df0], dtype=int )


def _df0_from_array(a):
    '''
    Degrees of freedom from an integer array with -1 read as None.
    '''
    def _v(x):
        x = int( x )
        return None if (x < 0) else x
    a = np.asarray( a )
    if a.ndim == 1:
        return tuple( _v(x) for x in a )
    return [ tuple( _v(x) for x in row )  for row in a ]


def _design_class(name):
    '''Design class of a stored name.'''
    name = name.upper()
    cls  = globals().get( name )
    if cls is None:
        from . import designs_mv
        cls = getattr( designs_mv, name, None )
    if cls is None:
        from .... exceptions import SPM1DFileError
        raise SPM1DFileError( f'unknown design "{name}"' )
    return cls


def _array2contrast(a, ind=None):
    '''
    Contrast object for ``glm`` labeled by position (``contrast 0``, ``contrast
    1``, etc.).
    '''
    i = 0 if (ind is None) else int( ind )
    name, name_s = f'contrast {i}', f'c{i}'
    if a.ndim == 1:
        return ContrastT( a, name=name, name_s=name_s )
    return ContrastF( a, name=name, name_s=name_s, ind=i )


class GLM(_Design):
    def __init__(self, X, c):
        #  glm(y, X, c) is the one entry point that accepts an arbitrary design
        #  matrix. The checker lives in spm1d.util because this layer must not
        #  import spm1d.stats.
        from .... util._arr import validate_design_matrix
        self.X         = validate_design_matrix( X )
        self._c        = self._check_contrast_shape( c )
        self.contrasts = self._assemble_contrasts()
        self.df0       = self._calculate_unadjusted_df()

    def _check_contrast_shape(self, c):
        '''
        Check that a contrast has one entry per design matrix column.
        '''
        from .... exceptions import SPM1DError
        p = self.X.shape[1]
        if isinstance(c, list) and not all( np.ndim(cc) == 0 for cc in c ):
            for cc in c:
                self._check_contrast_shape( np.asarray(cc, dtype=float) )
            return c
        a = np.asarray( c, dtype=float )
        if a.ndim == 1 and a.size != p:
            raise SPM1DError( f'The contrast has {a.size} entries but the design matrix has {p} columns. One entry per column is needed.' )
        if a.ndim == 2 and a.shape[0] != p:
            hint = f'  Did you mean the transpose, shape {(a.shape[1], a.shape[0])}?' if (a.shape[1] == p) else ''
            raise SPM1DError( f'An F contrast must be a (p, k) matrix with one row per design column (p = {p}) and one column per contrast. The given matrix has shape {a.shape}.{hint}' )
        if a.ndim > 2:
            raise SPM1DError( f'A contrast must be a vector or a 2D matrix. The given array is {a.ndim}D.' )
        return c

    def _assemble_contrasts(self):
        if isinstance(self._c, list):
            if all( np.ndim(cc) == 0 for cc in self._c ):
                #  A plain list of numbers such as glm(y, X, [0, 1]) is one contrast
                #  vector rather than a list of one-element contrasts.
                self._c   = np.asarray( self._c, dtype=float )
                contrasts = [   _array2contrast( self._c )    ]
            else:
                contrasts = [   _array2contrast( np.asarray(cc, dtype=float), ind=ii )  for ii,cc in enumerate(self._c) ]
        else:
            contrasts = [   _array2contrast( np.asarray(self._c, dtype=float) )    ]
        return contrasts

    @property
    def ctype(self):
        '''Contrast type (``"T"`` or ``"F"``).'''
        return self.contrasts[0].type
    @property
    def has_contrast_list(self):
        '''
        True if ``glm`` received a list of contrasts.
        '''
        return isinstance(self._c, list)


class FORMULA(_Design):
    '''
    General fixed-effects design built from a formula with one F contrast per
    term.
    '''

    formula    = None
    covariates = None

    def __init__(self, formula, data, subject=None):
        from . formula import from_formula
        d = from_formula( formula, data, subject )
        if not isinstance( d, FORMULA ):
            from .... exceptions import SPM1DError
            raise SPM1DError( f'The formula "{formula}" corresponds to the named design "{d._testname}". Build it with from_formula.' )
        self.__dict__.update( d.__dict__ )

    def _column_blocks(self):
        return list( self._blocks )

    def get_variance_model(self, cov_model='unstructured'):
        '''
        Variance model with one component per cell. Factor-free formulas accept
        only ``iid``.
        '''
        from .... exceptions import SPM1DError
        if cov_model == 'iid':
            return None
        if not self.factors:
            raise SPM1DError(
                f'The formula "{self.formula}" has no factor, and cov_model="unstructured" '
                'needs at least one factor. Pass cov_model="iid".' )
        AA    = [ f.A for f in self.factors ]
        keys  = list( zip( *[a.tolist()  for a in AA] ) )
        for k in sorted( set(keys) ):
            n = keys.count( k )
            if n < 2:
                cell = ', '.join( f'{f.name}={int(v)}'  for f, v in zip(self.factors, k) )
                raise SPM1DError(
                    f'The formula "{self.formula}" with cov_model="unstructured" '
                    f'needs at least two observations in every cell of the factor '
                    f'crossing, but the cell '
                    f'({cell}) has {n}. Pass cov_model="iid" or use more '
                    f'observations.' )
        return _cell_variance_model( self.factors, cov_model )

    def _rename_factors(self, names):
        from .... exceptions import SPM1DError
        raise SPM1DError( 'A formula design names its factors from the data. There is nothing to relabel.' )

    def isequal(self, other, verbose=False):
        return super().isequal( other, verbose ) and (self._blocks == other._blocks)

    def write_to_h5group(self, group):
        super().write_to_h5group( group )
        group.attrs['formula']       = self.formula
        group.attrs['block_names']   = [ n for n, _ in self._blocks ]
        group.attrs['block_widths']  = np.asarray( [ w for _, w in self._blocks ] )
        for i, f in enumerate( self.factors ):
            group.attrs[f'A{i}']    = np.asarray( f.A )
            group.attrs[f'name{i}'] = f.name
        for k, (n, x) in enumerate( self.covariates.items() ):
            group.attrs[f'cov{k}']     = np.asarray( x )
            group.attrs[f'covname{k}'] = n


class NORMALITY_RESIDUALS(_Design):
    def __init__(self, n):
        self.X         = np.ones((n,1))
        self.contrasts = None
        self.df0       = (1, 2)

class REGRESS(_Design):
    def __init__(self, x):
        n              = x.size
        self.X         = np.ones((n,2))
        #  Centering keeps [x, 1] well conditioned and leaves the slope
        #  unchanged.
        self.X[:,0]    = x - x.mean()
        self.contrasts = ContrastList(  [ContrastT( [1,0], name='x' )]  )
        self.df0       = (1, n-2)

    def _column_blocks(self):
        return [('x', 1), ('intercept', 1)]

class TTEST(_Design):
    def __init__(self, n):
        self.X         = np.ones((n,1))
        self.contrasts = ContrastList(  [ContrastT( [1,] )]  )
        self.df0       = (1, n-1)

    def _column_blocks(self):
        return [('intercept', 1)]


class TTEST_PAIRED(TTEST):
    '''
    Paired t test (the one-sample model on the paired differences).
    '''
    pass


class TTEST2(_Design):

    def _column_blocks(self):
        return [('A', 2)]

    def _init(self, n0, n1):
        self.X             = np.zeros((n0+n1,2))
        self.X[:n0,0]      = 1
        self.X[n0:,1]      = 1
        self.contrasts     = ContrastList([ContrastT( [1,-1] )])
        self.df0           = (1, n0+n1-2)


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model == 'iid':
            QQ  = None
        else:
            from . varcomp import VarianceComponents
            QQ  = VarianceComponents( [np.asarray(np.diag( x==1 ), dtype=float)  for x in self.X.T],
                                      ['A=0', 'A=1'] )
        return QQ


def _rowkron(X, Y):
    """
    Row-wise Kronecker product of X and Y.
    """
    return np.asarray( [np.kron(X[i], Y[i])  for i in range(X.shape[0])] )


def _block_contrasts(n, blocks):
    """
    F contrasts over consecutive column blocks. ``blocks`` is ``[(width, name),
    ...]``.
    """
    from . contrasts import ContrastList
    out, i = [], 0
    for ind, (width, name) in enumerate(blocks):
        C = []
        for k in range(width):
            c = np.zeros(n)
            c[i + k] = 1
            C.append(c)
        out.append( ContrastF( np.asarray(C).T, name=name, ind=ind ) )
        i += width
    return ContrastList( out )


def _cell_variance_model(factors, cov_model):
    """
    One variance component per cell.
    """
    if cov_model == 'iid':
        return None
    from . varcomp import gen_vc_model
    AA   = [f.A for f in factors]
    keys = list( zip(*[a.tolist()  for a in AA]) )
    u    = sorted( set(keys) )
    cell = np.array( [u.index(k)  for k in keys] )
    QQ   = gen_vc_model( np.array([cell]).T, [1], [0] )
    if len(factors) == 1:
        QQ.labels = [ f'{factors[0].name}={int(k[0])}'  for k in u ]
    else:
        QQ.labels = [ 'cell=' + str(tuple(int(x) for x in k))  for k in u ]
    return QQ


class _DesignANOVA(_Design):
    factors = None

    def _assemble(self):
        self._validate_design()
        self.X         = self._build_design_matrix()
        self.contrasts = self._build_contrasts()
        self.df0       = self._calculate_unadjusted_df()

    def _init_factors(self, *AA):
        self.factors = [Factor(A, name=chr(65+i))   for i,A in enumerate(AA)]

    def _experimental_factors(self):
        '''
        Experimental factors (excluding the subject factor).
        '''
        return [f for f in self.factors if getattr(f, 'name', '') != 'SUBJ']

    def _label(self, key):
        '''
        Effect label from factor letters (e.g., ``'A'`` gives ``Main A`` and
        ``'AB'`` gives ``Interaction A:B``).
        '''
        names = [ f.name for f in self._experimental_factors() ]
        parts = [ names[ ord(ch) - 65 ] for ch in key ]
        if len( parts ) == 1:
            return 'Main %s' % parts[0]
        return 'Interaction %s' % ':'.join( parts )

    def _rename_factors(self, names):
        '''
        Rename experimental factors and relabel effects.
        '''
        from .... exceptions import SPM1DError
        fs    = self._experimental_factors()
        names = tuple( str(s) for s in names )
        if len( names ) != len( fs ):
            raise SPM1DError( f'The "{self._testname}" design has {len(fs)} factors to label but {len(names)} labels were given: {names}.' )
        for f, name in zip( fs, names ):
            f.set_name( name )
        self.contrasts = self._build_contrasts()

    def _validate_design(self):
        '''
        Factor-only checks.
        '''
        from .... exceptions import SPM1DError
        for f in self.factors:
            n = np.unique( f.A ).size
            if n < 2:
                raise SPM1DError( f'Factor "{f.name}" of the "{self._testname}" design has only {n} level; at least two are required.' )


    @property
    def nfactors(self):
        '''
        Number of experimental factors (excluding the subject factor).
        '''
        return len( [f for f in self.factors if getattr(f, 'name', '') != 'SUBJ'] )


def _check_vc_support(testname, ncells, nsubj):
    """
    Raise if nsubj < ncells (unstructured covariance not estimable).
    """
    from .... exceptions import SPM1DError
    if nsubj < ncells:
        raise SPM1DError(
            f'"{testname}" with cov_model="unstructured" needs at least '
            f'{ncells} subjects, but has only {nsubj}. '
            f'Pass cov_model="iid" or use more subjects.' )


class ANOVA1(_DesignANOVA):
    def __init__(self, A):
        self.factors      = [ Factor(A, name='A') ]
        self._assemble()


    def _build_contrasts(self):
        n        = self.factors[0].nlevels
        C        = np.zeros( (n-1, n) )
        for i in range(n-1):
            C[i,i]   = 1
            C[i,i+1] = -1
        C = ContrastF( C.T, name=self._label('A'), ind=0 )
        return [C]

    def _build_design_matrix(self):
        return self.factors[0].get_design_main()

    def _column_blocks(self):
        return [('A', self.factors[0].n)]


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model == 'iid':
            QQ  = None
        else:
            from . varcomp import gen_vc_model
            A   = self.factors[0].A
            QQ  = gen_vc_model(  np.array([A]).T , [1], [0], names=['A']  )
        return QQ


class ANOVA1RM(_DesignANOVA):
    
    isrm = True

    def __init__(self, A, SUBJ):
        self.factors      = [ Factor(A, name='A'), Factor(SUBJ, name='SUBJ') ]
        self._assemble()


    def _build_contrasts(self):
        n        = self.factors[0].nlevels
        C        = np.zeros( (n-1, n) )
        for i in range(n-1):
            C[i,i]   = 1
            C[i,i+1] = -1

        nz       = self.factors[1].nlevels
        Cz       = np.zeros(  (n-1,  nz)  )
        C        = np.hstack([C, Cz])
        C = ContrastF( C.T, name=self._label('A'), ind=0, isrm=True )
        return [C]

    def _build_design_matrix(self):
        XA       = self.factors[0].get_design_main()
        XS       = self.factors[1].get_design_main()
        return np.hstack( [XA, XS] )

    def _column_blocks(self):
        fA, fS = self.factors
        return [('A', fA.n), ('SUBJ', fS.n)]


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model == 'iid':
            QQ  = None
        else:
            from . varcomp import gen_vc_model
            A   = self.factors[0].A
            S   = self.factors[1].A
            _check_vc_support( self._testname, np.unique(A).size,
                               np.unique(S).size )
            QQ  = gen_vc_model(  np.vstack([A,S]).T , [1,0], [0,1], names=['A', 'SUBJ']  )
        return QQ


class ANOVA2(_DesignANOVA):
    def __init__(self, A, B):
        self._init_factors( A, B )
        self._assemble()


    def _build_contrasts(self):
        from . contrasts import ContrastList

        fA,fB = self.factors
        n     = self.X.shape[1]
        nA    = fA.n - 1
        nB    = fB.n - 1
        nAB   = nA * nB

        CA = []
        for i in range(nA):
            c   = np.zeros(n)
            c[i] = 1
            CA.append(c)
        CA = ContrastF( np.asarray(CA).T, name=self._label('A'), ind=0 )


        CB = []
        for i in range(nB):
            c   = np.zeros(n)
            c[nA+i] = 1
            CB.append(c)
        CB = ContrastF( np.asarray(CB).T, name=self._label('B'), ind=1 )


        CAB  = []
        for i in range(nAB):
            c   = np.zeros(n)
            c[nA+nB+i] = 1
            CAB.append(c)
        CAB = ContrastF( np.asarray(CAB).T, name=self._label('AB'), ind=2 )

        return ContrastList([CA, CB, CAB])


    def _build_design_matrix(self):
        fA,fB     = self.factors
        XA        = fA.get_design_mway_main()
        XB        = fB.get_design_mway_main()
        XAB       = np.asarray(  [np.kron( XA[i], XB[i] )   for i in range(XA.shape[0])] )
        X0        = fA.get_design_intercept()
        X         = np.hstack( [XA, XB, XAB, X0] )
        return X

    def _column_blocks(self):
        fA, fB = self.factors
        nA, nB = fA.n - 1, fB.n - 1
        return [('A', nA), ('B', nB), ('AB', nA * nB), ('intercept', 1)]

    def get_variance_model(self, cov_model='unstructured'):
        if cov_model == 'iid':
            QQ  = None
        else:
            from . varcomp import gen_vc_model
            # One variance component per A-by-B cell as ANOVA1 builds one per
            # group.
            A    = self.factors[0].A
            B    = self.factors[1].A
            u    = sorted(set(zip(A.tolist(), B.tolist())))
            cell = np.array([u.index((a,b))  for a,b in zip(A,B)])
            QQ   = gen_vc_model(  np.array([cell]).T , [1], [0]  )
            QQ.labels = [ f'cell=({int(a)}, {int(b)})'  for a,b in u ]
        return QQ


class ANOVA2NESTED(_DesignANOVA):
    '''
    Two-way nested ANOVA with B nested within A. A is tested against B(A).
    '''

    def __init__(self, A, B):
        from . factors import FactorNested
        fA            = Factor(A, name='A')
        self.factors  = [ fA, FactorNested(B, fA, name='B') ]
        self._assemble()


    def _build_contrasts(self):
        fA, fB = self.factors
        n      = self.X.shape[1]
        nA     = fA.get_design_mway_main().shape[1]
        nB     = fB.get_design_main().shape[1]
        #  A is tested against B(A). B(A) is tested against the residual.
        CA = _block_contrasts(n, [(nA, self._label('A'))])[0]
        CB = _block_contrasts(n, [(nA, 'skip'), (nB, self._label('B'))])[1]
        CB.ind   = 1
        CA.fterm = 1
        #  Sums of squares are sequential in the order intercept, A and then
        #  B(A) because B(A) spans A.
        icept = [n - 1]
        acols = list(range(nA))
        bcols = list(range(nA, nA + nB))
        CA.xcols = ( icept + acols,          icept )
        CB.xcols = ( icept + acols + bcols,  icept + acols )
        from . contrasts import ContrastList
        return ContrastList( [CA, CB] )

    def _build_design_matrix(self):
        fA, fB = self.factors
        #  Effects coding for A (as ANOVA2 and ANOVA3 use) gives nA-1 columns.
        #  The A block's rank is therefore its degrees of freedom.
        XA     = fA.get_design_mway_main()
        XB     = fB.get_design_main()
        X0     = fA.get_design_intercept()
        return np.hstack( [XA, XB, X0] )

    def _column_blocks(self):
        fA, fB = self.factors
        return [('A', fA.get_design_mway_main().shape[1]), ('B', fB.get_design_main().shape[1]), ('intercept', 1)]

    def _validate_design(self):
        from .... exceptions import SPM1DError
        fA, fB = self.factors
        if np.unique( fA.A ).size < 2:
            raise SPM1DError( f'Factor "A" of the "{self._testname}" design has fewer than two levels.' )
        nested = [np.unique(fB.A[fA.A == u]).size  for u in fA.u]
        if min(nested) < 2:
            raise SPM1DError(
                f'The "{self._testname}" design needs at least two levels of B '
                f'within every level of A; the counts are {nested}.' )
        if len(set(nested)) != 1:
            raise SPM1DError(
                f'The "{self._testname}" design must be balanced: every level of '
                f'A must contain the same number of levels of B. The counts are '
                f'{nested}.' )


    def get_variance_model(self, cov_model='unstructured'):
        #  Refused rather than ignored so that the user does not get an
        #  uncorrected test after asking for a correction.
        if cov_model != 'iid':
            from .... exceptions import SPM1DError
            raise SPM1DError(
                f'In "{self._testname}" at least one effect is tested against another '
                f'effect rather than against the residual, and no covariance '
                f'correction is defined for that combination. Pass cov_model="iid".' )
        return None


class ANOVA3NESTED(_DesignANOVA):
    '''
    Three-way nested ANOVA with C nested within B nested within A. A is tested
    against B(A), B against C(B) and C against the residual.
    '''

    def __init__(self, A, B, C):
        from . factors import FactorNested, FactorNested2
        fA           = Factor(A, name='A')
        fB           = FactorNested(B, fA, name='B')
        fC           = FactorNested2(C, fB, name='C')
        self.factors = [fA, fB, fC]
        self._assemble()


    def _build_contrasts(self):
        from . contrasts import ContrastList
        fA, fB, fC = self.factors
        n   = self.X.shape[1]
        nA  = fA.get_design_mway_main().shape[1]
        nB  = fB.get_design_main().shape[1]
        nC  = fC.get_design_main().shape[1]
        cl  = _block_contrasts(n, [(nA, self._label('A')), (nB, self._label('B')), (nC, self._label('C'))])
        CA, CB, CC = cl
        CA.fterm = 1        # A against B(A)
        CB.fterm = 2        # B against C(B)
        #  Sums of squares are sequential in the order intercept, then A, then
        #  B(A), then C(B).
        icept = [n - 1]
        acols = list(range(nA))
        bcols = list(range(nA, nA + nB))
        ccols = list(range(nA + nB, nA + nB + nC))
        CA.xcols = ( icept + acols,                  icept )
        CB.xcols = ( icept + acols + bcols,          icept + acols )
        CC.xcols = ( icept + acols + bcols + ccols,  icept + acols + bcols )
        return ContrastList( [CA, CB, CC] )

    def _build_design_matrix(self):
        fA, fB, fC = self.factors
        XA = fA.get_design_mway_main()
        XB = fB.get_design_main()
        XC = fC.get_design_main()
        X0 = fA.get_design_intercept()
        return np.hstack( [XA, XB, XC, X0] )

    def _column_blocks(self):
        fA, fB, fC = self.factors
        return [('A', fA.get_design_mway_main().shape[1]), ('B', fB.get_design_main().shape[1]),
                ('C', fC.get_design_main().shape[1]), ('intercept', 1)]

    def _validate_design(self):
        from .... exceptions import SPM1DError
        fA, fB, fC = self.factors
        nB = [np.unique(fB.A[fA.A == u]).size  for u in fA.u]
        nC = [np.unique(fC.A[fB.A == u]).size  for u in np.unique(fB.A)]
        for nm, counts in (('B within A', nB), ('C within B', nC)):
            if min(counts) < 2:
                raise SPM1DError( f'The "{self._testname}" design needs at least '
                                  f'two levels of {nm}; the counts are {counts}.' )
            if len(set(counts)) != 1:
                raise SPM1DError( f'The "{self._testname}" design must be balanced: '
                                  f'the counts of {nm} are {counts}.' )


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model != 'iid':
            from .... exceptions import SPM1DError
            raise SPM1DError(
                f'In "{self._testname}" effects are tested against other effects rather '
                f'than against the residual, and no covariance correction is '
                f'defined for that combination. Pass cov_model="iid".' )
        return None


class ANOVA2ONERM(_DesignANOVA):
    '''
    Two-way mixed ANOVA with A between subjects and B within subjects.

        A   against S(A)
        B   against S x B
        AxB against S x B
    '''

    def __init__(self, A, B, SUBJ):
        from . factors import FactorNested
        fA           = Factor(A, name='A')
        fB           = Factor(B, name='B')
        fS           = FactorNested(SUBJ, fA, name='SUBJ')
        self.factors = [fA, fB, fS]
        self._assemble()


    def _blocks_raw(self):
        fA, fB, fS = self.factors
        return [ ('A',  fA.get_design_mway_main()),
                 ('B',  fB.get_design_mway_main()),
                 ('S',  fS.get_design_main()),
                 ('AB', _rowkron(fA.get_design_mway_main(), fB.get_design_mway_main())),
                 ('SB', fS.get_design_interaction(fB)) ]

    def _build_contrasts(self):
        from . contrasts import ContrastList
        blocks = self._blocks_raw()
        widths = [x.shape[1]  for _, x in blocks]
        n      = self.X.shape[1]
        icept  = [n - 1]
        #  cumulative column sets in term order
        cols, i, cum = {}, 0, list(icept)
        cumsets = {}
        for (name, x), w in zip(blocks, widths):
            cols[name] = list(range(i, i + w))
            i += w
            cumsets[name] = (list(cum) + cols[name], list(cum))
            cum = cum + cols[name]
        #  degrees of freedom of each term: the rank it adds
        from .... _la import rank as _rank
        def _df(name):
            full, red = cumsets[name]
            return int( _rank(self.X[:, full]) - _rank(self.X[:, red]) )

        cl = _block_contrasts(n, [(widths[0], self._label('A')),
                                  (widths[1], self._label('B'))])
        CA, CB = cl
        CAB = _block_contrasts(n, [(sum(widths[:3]), 'skip'),
                                   (widths[3], self._label('AB'))])[1]
        CAB.ind = 2
        CA.xcols,  CB.xcols,  CAB.xcols  = cumsets['A'], cumsets['B'], cumsets['AB']
        CA.fterm_xcols, CA.fterm_df   = cumsets['S'],  _df('S')
        CB.fterm_xcols, CB.fterm_df   = cumsets['SB'], _df('SB')
        CAB.fterm_xcols, CAB.fterm_df = cumsets['SB'], _df('SB')
        return ContrastList( [CA, CB, CAB] )

    def _build_design_matrix(self):
        XX = [x  for _, x in self._blocks_raw()]
        X0 = self.factors[0].get_design_intercept()
        return np.hstack( XX + [X0] )

    def _validate_design(self):
        from .... exceptions import SPM1DError
        fA, fB, fS = self.factors
        for f in (fA, fB):
            if np.unique(f.A).size < 2:
                raise SPM1DError( f'Factor "{f.name}" of the "{self._testname}" design has fewer than two levels.' )
        nsubj = [np.unique(fS.A[fA.A == u]).size  for u in fA.u]
        if min(nsubj) < 2:
            raise SPM1DError( f'The "{self._testname}" design needs at least two '
                              f'subjects within every level of A; the counts are {nsubj}.' )
        if len(set(nsubj)) != 1:
            raise SPM1DError( f'The "{self._testname}" design must be balanced: the '
                              f'subject counts within each level of A are {nsubj}.' )


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model != 'iid':
            from .... exceptions import SPM1DError
            raise SPM1DError(
                f'In "{self._testname}" the effects are tested against subject-level '
                f'error terms rather than against the residual, and no '
                f'covariance correction is defined for that combination. '
                f'Pass cov_model="iid".' )
        return None


class _DesignMixed(_DesignANOVA):
    """
    Base class of designs with effects tested against subject-level error
    strata.
    """

    def _build_contrasts(self):
        from . contrasts import ContrastList
        from .... _la import rank as _rank
        cols, cumsets, ntot = self._term_layout()
        def _df(name):
            full, red = cumsets[name]
            return int( _rank(self.X[:, full]) - _rank(self.X[:, red]) )
        out = []
        for ind, (term, errterm, label) in enumerate( self._effects() ):
            cc = np.zeros( (ntot, len(cols[term])) )
            for k, j in enumerate( cols[term] ):
                cc[j, k] = 1
            c = ContrastF( cc, name=label, ind=ind )
            c.xcols       = cumsets[term]
            c.fterm_xcols = cumsets[errterm]
            c.fterm_df    = _df(errterm)
            out.append( c )
        return ContrastList( out )

    def _build_design_matrix(self):
        XX = [x  for _, x in self._terms()]
        X0 = self.factors[0].get_design_intercept()
        return np.hstack( XX + [X0] )

    def _effects(self):
        from .... exceptions import SPM1DInternalError
        raise SPM1DInternalError( f'{type(self).__name__} does not define this method' )

    def _term_layout(self):
        """
        Column indices and degrees of freedom of each term.
        """
        terms   = self._terms()
        widths  = [x.shape[1]  for _, x in terms]
        ntot    = sum(widths) + 1               # + intercept
        icept   = [ntot - 1]
        cols, cumsets, i, cum = {}, {}, 0, list(icept)
        for (name, _), w in zip(terms, widths):
            cols[name]    = list(range(i, i + w))
            cumsets[name] = (list(cum) + cols[name], list(cum))
            cum           = cum + cols[name]
            i            += w
        return cols, cumsets, ntot

    def _terms(self):
        from .... exceptions import SPM1DInternalError
        raise SPM1DInternalError( f'{type(self).__name__} does not define this method' )


    def get_variance_model(self, cov_model='unstructured'):
        if cov_model != 'iid':
            from .... exceptions import SPM1DError
            raise SPM1DError(
                f'In "{self._testname}" the effects are tested against subject-level '
                f'error strata rather than against the residual, and no '
                f'covariance correction is defined for that combination. '
                f'Pass cov_model="iid".' )
        return None


class ANOVA3ONERM(_DesignMixed):
    """
    Three-way mixed ANOVA with A and B between subjects and C within subjects.
    """

    def __init__(self, A, B, C, SUBJ):
        from . factors import FactorNestedTwoWay
        fA = Factor(A, name='A')
        fB = Factor(B, name='B')
        fC = Factor(C, name='C')
        fS = FactorNestedTwoWay(SUBJ, fA, fB, name='SUBJ')
        self.factors = [fA, fB, fC, fS]
        self._assemble()


    def _effects(self):
        return [ ('A',   'S',  self._label('A')),
                 ('B',   'S',  self._label('B')),
                 ('C',   'SC', self._label('C')),
                 ('AB',  'S',  self._label('AB')),
                 ('AC',  'SC', self._label('AC')),
                 ('BC',  'SC', self._label('BC')),
                 ('ABC', 'SC', self._label('ABC')) ]

    def _terms(self):
        fA, fB, fC, fS = self.factors
        return [ ('A',   fA.get_design_mway_main()),
                 ('B',   fB.get_design_mway_main()),
                 ('C',   fC.get_design_mway_main()),
                 ('AB',  fA.get_design_interaction(fB)),
                 ('AC',  fA.get_design_interaction(fC)),
                 ('BC',  fB.get_design_interaction(fC)),
                 ('ABC', fC.get_design_interaction_3way(fA, fB)),
                 ('S',   fS.get_design_main()),
                 ('SC',  fS.get_design_interaction(fC)) ]


class ANOVA3TWORM(_DesignMixed):
    """
    Three-way mixed ANOVA with A between subjects and B and C within subjects.
    """

    def __init__(self, A, B, C, SUBJ):
        from . factors import FactorNested
        fA = Factor(A, name='A')
        fB = Factor(B, name='B')
        fC = Factor(C, name='C')
        fS = FactorNested(SUBJ, fA, name='SUBJ')
        self.factors = [fA, fB, fC, fS]
        self._assemble()


    def _effects(self):
        return [ ('A',   'S',   self._label('A')),
                 ('B',   'SB',  self._label('B')),
                 ('C',   'SC',  self._label('C')),
                 ('AB',  'SB',  self._label('AB')),
                 ('AC',  'SC',  self._label('AC')),
                 ('BC',  'SBC', self._label('BC')),
                 ('ABC', 'SBC', self._label('ABC')) ]

    def _terms(self):
        fA, fB, fC, fS = self.factors
        return [ ('A',   fA.get_design_mway_main()),
                 ('B',   fB.get_design_mway_main()),
                 ('C',   fC.get_design_mway_main()),
                 ('S',   fS.get_design_main()),
                 ('AB',  fA.get_design_interaction(fB)),
                 ('AC',  fA.get_design_interaction(fC)),
                 ('BC',  fB.get_design_interaction(fC)),
                 ('SB',  fS.get_design_interaction(fB)),
                 ('SC',  fS.get_design_interaction(fC)),
                 ('ABC', fC.get_design_interaction_3way(fA, fB)),
                 ('SBC', fS.get_design_interaction_3way(fB, fC)) ]


class ANCOVA(_DesignANOVA):
    '''
    One-way analysis of covariance with one or more covariates. The group
    effect is tested after covariate adjustment. ``x`` is a (J,) or (J,k)
    array.
    '''

    def __init__(self, A, x):
        self.factors = [ Factor(A, name='A') ]
        x            = np.asarray(x, dtype=float)
        self.x       = x.ravel() if (x.ndim < 2) else x
        self._assemble()


    def _build_contrasts(self):
        from . contrasts import ContrastList
        k = self.factors[0].n
        n = self.X.shape[1]
        #  The contrasts are the k-1 successive group differences with zero on
        #  the covariate.
        C = np.zeros( (n, k - 1) )
        for i in range(k - 1):
            C[i,     i] =  1
            C[i + 1, i] = -1
        return ContrastList( [ ContrastF(C, name=self._label('A'), ind=0) ] )

    def _build_design_matrix(self):
        fA = self.factors[0]
        XA = fA.get_design_main()                    # one column per group
        x  = self._xmat
        xc = x - x.mean(axis=0)                      # one centered column per covariate
        return np.hstack( [XA, xc] )

    def _column_blocks(self):
        return [('A', self.factors[0].n), ('x', self.ncov)]

    def _validate_design(self):
        from .... exceptions import SPM1DError
        super()._validate_design()
        fA = self.factors[0]
        x  = self._xmat
        if x.shape[0] != fA.A.size:
            raise SPM1DError( f'The covariate has {x.shape[0]} values but the '
                              f'group labels have {fA.A.size}. These must agree.' )
        for i in range( x.shape[1] ):
            if np.ptp( x[:,i] ) == 0:
                if x.shape[1] == 1:
                    raise SPM1DError( 'The covariate does not vary. Use "anova1" instead.' )
                raise SPM1DError( f'Covariate {i} does not vary. Remove it.' )
        if x.shape[1] > 1:
            xc = x - x.mean(axis=0)
            if np.linalg.matrix_rank( xc ) < x.shape[1]:
                raise SPM1DError( 'The covariates are linearly dependent. At least one '
                                  'is a linear combination of the others. Remove it.' )

    @property
    def _xmat(self):
        '''Covariates as a ``(J, k)`` array.'''
        return self.x.reshape( self.x.shape[0], -1 )


    def get_variance_model(self, cov_model='unstructured'):
        return _cell_variance_model( self.factors, cov_model )

    @property
    def ncov(self):
        '''Number of covariates.'''
        return self._xmat.shape[1]


class ANOVA2RM(_DesignMixed):
    """
    Two-way repeated-measures ANOVA with A and B within subjects.
    """

    isrm = True

    def __init__(self, A, B, SUBJ):
        self._init_factors( A, B )
        self.factors.append( Factor(SUBJ, name='SUBJ') )
        self._assemble()


    def _effects(self):
        return [ ('A',  'SA',  self._label('A')),
                 ('B',  'SB',  self._label('B')),
                 ('AB', 'SAB', self._label('AB')) ]

    def _terms(self):
        fA, fB, fS = self.factors
        XA  = fA.get_design_mway_main()
        XB  = fB.get_design_mway_main()
        XS  = fS.get_design_main()
        XAB = _rowkron(XA, XB)
        return [ ('A',   XA),
                 ('B',   XB),
                 ('AB',  XAB),
                 ('S',   XS),
                 ('SA',  _rowkron(XS, XA)),
                 ('SB',  _rowkron(XS, XB)),
                 ('SAB', _rowkron(XS, XAB)) ]


class ANOVA3(_DesignANOVA):
    '''
    Three-way between-subject ANOVA.
    '''

    def __init__(self, A, B, C):
        self._init_factors( A, B, C )
        self._assemble()


    def _blocks(self):
        nA, nB, nC = [f.n - 1  for f in self.factors]
        return [(nA,           self._label('A')),
                (nB,           self._label('B')),
                (nC,           self._label('C')),
                (nA*nB,        self._label('AB')),
                (nA*nC,        self._label('AC')),
                (nB*nC,        self._label('BC')),
                (nA*nB*nC,     self._label('ABC'))]

    def _build_contrasts(self):
        return _block_contrasts( self.X.shape[1], self._blocks() )

    def _build_design_matrix(self):
        fA, fB, fC = self.factors
        XA, XB, XC = [f.get_design_mway_main()  for f in self.factors]
        XAB  = _rowkron(XA, XB)
        XAC  = _rowkron(XA, XC)
        XBC  = _rowkron(XB, XC)
        XABC = _rowkron(XAB, XC)
        X0   = fA.get_design_intercept()
        return np.hstack( [XA, XB, XC, XAB, XAC, XBC, XABC, X0] )

    def _column_blocks(self):
        nA, nB, nC = [f.n - 1  for f in self.factors]
        return [('A', nA), ('B', nB), ('C', nC), ('AB', nA*nB), ('AC', nA*nC), ('BC', nB*nC), ('ABC', nA*nB*nC), ('intercept', 1)]


    def get_variance_model(self, cov_model='unstructured'):
        return _cell_variance_model( self.factors, cov_model )


class ANOVA3RM(_DesignMixed):
    """
    Three-way repeated-measures ANOVA with A, B and C within subjects.
    """

    isrm = True

    def __init__(self, A, B, C, SUBJ):
        self._init_factors( A, B, C )
        self.factors.append( Factor(SUBJ, name='SUBJ') )
        self._assemble()


    def _effects(self):
        return [ ('A',   'SA',   self._label('A')),
                 ('B',   'SB',   self._label('B')),
                 ('C',   'SC',   self._label('C')),
                 ('AB',  'SAB',  self._label('AB')),
                 ('AC',  'SAC',  self._label('AC')),
                 ('BC',  'SBC',  self._label('BC')),
                 ('ABC', 'SABC', self._label('ABC')) ]

    def _terms(self):
        fA, fB, fC, fS = self.factors
        XA, XB, XC = [f.get_design_mway_main()  for f in (fA, fB, fC)]
        XS   = fS.get_design_main()
        XAB  = _rowkron(XA, XB)
        XAC  = _rowkron(XA, XC)
        XBC  = _rowkron(XB, XC)
        XABC = _rowkron(XAB, XC)
        return [ ('A',    XA),
                 ('B',    XB),
                 ('C',    XC),
                 ('AB',   XAB),
                 ('AC',   XAC),
                 ('BC',   XBC),
                 ('ABC',  XABC),
                 ('S',    XS),
                 ('SA',   _rowkron(XS, XA)),
                 ('SB',   _rowkron(XS, XB)),
                 ('SC',   _rowkron(XS, XC)),
                 ('SAB',  _rowkron(XS, XAB)),
                 ('SAC',  _rowkron(XS, XAC)),
                 ('SBC',  _rowkron(XS, XBC)),
                 ('SABC', _rowkron(XS, XABC)) ]
