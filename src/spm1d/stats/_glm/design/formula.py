
'''
Designs from model formulas parsed by the ``formulaic`` package.

=====================  ======================
===================================
formula                ``subject=``            design
=====================  ======================
===================================
``'A'``                                        one-way ANOVA
``'A'``                within                  one-way repeated-measures ANOVA
``'A * B'``                                    two-way ANOVA
``'A * B'``            both within             two-way repeated-measures ANOVA
``'A * B'``            B within                two-way ANOVA, repeated measures
on B
``'A / B'``                                    two-way nested ANOVA (B within
A)
``'A * B * C'``                                three-way ANOVA (and its rm
variants)
``'A / B / C'``                                three-way nested ANOVA
``'A + x'``                                    one-way ANCOVA
``'x'``                                        linear regression
=====================  ======================
===================================

Other formulas build a general fixed-effects design with one F contrast per
term (independent observations only).
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np
from . import designs as _D
from . factors import Factor


def _SPM1DError(msg):
    from .... exceptions import SPM1DError
    return SPM1DError( msg )


# ------------------------------------------------------------------ parsing

def _parse(formula):
    '''
    Parse a formula. Returns terms as tuples of variable names and the response
    name if present, otherwise None.
    '''
    import formulaic                  # imported on first use because it is slow to import
    f    = formulaic.Formula( str(formula) )
    lhs  = None
    if hasattr( f, 'rhs' ):
        lhs_terms = [ tuple(str(x.expr) for x in t.factors)  for t in f.lhs ]
        if len(lhs_terms) != 1 or len(lhs_terms[0]) != 1:
            raise _SPM1DError( f'the response side of "{formula}" must be a single variable name' )
        lhs = lhs_terms[0][0]
        rhs = f.rhs
    else:
        rhs = f
    terms = []
    for t in rhs:
        names = tuple( str(x.expr) for x in t.factors )
        if names in (('1',), ('0',)):
            continue
        terms.append( names )
    if not terms:
        raise _SPM1DError( f'the formula "{formula}" contains no effects' )
    return terms, lhs


def _strip_C(name):
    '''
    Strip a ``C()`` wrapper. "C(A)" gives ("A", True) and "A" gives ("A",
    False).
    '''
    s = name.strip()
    if s.startswith('C(') and s.endswith(')'):
        return s[2:-1].strip(), True
    return s, False


def _is_factor(values, forced):
    if forced:
        return True
    a = np.asarray( values )
    if a.dtype.kind in 'biuUSO':
        return True
    if a.dtype.kind == 'f':
        return False
    raise _SPM1DError( f'a variable of dtype {a.dtype} cannot be classified as a factor or a covariate' )


def _as_factor_levels(values):
    '''
    Integer level codes in order of first appearance.
    '''
    a = np.asarray( values ).ravel()
    if a.dtype.kind in 'iub':
        return a.astype( int )
    _, idx, inv = np.unique( a, return_index=True, return_inverse=True )
    order = np.argsort( idx )
    remap = np.empty_like( order )
    remap[order] = np.arange( order.size )
    return remap[ inv ].astype( int )


class _Variables:
    '''Formula variables resolved against data.'''

    def __init__(self, terms, data):
        self.factors    = {}      # name -> (J,) int levels
        self.covariates = {}      # name -> (J,) float
        self.order      = []      # variable names in order of first appearance
        for t in terms:
            for raw in t:
                name, forced = _strip_C( raw )
                if name in self.factors or name in self.covariates:
                    continue
                if name not in data:
                    raise _SPM1DError( f'the formula contains "{name}" but data has no such variable. The variables in data are {", ".join(map(str, data.keys()))}.' )
                if _is_factor( data[name], forced ):
                    self.factors[name] = _as_factor_levels( data[name] )
                else:
                    self.covariates[name] = np.asarray( data[name], dtype=float ).ravel()
                self.order.append( name )
        J = { v.size for v in list(self.factors.values()) + list(self.covariates.values()) }
        if len(J) != 1:
            raise _SPM1DError( f'the variables have different lengths: {sorted(J)}' )
        self.J = J.pop()
        #  Terms are stored with C() stripped so that "C(A)" and "A" are the
        #  same term.
        self.terms = [ tuple( _strip_C(r)[0] for r in t )  for t in terms ]


# --------------------------------------------------------- named designs

def _within_between(vars_, subject):
    '''
    Identify the within-subject factors.
    '''
    S       = _as_factor_levels( subject )
    within  = []
    for name, A in vars_.factors.items():
        n_per_subject = [ np.unique( A[S == s] ).size  for s in np.unique(S) ]
        if all( n == 1 for n in n_per_subject ):
            within.append( False )
        elif all( n > 1 for n in n_per_subject ):
            within.append( True )
        else:
            raise _SPM1DError( f'factor "{name}" is within-subject for some subjects and between-subject for others. That is not supported' )
    return S, dict( zip(vars_.factors, within) )


def _match_named(vars_, subject):
    '''
    Named design described by a formula as (design, description) if present,
    otherwise None.
    '''
    F     = list( vars_.factors )
    V     = list( vars_.covariates )
    terms = set( vars_.terms )

    def full_factorial(names):
        from itertools import combinations
        out = set()
        for r in range(1, len(names) + 1):
            for c in combinations(names, r):
                out.add( tuple(c) )
        return out

    def nested_chain(names):
        return { tuple(names[:i + 1])  for i in range(len(names)) }

    def named(design, name):
        #  The design's factors take the formula's variable names so that every
        #  label reads as the user wrote it.
        if F:
            design._rename_factors( F )
        design.variables = tuple( F )
        return design, name

    if subject is None:
        if len(F) == 0 and len(V) == 1 and terms == {(V[0],)}:
            return named( _D.REGRESS( vars_.covariates[V[0]] ), 'regress' )
        if len(F) == 1 and len(V) == 1 and terms == {(F[0],), (V[0],)}:
            return named( _D.ANCOVA( vars_.factors[F[0]], vars_.covariates[V[0]] ), 'ancova' )
        if V:
            return None, None
        if len(F) == 1 and terms == {(F[0],)}:
            return named( _D.ANOVA1( vars_.factors[F[0]] ), 'anova1' )
        if len(F) == 2:
            A, B = ( vars_.factors[n] for n in F )
            if terms == full_factorial( F ):
                return named( _D.ANOVA2( A, B ), 'anova2' )
            if terms == nested_chain( F ):
                return named( _D.ANOVA2NESTED( A, B ), 'anova2nested' )
        if len(F) == 3:
            A, B, C = ( vars_.factors[n] for n in F )
            if terms == full_factorial( F ):
                return named( _D.ANOVA3( A, B, C ), 'anova3' )
            if terms == nested_chain( F ):
                return named( _D.ANOVA3NESTED( A, B, C ), 'anova3nested' )
        return None, None

    #  Repeated measures: a full factorial of one to three factors without
    #  covariates.
    if V or not F or terms != full_factorial( F ):
        return None, None
    S, within = _within_between( vars_, subject )
    between   = [ n for n in F if not within[n] ]
    withins   = [ n for n in F if within[n] ]
    if not withins:
        return None, None
    order = between + withins            # the named designs take between-subject factors first
    AA    = [ vars_.factors[n] for n in order ]
    key   = (len(between), len(withins))
    table = {
        (0, 1): (_D.ANOVA1RM,    'anova1rm'),
        (0, 2): (_D.ANOVA2RM,    'anova2rm'),
        (1, 1): (_D.ANOVA2ONERM, 'anova2onerm'),
        (0, 3): (_D.ANOVA3RM,    'anova3rm'),
        (2, 1): (_D.ANOVA3ONERM, 'anova3onerm'),
        (1, 2): (_D.ANOVA3TWORM, 'anova3tworm'),
    }
    if key not in table:
        return None, None
    cls, name = table[key]
    design    = cls( *AA, S )
    #  The named designs take between-subject factors first. The factors are
    #  then named after the variables in that order.
    design._rename_factors( order )
    design.variables = tuple( order )
    return design, name


# ------------------------------------------------------- general designs

def _deviation_columns(A):
    '''(k-1) sum-to-zero columns for a factor with levels 0..k-1.'''
    u = np.unique( A )
    k = u.size
    X = np.zeros( (A.size, k - 1) )
    for i in range(k - 1):
        X[A == u[i], i] = 1.0
    X[A == u[-1], :] = -1.0
    return X


def _general_design(vars_, formula):
    from . contrasts import ContrastF, ContrastList
    J        = vars_.J
    cols     = { n: _deviation_columns(A)  for n, A in vars_.factors.items() }
    cols.update( { n: (x - x.mean()).reshape(-1, 1)  for n, x in vars_.covariates.items() } )
    blocks   = [('intercept', 1)]
    XX       = [ np.ones((J, 1)) ]
    for t in vars_.terms:
        X = cols[t[0]]
        for n in t[1:]:
            Y = cols[n]
            X = np.hstack( [ X[:, [i]] * Y  for i in range(X.shape[1]) ] )
        XX.append( X )
        blocks.append( (':'.join(t), X.shape[1]) )
    X = np.hstack( XX )
    contrasts, i0 = [], 1
    for k, (name, w) in enumerate( blocks[1:] ):
        C = np.zeros( (X.shape[1], w) )
        C[i0:i0 + w, :] = np.eye( w )
        i0 += w
        t   = vars_.terms[k]
        #  A factor term is labeled "Main A". An interaction is labeled
        #  "Interaction A:B". A covariate term is labeled by its bare variable
        #  name just as cca and regress label theirs.
        label = ( 'Main %s' % t[0] ) if len(t) == 1 else ( 'Interaction %s' % ':'.join(t) )
        if len(t) == 1 and t[0] in vars_.covariates:
            label = t[0]
        contrasts.append( ContrastF( C, name=label, ind=k ) )
    design            = _D.FORMULA.__new__( _D.FORMULA )
    design.formula    = str( formula )
    design.factors    = [ Factor(A, name=n)  for n, A in vars_.factors.items() ]
    design.covariates = dict( vars_.covariates )
    design._blocks    = blocks
    design.X          = X
    design.contrasts  = ContrastList( contrasts )
    design.df0        = design._calculate_unadjusted_df()
    return design


# ------------------------------------------------------------------ public

def from_formula(formula, data, subject=None):
    '''
    Build a design from a formula and a mapping of variable names to arrays.

    :Parameters:

    - *formula* --- model formula such as ``'A * B + x'``
    - *data* --- mapping from variable names to arrays (e.g., a dict)
    - *subject* --- name of the subject variable for repeated-measures designs,
      otherwise None

    :Returns:

    - Design object

    :Example:

    >>> design = from_formula( 'A * B', dict(A=A, B=B), subject='SUBJ' )
    '''
    terms, _ = _parse( formula )
    vars_    = _Variables( terms, data )
    if isinstance( subject, str ):
        if subject not in data:
            raise _SPM1DError( f'subject="{subject}" is not a variable in data' )
        subject = data[subject]
    if subject is not None:
        subject = np.asarray( subject ).ravel()
        if subject.size != vars_.J:
            raise _SPM1DError( f'the subject variable has {subject.size} values but the model variables have {vars_.J}' )
    design, name = _match_named( vars_, subject )
    if design is not None:
        if not hasattr( design, 'variables' ):
            design.variables = tuple( vars_.order )
        return design
    if subject is not None:
        raise _SPM1DError(
            f'the formula "{formula}" with a subject variable is not one of the '
            'repeated-measures designs spm1d fits (a full factorial of one to '
            'three factors, no covariates, with at least one within-subject '
            'factor). Remove subject= to fit the fixed '
            'effects on independent observations, or reduce the model to a '
            'named design.' )
    return _general_design( vars_, formula )


def response(formula, data):
    '''
    Response array named on the formula's left-hand side if present, otherwise
    None.
    '''
    _, lhs = _parse( formula )
    if lhs is None:
        return None
    if lhs not in data:
        raise _SPM1DError( f'the response "{lhs}" in the formula is not a variable in data' )
    return np.asarray( data[lhs] )
