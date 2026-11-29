'''
Equal variance tests: Bartlett's test for between-subject designs and Box's M
test for mixed designs.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np
from . spher import _fwhm_bartlett, _cells
from ... _results.diagnostics import EqVarResults0D, EqVarResults1D
def _bartlett(ss, nu):
    '''
    Bartlett's test statistic (Bartlett 1937).
    '''
    ss, nu = np.asarray(ss, dtype=float), np.asarray(nu, dtype=float)
    k      = ss.size
    n      = nu.sum()
    sp     = (nu * ss).sum() / n
    with np.errstate(divide='ignore', invalid='ignore'):
        T  = n * np.log(sp) - (nu * np.log(ss)).sum()
    C      = 1 + ( (1 / nu).sum() - 1 / n ) / ( 3 * (k - 1) )
    return float( T / C )


def _boxm(SS, nu):
    '''
    Box's M test statistic (Box 1949).
    '''
    SS  = [ np.asarray(S, dtype=float) for S in SS ]
    nu  = np.asarray(nu, dtype=float)
    G   = len( SS )
    k   = SS[0].shape[0]
    n   = nu.sum()
    Sp  = sum( v * S  for v, S in zip(nu, SS) ) / n
    ld  = lambda S: np.linalg.slogdet( S )[1]
    M   = n * ld( Sp ) - sum( v * ld( S )  for v, S in zip(nu, SS) )
    c   = ( (1 / nu).sum() - 1 / n ) * (2 * k**2 + 3 * k - 1) / ( 6 * (k + 1) * (G - 1) )
    return float( (1 - c) * M )


def _group_labels(factors):
    '''Cell label for each observation.'''
    factors = [ np.asarray(f) for f in factors ]
    keys    = list( zip( *factors ) )
    cells   = sorted( set(keys) )
    return np.array( [ cells.index(k) for k in keys ] ), len( cells )


def _finish(x2, df):
    '''
    Package a chi-square statistic as a result object.
    '''
    if np.ndim( x2 ) == 1:
        import rft1d
        x2  = np.asarray( x2, dtype=float )
        w   = _fwhm_bartlett( x2 )
        p   = rft1d.chi2.sf( x2, df, x2.size, w )
        out = EqVarResults1D( x2, df, p )
        out.fwhm = w
        return out
    from scipy.stats import chi2
    return EqVarResults0D( float(x2), df, float(chi2.sf(x2, df)) )


def _bartlett_cells(y, factors, x=None):
    '''
    Bartlett's test over between-subject factor cells.
    '''
    from ... exceptions import SPM1DError
    y      = np.asarray( y, dtype=float )
    g, k   = _group_labels( factors )
    if k < 2:
        raise SPM1DError( 'The equal-variance test needs at least two between-subject groups (cells).' )
    ss, nu = [], []
    for i in range( k ):
        yi = y[g == i]
        if x is None:
            r  = yi - yi.mean( axis=0 )
            d  = yi.shape[0] - 1
        else:
            xi = np.asarray( x, dtype=float )[g == i].reshape( yi.shape[0], -1 )
            X  = np.column_stack( [np.ones(yi.shape[0]), xi - xi.mean(axis=0)] )
            b  = np.linalg.lstsq( X, yi, rcond=None )[0]
            r  = yi - X @ b
            d  = yi.shape[0] - X.shape[1]
        if d < 1:
            raise SPM1DError( f'Cell {i} has {yi.shape[0]} observations; each cell needs at least {2 if x is None else 2 + X.shape[1] - 1} to estimate its variance.' )
        ss.append( (r**2).sum( axis=0 ) / d )
        nu.append( d )
    ss  = np.array( ss )            # (k,) or (k, Q)
    nu  = np.array( nu, dtype=float )
    df  = k - 1
    if ss.ndim == 1:
        return _finish( _bartlett(ss, nu), df )
    x2  = np.array( [ _bartlett( ss[:, q], nu ) for q in range( ss.shape[1] ) ] )
    return _finish( x2, df )


def _boxm_mixed(y, between, within, SUBJ):
    '''Box's M over the between-subject groups of a mixed design.'''
    from ... exceptions import SPM1DError
    y          = np.asarray( y, dtype=float )
    x, levels, group = _cells( y, within, SUBJ, between )
    k          = x.shape[1]
    G          = np.unique( group ).size
    if G < 2:
        raise SPM1DError( 'The equal-covariance test needs at least two between-subject groups.' )
    ns         = [ int((group == g).sum()) for g in range(G) ]
    if min( ns ) <= k:
        raise SPM1DError( f'Each between-subject group needs more subjects than within-subject cells ({k}); group sizes are {ns}.' )
    nu         = np.array( ns, dtype=float ) - 1
    df         = int( (G - 1) * k * (k + 1) / 2 )
    if y.ndim == 1:
        SS = [ np.cov( x[group == g].T, ddof=1 ) for g in range(G) ]
        return _finish( _boxm(SS, nu), df )
    Q  = y.shape[1]
    x2 = np.empty( Q )
    for q in range( Q ):
        SS    = [ np.cov( x[group == g, :, q].T, ddof=1 ) for g in range(G) ]
        x2[q] = _boxm( SS, nu )
    return _finish( x2, df )


#  No between-subject groups and therefore no group variances to compare.
_NO_GROUPS  = ('ttest', 'ttest_paired', 'regress', 'anova1rm', 'anova2rm', 'anova3rm',
               'hotellings', 'hotellings_paired', 'cca')
#  Between-subject designs use Bartlett's test over the cells of all factors.
#  The covariates of an ANCOVA are partialled out within each cell.
_BARTLETT   = ('ttest2', 'anova1', 'anova2', 'anova3', 'anova2nested', 'anova3nested', 'ancova')
#  Mixed designs use Box's M over the between-subject groups. The indices are
#  those of the between-subject factors among A, B, C (design order). The rest
#  are within-subject.
_BOXM       = { 'anova2onerm': (0,), 'anova3onerm': (0, 1), 'anova3tworm': (0,) }
IMPLEMENTED = _BARTLETT + tuple( _BOXM ) + ('formula',)


def from_design(design, y):
    '''
    Equal variance test for an SPM's design.
    '''
    from ... exceptions import SPM1DError, SPM1DNotImplementedError
    name = design._testname
    y    = np.asarray( y, dtype=float )
    if name in _NO_GROUPS:
        raise SPM1DError( f'"{name}" has no between-subject groups. There are no group variances to compare.' )
    if name == 'formula':
        factors = list( getattr( design, 'factors', [] ) )
        if not factors:
            raise SPM1DError( f'"{name}" has no between-subject groups. There are no group variances to compare.' )
        cov = getattr( design, 'covariates', {} )
        x   = np.column_stack( list( cov.values() ) ) if cov else None
        return _bartlett_cells( y, [ f.A for f in factors ], x )
    if name in _BARTLETT:
        if name == 'ttest2':
            factors = [ np.asarray( design.X ).argmax( axis=1 ) ]
        else:
            factors = [ f.A for f in design.factors if f.name != 'SUBJ' ]
        return _bartlett_cells( y, factors, getattr( design, 'x', None ) )
    if name in _BOXM:
        factors = [ f for f in design.factors if f.name != 'SUBJ' ]
        SUBJ    = [ f for f in design.factors if f.name == 'SUBJ' ][0].A
        ib      = _BOXM[name]
        between = [ factors[i].A  for i in ib ]
        within  = [ f.A  for i, f in enumerate( factors ) if i not in ib ]
        return _boxm_mixed( y, between, within, SUBJ )
    raise SPM1DNotImplementedError(
        f'Equal-variance tests are not implemented for "{name}". '
        f'Implemented: {", ".join(IMPLEMENTED)}.' )
