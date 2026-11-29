
'''
Mauchly's test of sphericity.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np
from ... _results.diagnostics import SphericityResults0D, SphericityResults1D, SphericityResultsList
def _fwhm_bartlett(z):
    '''
    Smoothness of the sphericity statistic field estimated from the field
    itself.
    '''
    z   = np.asarray(z, dtype=float)
    sd  = z.std(ddof=1)
    if sd == 0:
        return np.inf
    z   = (z - z.mean()) / sd
    lam = np.diff(z).var(ddof=1)
    return np.inf if (lam <= 0) else float( np.sqrt( 4 * np.log(2) / lam ) )


def _mauchly_from_cov(S, d, C):
    '''
    Mauchly's chi-square statistic for one effect.
    '''
    from math import log
    p      = C.shape[1]
    SC     = C.T @ S @ C
    lam    = np.linalg.eigvalsh( SC )
    W      = np.prod( lam ) / ( lam.mean() ** p )
    W      = min( max( W, np.finfo(float).tiny ), 1.0 )
    return -( d - (2 * p**2 + p + 2) / (6 * p) ) * log( W )


def _effect_contrasts(nlevels, effect):
    '''
    Orthonormal contrast matrix of one within-subject effect.
    '''
    M = np.ones( (1, 1) )
    for i, k in enumerate( nlevels ):
        Ci = _contrast_basis( k ) if (i in effect) else np.full( (k, 1), 1.0 / np.sqrt(k) )
        M  = np.kron( M, Ci )
    return M


def _mauchly_teststat(x):
    '''
    Mauchly's test of sphericity at one node.

    x : (n, k) array of n subjects and k conditions
    '''
    from math import log
    n, k   = x.shape
    p      = k - 1
    C      = _contrast_basis( k )
    S      = C.T @ np.cov( x.T, ddof=1 ) @ C          # (p, p) covariance of the orthonormal contrasts
    lam    = np.linalg.eigvalsh( S )
    W      = np.prod( lam ) / ( lam.mean() ** p )
    W      = min( max( W, np.finfo(float).tiny ), 1.0 )
    x2     = -( n - 1 - (2 * p**2 + p + 2) / (6 * p) ) * log( W )
    return x2


def _contrast_basis(k):
    #  orthonormal basis of the contrasts (vectors orthogonal to the mean)
    Q, _ = np.linalg.qr( np.eye( k ) - 1.0 / k )
    return Q[:, :k - 1]


def _mauchly_df(k):
    p = k - 1
    return p * (p + 1) / 2 - 1


#  Below this many subjects the 1D random field correction is liberal
#  (see the note in mauchly1).
_NSUBJ_MIN_1D = 8


def mauchly1(y, A, SUBJ):
    '''
    Mauchly's test for a one-way repeated-measures design.
    '''
    uA  = np.unique(A)
    k   = uA.size
    if k < 3:
        from ... exceptions import SPM1DError
        raise SPM1DError( 'Sphericity holds trivially with two conditions. There is nothing to test.' )
    df  = _mauchly_df( k )
    if y.ndim==2:
        import rft1d
        Q   = y.shape[1]
        x   = np.dstack([y[A==a] for a in uA])
        x2  = np.asarray([_mauchly_teststat(x[:,q])  for q in range(Q)])
        #  The smoothness is the statistic field's rather than the residual
        #  field's (see _fwhm_bartlett).
        w   = _fwhm_bartlett( x2 )
        p   = rft1d.chi2.sf(x2, df, Q, w)
        out = SphericityResults1D(x2, df, p)
        out.fwhm = w
        #  The random field approximation degrades for a field this rough at
        #  very small samples.
        nsubj = y.shape[0] // k
        if nsubj < _NSUBJ_MIN_1D:
            import warnings
            from ... exceptions import SPM1DUserWarning
            from ... _settings import _user_stacklevel
            warnings.warn(
                f'The 1D sphericity test is mildly inaccurate for fewer than {_NSUBJ_MIN_1D} '
                'subjects and rough fields. Sphericity will be rejected with a false '
                'positive rate of about 0.10 when sphericity is true. Interpret these '
                'sphericity results with caution.',
                SPM1DUserWarning, stacklevel=_user_stacklevel() )
    else:
        from scipy.stats import chi2
        x   = np.vstack([y[A==a] for a in np.unique(A)]).T
        x2  = _mauchly_teststat(x)
        p   = chi2.sf(x2, df)
        out = SphericityResults0D(x2, df, p)
    return out


# Multi-factor designs give one Mauchly test per within-subject effect from
# the within-cell covariance pooled across between-subject groups (df = N - G),
# as in SPSS GLM repeated measures and R's car::Anova.


def _cells(y, within, SUBJ, between=()):
    '''
    Subject observations arranged by within-subject cell.
    '''
    from ... exceptions import SPM1DError
    within  = [ np.asarray(f) for f in within ]
    between = [ np.asarray(f) for f in between ]
    SUBJ    = np.asarray( SUBJ )
    levels  = [ np.unique(f) for f in within ]
    subj    = np.unique( SUBJ )
    ncells  = int( np.prod([u.size for u in levels]) )
    shape   = (subj.size, ncells) + tuple( y.shape[1:] )
    x       = np.full( shape, np.nan )
    import itertools
    for i, s in enumerate( subj ):
        rows = SUBJ == s
        for j, combo in enumerate( itertools.product(*levels) ):
            b = rows.copy()
            for f, v in zip( within, combo ):
                b &= (f == v)
            if b.sum() != 1:
                raise SPM1DError(
                    f'Subject {s} has {int(b.sum())} observations in within-subject cell {combo}; '
                    'the sphericity test needs exactly one observation per subject per cell.' )
            x[i, j] = y[b][0]
    group = np.zeros( subj.size, dtype=int )
    if between:
        for i, s in enumerate( subj ):
            rows = SUBJ == s
            labs = [ np.unique(f[rows]) for f in between ]
            if any( u.size != 1 for u in labs ):
                raise SPM1DError( f'Subject {s} appears in more than one level of a between-subject factor.' )
            group[i] = 0
        combos = sorted( { tuple(int(f[SUBJ == s][0]) for f in between)  for s in subj } )
        for i, s in enumerate( subj ):
            group[i] = combos.index( tuple(int(f[SUBJ == s][0]) for f in between) )
    return x, levels, group


def _pooled_cov(x, group):
    '''
    Pooled within-group covariance and its degrees of freedom.
    '''
    G   = np.unique( group )
    k   = x.shape[1]
    S   = np.zeros( (k, k) )
    d   = 0
    for g in G:
        xg = x[group == g]
        if xg.shape[0] < 2:
            continue
        S += (xg.shape[0] - 1) * np.cov( xg.T, ddof=1 )
        d += xg.shape[0] - 1
    return S / d, d


def _within_effects(names):
    '''
    All within-subject effects.
    '''
    import itertools
    out = []
    for r in range(1, len(names) + 1):
        out += [ c  for c in itertools.combinations( range(len(names)), r ) ]
    return out


def _test_effects(y, within, within_names, SUBJ, between=()):
    from ... exceptions import SPM1DError
    y          = np.asarray( y, dtype=float )
    x, levels, group = _cells( y, within, SUBJ, between )
    nlevels    = [ u.size for u in levels ]
    effects    = [ e for e in _within_effects(within_names)  if np.prod([nlevels[i] - 1 for i in e]) >= 2 ]
    if not effects:
        raise SPM1DError(
            'Sphericity holds trivially for every within-subject effect of this design '
            f'(within-subject levels {tuple(nlevels)}). There is nothing to test.' )
    names      = [ ':'.join( within_names[i] for i in e ) for e in effects ]
    CC         = [ _effect_contrasts( nlevels, e ) for e in effects ]
    dfs        = [ _mauchly_df( C.shape[1] + 1 ) for C in CC ]
    nsubj      = x.shape[0]
    G          = np.unique( group ).size
    if nsubj - G < 2:
        raise SPM1DError( f'The sphericity test needs at least two more subjects than between-subject groups (here there are {nsubj} subjects and {G} groups).' )
    if y.ndim == 2:
        import rft1d
        Q       = y.shape[1]
        results = []
        for C, df in zip( CC, dfs ):
            x2 = np.empty( Q )
            for q in range( Q ):
                S, d  = _pooled_cov( x[:, :, q], group )
                x2[q] = _mauchly_from_cov( S, d, C )
            w   = _fwhm_bartlett( x2 )
            p   = rft1d.chi2.sf( x2, df, Q, w )
            r   = SphericityResults1D( x2, df, p )
            r.fwhm = w
            results.append( r )
        if nsubj < _NSUBJ_MIN_1D:
            import warnings
            from ... exceptions import SPM1DUserWarning
            from ... _settings import _user_stacklevel
            warnings.warn(
                f'The 1D sphericity test is mildly inaccurate for fewer than {_NSUBJ_MIN_1D} '
                'subjects and rough fields. Interpret these sphericity results with caution.',
                SPM1DUserWarning, stacklevel=_user_stacklevel() )
    else:
        from scipy.stats import chi2
        S, d    = _pooled_cov( x, group )
        results = []
        for C, df in zip( CC, dfs ):
            x2 = _mauchly_from_cov( S, d, C )
            results.append( SphericityResults0D( x2, df, chi2.sf(x2, df) ) )
    for r, n in zip( results, names ):
        r.effect = n
    return SphericityResultsList( results, names )


#  Which of a repeated-measures design's experimental factors (A, B, C in
#  design order, excluding the subject factor) are within-subject. The
#  named designs take the between-subject factors first.
_WITHIN = {
    'anova1rm'    : (0,),
    'anova2rm'    : (0, 1),
    'anova2onerm' : (1,),
    'anova3rm'    : (0, 1, 2),
    'anova3onerm' : (2,),
    'anova3tworm' : (1, 2),
}


def from_design(design, y):
    '''
    Mauchly's test for an SPM's repeated-measures design.
    '''
    from ... exceptions import SPM1DError, SPM1DNotImplementedError
    name = design._testname
    if name not in _WITHIN:
        if not getattr( design, 'isrm', False ):
            raise SPM1DError( f'"{name}" is not a repeated-measures design. There is no sphericity to test.' )
        raise SPM1DNotImplementedError(
            f'Sphericity tests are not implemented for "{name}". '
            f'Implemented: {", ".join(_WITHIN)}.' )
    factors = [ f for f in design.factors if f.name != 'SUBJ' ]
    SUBJ    = [ f for f in design.factors if f.name == 'SUBJ' ][0].A
    y       = np.asarray( y, dtype=float )
    iw      = _WITHIN[name]
    within  = [ factors[i].A    for i in iw ]
    names   = [ factors[i].name for i in iw ]
    between = [ f.A  for i, f in enumerate( factors ) if i not in iw ]
    if name == 'anova1rm':
        r = mauchly1( y, within[0], SUBJ )
        r.effect = names[0]
        return r
    return _test_effects( y, within, names, SUBJ, between )
