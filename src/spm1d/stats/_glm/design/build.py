
'''
Design builders.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np

from . import designs as _D


#  Design class and constructor roles.
#  Roles:  'factor'  a between- or within-subject grouping vector
#          'subject' the subject vector of a repeated-measures design
#          'covariate' a continuous regressor
#          'n', 'n0', 'n1'  observation counts (no variable at all)
_REGISTRY = {
    'ttest'        : (_D.TTEST,        ('n',)),
    'ttest2'       : (_D.TTEST2,       ('n0', 'n1')),
    'regress'      : (_D.REGRESS,      ('covariate',)),
    'anova1'       : (_D.ANOVA1,       ('factor',)),
    'anova1rm'     : (_D.ANOVA1RM,     ('factor', 'subject')),
    'anova2'       : (_D.ANOVA2,       ('factor', 'factor')),
    'anova2nested' : (_D.ANOVA2NESTED, ('factor', 'factor')),
    'anova2onerm'  : (_D.ANOVA2ONERM,  ('factor', 'factor', 'subject')),
    'anova2rm'     : (_D.ANOVA2RM,     ('factor', 'factor', 'subject')),
    'anova3'       : (_D.ANOVA3,       ('factor', 'factor', 'factor')),
    'anova3nested' : (_D.ANOVA3NESTED, ('factor', 'factor', 'factor')),
    'anova3onerm'  : (_D.ANOVA3ONERM,  ('factor', 'factor', 'factor', 'subject')),
    'anova3tworm'  : (_D.ANOVA3TWORM,  ('factor', 'factor', 'factor', 'subject')),
    'anova3rm'     : (_D.ANOVA3RM,     ('factor', 'factor', 'factor', 'subject')),
    'ancova'       : (_D.ANCOVA,       ('factor', 'covariate')),
}

#  within-subject factors of each repeated-measures design by position
_WITHIN = {
    'anova1rm'    : (0,),
    'anova2onerm' : (1,),
    'anova2rm'    : (0, 1),
    'anova3onerm' : (2,),
    'anova3tworm' : (1, 2),
    'anova3rm'    : (0, 1, 2),
}

#  Nested designs. Each later factor's levels are nested within the previous
#  factor's.
_NESTED = ('anova2nested', 'anova3nested')


def testnames():
    '''Design names accepted by ``from_name`` and ``DesignBuilder``.'''
    return tuple( _REGISTRY.keys() )


def _lookup(testname):
    key = str( testname ).lower()
    if key not in _REGISTRY:
        from .... exceptions import SPM1DError
        raise SPM1DError( f'unknown design "{testname}". The known designs are {", ".join(_REGISTRY)}.' )
    return key, _REGISTRY[key]


# ---------------------------------------------------------------- templates

def _balanced_factors(nlevels, n):
    '''Fully crossed factors with n observations per cell.'''
    grids = np.meshgrid( *[np.arange(k) for k in nlevels], indexing='ij' )
    cells = [g.ravel()  for g in grids]
    return [np.repeat(c, n)  for c in cells]


def from_name(testname, nlevels=None, n=None, nsubj=None):
    '''
    Balanced template design.

    :Parameters:

    - *testname* --- one of ``testnames()``
    - *nlevels* --- number of levels of each factor
    - *n* --- observations per cell (a pair of group sizes for ``ttest2``)
    - *nsubj* --- subjects per between-subject cell (repeated-measures designs)

    :Returns:

    - Design object

    :Example:

    >>> d = from_name('anova1rm', nlevels=3, nsubj=8)
    >>> d.plot()
    '''
    key, (cls, roles) = _lookup( testname )
    if key == 'ttest':
        return cls( int(n) )
    if key == 'ttest2':
        n0, n1 = (n, n) if np.isscalar(n) else tuple(n)
        return cls( int(n0), int(n1) )
    if key == 'regress':
        return cls( np.linspace(-1, 1, int(n)) )
    if key == 'ancova':
        A, = _balanced_factors( (int(nlevels),), int(n) )
        return cls( A, np.linspace(-1, 1, A.size) )

    nlevels = (nlevels,) if np.isscalar(nlevels) else tuple( int(k) for k in nlevels )
    nfac    = roles.count( 'factor' )
    if len(nlevels) != nfac:
        from .... exceptions import SPM1DError
        raise SPM1DError( f'"{key}" has {nfac} factors but nlevels has {len(nlevels)} entries.' )

    if key in _NESTED:
        #  levels of factor i are distinct within each level of factor i-1
        cells = _balanced_factors( nlevels, int(n) )
        out   = [cells[0]]
        for i in range(1, nfac):
            parent = out[-1]
            out.append( parent * nlevels[i] + cells[i] )
        return cls( *out )

    if key in _WITHIN:
        within  = _WITHIN[key]
        between = [i for i in range(nfac) if i not in within]
        nb      = [nlevels[i] for i in between]
        nw      = [nlevels[i] for i in within]
        #  subjects are nested in the between-subject cells and crossed with
        #  the within-subject factors
        bcells  = _balanced_factors( nb, int(nsubj) ) if nb else []
        nsub    = int( np.prod(nb) ) * int(nsubj) if nb else int(nsubj)
        subj    = np.arange( nsub )
        wcells  = _balanced_factors( nw, 1 )
        nwc     = wcells[0].size
        factors = {}
        for i, b in zip( between, bcells ):
            factors[i] = np.repeat( b, nwc )
        for i, w in zip( within, wcells ):
            factors[i] = np.tile( w, nsub )
        args = [factors[i] for i in range(nfac)] + [np.repeat(subj, nwc)]
        return cls( *args )

    return cls( *_balanced_factors(nlevels, int(n)) )


# ---------------------------------------------------------------- instances

class DesignBuilder(object):
    '''
    Build a design from named experimental variables.

    :Example:

    >>> b = DesignBuilder( dict(cond=A, subject=S) )
    >>> d = b.build('anova1rm', 'cond', 'subject')
    '''

    def __init__(self, variables):
        self.variables = variables

    def __getitem__(self, name):
        try:
            v = self.variables[name]
        except (KeyError, IndexError, TypeError):
            from .... exceptions import SPM1DKeyError
            raise SPM1DKeyError( f'no variable named "{name}"' )
        return np.asarray( v ).ravel()

    def build(self, testname, *names, covariate=None):
        '''
        Build the named design from named variables. *covariate*: continuous
        variable name for ``regress`` and ``ancova``.
        '''
        key, (cls, roles) = _lookup( testname )
        args, names = [], list( names )
        for role in roles:
            if role in ('factor', 'subject'):
                if not names:
                    from .... exceptions import SPM1DError
                    raise SPM1DError( f'"{key}" needs a variable for its {role}' )
                args.append( self[names.pop(0)] )
            elif role == 'covariate':
                if covariate is None:
                    from .... exceptions import SPM1DError
                    raise SPM1DError( f'"{key}" needs covariate=<name>' )
                args.append( self[covariate].astype(float) )
            elif role == 'n':
                args.append( self[names.pop(0)].size if names else _first_length(self.variables) )
            elif role in ('n0', 'n1'):
                #  ttest2 from one grouping variable, n0 and n1 being the two group sizes
                if role == 'n0':
                    g      = self[names.pop(0)]
                    u      = np.unique( g )
                    if u.size != 2:
                        from .... exceptions import SPM1DError
                        raise SPM1DError( f'"ttest2" needs a two-level grouping variable. The given variable has {u.size} levels.' )
                    args  += [int((g == u[0]).sum()), int((g == u[1]).sum())]
        if names:
            from .... exceptions import SPM1DError
            raise SPM1DError( f'"{key}" takes {len(roles)} variables, leaving {len(names)} unused ({names}).' )
        return cls( *args )


def _first_length(variables):
    for k in variables:
        return np.asarray( variables[k] ).size
    from .... exceptions import SPM1DError
    raise SPM1DError( 'no variables to take a length from' )
