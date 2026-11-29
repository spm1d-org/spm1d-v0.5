'''
Variance component construction. Ported from "spm_non_sphericity.m" (SPM8).
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np


class VarianceComponents(list):
    '''
    Design variance components as a labeled list of J-by-J matrices.
    '''

    def __init__(self, QQ, labels=None):
        super().__init__( QQ )
        n = len( self )
        if labels is None:
            labels = [f'Q{i}'  for i in range(n)]
        if len(labels) != n:
            from .... exceptions import SPM1DError
            raise SPM1DError( f'{n} components but {len(labels)} labels' )
        self.labels = [str(s) for s in labels]

    def __repr__(self):
        s  = f'VarianceComponents ({len(self)} components, J={self.J})\n'
        for i,label in enumerate( self.labels ):
            s += f'    {i:>3}  {label}\n'
        return s


    def isequal(self, other):
        '''
        True if the other components have identical matrices and labels.
        '''
        if not isinstance( other, list ) or len(self) != len(other):
            return False
        if isinstance( other, VarianceComponents ) and self.labels != other.labels:
            return False
        return all( np.array_equal(a, b)  for a, b in zip(self, other) )

    @property
    def J(self):
        '''Number of observations.'''
        return int( self[0].shape[0] ) if len(self) else 0

    def plot(self, ax=None, **kwdargs):
        '''
        Plot variance components (see spm1d.plot.plot_variance_components).
        '''
        from .... plot import plot_variance_components
        return plot_variance_components( self, ax=ax, **kwdargs )


def gen_vc_model(I, var, dep, names=None):
    '''
    Generate a variance component model. Modified from "spm_non_sphericity.m"
    (SPM8).

    Translated from SPM12 spm_non_sphericity.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''

    n,f   = I.shape  # observations, factors
    names = [f'F{i}'  for i in range(f)] if (names is None) else list( names )

    # variance components for factor levels
    Q, labels = [], []
    for i,A in enumerate( I.T ):
        if var[i]:
            for u in np.unique( A ):
                q = np.diag( np.asarray(A==u, dtype=int) )
                Q.append( q )
                labels.append( f'{names[i]}={u}' )

    # effects (discounting factors with dependencies) as defined by interactions
    X     = np.ones((n,1), dtype=bool)
    for i,A in enumerate( I.T ):
        if not dep[i]:
            Xi    = np.array([A==u for u in np.unique(A)]).T
            Xj    = X
            X     = np.array([  xi & xj  for xj in Xj.T  for xi in Xi.T  ]).T
    X    = np.asarray(X, dtype=int)


    # dependencies among repeated measures created by the Hadamard product
    nx = X.shape[1]
    for i,A in enumerate( I.T ):
        if dep[i]:
            a = np.array([A==u for u in np.unique(A)]).T
            P = a @ a.T

            for ii in range(nx):
                for iii in range(ii+1, nx):
                    q = (  (X[:,[ii]] @ X[:,[iii]].T) + (X[:,[iii]] @ X[:,[ii]].T)) * P
                    Q.append( q  )
                    labels.append( f'{names[i]}:c{ii}~c{iii}' )

    if len(Q) == 0:
        Q, labels = [np.eye(n)], ['iid']

    return VarianceComponents( Q, labels )
