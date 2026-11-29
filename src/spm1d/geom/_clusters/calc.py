
'''
Cluster calculator.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np
from . cluster import Cluster
from . lst import ClusterList
from .. _label import bwlabel


class _SignedClusterCalculator(object):
    def __init__(self, z, u, sign=1):
        self.L             = None                  # labeled domain
        self.clusters      = []                    # list of cluster objects
        self.sign          = sign                  # inference direction (-1 or +1)
        self.n             = None                  # number of clusters 
        self.x             = np.arange( z.size )   # domain position
        self.z             = z                     # test stat
        self.u             = u                     # (critical) threshold
        if sign==-1:
            self.u         *= -1

    def assemble_clusters(self):
        for i in range(self.n):
            b     = self.L == (i+1)
            c     = Cluster(self.x[b], self.z[b], self.u, sign=self.sign)
            self.clusters.append( c )

    def _interp(self):
        for c in self.clusters:
            c._interp(self.z)
    
    def label(self):
        b        = (self.z >= self.u) if (self.sign==1) else (self.z <= self.u)
        L,n      = bwlabel(b)
        self.L   = L
        self.n   = n

class _SignedClusterCalculatorMasked( _SignedClusterCalculator ):
    
    def label(self):
        msk,zz   = self.z.mask, self.z.data
        b        = (zz >= self.u) if (self.sign==1) else (zz <= self.u)
        b[msk]   = False
        L,n      = bwlabel(b)
        self.L   = L
        self.n   = n


class ClusterCalculator(object):
    '''
    Identifies suprathreshold clusters.
    '''

    def __init__(self, z, u, dirn=0):
        self.dirn     = dirn
        self.z        = z
        self.u        = u
        self.calcpos  = None
        self.calcneg  = None
        self.clusters = None
        self._init_calculators()


    def _init_calculators(self):
        CalculatorClass = _SignedClusterCalculatorMasked if np.ma.is_masked(self.z) else _SignedClusterCalculator
        if self.dirn == 0:
            self.calcpos = CalculatorClass(self.z, self.u, sign=1)
            self.calcneg = CalculatorClass(self.z, self.u, sign=-1)
        elif self.dirn == 1:
            self.calcpos = CalculatorClass(self.z, self.u, sign=1)
        elif self.dirn == -1:
            self.calcneg = CalculatorClass(self.z, self.u, sign=-1)


    def assemble_clusters(self):
        c0,c1 = [],[]
        if self.calcpos is not None:
            self.calcpos.assemble_clusters()
            c0 = self.calcpos.clusters
        if self.calcneg is not None:
            self.calcneg.assemble_clusters()
            c1 = self.calcneg.clusters
        self.clusters = ClusterList( c0 + c1 ).sort()

    def _interp(self):
        for c in self.clusters:
            c._interp(self.z)

    def label(self):
        if self.calcpos is not None:
            self.calcpos.label()
        if self.calcneg is not None:
            self.calcneg.label()


def assemble_clusters(z, zc, dirn=0, circular=False):
    '''
    Suprathreshold clusters of a test statistic field.

    :Parameters:

    - *z* --- (Q,) test statistic field
    - *zc* --- critical threshold
    - *dirn* --- direction: 0 (two-tailed, default), +1 or -1
    - *circular* --- True for circular domains

    :Returns:

    - **ClusterList** sorted by position

    :Example:

        >>> clusters = spm1d.geom.assemble_clusters( z, 3.5, dirn=0 )
    '''
    calc = ClusterCalculator(z, zc, dirn=dirn)
    calc.label()
    calc.assemble_clusters()
    calc._interp()
    clusters = calc.clusters
    if circular:
        clusters._wrap()
    return clusters
