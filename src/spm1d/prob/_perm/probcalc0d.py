

# Copyright (C) 2026  Todd Pataky

import numpy as np


def critical_value(Z, alpha):
    '''Midpoint below the largest k = floor(alpha * nperm) permutation values.'''
    Z = np.sort( Z, axis=0 )
    k = int( np.floor( alpha * Z.shape[0] + 1e-9 ) )
    return 0.5 * ( Z[-k] + Z[-(k + 1)] )


class ProbCalc0DSingleStat(object):
    def __init__(self, stat, permuter, alpha=0.05, dirn=0):
        self.STAT      = stat
        self.permuter  = permuter
        self.alpha     = alpha
        self.dirn      = dirn


    def get_p_value(self, z):
        Z,dirn     = self.permuter.Z, self.dirn
        if self.STAT=='T':
            if dirn == 0:
                p  = ( np.abs(Z) > abs(z) ).mean()
            elif dirn in [1,None]:
                p  = ( Z > z ).mean()
            else:
                p  = ( Z < z ).mean()
        else:
            p      = ( Z > z ).mean()
        return p


    def get_z_critical(self):
        """
        Critical value of the permutation distribution. Two-tailed form for t
        statistics only.
        """
        a, dirn, Z = self.alpha, self.dirn, self.permuter.Z
        if (self.STAT == 'T') and (dirn == 0):
            zc    = critical_value( np.abs(Z), a )
        elif (self.STAT == 'T') and (dirn == -1):
            zc    = critical_value( -Z, a )
        else:
            zc    = critical_value( Z, a )
        return zc


class ProbCalc0DMultiStat(ProbCalc0DSingleStat):

    def get_p_value(self, z):
        p      = ( self.permuter.Z > z ).mean(axis=0)
        return p

    def get_z_critical(self):
        zc       = critical_value( self.permuter.Z, self.alpha )
        return zc