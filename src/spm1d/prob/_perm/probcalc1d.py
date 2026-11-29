

# Copyright (C) 2026  Todd Pataky

import numpy as np


class ProbCalc1DSingleStat(object):
    def __init__(self, stat, permuter, z, alpha=0.05, dirn=0):
        self.STAT      = stat
        self.permuter  = permuter
        self.alpha     = alpha
        self.dirn      = dirn
        self.z         = z


    def _p_point(self, z, Z, h0rejected=None):
        from .. _general import z_corrected_dirn
        _z       = z_corrected_dirn(z, self.dirn)
        # Iterating a masked array hands the comparison a masked element and
        # numpy converts that to nan with a warning. Masked nodes are therefore
        # skipped and restored afterwards.
        inroi    = np.logical_not( np.ma.getmaskarray(_z) ) if np.ma.is_masked(_z) else None
        zz_      = np.asarray( np.ma.getdata(_z) ) if (inroi is None) else np.asarray( np.ma.getdata(_z) )[inroi]
        p_point  = np.array([(Z > zz).mean() for zz in zz_])
        #  No factor of two for a two-tailed test. The primary PDF is the field
        #  maximum of |z| and already counts both tails.
        p_point  = self.clamp_p_point(p_point, h0rejected)
        if inroi is not None:
            p        = np.ma.masked_all( inroi.size )
            p[inroi] = p_point
            p_point  = p
        return p_point


    def clamp_p_cluster(self, p):
        '''
        Clamp upcrossing p-values to the range (minp, alpha) where minp is
        1/nperm.
        '''
        return max(min(p, self.alpha), self.minp)

    def clamp_p_point(self, p, h0rejected=None):
        '''
        Clamp point-level p values to (minp, alpha) if h0 is rejected and to
        (alpha, 1) otherwise. minp is 1/nperm.
        '''
        if (self.h0rejected if (h0rejected is None) else h0rejected):
            p = [min(pp, self.alpha)  for pp in p]
            p = [max(pp, self.minp)   for pp in p]
        else:
            p = [max(pp, self.alpha)  for pp in p]
        return np.array(p)

    def cluster_inference(self, clusters, metric_type=''):
        '''
        Cluster-level p values.
        '''
        Z2    = self.permuter.Z2
        for i,c in enumerate(clusters):
            x = self.permuter.metric.get_single_cluster_metric( c )
            p = (Z2 > x).mean()
            p = self.clamp_p_cluster(p)
            clusters[i] = c._as_inference_cluster( x, p, metric_type=metric_type )
        return clusters

    def get_p_point(self):
        '''
        Point-level p values.
        '''
        return self._p_point( self.z, self.permuter.Z )

    def get_z_critical(self):
        """
        Critical value of the permutation distribution.
        """
        a, Z    = self.alpha, self.permuter.Z
        zc      = np.percentile(Z, 100 * (1 - a), method='midpoint')
        self.zc = zc
        return zc

    @property
    def h0rejected(self):
        # np.ma max/min ignore masked nodes.
        if self.dirn==0:
            h   = np.abs(self.z).max() > self.zc
        elif self.dirn in [1,None]:
            h   = self.z.max() > self.zc
        else:
            h   = self.z.min() < -self.zc
        return h

    @property
    def minp(self):
        return 1 / self.permuter.nperm_actual

    def setlevel_inference(self, clusters):
        '''
        Set-level inference.
        '''
        #  Z2min and C2 are built in the same pass as Z2
        #  (_Permuter1D.build_secondary_pdf). No factor of two, as in
        #  cluster_inference.
        Z2min,C2 = self.permuter.Z2min, self.permuter.C2
        c      = len( clusters )
        k      = min([self.permuter.metric.get_single_cluster_metric( c )  for c in clusters])
        p      = ((C2>=c) & (Z2min>k)).mean()
        p      = self.clamp_p_cluster(p)
        return p


class ProbCalc1DMultiStat(ProbCalc1DSingleStat):
    pass

    @property
    def anyh0rejected(self):
        for zz,zzc in zip(self.z, self.zc):
            h = zz.max() > zzc
            if h:
                break
        return h

    def clamp_p_zmax(self, p, i):
        '''
        Clamp field maximum p values to (minp, alpha) if h0 is rejected and to
        (alpha, 1) otherwise. minp is 1/nperm.
        '''
        if self.thish0rejected(i):
            p = max(min(p, self.alpha), self.minp)
        else:
            p = max(p, self.alpha)
        return p

    def cluster_inference(self, Z2, clusters, metric_type=''):
        for i,c in enumerate(clusters):
            x = self.permuter.metric.get_single_cluster_metric( c )
            p = (Z2 > x).mean()
            p = self.clamp_p_cluster(p)
            clusters[i] = c._as_inference_cluster( x, p, metric_type=metric_type )
        return clusters

    def get_p_point(self, i):
        '''
        Point-level p values for one effect.
        '''
        return self._p_point( self.z[i], self.permuter.Z[:,i],
                              h0rejected=self.thish0rejected(i) )

    def get_p_zmax(self, i):
        '''
        P value of the field maximum.
        '''
        z,Z    = self.z[i], self.permuter.Z[:,i]
        p      = ( Z > z.max() ).mean()
        p      = self.clamp_p_zmax(p, i)
        return p

    def get_z_critical(self):
        perc     = 100*(1-self.alpha)
        zc       = np.percentile(self.permuter.Z, perc, method='midpoint', axis=0)
        self.zc  = zc
        return zc

    def setlevel_inference(self, Z2min, C2, clusters):
        '''
        Set-level inference for one effect.
        '''
        c      = len( clusters )
        k      = min([self.permuter.metric.get_single_cluster_metric( c )  for c in clusters])
        p      = ((C2>=c) & (Z2min>k)).mean()
        p      = self.clamp_p_cluster(p)
        return p

    def thish0rejected(self, i):
        return self.z[i].max() > self.zc[i]