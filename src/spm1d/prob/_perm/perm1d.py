

# Copyright (C) 2026  Todd Pataky

import numpy as np
from .. _results import InferenceResults1D
from . permuters import get_permuter
from . import build_permuter
from ... geom import assemble_clusters
from ... geom._clusters import ClusterList


def inference1d_multi(STAT, z, alpha=0.05, dirn=0, testname=None, args=None, nperm=None, circular=False, cluster_metric='MaxClusterExtent', roi=None, QQ=None):
    from . probcalc1d import ProbCalc1DMultiStat
    permuter  = build_permuter( get_permuter(testname, 1), args, 1, roi, QQ )
    permuter.dirn = dirn
    permuter.build_pdf(  nperm  )
    permuter.check_alpha( alpha )
    probcalc = ProbCalc1DMultiStat(STAT, permuter, z, alpha, dirn)
    zc       = probcalc.get_z_critical()

    if probcalc.anyh0rejected:
        permuter.set_metric( cluster_metric )
        permuter.build_secondary_pdfs( zc, circular )

    #  Secondary PDFs exist only if something was rejected. Otherwise Z2 and C2
    #  are absent or None.
    _n  = len(z)
    def _or_none(name):
        x = getattr(permuter, name, None)
        return [None] * _n  if (x is None) else x
    Z2s    = _or_none('Z2')
    Z2mins = _or_none('Z2min')
    C2s    = _or_none('C2')
    Z      = np.asarray( permuter.Z )

    results = []
    for i,(zz,zzc,Z2,Z2min,C2) in enumerate( zip(z , zc, Z2s, Z2mins, C2s) ):
        if zz.max() > zzc:
            clusters = assemble_clusters(zz, zzc, dirn=1, circular=circular)
            clusters = probcalc.cluster_inference( Z2, clusters )
            p_set    = probcalc.setlevel_inference( Z2min, C2, clusters )
        else:
            clusters = ClusterList( [] )
            p_set    = None

        p_point = probcalc.get_p_point( i )
        extras  = dict(nperm=permuter.nperm, nuperm=int(permuter.nPermTotal), Z=Z[:, i], Z2=Z2)
        res     = InferenceResults1D( 'perm', STAT, zz, alpha, None, dirn, zzc,
                                      p_set, clusters, p_point,
                                      isparametric=False, extras=extras )
        results.append( res )


    return results


def inference1d(STAT, z, alpha=0.05, dirn=0, testname=None, args=None, nperm=None, circular=False, cluster_metric='MaxClusterExtent', roi=None, QQ=None):
    from . probcalc1d import ProbCalc1DSingleStat
    # The search region is applied by _Permuter1D._set_roi. Every permuted
    # field is masked within the region.
    permuter  = build_permuter( get_permuter(testname, 1), args, 1, roi, QQ )
    #  The direction must be set before the PDF is built because a two-tailed
    #  primary null is the field maximum of |z| (permuters._fold_and_max).
    permuter.dirn = dirn
    permuter.build_pdf(  nperm  )
    permuter.check_alpha( alpha )
    probcalc = ProbCalc1DSingleStat(STAT, permuter, z, alpha, dirn)
    zc       = probcalc.get_z_critical()

    if probcalc.h0rejected:
        permuter.set_metric( cluster_metric )
        permuter.build_secondary_pdf( zc, circular )
        clusters = assemble_clusters(z, zc, dirn=dirn, circular=circular)
        clusters = probcalc.cluster_inference( clusters, metric_type=permuter.metric.single_cluster_metric_label )
        p_set    = probcalc.setlevel_inference( clusters )
        
        
        
        
    else:
        clusters = ClusterList( [] )
        p_set    = None


    
    
    p_point  = probcalc.get_p_point()
    
    

    extras   = dict(nperm=permuter.nperm, nuperm=int(permuter.nPermTotal), Z=np.asarray(permuter.Z), Z2=getattr(permuter, 'Z2', None))
    results  = InferenceResults1D('perm', STAT, z, alpha, None, dirn, zc, p_set, clusters, p_point, isparametric=False, extras=extras)

    
    return results
