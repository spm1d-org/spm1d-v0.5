
# Copyright (C) 2026  Todd Pataky

import numpy as np
from .. _results import InferenceResults0D
from . permuters import get_permuter
from . import build_permuter


def inference0d(STAT, z, alpha=0.05, dirn=0, testname=None, args=None, nperm=None, QQ=None):
    from . probcalc0d import ProbCalc0DSingleStat
    permuter = build_permuter( get_permuter(testname, 0), args, 0, None, QQ )
    permuter.dirn = dirn
    permuter.build_pdf(  nperm  )
    permuter.check_alpha( alpha )
    probcalc = ProbCalc0DSingleStat(STAT, permuter, alpha, dirn)
    zc       = probcalc.get_z_critical()
    p        = probcalc.get_p_value(z)
    extras   = dict(nperm=permuter.nperm, nuperm=int(permuter.nPermTotal), Z=np.asarray(permuter.Z))
    results  = InferenceResults0D( 'perm', STAT, z, alpha, None, dirn, zc, p, isparametric=False, extras=extras )
    return results
    


def inference0d_multi(stat, z, alpha=0.05, dirn=0, testname=None, args=None, nperm=None, QQ=None):
    """
    Permutation inference for a 0D design with more than one effect.
    """
    from . probcalc0d import ProbCalc0DMultiStat
    permuter = build_permuter( get_permuter(testname, 0), args, 0, None, QQ )
    permuter.dirn = dirn
    permuter.build_pdf(  nperm  )
    permuter.check_alpha( alpha )
    probcalc = ProbCalc0DMultiStat(stat, permuter, alpha, dirn)
    zc       = probcalc.get_z_critical()
    p        = probcalc.get_p_value(z)
    Z        = np.asarray( permuter.Z )
    return [ InferenceResults0D( 'perm', stat, float(zz), alpha, None, dirn,
                                 float(zzc), float(pp), isparametric=False,
                                 extras=dict(nperm=permuter.nperm, nuperm=int(permuter.nPermTotal), Z=Z[:, i]) )
             for i, (zz, zzc, pp) in enumerate( zip(z, zc, p) ) ]
