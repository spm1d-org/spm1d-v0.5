

'''
Utilities for comparing results with spm1d v0.4.
'''

# Copyright (C) 2026  Todd Pataky


import warnings
from .. exceptions import SPM1DDeveloperWarning


def isequal_ci(self, other):
    '''
    Compare a v0.4 CI object (self) with a v0.5 CI object (other).
    '''
    import numpy as np
    from . _eq import _equal
    if (self.dim==1) and not _equal(self.fwhm, other.fwhm, approx=True):
        # The v0.4 critical threshold is rebuilt from the v0.5 resel count
        # before comparison (see isequal_spm). A ci height is linear in zstar.
        import rft1d
        msg  = 'spm1d.v4 check: changing v4 FWHM from %.5f to %.5f and rebuilding the ci.' %(self.fwhm, other.fwhm)
        warnings.warn(msg, SPM1DDeveloperWarning, stacklevel=2)
        zstar        = rft1d.t.isf_resels(0.5*self.alpha, self.df[1], other.resels, withBonf=True, nNodes=self.Q)
        self.hstar   = np.asarray(self.hstar) * (zstar / self.zstar)
        self.zstar   = zstar
        self.fwhm    = other.fwhm
        self.resels  = other.resels
        if not self.ismultimean:
            cv           = 0 if (self.criterion_value is None) else self.criterion_value
            dv,cv        = np.asarray(self.datum_value), np.asarray(cv)
            self.h0reject = bool(  np.any( np.abs(dv-cv) > self.hstar )  )
    attrs   = ['dim', ('kind', '_kind'), 'alpha', 'df', ('zstar','zc'), ('hstar','hc'), 'h0reject', 'isparametric', ('ismultimean', '_ismultimean')]
    #  The approximate comparison is for floats. Non-numeric attributes are
    #  compared exactly.
    numeric = {'alpha', 'df', 'zstar', 'hstar'}
    boolean = {'h0reject', 'isparametric', 'ismultimean'}
    for s in attrs:
        s0,s1 = (s,s) if isinstance(s, str) else s
        x0,x1 = getattr(self, s0), getattr(other, s1)
        if s0 in ['zstar']:
            x0 = abs(x0)   # zc threshold is negative if dirn==-1
            x1 = abs(x1)   # zc threshold is negative if dirn==-1
        if s0 in numeric:
            equal = _equal(x0, x1, approx=True)
        elif s0 in boolean:
            equal = bool(x0) == bool(x1)
        else:
            equal = x0 == x1
        if not equal:
            print( f'{s} unequal')
            return False
    return True


def isequal_spm(self, other, name=None):
    '''
    Compare a v0.4 SPM object (self) with a v0.5 SPM object (other).
    '''
    from . _eq import _equal
    if isinstance(self, list):
        for slf,oth in zip(self, other):
            if not isequal_spm(slf, oth, name=name):
                return False
        return True
    else:
        attrs = ['z', 'df', ('zstar', 'zc')]
        if self.dim==0:
            attrs.append( 'p' )
        else:
            if not _equal(self.fwhm, other.fwhm, approx=True):
                msg  = '' if (name is None) else f'Dataset name: {name}\n'
                msg += 'spm1d.v4 check: changing v4 FWHM from %.5f to %.5f and reconducting inference.' %(self.fwhm, other.fwhm)
                warnings.warn(msg, SPM1DDeveloperWarning, stacklevel=2)
                self.fwhm   = other.fwhm
                self.resels = other.resels
                # Inference is repeated with the original settings because the
                # v0.4 default two_tailed=False may not be what the caller
                # used.
                self        = self.inference(self.alpha, two_tailed=self.two_tailed)
        for s in attrs:
            s0,s1 = (s,s) if isinstance(s, str) else s
            x0,x1 = getattr(self, s0), getattr(other, s1)
            if s0 in ['zstar']:
                x0 = abs(x0)   # zc threshold is negative if dirn==-1
                x1 = abs(x1)   # zc threshold is negative if dirn==-1
            if not _equal(x0, x1, approx=True):
                print( f'{s} unequal')
                return False
        return True