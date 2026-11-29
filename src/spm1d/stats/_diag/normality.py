
'''
D'Agostino-Pearson K2 test of normality for model residuals.
'''

# Copyright (C) 2026  Todd Pataky

from math import log
import numpy as np
from ... util._arr import asarray
from .. _dec import checkargs


def k2_single_node(x):
    '''
    D'Agostino-Pearson K2 test statistic at a single node.

    Reference:

    D'agostino RB, Belanger A, D'Agostino Jr RB (1990) A suggestion for using
    powerful and informative tests of normality. The American Statistician.
    44(4): 316-321.
    '''
    n    = x.shape[0]
    xbar = x.mean()
    # moments
    m2   = ((x - xbar)**2).sum() / n
    m3   = ((x - xbar)**3).sum() / n
    m4   = ((x - xbar)**4).sum() / n
    # skewness
    sqrtb1 = m3 / (m2**(1.5))  # Eqn.4
    Y      = sqrtb1 * ( (n+1)*(n+3) / (6*(n-2))  )**0.5  # Eqn.8
    B2     = (3 * ((n**2 + 27*n - 70) * (n+1) * (n+3))) / ( (n-2) * (n+5) * (n+7) * (n+9)   ) # Eqn.9
    W2     = -1 + (2*(B2 - 1))**0.5  # Eqn.10
    d      = 1 / (log(W2**0.5)**0.5)  # Eqn.11
    a      = ( 2 / (W2 -1) ) ** 0.5   # Eqn.12
    z1     = d * log( Y/a + ((Y/a)**2 + 1)**0.5 )  # Eqn.13
    # kurtosis
    b2     = m4 / (m2**2)  # Eqn.5
    eb2    = 3 * (n-1) / (n+1)  # Eqn.14
    varb2  = (24 * n * (n-2) * (n-3)) / (  (n+1)**2 * (n+3) * (n+5)  )  # Eqn.15
    x      = (b2 - eb2) / ( varb2**0.5 )  # Eqn.16
    B1b2   = (6 * (n**2 - 5*n + 2)) / ( (n+7) * (n+9) ) * (   (6 * (n+3) * (n+5))   /   (n * (n-2) * (n-3) )   )**0.5  # Eqn.17
    A      = 6 + ( 8 / (B1b2) ) * (   (2/(B1b2))   +   (1 + (4/(B1b2**2)))**0.5   )  # Eqn.18
    z2     = (   (1 - 2/(9*A))   -   ( (1-(2/A)) / (1 + x * (2 / (A-4) )**0.5 ) )**(1/3)   )  /  ((2/(9*A))**0.5)  # Eqn.19
    # test statistic
    z1,z2  = float(z1), float(z2)
    k2     = z1**2 + z2**2
    return k2,z1,z2


def k2_fields(y):
    """
    K2 at every node of a (J,Q) array. Returns (k2, z1, z2).
    """
    y    = np.asarray(y, dtype=float)
    n    = y.shape[0]
    d    = y - y.mean(axis=0)
    m2   = (d**2).mean(axis=0)
    m3   = (d**3).mean(axis=0)
    m4   = (d**4).mean(axis=0)
    #  skewness
    sqrtb1 = m3 / m2**1.5                                             # Eqn.4
    Y      = sqrtb1 * ( (n+1)*(n+3) / (6*(n-2)) )**0.5                # Eqn.8
    B2     = (3 * ((n**2 + 27*n - 70) * (n+1) * (n+3))) \
             / ( (n-2) * (n+5) * (n+7) * (n+9) )                      # Eqn.9
    W2     = -1 + (2*(B2 - 1))**0.5                                   # Eqn.10
    delta  = 1 / (log(W2**0.5)**0.5)                                  # Eqn.11
    alpha  = ( 2 / (W2 - 1) ) ** 0.5                                  # Eqn.12
    z1     = delta * np.log( Y/alpha + ((Y/alpha)**2 + 1)**0.5 )      # Eqn.13
    #  kurtosis
    b2     = m4 / m2**2                                               # Eqn.5
    eb2    = 3 * (n-1) / (n+1)                                        # Eqn.14
    varb2  = (24 * n * (n-2) * (n-3)) / ( (n+1)**2 * (n+3) * (n+5) )  # Eqn.15
    x      = (b2 - eb2) / varb2**0.5                                  # Eqn.16
    B1b2   = (6 * (n**2 - 5*n + 2)) / ( (n+7) * (n+9) ) \
             * ( (6 * (n+3) * (n+5)) / (n * (n-2) * (n-3)) )**0.5     # Eqn.17
    A      = 6 + ( 8 / B1b2 ) * ( (2/B1b2) + (1 + (4/B1b2**2))**0.5 ) # Eqn.18
    z2     = ( (1 - 2/(9*A)) - ((1 - (2/A)) / (1 + x*(2/(A-4))**0.5))**(1/3) ) \
             / ((2/(9*A))**0.5)                                       # Eqn.19
    return z1**2 + z2**2, z1, z2


@checkargs
def normality_residuals(r):
    '''
    K2 test of a (J,) or (J,Q) array of residuals.
    '''
    return residuals( r )


def residuals(y):
    '''
    D'Agostino-Pearson K2 test statistic continuum for model residuals.
    '''
    y      = asarray(y)
    J      = y.shape[0]
    if J < 8:
        from ... exceptions import SPM1DError
        raise SPM1DError( f'In order to conduct a normality test there must be at least 8 observations. Only {J} found.' )
    df     = 1, 2
    if y.ndim==1:
        from ... _results import SPM0D as _SPM
        k2,z1,z2 = k2_single_node(y)
    else:
        from ... _results import SPM1D as _SPM
        k2,z1,z2 = k2_fields( y )
        
        
    
    
    from .. _glm.design.designs import NORMALITY_RESIDUALS
    from .. _glm.teststats import TestStatisticX2
    design       = NORMALITY_RESIDUALS( y.shape[0] )
    model        = None
    fit          = None
    teststat     = TestStatisticX2(k2, df)
    spm          = _SPM(design, model, fit, teststat)
    spm.skewness = z1
    spm.kurtosis = z2
    spm._normality_residuals = y   # saved in place of a fit and recomputed on loading
    if y.ndim==2:
        from ... geom._smoothness import SmoothnessEstimates
        sm       = SmoothnessEstimates( y, method='taylor2007', roi=None )
        spm._set_smoothness_estimates( sm )
        #  K2 is not a chi-square field in the tail. Inference uses the K2 EC
        #  density (normality.ec).
        spm._isnormality = True
    return spm


