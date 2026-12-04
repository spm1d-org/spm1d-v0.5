
# Copyright (C) 2026  Todd Pataky

import itertools
from math import factorial as _factorial
import numpy as np
from math import factorial
from . import calculators
from . metrics import metric_dict


#---------------------------------------------------------------------------------
#  0D and 1D PERMUTERS (ABSTRACT CLASSES)
#---------------------------------------------------------------------------------


def _fold_and_max(Z, dirn):
    """
    Primary null distribution of the field maximum (maximum of |z| for
    two-tailed tests).
    """
    Z = np.asarray(Z)
    if dirn == 0:
        return np.array( np.ma.abs(Z).max(axis=1) )
    if dirn == -1:
        return (-Z).max(axis=1)
    return Z.max(axis=1)


DEFAULT_NPERM = 10000   # random permutations, when more than this many are possible


class _Permuter(object):
    CalculatorClass  = None

    ismultivariate   = False

    alpha            = None

    dirn             = None

    def __eq__(self, other):

        if type(self) != type(other):
            return False

        for k,v in self.__dict__.items():
            if k.startswith('_'):
                continue

            v1 = getattr(other, k)

            if v is None:
                eq = v1 is None

            elif isinstance(v, float) and np.isnan(v):
                eq = np.isnan( v1 )

            elif k in ('calc','metric'):
                eq = True

            elif isinstance(v, tuple) and isinstance(v[0], np.ndarray):
                for vv,vv1 in zip(v,v1):
                    eq = np.all( np.isclose(vv, vv1, rtol=1e-5, atol=1e-9, equal_nan=True ) )
                    if not eq:
                        break

            elif isinstance(v, np.ndarray):
                eq = np.all( np.isclose(v, v1, rtol=1e-5, atol=1e-9, equal_nan=True ) )

            elif isinstance(v, (str,int,float,tuple,list,dict)):
                eq = v==v1

            else:
                from ... exceptions import SPM1DInternalError
                raise SPM1DInternalError( f'Unable to hash type: {type(v)}' )

            if not eq:
                return False


        return True

    def __repr__(self):
        return self.__class__.__name__


    def _set_teststat_calculator(self, *args):
        self.calc    = self.CalculatorClass(*args)


    def build_pdf(self, iterations=None):
        iterations = self.resolve_nperm( iterations )
        from ... util._prog import ProgressBar
        pbar = ProgressBar(width=50, iterations=self.nperm, label='Permuting')
        return pbar

    def resolve_nperm(self, n):
        '''
        Number of permutations. Default: min(10000, nPermTotal). -1: every
        unique permutation.
        '''
        if n is None:
            n = -1 if (self.nPermTotal <= DEFAULT_NPERM) else DEFAULT_NPERM
        elif n > self.nPermTotal:
            from ... exceptions import SPM1DError
            raise SPM1DError( f'Number of specified permutations ({n}) exceeds the total number of possible permutations ({self.nPermTotal}).')
        self.nperm = int( self.nPermTotal if (n==-1) else n )
        return n

    def check_alpha(self, alpha):
        if alpha < 1/self.nperm:
            from math import ceil
            from ... exceptions import SPM1DError
            if self.nperm == self.nPermTotal:
                raise SPM1DError( f'alpha={alpha} is below the smallest achievable p value. Only {self.nPermTotal} unique permutations exist. alpha must therefore be at least 1/{self.nPermTotal} = {1/self.nPermTotal:.5f}.' )
            raise SPM1DError( f'nperm={self.nperm} is too small. For alpha={alpha}, nperm must be at least {ceil(1/alpha)}.' )

    def get_test_stat(self, labels):
        pass

    def get_test_stat_original(self):
        return self.get_test_stat( self.labels0 )

    @property
    def nperm_actual(self):
        return self.Z.size


class _Permuter0D(_Permuter):
    dim  = 0   # data dimensionality
    minp = 0   # minimum possible p value
    maxp = 1   # maximum possible p value


class _Permuter1D(_Permuter):
    dim    = 1      # data dimensionality
    roi    = None   # region of interest
    _roin  = None   # boolean opposite of roi
    hasroi = False

    def _set_roi(self, roi):
        if roi is not None:
            self.roi    = np.asarray(roi, dtype=bool)
            self._roin  = np.logical_not( self.roi )
            self.hasroi = True
            roi         = np.asarray( [self.roi]*self.J, dtype=bool )
            if self.ismultivariate:
                roi     = np.dstack( [roi]*self.I )
            self.Y      = np.ma.masked_array( self.Y, np.logical_not(roi) )


    def build_secondary_pdf(self, zstar, circular=False):
        #  Z2 is the maximum cluster metric, Z2min the minimum and C2 the count.
        from ... util._prog import ProgressBar
        pbar = ProgressBar(width=50, iterations=len(self.ZZ), label='ClusterPDF')
        Z2,Z2min,C2 = [],[],[]
        for i,z in enumerate(self.ZZ):
            x  = self.metric.get_all_cluster_metrics(z, zstar, dirn=self.dirn,
                                                     circular=circular)
            n  = len(x)
            C2.append( n )
            Z2.append( 0 if (n==0) else max(x) )
            Z2min.append( 0 if (n==0) else min(x) )
            pbar.update(i)
        self.Z2    = np.asarray( Z2 )
        self.Z2min = np.asarray( Z2min )
        self.C2    = np.asarray( C2 )
        pbar.destroy()


    def get_test_stat_original(self):
        z = self.get_test_stat( self.labels0 )
        if self.hasroi:
            z = np.ma.masked_array( z, self._roin )
        return z
    def set_metric(self, metric_name):
        self.metric     = metric_dict[metric_name]


#---------------------------------------------------------------------------------
#  ONE-SAMPLE PERMUTERS
#---------------------------------------------------------------------------------

class _PermuterOneSample(object):
    @property
    def halved(self):
        '''True if every test statistic value occurs twice over all sign flips (T2 or two-tailed t).'''
        return self.ismultivariate or (self.dirn == 0)

    @property
    def nPermTotal(self):
        '''Number of unique permutations.'''
        return 2**(self.N - 1) if self.halved else 2**self.N

    def _get_signs(self, labels):
        return -2*np.array(labels) + 1

    def _set_stat_calculator(self):
        self.calc       = self.CalculatorClass(self.J, self.mu)


    def build_pdf(self, iterations=None):
        iterations = self.resolve_nperm( iterations )
        pbar = super().build_pdf( iterations )
        Z              = []
        if iterations==-1:
            LABELS     = itertools.product((0,1), repeat=self.N)
            if self.halved:
                # Negating all signs repeats z; fix first sign.
                LABELS = ( (0,) + x  for x in itertools.product((0,1), repeat=self.N-1) )
            Z          = []
            for i,labels in enumerate(LABELS):
                Z.append( self.get_test_stat(labels) )
                pbar.update(i)
        else:
            for i in range(iterations):
                labels = np.random.binomial(1, 0.5, self.N)
                Z.append( self.get_test_stat(labels) )
                pbar.update(i)
        self.Z         = np.asarray(Z)
        if self.dim==1:
            self.ZZ    = self.Z
            self.Z     = _fold_and_max(self.Z, self.dirn)
        pbar.destroy()

    def get_signs(self, labels):
        return self._get_signs(labels)

    def get_test_stat(self, labels):
        signs          = self.get_signs(labels)
        y              = signs * (self.Y - self.mu)
        return self.calc.get_test_stat_mu_subtracted(y)


class _PermuterOneSample0D(_PermuterOneSample, _Permuter0D):
    def __init__(self, y, mu=None):
        self.Y          = y
        self.J          = y.shape[0]                # number of responses
        #  One sign per response even for a vector response. The whole
        #  observation is negated rather than its components separately.
        self.N          = self.J                    # total number of permutable elements
        self.Z          = None                      # test statistic distribution
        self.mu         = 0 if mu is None else mu   # datum
        self.labels0    = np.array( [0]*self.N )    # original labels
        self.calc       = None                      # test statistic calculator (set by subclasses)
        self._set_stat_calculator()


class _PermuterOneSample1D(_PermuterOneSample, _Permuter1D):
    def __init__(self, y, mu=None, roi=None):
        self.Y          = y
        self.J          = y.shape[0]                # number of responses
        self.Q          = y.shape[1]                # number of continuum nodes
        self.I          = 1 if y.ndim==2 else y.shape[2]  # number of vector components
        #  one sign per response (see _PermuterOneSample0D)
        self.N          = self.J                    # total number of permutable elements
        self.ZZ         = None                      # all permuted test statistic fields
        self.Z          = None                      # primary PDF, the distribution of test statistic field maxima
        self.Z2         = None                      # secondary PDF, the cluster metric distribution
        self.mu         = 0 if mu is None else mu   # datum
        self.roi        = None                      # region(s) of interest
        self.labels0    = np.array( [0]*self.J )    # original labels
        self.calc       = None                      # test statistic calculator (set by subclasses)
        self._set_stat_calculator()
        self._set_roi(roi)


class PermuterHotellings0D(_PermuterOneSample0D):
    ismultivariate  = True
    CalculatorClass = calculators.CalculatorHotellings0D
    def get_signs(self, labels):
        return self._get_signs(labels)[:, None]              # (J,1) over (J,I)
class PermuterHotellings1D(_PermuterOneSample1D):
    ismultivariate  = True
    CalculatorClass = calculators.CalculatorHotellings1D
    def get_signs(self, labels):
        return self._get_signs(labels)[:, None, None]        # (J,1,1) over (J,Q,I)
class PermuterTtest0D(_PermuterOneSample0D):
    CalculatorClass    = calculators.CalculatorTtest
class PermuterTtest1D(_PermuterOneSample1D):
    CalculatorClass    = calculators.CalculatorTtest
    def get_signs(self, labels):
        return self._get_signs(labels)[:, None]              # (J,1) over (J,Q)


#---------------------------------------------------------------------------------
#  REGRESSION PERMUTERS
#---------------------------------------------------------------------------------

class _PermuterRegress(object):
    def __init__(self, y, x):
        self.Y             = y
        self.x             = x
        self.J             = x.size
        self.labels0       = np.arange( self.J )  # original labels
        self.nPermTotal    = int( factorial( self.J ) )
        self.calc          = None
        self.Z             = None  # PDF
        self._set_stat_calculator()


    def _set_stat_calculator(self):
        self.calc          = self.CalculatorClass(self.x)

    def build_pdf(self, iterations=None):
        iterations = self.resolve_nperm( iterations )
        pbar = super().build_pdf( iterations )
        if iterations==-1:
            LABELS       = itertools.permutations( range(self.J) )
            Z            = []
            for i,ind in enumerate(LABELS):
                Z.append(  self.get_test_stat(ind)  )
                pbar.update(i)
        else:
            Z            = []
            for i in range(iterations):
                ind      = np.random.permutation( self.J )
                Z.append(  self.get_test_stat(ind)  )
                pbar.update(i)
        self.Z           = np.array(Z)
        if self.dim==1:
            self.ZZ    = self.Z
            self.Z     = _fold_and_max(self.Z, self.dirn)
        pbar.destroy()

    def get_test_stat(self, ind):
        return self.calc.get_test_stat( self.Y[ list(ind) ] )


class _PermuterRegress1D(_PermuterRegress, _Permuter1D):
    def __init__(self, y, x, roi=None):
        self.Y             = y
        self.x             = x
        self.J             = x.size
        self.I             = y.shape[2] if self.ismultivariate else 1   # number of vector components
        self.labels0       = np.arange( self.J )  # original labels
        self.nPermTotal    = int( factorial( self.J ) )
        self.calc          = None
        self.ZZ            = None                      # all permuted test statistic fields
        self.Z             = None                      # primary PDF, the distribution of test statistic field maxima
        self.Z2            = None                      # secondary PDF, the cluster metric distribution
        self.roi           = roi                       # region(s) of interest
        self._set_stat_calculator()
        self._set_roi(roi)


class PermuterCCA0D(_PermuterRegress, _Permuter0D):
    ismultivariate         = True
    CalculatorClass        = calculators.CalculatorCCA0D
class PermuterCCA1D(_PermuterRegress1D):
    ismultivariate = True
    CalculatorClass        = calculators.CalculatorCCA1D
class PermuterRegress0D(_PermuterRegress, _Permuter0D):
    CalculatorClass        = calculators.CalculatorRegress0D
class PermuterRegress1D(_PermuterRegress1D):
    CalculatorClass        = calculators.CalculatorRegress1D


#---------------------------------------------------------------------------------
#  TWO-SAMPLE PERMUTERS
#---------------------------------------------------------------------------------

class _PermuterTwoSample(object):
    def __init__(self, yA, yB, QQ=None):
        self.QQ             = QQ
        yA,yB               = np.asarray(yA, dtype=float), np.asarray(yB, dtype=float)
        self.Y              = self._stack(yA, yB)
        self.JA             = yA.shape[0]
        self.JB             = yB.shape[0]
        self.J              = self.JA + self.JB
        self.labels0        = np.array( [0]*self.JA + [1]*self.JB )  # original labels
        self.labelsZeros    = np.array( [0]*self.J )
        self.calc           = None
        self.Z              = None
        self._set_stat_calculator()

    def _set_stat_calculator(self):
        cls                 = self.CalculatorClass
        if self.QQ is not None:
            #  One variance per group (cov_model="unstructured") with the
            #  studentized statistic recomputed per permutation.
            cls             = calculators.CalculatorTtest2Studentized
        self.calc           = cls(self.JA, self.JB)

    @property
    def halved(self):
        '''True if every z occurs twice over all permutations (JA=JB with T2 or two-tailed t).'''
        return (self.JA == self.JB) and (self.ismultivariate or (self.dirn == 0))

    @property
    def nPermTotal(self):
        '''Number of unique permutations.'''
        n = factorial(self.J) // ( factorial(self.JA)*factorial(self.JB) )
        return n // 2 if self.halved else n

    def _stack(self, yA, yB):
        return np.hstack( [yA, yB] ) if yA.ndim==1 else np.vstack( [yA, yB] )

    def build_pdf(self, iterations=None):
        iterations = self.resolve_nperm( iterations )
        pbar = super().build_pdf( iterations )
        if iterations==-1:
            ONES            = itertools.combinations(range(self.J), self.JB)
            if self.halved:
                ONES        = itertools.combinations(range(1, self.J), self.JB)
            Z               = []
            for i,ones in enumerate(ONES):
                Z.append( self.get_test_stat_ones(ones) )
                pbar.update(i)
        else:
            Z               = []
            for i in range(iterations):
                pbar.update(i)
                ones        = np.random.permutation(self.J)[:self.JB]
                Z.append(  self.get_test_stat_ones(ones)  )
        self.Z              = np.asarray(Z)
        if self.dim==1:
            self.ZZ         = self.Z
            self.Z          = _fold_and_max(self.Z, self.dirn)
        pbar.destroy()

    def get_test_stat(self, labels):
        yA,yB               = self.Y[labels==0], self.Y[labels==1]
        return self.calc.get_test_stat(yA, yB)

    def get_test_stat_ones(self, ones):
        labels              = self.labelsZeros.copy()
        labels[list(ones)]  = 1
        return self.get_test_stat(labels)


class _PermuterTwoSample1D(_PermuterTwoSample, _Permuter1D):
    def __init__(self, yA, yB, roi=None, QQ=None):
        super(_PermuterTwoSample1D, self).__init__(yA, yB, QQ=QQ)
        self.roi            = None
        self.I              = yA.shape[2] if self.ismultivariate else 1   # number of vector components
        self._set_roi(roi)

class PermuterHotellings20D(_PermuterTwoSample, _Permuter0D):
    ismultivariate    = True
    CalculatorClass   = calculators.CalculatorHotellings20D
class PermuterHotellings21D(_PermuterTwoSample1D):
    ismultivariate    = True
    CalculatorClass   = calculators.CalculatorHotellings21D
class PermuterTtest20D(_PermuterTwoSample, _Permuter0D):
    CalculatorClass   = calculators.CalculatorTtest2
class PermuterTtest21D(_PermuterTwoSample1D):
    CalculatorClass   = calculators.CalculatorTtest2


#---------------------------------------------------------------------------------
#  ANOVA PERMUTERS
#---------------------------------------------------------------------------------

def _multiset_permutations(items):
    '''
    All distinct orderings of a sequence with repeated labels.
    '''
    from collections import Counter
    counts = Counter( [int(x) for x in items] )
    keys   = sorted( counts )
    n      = len( items )
    out    = [None] * n
    def rec(i):
        if i == n:
            yield tuple( out )
            return
        for k in keys:
            if counts[k]:
                counts[k] -= 1
                out[i]     = k
                yield from rec( i + 1 )
                counts[k] += 1
    return rec( 0 )


def _multinomial(items):
    '''Number of distinct orderings of a sequence with repeated labels.'''
    from collections import Counter
    n = _factorial( len(items) )
    for c in Counter( [int(x) for x in items] ).values():
        n //= _factorial( c )
    return n


class _PermuterANOVA(object):
    def __init__(self, y, *args, QQ=None):
        self.QQ         = QQ                        # variance model, one-way only (see check_perm_applicable)
        self.Y          = y
        self.J          = y.shape[0]                # number of responses
        self.Z          = None                      # test statistic distribution
        self.labels0    = np.arange( self.J )       # original labels
        self.calc       = None
        self._set_teststat_calculator(*args)
        self._set_exchangeability()
        self.nPermTotal = self._count_permutations()


    #  Permutations are distinct assignments of observations to design cells
    #  rather than row orderings. The count is J! / prod(n_cell!) for a
    #  between-subject design. With a subject factor the subjects are assigned
    #  to the between-subject groups and the observations within each subject
    #  to the within-subject cells.

    def _cells(self):
        '''
        Cell labels of the non-subject factors split into between-subject and
        within-subject parts.
        '''
        design  = getattr( self.calc, 'design', None )
        factors = [ f  for f in (getattr(design, 'factors', None) or [])  if getattr(f, 'name', None) != 'SUBJ' ]
        if factors:
            cols = [ np.asarray(f.A).ravel()  for f in factors ]
        elif hasattr( self, 'A' ):
            cols = [ np.asarray(self.A).ravel() ]
        else:
            return None, None
        POS = self.subject_positions
        if POS is None:
            between, within = [], cols
        else:
            between = [ c  for c in cols  if all( np.unique(c[pos]).size == 1  for pos in POS ) ]
            within  = [ c  for c in cols  if not any( c is b  for b in between ) ]
        def labels(cs):
            if not cs:
                return np.zeros( self.J, dtype=int )
            _, lab = np.unique( np.array(cs).T, axis=0, return_inverse=True )
            return np.asarray( lab ).ravel()
        return labels( between ), labels( within )

    def _all_labels(self):
        bl, wl = self._cells()
        if bl is None:
            return itertools.permutations( range(self.J) )
        POS = self.subject_positions
        if POS is None:
            cells = np.unique( wl )
            rows  = { c: np.flatnonzero( wl == c )  for c in cells }
            def gen():
                for q in _multiset_permutations( wl ):
                    q   = np.asarray( q )
                    ind = np.empty( self.J, dtype=int )
                    for c in cells:
                        ind[ rows[c] ] = np.flatnonzero( q == c )
                    yield ind
            return gen()
        S   = len( POS )
        sbl = np.array( [ bl[pos][0]  for pos in POS ] )          # each subject's between-subject group
        def gen():
            for q in _multiset_permutations( sbl ):                # q[s] is the group subject s is assigned to
                q       = np.asarray( q )
                slot_of = {}
                for g in np.unique( sbl ):
                    for t, s in zip( np.flatnonzero(sbl == g), np.flatnonzero(q == g) ):
                        slot_of[ int(s) ] = int(t)
                inner = [ list( _multiset_permutations( wl[POS[s]] ) )  for s in range(S) ]
                for combo in itertools.product( *inner ):
                    ind = np.empty( self.J, dtype=int )
                    for s, w in enumerate( combo ):
                        w    = np.asarray( w )
                        spos = POS[ slot_of[s] ]                   # the slot's rows and their cells
                        for c in np.unique( wl[spos] ):
                            ind[ spos[ wl[spos] == c ] ] = POS[s][ w == c ]
                    yield ind
        return gen()

    def _count_permutations(self):
        bl, wl = self._cells()
        if bl is None:
            n = _factorial( self.J )
        elif self.subject_positions is None:
            n = _multinomial( wl )
        else:
            POS = self.subject_positions
            n   = _multinomial( [ bl[pos][0]  for pos in POS ] )
            for pos in POS:
                n *= _multinomial( wl[pos] )
        return int( n )

    def _random_labels(self):
        if self.subject_positions is None:
            return np.random.permutation( self.J )
        POS   = self.subject_positions
        order = np.random.permutation( len(POS) )
        ind   = np.empty( self.J, dtype=int )
        for slot, src in enumerate(order):
            ind[ POS[slot] ] = np.random.permutation( POS[src] )
        return ind

    def _set_exchangeability(self):
        '''
        Set relabellings exchangeable under the null hypothesis. Designs with a
        subject factor: whole subjects are relabelled and observations are
        permuted within subjects.
        '''
        self.subject_positions = None
        design = getattr(self.calc, 'design', None)
        for f in getattr(design, 'factors', []) or []:
            if getattr(f, 'name', None) == 'SUBJ':
                u = np.unique( f.A )
                self.subject_positions = [np.flatnonzero(f.A == uu)  for uu in u]
                break


    def build_pdf(self, iterations=None):
        iterations = self.resolve_nperm( iterations )
        pbar = super().build_pdf( iterations )
        Z    = []
        if iterations==-1:
            for i,ind in enumerate( self._all_labels() ):
                Z.append(  self.get_test_stat( ind )  )
                pbar.update(i)
        else:
            for i in range(iterations):
                Z.append(  self.get_test_stat( self._random_labels() )  )
                pbar.update(i)
        pbar.destroy()
        self.Z           = np.array(Z)
        if self.dim==1:
            self.ZZ    = self.Z
            #  F and X2 are one-tailed. No folding is needed.
            self.Z     = self.Z.max(axis=-1)

    def get_design_label(self):
        return self.calc.design.get_design_label()

    def get_effect_labels(self):
        return self.calc.design.get_effect_labels()

    def get_test_stat(self, ind):
        return self.calc.get_test_stat( self.Y[ list(ind) ] )


class _PermuterANOVA0D(_PermuterANOVA, _Permuter0D):
    pass
class _PermuterANOVA1D(_PermuterANOVA, _Permuter1D):
    def __init__(self, y,  *args, roi=None, QQ=None):
        super().__init__(y, *args, QQ=QQ)
        self.ZZ         = None                      # all permuted test statistic fields
        self.Z2         = None                      # secondary PDF, the cluster metric distribution
        self._set_roi(roi)

    def get_test_stat(self, ind):
        z               = super().get_test_stat(ind)
        if self.hasroi:
            z[ self._roin ] = 0
        return z


class _PermuterANOVA0DmultiF(_PermuterANOVA0D):
    pass


class _PermuterANOVA1DmultiF(_PermuterANOVA1D):


    def build_secondary_pdfs(self, zstarlist, circular=False):
        #  Same three distributions as build_secondary_pdf (maximum, minimum
        #  and count).
        Z2,Z2min,C2 = [], [], []
        for i,zstar in enumerate(zstarlist):
            Z      = self.ZZ[:,i,:]   # all test statistic fields for one ANOVA term
            z2,z2min,c2  = [], [], []
            for z in Z:
                x  = self.metric.get_all_cluster_metrics(z, zstar, dirn=self.dirn,
                                                         circular=circular)
                n  = len(x)
                z2.append( 0 if (n==0) else max(x) )
                z2min.append( 0 if (n==0) else min(x) )
                c2.append(n)
            Z2.append(z2)
            Z2min.append(z2min)
            C2.append(c2)
        self.Z2    = np.array(Z2)
        self.Z2min = np.array(Z2min)
        self.C2    = np.array(C2)

    def get_test_stat(self, ind):
        zz       = self.calc.get_test_stat( self.Y[ list(ind) ] )
        if self.hasroi:
            #  The fields the GLM returns are read-only.
            zz   = [ np.array( z, dtype=float )  for z in zz ]
            for z in zz:
                z[ self._roin ] = 0
        return zz

    def get_test_stat_original(self):
        z = self.get_test_stat( self.labels0 )
        if self.hasroi:
            for i,zz in enumerate(z):
                zz = np.ma.masked_array( zz, self._roin )
                z[i] = zz
        return z


def _anova1_calculator(QQ, A):
    if QQ is None:
        return calculators.CalculatorANOVA1( A )
    return calculators.CalculatorANOVA1Studentized( A, QQ )

class PermuterANOVA10D(_PermuterANOVA0D):
    def _set_teststat_calculator(self, *args):
        self.calc  = _anova1_calculator( self.QQ, args[0] )
class PermuterANOVA1rm0D(_PermuterANOVA0D):
    CalculatorClass    = calculators.CalculatorANOVA1rm
class PermuterANOVA11D(_PermuterANOVA1D):
    def _set_teststat_calculator(self, *args):
        self.calc  = _anova1_calculator( self.QQ, args[0] )
class PermuterANOVA1rm1D(_PermuterANOVA1D):
    CalculatorClass    = calculators.CalculatorANOVA1rm


class PermuterANOVA20D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2
class PermuterANOVA2nested0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2nested
class PermuterANOVA2onerm0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2onerm
class PermuterANOVA2rm0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2rm


class PermuterANOVA21D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2
class PermuterANOVA2nested1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2nested
class PermuterANOVA2onerm1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2onerm
class PermuterANOVA2rm1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA2rm


class PermuterANOVA30D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3
class PermuterANOVA3nested0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3nested
class PermuterANOVA3onerm0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3onerm
class PermuterANOVA3tworm0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3tworm
class PermuterANOVA3rm0D(_PermuterANOVA0DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3rm


class PermuterANOVA31D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3
class PermuterANOVA3nested1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3nested
class PermuterANOVA3onerm1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3onerm
class PermuterANOVA3tworm1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3tworm
class PermuterANOVA3rm1D(_PermuterANOVA1DmultiF):
    CalculatorClass    = calculators.CalculatorANOVA3rm


#---------------------------------------------------------------------------------
#  MANOVA PERMUTERS
#---------------------------------------------------------------------------------

class _PermuterMANOVA(_PermuterANOVA):
    ismultivariate = True
    def __init__(self, y, A, **kwargs):
        self.A         = A
        self.I         = y.shape[ self.dim + 1 ]
        super(_PermuterMANOVA, self).__init__(y, A, **kwargs)
    def _set_teststat_calculator(self, *args):
        self.calc      = self.CalculatorClass( self.A, self.I )

class PermuterMANOVA10D(_PermuterMANOVA, _Permuter0D):
    CalculatorClass    = calculators.CalculatorMANOVA10D
class PermuterMANOVA11D(_PermuterANOVA1D, _PermuterMANOVA):
    CalculatorClass    = calculators.CalculatorMANOVA11D


permuter_class_dict = {
    'ttest'             : [PermuterTtest0D, PermuterTtest1D],
    'ttest2'            : [PermuterTtest20D, PermuterTtest21D],
    'ttest_paired'      : [PermuterTtest0D, PermuterTtest1D],
    'regress'           : [PermuterRegress0D, PermuterRegress1D],
    'anova1'            : [PermuterANOVA10D, PermuterANOVA11D],
    'anova1rm'          : [PermuterANOVA1rm0D, PermuterANOVA1rm1D],
    'anova2'            : [PermuterANOVA20D, PermuterANOVA21D],
    'anova2nested'      : [PermuterANOVA2nested0D, PermuterANOVA2nested1D],
    'anova2onerm'       : [PermuterANOVA2onerm0D, PermuterANOVA2onerm1D],
    'anova2rm'          : [PermuterANOVA2rm0D, PermuterANOVA2rm1D],
    'anova3'            : [PermuterANOVA30D, PermuterANOVA31D],
    'anova3nested'      : [PermuterANOVA3nested0D, PermuterANOVA3nested1D],
    'anova3onerm'       : [PermuterANOVA3onerm0D, PermuterANOVA3onerm1D],
    'anova3rm'          : [PermuterANOVA3rm0D, PermuterANOVA3rm1D],
    'anova3tworm'       : [PermuterANOVA3tworm0D, PermuterANOVA3tworm1D],
    'cca'               : [PermuterCCA0D, PermuterCCA1D],
    'hotellings'        : [PermuterHotellings0D, PermuterHotellings1D],
    'hotellings_paired' : [PermuterHotellings0D, PermuterHotellings1D],
    'hotellings2'       : [PermuterHotellings20D, PermuterHotellings21D],
    'manova1'           : [PermuterMANOVA10D, PermuterMANOVA11D],
}


def check_permuter_available(testname):
    '''
    Raise SPM1DNotImplementedError if no permuter exists for the procedure.
    '''
    if testname not in permuter_class_dict:
        from ... exceptions import SPM1DNotImplementedError
        raise SPM1DNotImplementedError(
            f'Permutation inference is not implemented for "{testname}". '
            f'Procedures with permutation inference: {", ".join(permuter_class_dict)}.' )


def get_permuter(testname, dim, roi=None):
    check_permuter_available( testname )
    return permuter_class_dict[ testname ][dim]
