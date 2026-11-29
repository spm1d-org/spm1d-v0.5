
# Copyright (C) 2026  Todd Pataky

import itertools
import numpy as np


class Factor(object):
    '''
    Experimental factor.
    '''
    def __init__(self, A, name='A', name_s=None, level_names=None):
        self.A            = np.asarray(A, dtype=int)
        self.J            = None
        self.u            = None
        self.n            = None
        self.name         = None
        self.name_s       = None
        self.unames       = None
        self.set_name(name, name_s)
        self._parse( level_names )

    def __eq__(self, other):
        return self.isequal(other, verbose=False)

    def __repr__(self):
        from .... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_header( f'Factor "{self.name}"' )
        dp.add( 'name' )
        dp.add( 'name_s' )
        dp.add( 'J', '%d' )
        dp.add( 'n', '%d' )
        dp.add( 'u', dp.fmt['intlist2string'] )
        dp.add( 'unames' )
        return dp.asstr()


    def _parse(self, level_names):
        self.J            = self.A.size
        self.u            = np.unique(self.A)
        self.n            = self.u.size
        if level_names is None:
            self.unames   = [f'{self.name}{uu}'  for uu in self.u]
        else:
            self.unames   = [str(s) for s in level_names]


    def get_design_interaction(self, other):
        '''
        Design matrix columns of this factor's interaction with ``other``.
        '''
        XAB        = []
        A,B        = self.A, other.A
        for uB in other.u[1:]:
            for uA in self.u[1:]:
                x      = np.zeros(self.J)
                x[(A==uA)&(B==uB)] =  1
                XAB.append(x)
        return np.array(XAB).T

    def get_design_interaction_3way(self, other, another):
        '''
        Design matrix columns of the three-way interaction with ``other`` and
        ``another``.
        '''
        XABC  = []
        A,B,C = self.A, other.A, another.A
        for uC in another.u[1:]:
            for uB in other.u[1:]:
                for uA in self.u[1:]:
                    x = np.zeros(self.J)
                    x[(A==uA) & (B==uB) & (C==uC)] = 1
                    XABC.append(x)
        return np.asarray(XABC).T

    def get_design_intercept(self):
        '''Intercept column as a ``(J, 1)`` array of ones.'''
        return np.ones((self.J,1))

    def get_design_main(self):
        '''
        Design matrix columns of this factor's main effect.
        '''
        X = []
        for u in self.u:
            x = np.zeros(self.J)
            x[self.A==u] =  1
            X.append(x)
        return np.array( X ).T

    def get_design_mway_interaction(self, other):
        '''
        Interaction columns in cell-means coding.
        '''
        A,B  = self.A, other.A
        XAB  = []
        for uA0,uA1 in itertools.combinations(self.u, 2):
            for uB0,uB1 in itertools.combinations(other.u, 2):
                x      = np.zeros(self.J)
                x[(A==uA0)&(B==uB0)] =  +1
                x[(A==uA0)&(B==uB1)] =  -1
                x[(A==uA1)&(B==uB0)] =  -1
                x[(A==uA1)&(B==uB1)] =  +1
                XAB.append(x)
        return np.array(XAB).T

    def get_design_mway_main(self):
        '''
        Main effect columns in cell-means coding.
        '''
        X = []
        for i,u0 in enumerate(self.u[:-1]):
            x = np.zeros(self.J)
            x[self.A==u0] = 1
            x[self.A==self.u[-1]] = -1
            X.append(x)
        return np.array( X ).T

    def isequal(self, other, verbose=False):
        '''
        True if the other factor has identical levels, names and labels.
        '''
        if type(self) != type(other):
            return False

        if not np.all(self.A == other.A):
            return False

        if not np.all(self.u == other.u):
            return False

        if self.J != other.J:
            return False

        if self.n != other.n:
            return False

        if self.name != other.name:
            return False

        if self.name_s != other.name_s:
            return False

        if self.unames != other.unames:
            return False

        return True

    @property
    def level_names(self):
        '''Level labels (same as ``unames``).'''
        return self.unames

    @property
    def nlevels(self):
        '''Number of levels (same as ``n``).'''
        return self.n

    def set_name(self, name, name_s=None):
        '''
        Set the factor name and the corresponding level labels (e.g.,
        ``supp0``, ``supp1``).
        '''
        self.name   = str( name )
        self.name_s = self.name if (name_s is None) else str( name_s )
        if self.u is not None:
            self.unames = [f'{self.name}{uu}'  for uu in np.unique(self.A)]


class FactorNested(Factor):
    '''
    Factor B nested within factor A (``NEST``).
    '''

    def __init__(self, A, nestfactor, name='B'):
        self.NEST       = nestfactor
        super().__init__(A, name=name)


    def _parse(self, level_names=None):
        """
        Levels grouped by the nesting factor.
        """
        self.J      = self.A.size
        self.u      = [np.unique(self.A[self.NEST.A == u])  for u in self.NEST.u]
        self.n      = [u.size  for u in self.u]
        self.unames = [f'{self.name}{uu}'  for uu in np.unique(self.A)]


    def get_design_interaction(self, other):
        '''
        Design matrix columns of the interaction of this nested factor with
        ``other``.
        '''
        A,B,S  = self.NEST.A, other.A, self.A
        X      = []
        for uA,US in zip(self.NEST.u, self.u):
            for uB in other.u[1:]:
                for uS in US[1:]:
                    x      = np.zeros(self.J)
                    x[(A==uA)&(B==uB)&(S==uS)] =  1
                    X.append(x)
        return np.asarray(X).T

    def get_design_interaction_3way(self, other, another):
        '''
        Design matrix columns of the three-way interaction with ``other`` and
        ``another``.
        '''
        A,B,C,S  = self.NEST.A, other.A, another.A, self.A
        X        = []
        for uA,US in zip(self.NEST.u, self.u):
            for uB in other.u[1:]:
                for uC in another.u[1:]:
                    for uS in US[1:]:
                        x      = np.zeros(self.J)
                        x[(A==uA)&(B==uB)&(C==uC)&(S==uS)] =  1
                        X.append(x)
        return np.asarray(X).T

    def get_design_main(self):
        '''
        Design matrix columns of this nested factor's main effect.
        '''
        A, B = self.NEST.A, self.A
        X    = []
        for uA, UB in zip(self.NEST.u, self.u):
            for uB in UB[1:]:
                x = np.zeros(self.J)
                x[(A == uA) & (B == uB)] = 1
                X.append(x)
        return np.asarray( X ).T

    def get_Q(self):
        '''
        Variance component matrices with one ``(J,J)`` diagonal matrix per
        level.
        '''
        Q = []
        for u in self.u:
            for uu in u:
                q = np.asarray(np.diag(self.A==uu), dtype=float)
                Q.append(q)
        return Q

    @property
    def nlevels(self):
        '''
        Total number of levels.
        '''
        return int( np.unique(self.A).size )


class FactorNested2(Factor):
    '''
    Factor C nested within B nested within A.
    '''

    def __init__(self, A, nestfactor, name='C'):
        self.NEST0 = nestfactor.NEST      # the outer factor
        self.NEST1 = nestfactor           # the middle factor
        super().__init__(A, name=name)


    def _parse(self, level_names=None):
        A, B, C  = self.NEST0.A, self.NEST1.A, self.A
        uA, UB   = self.NEST0.u, self.NEST1.u
        self.J   = self.A.size
        self.u   = [[np.unique(C[(A == uuA) & (B == uuB)])  for uuB in uB]
                    for uuA, uB in zip(uA, UB)]
        self.n   = [[uu.size  for uu in u]  for u in self.u]
        self.unames = [f'{self.name}{uu}'  for uu in np.unique(self.A)]


    def get_design_main(self):
        '''
        Design matrix columns of this nested factor's main effect.
        '''
        A, B, C = self.NEST0.A, self.NEST1.A, self.A
        X = []
        for uA, UB, UUC in zip(self.NEST0.u, self.NEST1.u, self.u):
            for uB, UC in zip(UB, UUC):
                for uC in UC[1:]:
                    x = np.zeros(self.J)
                    x[(A == uA) & (B == uB) & (C == uC)] = 1
                    X.append(x)
        return np.asarray( X ).T

    def get_Q(self):
        '''
        Variance component matrices with one ``(J,J)`` diagonal matrix per
        level.
        '''
        Q = []
        for u in self.u:
            for uu in u:
                for uuu in uu:
                    Q.append( np.asarray(np.diag(self.A == uuu), dtype=float) )
        return Q

    @property
    def nlevels(self):
        '''
        Total number of levels.
        '''
        return int( np.unique(self.A).size )


class FactorNestedTwoWay(Factor):
    '''
    Subjects nested within the cells of a two-way design.
    '''

    def __init__(self, SUBJ, A, B, name='SUBJ'):
        self.NEST0 = A
        self.NEST1 = B
        super().__init__(SUBJ, name=name)


    def _parse(self, level_names=None):
        A, B, S  = self.NEST0.A, self.NEST1.A, self.A
        uA, uB   = self.NEST0.u, self.NEST1.u
        self.J   = self.A.size
        self.u   = [[np.unique( S[(A == uuA) & (B == uuB)] )  for uuB in uB]
                    for uuA in uA]
        self.n   = [[uu.size  for uu in u]  for u in self.u]
        self.unames = [f'{self.name}{uu}'  for uu in np.unique(self.A)]


    def get_design_interaction(self, other):
        '''
        Design matrix columns of the subject-by-``other`` interaction.
        '''
        A, B, C, S = self.NEST0.A, self.NEST1.A, other.A, self.A
        X = []
        for uA in self.NEST0.u:
            for uB in self.NEST1.u:
                uS = np.unique( S[(A == uA) & (B == uB)] )
                for uC in other.u[1:]:
                    for uuS in uS[1:]:
                        x = np.zeros(self.J)
                        x[(A == uA) & (B == uB) & (C == uC) & (S == uuS)] = 1
                        X.append(x)
        return np.asarray(X).T

    def get_design_main(self):
        '''
        Design matrix columns of the subject effect.
        '''
        A, B, S = self.NEST0.A, self.NEST1.A, self.A
        X = []
        for uuA in np.unique(A):
            for uuB in np.unique(B):
                uS = np.unique( S[(A == uuA) & (B == uuB)] )
                for uuS in uS[1:]:
                    x = np.zeros(self.J)
                    x[(A == uuA) & (B == uuB) & (S == uuS)] = 1
                    X.append(x)
        return np.asarray( X ).T

    @property
    def nlevels(self):
        '''
        Total number of levels.
        '''
        return int( np.unique(self.A).size )
