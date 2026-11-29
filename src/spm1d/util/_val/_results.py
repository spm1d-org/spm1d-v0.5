
# Copyright (C) 2026  Todd Pataky

import numpy as np

#  The plot methods forward to spm1d.plot. That module imports matplotlib only
#  when a plot is drawn.


class SimulationResults(object):
    def __init__(self, z, validator):
        self.x         = np.asarray(z, dtype=float)
        self.validator = validator

    def __repr__(self):
        s  = f'{self.__class__.__name__}\n'
        s += f'  n       = {self.n}\n'
        s += f'  x       = {self._xstr}\n'
        s += f'  xc      = {self._xcstr}\n'
        s += f'  p       = {self._pstr}\n'
        s += f'  tol     = {self.tol:.5f}\n'
        s += f'  isvalid = {self.isvalid}\n'
        return s


    @property
    def _pstr(self):
        return f'{self.p:.5f}'

    @property
    def _xcstr(self):
        return f'{self.xc:.5f}'

    @property
    def _xstr(self):
        return f'({self.n},) array'


    @property
    def alpha(self):
        return self.validator.alpha

    @property
    def fpr(self):
        return self.p

    @property
    def isvalid(self):
        return bool( abs(self.p - self.alpha) <= self.tol )

    @property
    def n(self):
        return self.x.size

    @property
    def p(self):
        if self.valtype=='h0':
            return self.x.mean(axis=0)
        elif self.valtype=='p':
            return (self.x < self.alpha).mean(axis=0)
        elif self.valtype=='z':
            return (self.x > self.xc).mean(axis=0)

    def plot(self):
        from ... plot import plot_validation
        return plot_validation( self )

    @property
    def tol(self):
        '''
        Validation tolerance.
        '''
        if self.validator._tol is not None:
            return self.validator._tol
        a = self.alpha
        return self.validator.nsd * ( a * (1 - a) / self.n ) ** 0.5

    @property
    def valtype(self):
        return self.validator.valtype

    @property
    def xc(self):
        if self.valtype=='z':
            return self.validator.u
        else:
            return self.alpha
        
        
class SimulationResultsMultiContrast(SimulationResults):
    @property
    def _pstr(self):
        return str( np.around(self.p, 5) )

    @property
    def _xcstr(self):
        return str( np.around(self.xc, 5) )

    @property
    def _xstr(self):
        return f'({self.n},{self.m}) array'


    @property
    def isvalid_omnibus(self):
        return bool( abs(self.p_omnibus - self.alpha) <= self.tol )

    @property
    def m(self):
        return self.x.shape[1]

    @property
    def n(self):
        return self.x.shape[0]

    @property
    def p_omnibus(self):
        if self.valtype=='h0':
            return self.x.mean()
        elif self.valtype=='p':
            return (self.x < self.alpha).mean()
        elif self.valtype=='z':
            return (self.x > self.xc).mean()

    def plot(self):
        from ... plot import plot_validation_multi
        return plot_validation_multi( self )
        
