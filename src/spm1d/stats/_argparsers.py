
# Copyright (C) 2026  Todd Pataky

from math import inf
import numpy as np
from .. _argparse import ArgumentParser


def _force_iterations_deprecation_msg():
    msg  = 'The keyword argument "force_iterations" is deprecated and will be removed from a future version of spm1d.\n'
    msg += '  - In spm1d 0.4 "force_iterations=True" confirmed a large number of permutations (more than 1e5).\n'
    msg += '  - In spm1d 0.5 set "nperm" to the number wanted (e.g. "nperm=1000000") instead.'
    return msg

def _iterations_deprecation_msg():
    msg  = 'The keyword argument "iterations" is deprecated and will be removed from a future version of spm1d. Use "nperm" in place of "iterations".'
    return msg

def _two_tailed_deprecation_msg():
    msg  = 'The keyword argument "two_tailed" is deprecated and will be removed from a future version of spm1d.\n'
    msg += '  - Use "dirn=0" for two-tailed inference (the same as "two_tailed=True")\n'
    msg += '  - Use "dirn=1" for one-tailed inference (the same as "two_tailed=False")\n'
    msg += '  - Use "dirn=-1" for opposite-direction one-tailed inference'
    return msg


class InferenceArgumentParser0D( ArgumentParser ):

    def __init__(self, stat, method):
        super().__init__()
        self.stat     = stat
        self.method   = method
        self.kwargs   = None
        self._init()
    
    def _init(self):
        self.add_arg('alpha', type=(int,float,np.floating), range=(0,1), open_range=True)
        self.add_kwarg('method', values=['param','perm'], default='param')
        if self.stat =='T':
            self.add_kwarg(name='dirn', values=[-1,0,1], default=0)
            k = self.add_kwarg(name='two_tailed', values=[True,False,None], default=None)
            k.set_deprecated_warning( _two_tailed_deprecation_msg() )
            self.set_invalid_combinations( ('dirn', 'two_tailed'), [(0,False), (1,True), (-1,True)])
        if self.method in ('param', 'rft'):
            #  A critical value given directly in place of one derived from
            #  alpha (private plumbing of the post hoc thresholds).
            self.add_kwarg(name='_zc', type=(int,float,np.floating), range=(0,inf), open_range=True)
        
        if self.method=='perm':
            k0 = self.add_kwarg(name='iterations', type=(int,np.integer), range=(-1,inf), default=-1, badvalues=list(range(0,10)))
            #  -1 means every unique permutation. None means the smaller of
            #  10000 and the number of unique permutations.
            self.add_kwarg(name='nperm', type=(int,np.integer), range=(-1,inf), default=None, badvalues=list(range(0,10)))
            k1 = self.add_kwarg(name='force_iterations', type=bool)
            
            k0.set_deprecated_warning( _iterations_deprecation_msg() )
            k1.set_deprecated_warning( _force_iterations_deprecation_msg() )
            self.set_invalid_pairs( ('iterations', 'nperm'))
        

    def parse(self, alpha, **kwargs):
        super().parse(alpha, method=self.method, **kwargs)
        self.kwargs = kwargs
        if (self.stat=='T') and ('two_tailed' in kwargs):
            if 'dirn' not in kwargs:
                self.kwargs['dirn'] = 0 if kwargs['two_tailed'] else 1
            self.kwargs.pop( 'two_tailed' )
        if (self.method=='perm') and ('iterations' in kwargs):
            self.kwargs['nperm'] = self.kwargs['iterations']
            self.kwargs.pop('iterations')
        if (self.method=='perm') and ('force_iterations' in kwargs):
            self.kwargs.pop('force_iterations')
        
