
# Copyright (C) 2026  Todd Pataky

import numpy as np


def none2empty(x):
    if x is None:
        x = '_spm1d_None'
    return x

def back2none(x):
    if isinstance(x, str) and (x == '_spm1d_None'):
        x = None
    return x


from .. util._serial import DictSerial


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal( np.asarray(a), np.asarray(b) )
    return a == b


class InputArguments(DictSerial):
    def __init__(self, *args, **kwargs):
        self.args   = args
        self.kwargs = kwargs

    def __eq__(self, other):
        return self.isequal(other)


    @staticmethod
    def from_h5group(group):
        g0     = group['args']
        g1     = group['kwargs']
        args   = [g0.attrs[f'arg{i}']  for i in range( len(g0.attrs) )]
        kwargs = dict( **g1.attrs )
        for i,x in enumerate(args):
            try:
                args[i] = x.item()
            except (AttributeError, ValueError):
                pass
            args[i] = back2none( args[i] )
        for k,v in kwargs.items():
            try:
                kwargs[k] = v.item()
            except (AttributeError, ValueError):
                pass
            kwargs[k] = back2none( kwargs[k] )
        return InputArguments( *args, **kwargs )

    def isequal(self, other):
        if type(self) != type(other):
            return False
        if len(self.args) != len(other.args):
            return False
        for arg0,arg1 in zip(self.args, other.args):
            if not _same(arg0, arg1):
                return False
        if set(self.kwargs) != set(other.kwargs):
            return False
        return all( _same(self.kwargs[k], other.kwargs[k])  for k in self.kwargs )

    def write_to_h5group( self, group ):
        g_args   = group.create_group('args')
        g_kwargs = group.create_group('kwargs')
        for i,x in enumerate(self.args):
            x    = none2empty( x )
            g_args.attrs[f'arg{i}'] = x
        for k,v in self.kwargs.items():
            v    = none2empty( v )
            g_kwargs.attrs[k] = v

