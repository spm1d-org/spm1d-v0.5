
'''
Decorators.
'''

# Copyright (C) 2026  Todd Pataky

from functools import wraps
from time import perf_counter


def spm1d_timer(f):
    '''
    Print the run time of ``f`` when ``spm1d.settings.timer_on`` is True.
    '''
    @wraps(f)
    def timed(*args, **kwargs):
        from .. import settings
        if not settings.timer_on:
            return f(*args, **kwargs)
        start  = perf_counter()
        result = f(*args, **kwargs)
        print( f'[spm1d_timer: {f.__name__}] elapsed time: {perf_counter() - start:.5} s' )
        return result
    return timed
