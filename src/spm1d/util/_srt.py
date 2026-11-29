
'''
Array sorting utilities.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np


def argsort_columns(*args, reverse=True):
    '''
    Sort array columns in reverse order (long-form order for ANOVA factors).
    '''
    a   = np.vstack(args).T
    if reverse:
        ind = np.lexsort(  a.T[::-1]  )
    else:
        ind = np.lexsort(  a.T  )
    return ind