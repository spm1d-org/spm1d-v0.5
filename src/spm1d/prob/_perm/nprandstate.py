
# Copyright (C) 2026  Todd Pataky

import numpy as np


from ... util._serial import DictSerial


class NumpyRandomState(tuple, DictSerial):
    
    def __eq__(self, other):
        for x0,x1 in zip(self, other):
            if isinstance(x0, np.ndarray):
                if not np.all(x0==x1):
                    return False
            elif x0!=x1:
                return False
        return True
    
    def __new__(cls, state=None):
        if state is None:
            state = np.random.get_state()
        return super().__new__( cls, state )

    @staticmethod
    def from_h5group(group):
        state  = []
        for i in range(group.attrs['nparams']):
            x  = group.attrs[f'state{i}']
            try:
                x = x.item()
            except (AttributeError, ValueError):
                pass
            state.append( x )
        return NumpyRandomState(state)

    def write_to_h5group(self, group):
        group.attrs['nparams'] = len(self)
        for i,x in enumerate(self):
            group.attrs[f'state{i}'] = x