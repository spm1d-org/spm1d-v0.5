

'''
Utilities for __repr__ methods.
'''

# Copyright (C) 2026  Todd Pataky


def _build_fmt_dict():
    from . import _str as _strmodule
    keys,values = [],[]
    for s in dir(_strmodule):
        if not s.startswith('_'):
            keys.append(s)
            values.append( eval(f'_strmodule.{s}') )
    return dict( zip(keys,values) )
    


class DisplayParams(list):
    def __init__(self, obj):
        super().__init__( [ ] )
        self.obj  = obj
        self.fmt  = _build_fmt_dict()
        self.attrs = {}


    def add(self, key, fmt=None, suffix=None, attr=None):
        #  "attr" names the attribute to read when it differs from the
        #  displayed key (a private attribute shown under its plain name)
        fmt = '%s' if (fmt is None) else fmt
        self.attrs[key] = key if (attr is None) else attr
        self.append( (key,fmt,suffix) )

    def add_default_header(self):
        self.add_header( self.obj.__class__.__name__ )

    def add_header(self, s):
        self.append( (s, None, None) )

    def asstr(self):
        s = ''
        n = max( [len(k)  for k in self.keys] )
        for k,v,sfx in self:
            if v is None:
                s += f'{k}'
            elif isinstance(v, str):
                x  = getattr(self.obj, self.attrs[k])
                s += f'    {k:<{n}} : {v%x}'
            elif callable(v):
                x  = getattr(self.obj, self.attrs[k])
                s += f'    {k:<{n}} : {v(x)}'
            s += '\n' if sfx is None else f' {sfx}\n'
        return s

    @property
    def keys(self):
        for k,v,sfx in self:
            if v is not None:
                yield k


