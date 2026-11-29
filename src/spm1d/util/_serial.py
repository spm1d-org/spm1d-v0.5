
'''
Dictionary serialization of result objects.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np


_MASK_SUFFIX = '__mask'


def _store(v):
    '''Attribute value as stored in the dictionary.'''
    if isinstance(v, np.ma.MaskedArray):
        return np.ma.getdata( v ), np.asarray( np.ma.getmaskarray(v), dtype=bool )
    if isinstance(v, np.generic):
        return v.item(), None
    if isinstance(v, (list, tuple)):
        if len(v) and all( isinstance(x, (bool, int, float, np.generic)) for x in v ):
            return np.asarray( v ), None
        return list( v ), None
    return v, None


class _Attrs(dict):
    '''Attribute mapping of a MemGroup.'''

    def __contains__(self, key):
        return dict.__contains__( self, key )

    def __getitem__(self, key):
        v = super().__getitem__( key )
        if dict.__contains__( self, key + _MASK_SUFFIX ):
            v = np.ma.masked_array( v, mask=super().__getitem__(key + _MASK_SUFFIX) )
        return v

    def __iter__(self):
        return iter( self.names() )

    def __len__(self):
        return len( self.names() )

    def __setitem__(self, key, value):
        v, mask = _store( value )
        super().__setitem__( key, v )
        if mask is not None:
            super().__setitem__( key + _MASK_SUFFIX, mask )


    def items(self):
        return [(k, self[k]) for k in self.names()]

    def keys(self):
        return self.names()

    def names(self):
        '''Attribute names without mask companions.'''
        return [k for k in super().keys() if not k.endswith(_MASK_SUFFIX)]


class MemGroup(object):
    '''
    In-memory replacement for an h5py group.
    '''

    def __init__(self):
        self.attrs   = _Attrs()
        self._groups = {}

    def __contains__(self, name):
        return name in self._groups

    def __getitem__(self, name):
        return self._groups[name]


    def create_group(self, name):
        g = MemGroup()
        self._groups[name] = g
        return g

    @classmethod
    def from_dict(cls, d):
        g = cls()
        for k, v in d.items():
            if isinstance(v, dict):
                g._groups[k] = cls.from_dict( v )
            else:
                dict.__setitem__( g.attrs, k, v )
        return g

    def keys(self):
        return list( self._groups.keys() )

    def to_dict(self):
        d = {}
        for k in dict.keys( self.attrs ):            # mask companions included
            d[k] = dict.__getitem__( self.attrs, k )
        for k, g in self._groups.items():
            d[k] = g.to_dict()
        return d


#  HDF5 object headers are limited to 64 KB. A value whose bytes exceed the
#  threshold below becomes a dataset of the same name and attrs[name] reads it
#  back from wherever it is.
_H5_ATTR_MAX_BYTES = 16384


class _H5Attrs(object):
    '''
    Attribute mapping of an H5Group (large arrays stored as datasets).
    '''

    def __init__(self, g):
        self._g = g

    def __contains__(self, key):
        return (key in self._g.attrs) or (key in self._dataset_names())

    def __getitem__(self, key):
        if key in self._g.attrs:
            return self._g.attrs[key]
        if key in self._dataset_names():
            return self._g[key][()]
        from .. exceptions import SPM1DFileError
        raise SPM1DFileError( key )

    def __iter__(self):
        return iter( self.keys() )

    def __len__(self):
        return len( self.keys() )

    def __setitem__(self, key, value):
        a = np.asarray( value )
        if (a.dtype.kind in 'biufc') and (a.nbytes > _H5_ATTR_MAX_BYTES):
            if key in self._g:
                del self._g[key]
            self._g.create_dataset( key, data=a )
        else:
            self._g.attrs[key] = value

    def _dataset_names(self):
        import h5py
        return [k for k in self._g.keys() if isinstance( self._g[k], h5py.Dataset )]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def keys(self):
        return list( self._g.attrs.keys() ) + self._dataset_names()


class H5Group(object):
    '''
    Wrapper around an h5py group.
    '''

    def __init__(self, g):
        self._g    = g
        self.attrs = _H5Attrs( g )

    def __contains__(self, name):
        return name in self.keys()

    def __getitem__(self, name):
        return H5Group( self._g[name] )

    def create_group(self, name):
        return H5Group( self._g.create_group( name ) )

    def keys(self):
        import h5py
        return [k for k in self._g.keys() if isinstance( self._g[k], h5py.Group )]


def to_dict(obj, **kwargs):
    '''Dictionary form of any object with ``write_to_h5group``.'''
    g = MemGroup()
    obj.write_to_h5group( g, **kwargs )
    return g.to_dict()


def from_dict(reader, d):
    '''Rebuild an object from its dictionary form.'''
    return reader( MemGroup.from_dict(d) )


class DictSerial(object):
    '''
    Mixin that adds ``_to_dict`` and ``_from_dict``.
    '''

    @classmethod
    def _from_dict(cls, d):
        return from_dict( cls.from_h5group, d )

    def _to_dict(self):
        return to_dict( self )


def _dict_value(v):
    '''Attribute value as stored by ``AttrDictSerial``.'''
    if hasattr( v, '_to_dict' ):
        return v._to_dict()
    if isinstance(v, (list, tuple)) and len(v) and all( hasattr(x, '_to_dict') for x in v ):
        return [ x._to_dict()  for x in v ]
    if isinstance(v, tuple) and not all( isinstance(x, (bool, int, float, np.generic)) for x in v ):
        return [ _dict_value(x)  for x in v ]        # a mixed tuple such as (name, array)
    return v


class AttrDictSerial(object):
    '''
    Mixin that adds ``_to_dict`` to result classes without an HDF5 writer.
    '''
    _dict_exclude = ()
    _dict_include = ()

    def _to_dict(self):
        g = MemGroup()
        g.attrs['class'] = type( self ).__name__
        names = [ k for k in dir( self ) if not k.startswith( '_' ) and (k not in self._dict_exclude) ]
        for k in sorted( names ):
            try:
                v = getattr( self, k )
            except Exception:
                continue
            if callable( v ) and not isinstance( v, np.ndarray ):
                continue
            g.attrs[k] = _dict_value( v )
        for k in self._dict_include:
            g.attrs[ k.lstrip( '_' ) ] = _dict_value( getattr( self, k ) )
        return g.to_dict()
