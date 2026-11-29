'''
spm1d attribute errors.

Misspelled method or attribute names raise an SPM1DAttributeError.
'''

# Copyright (C) 2026  Todd Pataky

import difflib


def _closest(name, candidates):
    m = difflib.get_close_matches( name, candidates, n=1, cutoff=0.6 )
    return m[0] if m else None


def _message(what, name, candidates):
    msg = f'{what} has no attribute "{name}".'
    s   = _closest( name, candidates )
    if s is not None:
        msg += f' Did you mean "{s}"?'
    return msg


class AttrHints(object):
    '''
    Mixin that turns an unknown public attribute into an SPM1DAttributeError
    with a "did you mean" suggestion.
    '''

    def __getattr__(self, name):
        from . exceptions import SPM1DAttributeError
        cls = type(self).__name__
        #  A property that raises AttributeError falls through to __getattr__.
        #  It is read again so that its own error surfaces.
        descriptor = getattr( type(self), name, None )
        if (descriptor is not None) and hasattr( descriptor, '__get__' ):
            return descriptor.__get__( self, type(self) )
        if name.startswith('_'):
            raise SPM1DAttributeError( f'{cls} object has no attribute "{name}".', name=name, obj=self )
        #  _attr_hints maps a missing name to (attribute to point at, note). A
        #  None attribute leaves the note standing alone.
        hint = ( getattr( type(self), '_attr_hints', None ) or {} ).get( name )
        if hint is not None:
            other, note = hint
            if other is None:
                raise SPM1DAttributeError( f'{cls} object has no attribute "{name}". {note}', name=name, obj=self )
            raise SPM1DAttributeError( f'{cls} object has no attribute "{name}". Did you mean "{other}"? {note}', name=name, obj=self )
        candidates = [ n  for n in dir( type(self) )  if not n.startswith('_') ]
        try:
            candidates += [ n  for n in vars( self )  if not n.startswith('_') ]
        except TypeError:
            pass
        raise SPM1DAttributeError( _message( f'{cls} object', name, sorted(set(candidates)) ), name=name, obj=self )


def module_getattr(modname, namespace, hints=None):
    '''
    Module-level ``__getattr__`` that gives public spm1d modules the same "did
    you mean" errors. ``hints`` maps removed names to a note on what replaced
    them.
    '''
    hints = hints or {}
    def __getattr__(name):
        from . exceptions import SPM1DAttributeError
        if name.startswith('_'):
            raise SPM1DAttributeError( f'module "{modname}" has no attribute "{name}".', name=name )
        if name in hints:
            raise SPM1DAttributeError( f'module "{modname}" has no attribute "{name}". {hints[name]}', name=name )
        candidates = sorted( n  for n in namespace  if not n.startswith('_') )
        raise SPM1DAttributeError( _message( f'module "{modname}"', name, candidates ), name=name )
    return __getattr__
