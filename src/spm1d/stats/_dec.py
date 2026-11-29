'''
Decorators for user-facing procedures in spm1d.stats.
'''

# Copyright (C) 2026  Todd Pataky

import functools
import inspect


def _bind(fn, args, kwargs):
    '''
    Check call against procedure signature.
    '''
    try:
        inspect.signature( fn ).bind( *args, **kwargs )
    except TypeError as e:
        from .. exceptions import SPM1DError, SPM1DKeywordError
        msg    = str( e )
        params = [ p  for p in inspect.signature( fn ).parameters  if not p.startswith('_') ]
        if 'unexpected keyword' in msg:
            key = msg.split("'")[-2] if "'" in msg else '?'
            raise SPM1DKeywordError( f'{fn.__name__}() has no keyword argument "{key}". Its arguments are: {", ".join(params)}.' ) from None
        raise SPM1DError( f'{fn.__name__}(): {msg}. Its arguments are: {", ".join(params)}.' ) from None


def _coerce(fn, args, kwargs, skip=()):
    '''
    Convert array-like call arguments to arrays.
    '''
    from . _argchecks import asarray_args, asarray, NO_COERCE
    sig = inspect.signature( fn )
    if any( p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in sig.parameters.values() ):
        return asarray_args( args, kwargs )
    ba  = sig.bind( *args, **kwargs )
    for name, value in list( ba.arguments.items() ):
        if (name in NO_COERCE) or (name in skip):
            continue
        ba.arguments[name] = asarray( value, name )
    return ba.args, ba.kwargs


def appendargs(f):
    '''
    Record input arguments on the returned SPM object.
    '''
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        from . _args import InputArguments
        spm   = f(*args, **kwargs)
        iargs = InputArguments( *args, **kwargs )
        spm._set_args( iargs )
        return spm
    return wrapper


def coerceargs(fn):
    '''
    Convert array-like arguments to arrays for procedures without a Checker.
    '''
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _bind( fn, args, kwargs )
        args, kwargs = _coerce( fn, args, kwargs )
        return fn(*args, **kwargs)
    return wrapper


def checkargs(fn):
    '''
    Convert and validate a procedure's arguments.
    '''
    from . import _argchecks
    Checker = getattr( _argchecks, f'Checker{ fn.__name__.upper() }' )

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _bind( fn, args, kwargs )
        #  Array-like input is coerced first so that the Checker and the
        #  wrapped function both see ndarrays.
        args, kwargs = _coerce( fn, args, kwargs, skip=getattr( Checker, '_no_coerce', () ) )
        #  The Checker receives only the keyword arguments it declares.
        accepted = set( inspect.signature( Checker.__init__ ).parameters )
        ckwargs  = { k:v for k,v in kwargs.items() if k in accepted }
        Checker( *args, **ckwargs ).check()
        return fn(*args, **kwargs)
    return wrapper


_DIMS = {
    'univariate'   : ( ('J', 'number of observations'), ('Q', 'number of domain nodes (1D data)') ),
    'multivariate' : ( ('J', 'number of observations'), ('Q', 'number of domain nodes (1D data)'), ('I', 'number of vector components') ),
}


def docappend(suffix):
    '''
    Append shared text to a function's docstring.
    '''
    def decorate(f):
        doc = f.__doc__ or ''
        indent = ''
        for line in doc.splitlines():
            if line.strip():
                indent = line[:len(line) - len(line.lstrip())]
                break
        i = suffix.find( indent + ':Note:' )
        head, tail = (suffix, '') if i < 0 else (suffix[:i], suffix[i:])
        j = doc.find( indent + ':Example:' )
        if j >= 0:
            doc = doc[:j] + head.lstrip('\n') + '\n' + doc[j:]
        else:
            doc = doc.rstrip() + '\n' + head
        if tail:
            doc = doc.rstrip() + '\n\n' + tail
        f.__doc__ = doc
        return f
    return decorate


def docdims(kind='univariate'):
    '''
    Add a ``:Dimensions:`` field to a procedure's docstring.
    '''
    dims = _DIMS[kind]
    def decorate(f):
        doc = f.__doc__ or ''
        indent = ''
        for line in doc.splitlines():
            if line.strip():
                indent = line[:len(line) - len(line.lstrip())]
                break
        field = indent + ':Dimensions:\n' + ''.join( f'{indent}    - *{sym}* --- {meaning}\n' for sym, meaning in dims ) + '\n'
        for marker in (':Returns:', ':Example:', ':Note:'):
            i = doc.find( indent + marker )
            if i >= 0:
                doc = doc[:i] + field + doc[i:]
                break
        else:
            doc = doc.rstrip() + '\n\n' + field + indent
        f.__doc__ = doc
        return f
    return decorate
