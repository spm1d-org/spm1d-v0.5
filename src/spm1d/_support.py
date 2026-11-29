
'''
System information for bug reports.
'''

# Copyright (C) 2026  Todd Pataky


import os
import platform
import sys


_PACKAGES = ('spm1d', 'rft1d', 'numpy', 'scipy', 'matplotlib')


def _version(name):
    '''
    Package version preferably selected as ``__version__`` over install
    metadata.
    '''
    mod = sys.modules.get(name)
    v   = None if (mod is None) else getattr(mod, '__version__', None)
    if v is not None:
        return str(v)
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return 'not installed'


def _install_kind():
    '''
    Whether spm1d was installed or is being run from a source tree.
    '''
    parts = os.path.abspath( __file__ ).split( os.sep )
    inst  = ('site-packages' in parts) or ('dist-packages' in parts)
    return 'installed' if inst else 'source'


class Config(object):
    '''
    Snapshot of dependency versions and platform.
    '''

    def __init__(self, packages=None):
        names         = list( _PACKAGES if (packages is None) else packages )
        #: Reported package names in order.
        self.names    = names
        #: Version string per package name (``"not installed"`` if absent).
        self.packages = dict( [(s, _version(s)) for s in names] )
        #: Python version and implementation.
        self.python   = '%d.%d.%d (%s)' % (sys.version_info[:3]
                                           + (platform.python_implementation(),))
        #: Operating system and machine.
        self.platform = platform.platform()
        #: ``"installed"`` (site-packages) or ``"source"`` (checkout).
        self.install  = _install_kind()

    def __repr__(self):
        return self.asstr()

    def _rows(self):
        rows = [(s, self.packages[s]) for s in self.names]
        rows.append( ('python',   self.python) )
        rows.append( ('platform', self.platform) )
        rows.append( ('install',  self.install) )
        return rows

    def asdict(self):
        '''
        Values as a dictionary.

        :Returns:

        - Dictionary with one entry per package plus ``python``, ``platform``
          and ``install``

        :Example:

            >>> import spm1d
            >>> config = spm1d.get_config()
            >>> print( sorted( config.asdict().keys() )[:4] )
            ['install', 'matplotlib', 'numpy', 'platform']
        '''
        d = dict( self.packages )
        d['python']   = self.python
        d['platform'] = self.platform
        d['install']  = self.install
        return d

    def asstr(self):
        '''
        Printed form with one aligned "name value" pair per line.

        :Returns:

        - String (same as ``print( config )``)

        :Example:

            >>> import spm1d
            >>> config = spm1d.get_config()
            >>> print( config.asstr().splitlines()[0].split()[0] )
            spm1d
        '''
        rows = self._rows()
        n    = max( [len(k) for k, v in rows] )
        return '\n'.join( ['%-*s  %s' % (n, k, v) for k, v in rows] )


def get_config(packages=None):
    '''
    Versions and platform for bug report submission.

    :Parameters:

    - *packages* --- sequence of additional package names to report (default
      None)

    :Returns:

    - **Config** object.

    :Example:

        >>> import spm1d
        >>> print( spm1d.get_config() )
        spm1d       0.5.0
        rft1d       0.2.8
        numpy       2.1.0
        scipy       1.14.0
        matplotlib  3.9.0
        python      3.12.4 (CPython)
        platform    macOS-15.1-arm64-arm-64bit
        install     installed

    '''
    names = list( _PACKAGES )
    if packages is not None:
        names += [s for s in packages if s not in names]
    return Config( names )
