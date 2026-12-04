#!/usr/bin/env python
'''
Set package version, example:

    python scripts/update_version.py 0.5.1
'''

# Copyright (C) 2026  Todd Pataky

import datetime
import os
import re
import sys


HERE     = os.path.dirname( os.path.abspath( __file__ ) )
ROOT     = os.path.dirname( HERE )
INIT     = os.path.join( ROOT, 'src', 'spm1d', '__init__.py' )
CITATION = os.path.join( ROOT, 'CITATION.cff' )
README   = os.path.join( ROOT, 'README.md' )


def current_version():
    s = open( INIT ).read()
    return re.search( r"^__version__\s*=\s*'([^']+)'", s, re.M ).group( 1 )


def version_tuple(v):
    m = re.match( r'^(\d+)\.(\d+)\.(\d+)', v )
    return tuple( int( x ) for x in m.groups() )


def main(argv):
    if len( argv ) != 2:
        print( __doc__.strip() )
        return 2
    new = argv[1]
    if not re.fullmatch( r'\d+\.\d+\.\d+', new ):
        print( f'Refused: "{new}" is not of the form N.N.N' )
        return 1
    old = current_version()
    if version_tuple( new ) < version_tuple( old ) or new == old:
        print( f'Refused: "{new}" is not higher than the current version {old}' )
        return 1
    today = datetime.date.today().isoformat()
    s = open( INIT ).read()
    s = re.sub( r"^__version__\s*=\s*'[^']+'", f"__version__ = '{new}'", s, count=1, flags=re.M )
    open( INIT, 'w' ).write( s )
    print( f'{os.path.relpath( INIT, ROOT )}: __version__ = {new}' )
    s = open( CITATION ).read()
    s = re.sub( r'^version: .*$', f'version: {new}', s, count=1, flags=re.M )
    s = re.sub( r'^date-released: .*$', f'date-released: {today}', s, count=1, flags=re.M )
    open( CITATION, 'w' ).write( s )
    print( f'{os.path.relpath( CITATION, ROOT )}: version {new}, date-released {today}' )
    s = open( README ).read()
    s = re.sub( r'!\[version\]\(https://img\.shields\.io/badge/version-[^-]+-blue\)', f'![version](https://img.shields.io/badge/version-{new}-blue)', s, count=1 )
    open( README, 'w' ).write( s )
    print( f'{os.path.relpath( README, ROOT )}: version badge {new}' )
    return 0


if __name__ == '__main__':
    sys.exit( main( sys.argv ) )
