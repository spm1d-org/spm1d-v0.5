'''
Make the v0.4 reference importable.

Several tests compare v0.5 against released v0.4, which means importing two
versions of one package into one interpreter.

    pip install --target .v4ref --no-deps "spm1d==0.4.58"
    mv .v4ref/spm1d .v4ref/spm1d_v4
'''

import importlib.util
import pathlib
import sys


def _add_v4_reference():
    try:
        spec = importlib.util.find_spec('spm1d_v4')
    except ImportError:
        spec = None
    if (spec is not None) and (spec.loader is not None):
        return
    d = pathlib.Path(__file__).parent / '.v4ref'
    if d.is_dir():
        sys.path.insert(0, str(d))


_add_v4_reference()
