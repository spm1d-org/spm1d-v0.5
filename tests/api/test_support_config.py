'''
spm1d.get_config.
'''

import getpass
import os
import platform
import subprocess
import sys

import spm1d


SRC = os.path.dirname( os.path.dirname( os.path.abspath(spm1d.__file__) ) )


def _python(code):
    env = dict(os.environ)
    env['PYTHONPATH'] = SRC + os.pathsep + env.get('PYTHONPATH', '')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [ln for ln in out.stdout.strip().split('\n') if ln.strip()]
    return lines[-1].strip() if lines else ''


def test_reports_the_packages_a_result_depends_on():
    s = str( spm1d.get_config() )
    for name in ('spm1d', 'rft1d', 'numpy', 'scipy', 'matplotlib',
                 'python', 'platform', 'install'):
        assert name in s, name
    assert spm1d.__version__ in s


def test_values_are_available_programmatically():
    d = spm1d.get_config().asdict()
    assert d['spm1d'] == spm1d.__version__
    assert d['install'] in ('installed', 'source')
    assert str( spm1d.get_config() ).count('\n') == len(d) - 1


def test_extra_packages_are_appended_not_substituted():
    c = spm1d.get_config( packages=['pytest', 'numpy'] )
    d = c.asdict()
    assert 'pytest' in d
    assert d['numpy'] == spm1d.get_config().asdict()['numpy']
    assert c.names.count('numpy') == 1          # asked for again, not duplicated


def test_a_missing_package_is_named_rather_than_raising():
    d = spm1d.get_config( packages=['definitely_not_a_package'] ).asdict()
    assert d['definitely_not_a_package'] == 'not installed'


def test_nothing_identifying_is_reported():
    s     = str( spm1d.get_config() ).lower()
    leaks = [platform.node(), os.path.expanduser('~'), os.sep + 'spm1d']
    try:
        leaks.append( getpass.getuser() )
    except Exception:                      # no account name on this system
        pass
    for x in leaks:
        x = (x or '').strip().lower()
        if len(x) > 2:                     # a one- or two-character match is noise
            assert x not in s, f'configuration leaks {x!r}'


def test_asking_for_the_configuration_does_not_import_matplotlib():
    assert _python(
        'import sys, spm1d;'
        ' spm1d.get_config();'
        ' print("matplotlib" in sys.modules or "matplotlib.pyplot" in sys.modules)'
    ) == 'False'


def test_the_matplotlib_version_is_reported_even_though_it_is_not_imported():
    d = spm1d.get_config().asdict()
    assert d['matplotlib'] != 'not installed'


def test_version_is_pep_440():
    import re
    pep440 = re.compile(
        r'^([1-9][0-9]*!)?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))*'
        r'((a|b|rc)(0|[1-9][0-9]*))?(\.post(0|[1-9][0-9]*))?(\.dev(0|[1-9][0-9]*))?$')
    assert pep440.match( spm1d.__version__ ), spm1d.__version__
