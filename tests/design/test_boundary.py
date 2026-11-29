'''
Import boundary of spm1d.stats._glm.design.
'''

import ast
import os


HERE = os.path.dirname( os.path.abspath(__file__) )
SRC  = os.path.abspath( os.path.join(HERE, '..', '..', 'src') )

DESIGN_MODULES = {
    'spm1d.stats._glm.design'           : 'src/spm1d/stats/_glm/design/__init__.py',
    'spm1d.stats._glm.design.designs'   : 'src/spm1d/stats/_glm/design/designs.py',
    'spm1d.stats._glm.design.factors'   : 'src/spm1d/stats/_glm/design/factors.py',
    'spm1d.stats._glm.design.contrasts' : 'src/spm1d/stats/_glm/design/contrasts.py',
    'spm1d.stats._glm.design.varcomp'   : 'src/spm1d/stats/_glm/design/varcomp.py',
    'spm1d.stats._glm.design.build'     : 'src/spm1d/stats/_glm/design/build.py',
}

FORBIDDEN_PACKAGES = ('spm1d.stats', 'spm1d.prob', 'rft1d')

DESIGN_PACKAGE = 'spm1d.stats._glm.design'


def _inside_design(target):
    return target == DESIGN_PACKAGE or target.startswith(DESIGN_PACKAGE + '.')

ALLOWED = ('spm1d.util', 'spm1d._settings', 'spm1d.exceptions')


BASELINE = set()


def _resolve(modname, node):
    '''Resolve an ast import node to absolute module names.'''
    out = []
    if isinstance(node, ast.Import):
        out = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            base = node.module or ''
        else:
            parts = modname.split('.')
            if not _is_package(modname):          # a module: "." is its package
                parts = parts[:-1]
            if node.level > 1:
                parts = parts[:-(node.level - 1)]
            base  = '.'.join(parts + ([node.module] if node.module else []))
        out = [base]
    return [o for o in out if o]


def _is_package(modname):
    path = _module_path(modname)
    return bool(path) and path.endswith('__init__.py')


def _parse(path):
    """Parse a source file."""
    with open(path, encoding='utf-8') as fh:
        return ast.parse( fh.read() )


def _violations():
    found = set()
    for modname, relpath in DESIGN_MODULES.items():
        path = os.path.join(SRC, '..', relpath)
        tree = _parse(path)
        for node in ast.walk(tree):
            for target in _resolve(modname, node):
                if any(target == a or target.startswith(a + '.') for a in ALLOWED):
                    continue
                if _inside_design(target):
                    continue
                for pkg in FORBIDDEN_PACKAGES:
                    if target == pkg or target.startswith(pkg + '.'):
                        found.add( (modname, target) )
    return found


def test_design_modules_exist():
    for relpath in DESIGN_MODULES.values():
        assert os.path.exists(os.path.join(SRC, '..', relpath)), relpath


def test_boundary_violations_match_the_baseline():
    found = _violations()
    new   = found - BASELINE
    gone  = BASELINE - found
    msg   = []
    if new:
        msg.append('NEW boundary violations (the design layer must not import '
                   + ', '.join(FORBIDDEN_PACKAGES) + '):\n  '
                   + '\n  '.join('%s -> %s' % v for v in sorted(new)))
    if gone:
        msg.append('Boundary violations have been REMOVED -- good. Update '
                   'BASELINE in this file to match:\n  '
                   + '\n  '.join('%s -> %s' % v for v in sorted(gone)))
    assert not msg, '\n\n'.join(msg)


def test_factors_and_contrasts_are_already_clean():
    found = {m for m, _ in _violations()}
    assert 'spm1d.stats._glm.design.factors'   not in found
    assert 'spm1d.stats._glm.design.contrasts' not in found


def _internal_imports(modname, tree):
    """spm1d.* modules imported by this one, at any nesting depth."""
    out = set()
    for node in ast.walk(tree):
        for target in _resolve(modname, node):
            if target == 'spm1d' or target.startswith('spm1d.'):
                out.add(target)
    return out


def _module_path(modname):
    rel = os.path.join(*modname.split('.')) + '.py'
    p   = os.path.join(SRC, rel)
    if os.path.exists(p):
        return p
    p = os.path.join(SRC, *modname.split('.'), '__init__.py')
    return p if os.path.exists(p) else None


def test_transitive_closure_reaches_no_statistics():
    seen, todo, bad = set(), set(DESIGN_MODULES), []
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        seen.add(mod)
        path = _module_path(mod)
        if path is None:                      # spm1d itself, or a from-import
            continue                          # of a NAME rather than a module
        for target in _internal_imports(mod, _parse(path)):
            if _inside_design(target):
                continue
            for pkg in FORBIDDEN_PACKAGES:
                if target == pkg or target.startswith(pkg + '.'):
                    bad.append('%s -> %s' % (mod, target))
            if any(target == a or target.startswith(a + '.') for a in ALLOWED):
                continue
            if target not in seen:
                todo.add(target)
    assert not bad, ('the design layer transitively reaches the statistics:\n  '
                     + '\n  '.join(sorted(set(bad))))


def test_design_package_imports_in_a_fresh_interpreter():
    import subprocess, sys
    code = ('import sys; sys.path.insert(0, %r); '
            'import spm1d.stats._glm.design as d; '
            'print(",".join(sorted(d.__all__)))' % SRC)
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    names = set( r.stdout.strip().split(',') )
    assert {'designs', 'factors', 'contrasts', 'varcomp', 'build'} <= names, r.stdout


def test_glm_no_longer_holds_the_design_modules():
    for name in ('designs', 'factors', 'contrasts', 'varcomp'):
        p = os.path.join(SRC, 'spm1d', 'stats', '_glm', name + '.py')
        assert not os.path.exists(p), 'left behind in _glm: %s' % p
