'''
Comparison of critical heights across inference results.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


_COLS = ('analysis', 'STAT', 'df', 'FWHM', 'resels', 'zc')


def _rows(objs, labels=None):
    """Flatten SPM lists and keep each item's label."""
    out = []
    for i, o in enumerate(objs):
        lab = None if (labels is None) or (i >= len(labels)) else labels[i]
        sub = getattr(o, 'labels', None)
        if isinstance(o, (list, tuple)):
            names = list(sub) if sub else [None] * len(o)
            for s, n in zip(o, names):
                out.append( (n, s) )
        else:
            out.append( (lab, o) )
    return out


def _cell(spm, name):
    if name == 'STAT':
        return str( getattr(spm, 'STAT', '?') )
    if name == 'df':
        df = getattr(spm, 'df', None)
        if df is None:
            return '-'
        return '(%s)' % ', '.join(
            ('%.3f' % float(v)).rstrip('0').rstrip('.') for v in np.atleast_1d(df) )
    if name == 'FWHM':
        v = getattr(spm, 'fwhm', None)
        return '-' if v is None else '%.4f' % float(v)
    if name == 'resels':
        r = getattr(spm, 'resels', None)
        if r is None:
            return '-'
        return '%.4f' % float( np.atleast_1d(r)[-1] )
    if name == 'zc':
        v = getattr(spm, 'zc', None)
        if v is None:
            return '-'
        v = np.atleast_1d( np.asarray(v, dtype=float) ).ravel()
        return '%.4f' % float(v[0]) if v.size == 1 else '(%.4f, %.4f)' % (v[0], v[-1])
    return '-'


def _print_zc_comparison(spms, labels=None):
    '''
    Print one row per inference result showing STAT, df, FWHM, resels and zc.
    '''
    rows = _rows( spms, labels )

    named = [(lab or ('analysis %d' % (i+1)), spm) for i, (lab, spm) in enumerate(rows)]
    body  = [[lab] + [_cell(spm, c) for c in _COLS[1:]] for lab, spm in named]
    head  = list( _COLS )
    w     = [max(len(head[j]), max(len(r[j]) for r in body)) for j in range(len(head))]

    line  = lambda cells: '  '.join( c.ljust(w[j]) for j, c in enumerate(cells) ).rstrip()
    s     = [line(head), '  '.join('-' * x for x in w)]
    s    += [line(r) for r in body]

    fwhm  = [_cell(spm, 'FWHM') for _, spm in named]
    if len(set(fwhm)) == 1 and fwhm[0] != '-':
        s.append('')
        s.append('FWHM is identical across rows: these analyses share one fitted')
        s.append('model. The thresholds therefore differ only because the')
        s.append('reference distributions do.')
    elif len(named) > 1 and '-' not in fwhm:
        s.append('')
        s.append('FWHM DIFFERS across rows: these analyses were fitted separately,')
        s.append('so their fields have different geometry and the thresholds are')
        s.append('not commensurable.')

    #  0D has no clusters.
    anyfield = any( getattr(spm, 'dim', 0) == 1 for _, spm in named )
    if anyfield and (len({ _cell(spm, 'zc') for _, spm in named }) > 1):
        s.append('')
        s.append('Cluster-level p values are not comparable across rows: a cluster')
        s.append('extent probability depends on the primary threshold height, and')
        s.append('that differs above.')

    print( '\n'.join(s) + '\n' )
