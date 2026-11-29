"""
Generate the Euler-characteristic density table for the K2 normality field.
"""

import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, '_k2_ec_work')
OUT  = os.path.abspath(os.path.join(HERE, '..', '..', 'src', 'spm1d', 'stats',
                                    '_diag', 'k2_ec_table.npz'))

#  Dense where h changes fastest and sparse above;  the top of the grid is far
#  beyond any realistic sample size, and h is held constant above it.
JGRID = [8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 56,
         64, 80, 96, 128, 160, 200, 256]
UGRID = np.round(np.arange(2.0, 60.01, 0.1), 4)

Q_CAL    = 101      # field length used for calibration;  h does not depend on it
FWHM_CAL = 20.0     # ditto for the smoothness


def _h_for_J(J, nfields, seed0=0, Q=Q_CAL, fwhm=FWHM_CAL, progress=False):
    """h(u) for one sample size:  FWHM * E[local maxima above u] / L."""
    import rft1d
    from spm1d.stats.normality.k2 import k2_fields
    L     = float(Q - 1)
    counts = np.zeros(UGRID.size)
    t0    = time.time()
    for i in range(nfields):
        np.random.seed(seed0 + i)
        y = rft1d.randn1d(J, Q, fwhm, pad=True)
        y = y - y.mean(axis=0)
        k = k2_fields(y)[0]
        #  interior local maxima;  ">=" on one side so a flat top counts once
        m = k[1:-1][ (k[1:-1] >= k[:-2]) & (k[1:-1] > k[2:]) ]
        if m.size:
            counts += (m[:, None] >= UGRID[None, :]).sum(axis=0)
        if progress and (i+1) % 20000 == 0:
            print('      J=%d  %d/%d  %.0fs' % (J, i+1, nfields, time.time()-t0),
                  flush=True)
    return fwhm * (counts / nfields) / L


def generate(Js, nfields, seed0=0):
    os.makedirs(WORK, exist_ok=True)
    for J in Js:
        f = os.path.join(WORK, 'h_J%04d_s%08d_n%08d.npz' % (J, seed0, nfields))
        if os.path.exists(f):
            print('   J=%-4d already done' % J, flush=True); continue
        t0 = time.time()
        h  = _h_for_J(J, nfields, seed0=seed0)
        np.savez_compressed(f, J=J, u=UGRID, h=h, nfields=nfields,
                            seed0=seed0, Q=Q_CAL, fwhm=FWHM_CAL)
        print('   J=%-4d %d fields in %.0fs -> %s'
              % (J, nfields, time.time()-t0, os.path.basename(f)), flush=True)


def _rho0_for_J(J, nsamples, seed, chunk=200000):
    #  rho0(u):  P(K2 > u) at a SINGLE node, for a sample of size J.
    #  This is the R0 term of the expected EC and is a property of the
    #  statistic alone -- no field, no smoothness, no geometry.  Samples are
    #  the columns of a (J x chunk) array so k2_fields does the work
    #  vectorised.
    from spm1d.stats.normality.k2 import k2_fields
    counts = np.zeros(UGRID.size, dtype=np.int64)
    rng    = np.random.default_rng(seed)
    done   = 0
    while done < nsamples:
        m = min(chunk, nsamples - done)
        k = k2_fields( rng.standard_normal((J, m)) )[0]
        counts += (k[None, :] > UGRID[:, None]).sum(axis=1)
        done   += m
    return counts / float(nsamples)


def generate_rho0(Js, nsamples, seed0=0):
    os.makedirs(WORK, exist_ok=True)
    for J in Js:
        f = os.path.join(WORK, 'r0_J%04d_s%08d_n%010d.npz'
                               % (J, seed0, nsamples))
        if os.path.exists(f):
            print('   rho0 J=%-4d already done' % J, flush=True); continue
        t0 = time.time()
        r  = _rho0_for_J(J, nsamples, (seed0, J, nsamples))
        np.savez_compressed(f, J=J, u=UGRID, rho0=r, nsamples=nsamples,
                            seed0=seed0)
        print('   rho0 J=%-4d %d samples in %.0fs' % (J, nsamples,
              time.time()-t0), flush=True)


def combine():
    fs = sorted(f for f in os.listdir(WORK) if f.startswith('h_J'))
    if not fs:
        raise SystemExit('nothing in %s' % WORK)
    #  pool the chunks of each J by field count;  h is a mean over fields, so
    #  the pooled value is the weighted mean and the seed ranges never overlap
    acc = {}
    seen = set()
    for f in fs:
        d = np.load(os.path.join(WORK, f))
        J, n, s0 = int(d['J']), int(d['nfields']), int(d['seed0'])
        assert np.allclose(d['u'], UGRID), '%s has a different u grid' % f
        key = (J, s0)
        assert key not in seen, 'duplicate seed range for J=%d' % J
        seen.add(key)
        a = acc.setdefault(J, [np.zeros(UGRID.size), 0])
        a[0] += d['h'] * n
        a[1] += n
    #  the same pooling for the R0 plane
    acc0, seen0 = {}, set()
    for f in sorted(x for x in os.listdir(WORK) if x.startswith('r0_J')):
        d = np.load(os.path.join(WORK, f))
        J, n, s0 = int(d['J']), int(d['nsamples']), int(d['seed0'])
        assert np.allclose(d['u'], UGRID), '%s has a different u grid' % f
        key = (J, s0, n)
        assert key not in seen0, 'duplicate seed range for rho0 J=%d' % J
        seen0.add(key)
        a = acc0.setdefault(J, [np.zeros(UGRID.size), 0])
        a[0] += d['rho0'] * n
        a[1] += n
    Js = sorted(acc)
    missing = [J for J in Js if J not in acc0]
    if missing:
        raise SystemExit('no rho0 for J = %s;  run with --what rho0 first'
                         % ', '.join(str(J) for J in missing))
    H  = [acc[J][0]  / acc[J][1]   for J in Js]
    N  = [acc[J][1]                for J in Js]
    R0 = [acc0[J][0] / acc0[J][1]  for J in Js]
    N0 = [acc0[J][1]               for J in Js]
    o  = np.argsort(Js)
    Js = np.array(Js)
    np.savez_compressed(OUT,
                        J=Js[o], u=UGRID, h=np.array(H)[o],
                        nfields=np.array(N)[o],
                        rho0=np.array(R0)[o], nsamples0=np.array(N0)[o],
                        Q_cal=Q_CAL, fwhm_cal=FWHM_CAL)
    print('wrote %s' % OUT)
    print('   %d sample sizes from %d to %d, %d levels from %g to %g'
          % (len(Js), min(Js), max(Js), UGRID.size, UGRID[0], UGRID[-1]))
    print('   %.1f KiB' % (os.path.getsize(OUT)/1024))


if __name__ == '__main__':
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'src')))
    ap = argparse.ArgumentParser()
    ap.add_argument('--J', type=int, nargs='*', default=None,
                    help='sample sizes to generate (default: the whole grid)')
    ap.add_argument('--nfields', type=int, default=100000)
    ap.add_argument('--seed0',   type=int, default=0)
    ap.add_argument('--nsamples', type=int, default=10000000,
                    help='0D samples per J for the R0 plane')
    ap.add_argument('--what', choices=['h', 'rho0', 'both'], default='both')
    ap.add_argument('--combine', action='store_true')
    a = ap.parse_args()
    if a.combine:
        combine()
    else:
        if a.what in ('h', 'both'):
            generate(a.J or JGRID, a.nfields, seed0=a.seed0)
        if a.what in ('rho0', 'both'):
            generate_rho0(a.J or JGRID, a.nsamples, seed0=a.seed0)
