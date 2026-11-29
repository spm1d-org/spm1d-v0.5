"""
Simulate the distribution of the field maximum and compare its survival
function with the random field theory (RFT) prediction.

WHY THIS EXISTS
---------------
All 1D inference results carry p_zmax, the RFT probability that the field's
maximum exceeds the observed extreme.  RFT's exceedance probability is the
Poisson clumping form 1 - exp(-E[EC]), which is accurate for high thresholds
(small p) and departs from the true exceedance probability for low thresholds
(large p).  The figures on the "Reporting p values" theory page show the
simulated survival function of the maximum, P(zmax > u), against the RFT
prediction, so that the accuracy of a reported p value can be read directly
off the curves.

WHAT IS SIMULATED
-----------------
  * Gaussian fields:  Q = 101 nodes, FWHM in {5, 10, 20, 40}, 50,000 fields
    each (rft1d.randn1d), the maximum of z against rft1d.norm.sf(u).  (The
    maximum of |z| is stored too, for the two-tailed case, but the page shows
    one-tailed inference only;  tailedness is a separate matter.)
  * One-sample t fields:  J in {5, 20} observations, FWHM in {10, 25}, 20,000
    fields each, t = mean / (sd / sqrt(J)) at every node, against
    rft1d.t.sf(u, J - 1) with the known FWHM.

USAGE
-----
    python nonsignificant_results.py simulate      # ~2 min
    python nonsignificant_results.py plot

Results are cached in _p_zmax_work/ beside this script, and the figures are
written as light and dark pairs (see ../_style.py).
"""

import os, sys
import numpy as np
import rft1d
from matplotlib import pyplot as plt
plt.rc( 'font', size=11 )

HERE    = os.path.dirname( os.path.abspath(__file__) )
WORK    = os.path.join( HERE, '_p_zmax_work' )
sys.path.insert( 0, os.path.join( HERE, '..' ) )
Q       = 101
FWHMS   = [5, 10, 20, 40]
TCASES  = [(5, 10), (5, 25), (20, 10), (20, 25)]      # (J, FWHM)
SEED    = 0



def simulate(n_gauss=50000, n_t=20000):
    os.makedirs( WORK, exist_ok=True )
    for fwhm in FWHMS:
        np.random.seed( SEED )
        y = rft1d.randn1d( n_gauss, Q, fwhm, pad=True )
        np.savez_compressed( os.path.join(WORK, f'gauss_fwhm{fwhm:03d}.npz'),
                             zmax=y.max(axis=1), amax=np.abs(y).max(axis=1) )
        print( f'Gaussian  FWHM={fwhm}  done' )
    for J, fwhm in TCASES:
        np.random.seed( SEED )
        tmax, amax = np.empty( n_t ), np.empty( n_t )
        for i in range( n_t ):
            y       = rft1d.randn1d( J, Q, fwhm, pad=True )
            t       = y.mean(axis=0) / ( y.std(axis=0, ddof=1) / np.sqrt(J) )
            tmax[i] = t.max()
            amax[i] = np.abs(t).max()
        np.savez_compressed( os.path.join(WORK, f'ttest_J{J:03d}_fwhm{fwhm:03d}.npz'), tmax=tmax, amax=amax )
        print( f'ttest  J={J}  FWHM={fwhm}  done' )


def _trim(ax):
    ax.spines['top'].set_visible( False )
    ax.spines['right'].set_visible( False )


def _sf_panel(ax, cases, loader, sf_theory, heights, label):
    from _style import PALETTE, gray, isdark
    #  the darkest logo color disappears on the dark background:  the dark
    #  style uses the same hues lightened
    colors  = ('#b7ecf6', '#6fd3e8', '#2eb0ce', '#1a87a0') if isdark() else PALETTE
    bg      = plt.rcParams['axes.facecolor']
    for case, c in zip( cases, colors ):
        m    = loader( case )
        sf   = np.array( [ (m > h).mean() for h in heights ] )
        ax.plot( heights, sf_theory(case, heights), '-', color=c, lw=2, label=label(case) )
        ax.plot( heights, sf, 'o', color=c, ms=4, mfc=bg, mew=1.5 )
    ax.plot( [], [], '-', color=gray( 0.3 ), lw=2, label='Theoretical (RFT)' )
    ax.plot( [], [], 'o', color=gray( 0.3 ), ms=4, mfc=bg, mew=1.5, label='Simulated' )
    for p in (0.5, 0.2, 0.05):
        ax.axhline( p, color=gray( 0.8 ), lw=0.8, zorder=0 )
        ax.text( heights[-1], p, f' p = {p}', va='center', ha='left', color=gray( 0.4 ), fontsize=9 )
    ax.set_xlabel( 'u' )
    ax.set_ylabel( 'P( z$_\\mathrm{max}$ > u )' )
    ax.set_ylim( 0, 1.05 )
    _trim( ax )


def plot_gaussian():
    fig, ax = plt.subplots( 1, 1, figsize=(6.5, 4.6) )
    heights = np.linspace( 0, 4, 41 )
    load1 = lambda f: np.load( os.path.join(WORK, f'gauss_fwhm{f:03d}.npz') )['zmax']
    sf1   = lambda f, h: np.asarray( rft1d.norm.sf(h, Q, f) )
    _sf_panel( ax, FWHMS, load1, sf1, heights, lambda f: f'FWHM = {f}' )
    ax.legend( frameon=False, fontsize=9 )
    fig.tight_layout()
    return fig


def plot_ttest():
    fig, ax = plt.subplots( 1, 1, figsize=(6.5, 4.6) )
    heights = np.linspace( 0, 6, 49 )
    load1 = lambda c: np.load( os.path.join(WORK, f'ttest_J{c[0]:03d}_fwhm{c[1]:03d}.npz') )['tmax']
    sf1   = lambda c, h: np.asarray( rft1d.t.sf(h, c[0] - 1, Q, c[1]) )
    lab   = lambda c: f'J = {c[0]}, FWHM = {c[1]}'
    _sf_panel( ax, TCASES, load1, sf1, heights, lab )
    ax.legend( frameon=False, fontsize=9 )
    fig.tight_layout()
    return fig


def print_table():
    '''Simulated P(zmax > u) at the heights where RFT gives p = 0.05 ... 0.8.'''
    ps = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
    for key, tail, k in [('zmax', 'one-tailed', 1)]:
        print( f'\n{tail}:  simulated probability at the height where RFT gives p' )
        print( '| RFT p | ' + ' | '.join( f'FWHM {w}' for w in FWHMS ) + ' |' )
        print( '|---|' + '---|' * len(FWHMS) )
        for p in ps:
            row = []
            for fwhm in FWHMS:
                m = np.load( os.path.join(WORK, f'gauss_fwhm{fwhm:03d}.npz') )[key]
                u = float( rft1d.norm.isf( p / k, Q, fwhm ) )
                row.append( f'{(m > u).mean():.3f}' )
            print( f'| {p} | ' + ' | '.join(row) + ' |' )


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'simulate':
        simulate()
    elif cmd == 'plot':
        from _style import savepair
        savepair( plot_gaussian, __file__, 'p_zmax_gaussian', dpi=120 )
        savepair( plot_ttest, __file__, 'p_zmax_ttest', dpi=120 )
        print_table()
