"""
Figures of the "spm1d Performance" theory page.

The false positive rates (FPRs) measured under heteroscedasticity and
non-sphericity are drawn here. The two baseline FPR figures are simulation
results produced outside the repository and are kept as they are.

The FPRs are simulation results (alpha = 0.05). cov_model='iid' results are
drawn in red and cov_model='unstructured' results in cyan. Rows without a
result in one dimensionality are left empty in that panel.

USAGE
-----
    python performance.py
"""

import os, sys
import numpy as np
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import outdir

FIGDIR  = outdir( __file__ )
ALPHA   = 0.05
RED     = '#d0453a'
CYAN    = '#2eb0ce'

#  (label, {dim: (iid, unstructured)}),  None marks a missing result;
#  a label without results is a group heading
ROWS = [
    ('Heteroscedasticity', None),
    ('ttest2    6, 18     2× SD in smaller group', {1: (0.31, 0.058)}),
    ('ttest2    20, 5     4× SD', {0: (None, 0.054), 1: (None, 0.075)}),
    ('anova1    6, 6, 6   9× variance', {0: (0.069, 0.052)}),
    ('anova1    9, 6, 3   equal variances', {0: (0.048, 0.055)}),
    ('anova1    9, 6, 3   9× variance in smallest group', {0: (0.162, 0.081), 1: (0.562, 0.048)}),
    ('anova1    9, 6, 3   9× variance in largest group', {0: (0.027, 0.054)}),
    ('Nonsphericity', None),
    ('anova1rm     3 × 10    spherical', {0: (0.050, 0.038), 1: (0.048, 0.040)}),
    ('anova1rm     3 × 8     non-spherical', {0: (0.076, 0.057)}),
    ('anova1rm     3 × 10    non-spherical', {1: (0.162, 0.047)}),
    ('anova1rm     4 × 8     non-spherical', {0: (0.078, 0.045), 1: (0.153, 0.048)}),
    ('anova3onerm  effect C       unequal variances', {1: (0.105, None)}),
    ('anova3onerm  effect A×B×C   AR(1) correlation', {1: (0.082, None)}),
]


def plot():
    import matplotlib
    matplotlib.use( 'Agg' )
    from matplotlib import pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    os.makedirs( FIGDIR, exist_ok=True )
    n = len( ROWS )
    for theme, fname, ink, bg in (('light', 'violation_fpr_light.png', '0.15', 'white'), ('dark', 'violation_fpr_dark.png', '0.85', 'none')):
        fig, axs = plt.subplots( 1, 2, figsize=(10.5, 1.0 + 0.32 * n), sharey=True )
        for ax, dim in zip( axs, (0, 1) ):
            for i, (label, res) in enumerate( ROWS ):
                if res is None or dim not in res:
                    continue
                iid, uns = res[dim]
                if (iid is not None) and (uns is not None):
                    ax.plot( [iid, uns], [i, i], '-', color=ink, alpha=0.3, lw=1, zorder=2 )
                if iid is not None:
                    ax.plot( iid, i, 'o', ms=6, color=RED, mec=ink, mew=0.4, zorder=3 )
                if uns is not None:
                    ax.plot( uns, i, 'o', ms=6, color=CYAN, mec=ink, mew=0.4, zorder=3 )
            ax.axvline( ALPHA, color=ink, lw=1, ls='--', zorder=1 )
            ax.set_xscale( 'log' )
            ax.set_xlim( 0.015, 0.8 )
            ax.set_ylim( n - 0.5, -0.5 )
            ticks = [0.02, 0.05, 0.1, 0.2, 0.5]
            ax.set_xticks( ticks )
            ax.set_xticklabels( [str(t) for t in ticks] )
            ax.minorticks_off()
            ax.set_title( f'{dim}D data', color=ink, fontsize=11 )
            ax.set_xlabel( 'false positive rate', color=ink )
            ax.grid( axis='x', color=ink, alpha=0.15 )
            ax.tick_params( colors=ink )
            for s in ax.spines.values():
                s.set_color( ink )
            ax.set_facecolor( 'none' )
        axs[0].set_yticks( range(n) )
        axs[0].set_yticklabels( [] )
        tr = blended_transform_factory( fig.transFigure, axs[0].transData )
        for i, (label, res) in enumerate( ROWS ):
            if res is None:
                fig.text( 0.01, i, label, transform=tr, va='center', ha='left', fontsize=10, fontweight='bold', color=ink )
            else:
                fig.text( 0.02, i, label, transform=tr, va='center', ha='left', fontsize=8.5, family='monospace', color=ink )
        axs[0].plot( [], [], 'o', ms=6, color=RED, mec=ink, mew=0.4, label="cov_model='iid'" )
        axs[0].plot( [], [], 'o', ms=6, color=CYAN, mec=ink, mew=0.4, label="cov_model='unstructured'" )
        leg = axs[0].legend( loc='lower right', fontsize=8.5, frameon=False )
        for t in leg.get_texts():
            t.set_color( ink )
        fig.patch.set_facecolor( bg )
        fig.subplots_adjust( left=0.38, right=0.98, top=0.93, bottom=0.11, wspace=0.06 )
        fig.savefig( os.path.join(FIGDIR, fname), dpi=120, facecolor=bg, transparent=(theme == 'dark') )
        plt.close( fig )


if __name__ == '__main__':
    plot()
