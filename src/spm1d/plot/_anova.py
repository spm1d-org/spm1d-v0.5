

# Copyright (C) 2026  Todd Pataky

def _plot_F_list(FF, plot_threshold_label=True, plot_p_values=True, autoset_ylim=True):
    #  importing spm1d must not import matplotlib
    import numpy as np
    import matplotlib.pyplot as plt

    m      = FF.nfactors
    #  Labels belong to the design's contrasts. A list built without a design
    #  gets untitled panels.
    labels = FF.effect_labels or ([None] * len(FF))
    AX     = []
    for i,F in enumerate(FF):
        ax = plt.subplot(m,m,i+1)
        F.plot(ax=ax)
        ax.set_title( labels[i] )
        if F.isinference:
            if plot_threshold_label:
                F.plot_threshold_label(fontsize=8)
            if plot_p_values:
                F.plot_p_values(size=8)
        AX.append(ax)
        if i%m > 0:
            ax.set_ylabel('')
    if len(FF)>2:
        AXX  = []
        if m==2:
            AXX  = [ AX[0] ]
        elif m==3:
            if len(FF)==7:
                AXX = AX[:4]
        [ax.set_xticklabels([])    for ax in AXX]
    if autoset_ylim:
        ylim   = np.array(  [ax.get_ylim()  for ax in AX]  )
        ylim   = ylim[:,0].min(), ylim[:,1].max()
        plt.setp(AX, ylim=ylim)

