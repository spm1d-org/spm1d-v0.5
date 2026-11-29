
'''
Classes for high-level plotting.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np
import matplotlib.pyplot as plt
from . import _style


eps    = np.finfo(float).eps   # smallest float, used to avoid divide-by-zero errors


def plot_cluster(ax, cluster, **kwargs):
    '''
    Plot one suprathreshold cluster as a filled polygon.
    '''
    from matplotlib.patches import Polygon
    parts = (cluster._c0, cluster._c1) if cluster.iswrapped else (cluster,)
    h     = []
    for c in parts:
        patch = Polygon( c._asarray(), **kwargs )
        ax.add_patch( patch )
        h.append( patch )
    return h


class DataPlotter(object):
    def __init__(self, ax=None):
        self.ax        = self._gca(ax)
        self.x         = None

    @staticmethod
    def _gca(ax):
        if ax is None:
            return plt.gca()
        from matplotlib.axes import Axes
        if not isinstance(ax, Axes):
            from .. exceptions import SPM1DTypeError
            raise SPM1DTypeError( f'"ax" must be a matplotlib Axes (e.g. from plt.subplots or plt.axes); the given value is of type {type(ax).__name__}.' )
        return ax

    def _set_axlim(self):
        self._set_xlim()
        self._set_ylim()

    def _set_x(self, x, Q):
        self.x         = np.arange(Q) if x is None else x

    def _set_xlim(self):
        plt.setp(self.ax, xlim=(self.x.min(), self.x.max())  )

    def _set_ylim(self):
        def minmax(x):
            return np.ma.min(x), np.ma.max(x)
        ax          = self.ax
        ymin,ymax   = +1e10, -1e10
        for line in ax.lines:
            y0,y1   = minmax( line.get_data()[1] )
            ymin    = min(y0, ymin)
            ymax    = max(y1, ymax)
        for collection in ax.collections:
            datalim = collection.get_datalim(ax.transData)
            y0,y1   = minmax(  np.asarray(datalim)[:,1]  )
            ymin    = min(y0, ymin)
            ymax    = max(y1, ymax)
        for text in ax.texts:
            from matplotlib.backend_bases import RendererBase
            r       = RendererBase()
            bbox    = text.get_window_extent(r)
            y0,y1   = ax.transData.inverted().transform(bbox)[:,1]
            ymin    = min(y0, ymin)
            ymax    = max(y1, ymax)
        dy = 0.075*(ymax-ymin)
        ax.set_ylim(ymin-dy, ymax+dy)

    def plot(self, *args, **kwdargs):
        if self.x is None:
            h = self.ax.plot(*args, **kwdargs)
        else:
            h = self.ax.plot(self.x, *args, **kwdargs)
        return h


    def plot_cloud(self, Y, facecolor=None, edgecolor=None, alpha=0.5, edgelinestyle='-'):
        facecolor, edgecolor = _style.gray(0.8, facecolor), _style.gray(0.8, edgecolor)
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        y0,y1       = Y
        x,y0,y1     = self.x.tolist(), y0.tolist(), y1.tolist()
        x           = [x[0]]  + x  + [x[-1]]
        y0          = [y0[0]] + y0 + [y0[-1]]
        y1          = [y1[0]] + y1 + [y1[-1]]
        y1.reverse()
        x1          = np.copy(x).tolist()
        x1.reverse()
        x,y         = x + x1, y0 + y1
        patches     = PatchCollection(   [  Polygon(  np.array([x,y]).T  )  ], edgecolors=None)
        self.ax.add_collection(patches)
        plt.setp(patches, facecolor=facecolor, edgecolor=edgecolor, alpha=alpha, linestyle=edgelinestyle)
        return patches

    def plot_datum(self, y=0, color=None, linestyle=':'):
        self.ax.axhline(y, color=_style.ink(color), lw=1, linestyle=linestyle)

    def plot_errorbar(self, y, e, x=0, color=None, markersize=10, linewidth=2, hbarw=0.1):
        self.ax.plot(x, y, 'o', markersize=markersize, color=color)
        self.ax.plot([x,x], [y-e, y+e], '-', color=color, lw=linewidth)
        w  = hbarw * e
        self.ax.plot([x-w,x+w], [y-e]*2, '-', color=color, lw=linewidth)
        self.ax.plot([x-w,x+w], [y+e]*2, '-', color=color, lw=linewidth)

    def plot_roi(self, roi, ylim=None, facecolor='b', edgecolor=None, alpha=0.5):
        edgecolor = _style.panel(edgecolor)
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        from .. geom import bwlabel
        L,n       = bwlabel( np.asarray( roi, dtype=bool ) )
        y0,y1     = self.ax.get_ylim() if ylim is None else ylim
        poly      = []
        for i in range(n):
            x0,x1 = np.argwhere(L==(i+1)).flatten()[[0,-1]]
            verts = [(x0,y0), (x1,y0), (x1,y1), (x0,y1)]
            poly.append( Polygon(verts) )
            plt.setp(poly, facecolor=facecolor, edgecolor=edgecolor, alpha=alpha)
        self.ax.add_collection( PatchCollection(poly, match_original=True) )


    def set_ax_prop(self, *args, **kwdargs):
        plt.setp(self.ax, *args, **kwdargs)


class SPMPlotter(DataPlotter):
    def __init__(self, spm, ax=None):
        self.ax        = self._gca(ax)
        self.x         = np.arange(spm.Q)
        self.spm       = spm
        self.z         = None
        self.zma       = None   # masked
        self.ismasked  = None
        self.set_data()

    def _get_statstr(self):
        return 't' if self.spm.STAT=='T' else self.spm.STAT

    def plot(self, color=None, lw=3, label=None):
        h = self.plot_field(color=_style.ink(color), lw=lw, label=label)
        self.plot_datum()
        self._set_ylim()
        return h

    def plot_field(self, **kwdargs):
        keys   = kwdargs.keys()
        if 'color' not in keys:
            kwdargs.update( dict(color=_style.ink()) )
        if ('lw' not in keys) and ('linewidth' not in keys):
            kwdargs.update( dict(lw=2) )
        if ('ls' not in keys) and ('linestyle' not in keys):
            kwdargs.update( dict(ls='-') )
        if 'marker' not in keys:
            kwdargs.update( dict(marker=' ') )
        ax,x    = self.ax, self.x
        if self.ismasked:
            h = ax.plot(x, self.zma, **kwdargs)
        else:
            h = ax.plot(x, self.z, **kwdargs)
        return h[0]


    def plot_ylabel(self):
        ss = self._get_statstr()
        self.ax.set_ylabel( f'SPM{{{ss}}}' , size=16)


    def set_data(self):
        if isinstance(self.spm.z, np.ma.MaskedArray):
            self.zma      = self.spm.z.copy()
            self.z        = np.asarray(self.spm.z, dtype=float)
            self.ismasked = True
        else:
            self.z        = self.spm.z
            self.ismasked = False


class SPMiPlotter(SPMPlotter):
    def __init__(self, spmi, ax=None):
        super(SPMiPlotter, self).__init__(spmi, ax)


    def _box_extent(self, h, renderer):
        '''
        Extent ``(x0, x1, y0, y1)`` of text ``h`` in data units.
        '''
        h.update_bbox_position_size(renderer)
        patch = h.get_bbox_patch()
        bb    = patch.get_window_extent(renderer) if (patch is not None) else h.get_window_extent(renderer)
        (a0,b0),(a1,b1) = self.ax.transData.inverted().transform( [[bb.x0, bb.y0], [bb.x1, bb.y1]] )
        return min(a0,a1), max(a0,a1), min(b0,b1), max(b0,b1)

    def _place_p_values(self, h):
        '''
        Place p value labels clear of the SPM curve.
        '''
        ax       = self.ax
        r        = ax.figure.canvas.get_renderer()
        x        = np.asarray( self.x, dtype=float )
        z        = np.ma.masked_invalid( np.ma.asarray( self.spm.z, dtype=float ) )
        placed   = []
        def clear(ext):
            a0,a1,b0,b1 = ext
            zz   = z[ (x >= a0) & (x <= a1) ]
            if (zz.count() > 0) and not ((zz.max() < b0) or (zz.min() > b1)):
                return False
            for (c0,c1,d0,d1) in placed:
                if (a0 < c1) and (c0 < a1) and (b0 < d1) and (d0 < b1):
                    return False
            return True
        for hh, cluster in zip(h, self.spm.clusters):
            xc,yc     = hh.get_position()
            a0,a1,b0,b1 = self._box_extent(hh, r)
            w,ht      = a1 - a0, b1 - b0
            ex0,ex1   = cluster.endpoints
            xs        = np.linspace(ex0 + 0.5*w, ex1 - 0.5*w, 21) if (ex1 - ex0) > w else np.array([])
            xs        = np.hstack( [[xc], xs[ np.argsort( np.abs(xs - xc) ) ]] )
            pos       = None
            for xx in xs:
                ext   = (xx - 0.5*w, xx + 0.5*w, yc - 0.5*ht, yc + 0.5*ht)
                if clear(ext):
                    pos = (xx, yc)
                    break
            if pos is None:
                lo,hi = ax.get_xlim()
                xc    = min( max(xc, min(lo,hi) + 0.5*w), max(lo,hi) - 0.5*w )   # keep the box inside the axes
                zz    = z[ (x >= xc - 0.5*w) & (x <= xc + 0.5*w) ]
                if cluster.sign < 0:
                    yy = zz.min() - 0.75*ht
                else:
                    yy = zz.max() + 0.75*ht
                pos   = (xc, yy)
            hh.set_position( pos )
            placed.append( self._box_extent(hh, r) )

    def _threshold_label_x(self, h, y, preferred=0.4, n=50, renderer=None):
        '''
        Threshold label x position clear of the SPM curve.
        '''
        ax        = self.ax
        x         = np.asarray( self.x, dtype=float )
        z         = np.ma.masked_invalid( np.ma.asarray( self.spm.z, dtype=float ) )
        x0,x1     = x.min(), x.max()
        r         = renderer
        if r is None:
            try:
                r = ax.figure.canvas.get_renderer()
            except Exception:
                from matplotlib.backend_bases import RendererBase
                r = RendererBase()
        bb        = h.get_window_extent(r)
        inv       = ax.transData.inverted()
        (a0,b0),(a1,b1) = inv.transform( [[bb.x0, bb.y0], [bb.x1, bb.y1]] )
        w,ht      = abs(a1 - a0), abs(b1 - b0)
        if w >= (x1 - x0):
            return x0
        lo,hi     = min(b0,b1) - 0.2*ht, max(b0,b1) + 0.2*ht    # the label's vertical extent, with a margin
        dx        = 0.02*(x1 - x0)                               # horizontal margin, for the line width and glyph edges
        cands     = np.linspace(x0, x1 - w, n)
        cands     = cands[ np.argsort( np.abs(cands - (x0 + preferred*(x1 - x0))) ) ]
        def zseg(xc):
            return z[ (x >= xc - dx) & (x <= xc + w + dx) ]
        #  The first choice is the curve entirely below the label. The second
        #  is the curve entirely above it.
        for test in ( lambda zz: zz.max() < lo,  lambda zz: zz.min() > hi ):
            for xc in cands:
                zz = zseg(xc)
                if (zz.count() == 0) or test(zz):
                    return xc
        return x0


    def plot(self, color=None, lw=3, linestyle='-', marker=' ', facecolor=None, thresh_color=None, label=None, plot_thresh=True):
        self.plot_field(color=_style.ink(color), lw=lw, linestyle=linestyle, marker=marker, label=label)
        self.plot_datum()
        if plot_thresh:
            self.plot_threshold(color=thresh_color)
        self.plot_cluster_patches(facecolor=facecolor)
        self._set_ylim()

    def plot_cluster_patches(self, facecolor=None):
        facecolor = _style.gray(0.8, facecolor)
        h         = []
        if self.spm.clusters is not None:
            for c in self.spm.clusters:
                h += plot_cluster( self.ax, c, color=facecolor )
        return h

    def plot_p_values(self, size=8, offsets=None, offset_all_clusters=None, autoplace=None):
        from .. util._str import p2string
        #  p_cluster is None when nothing survives the threshold and a list of
        #  None for FDR.
        if (not self.spm.p_cluster) or all( p is None  for p in self.spm.p_cluster ):
            return []
        n          = len(self.spm.p_cluster)
        manual     = (offsets is not None) or (offset_all_clusters is not None)
        if offsets is None:
            if offset_all_clusters is None:
                offsets = [(0,0)]*n
            else:
                offsets = [offset_all_clusters]*n
        if len(offsets) < n:
            import warnings
            from .. exceptions import SPM1DUserWarning
            warnings.warn( 'There are fewer offsets than clusters. To set one offset for all clusters use the offset_all_clusters keyword.', SPM1DUserWarning, stacklevel=3 )
        h          = []
        for cluster,offset in zip(self.spm.clusters, offsets):
            x,y    = cluster.centroid
            x     += offset[0]
            y     += offset[1]
            s      = p2string(cluster.p, header=True)
            hh     = self.ax.text(x, y, s, size=size, ha='center', va='center', bbox=dict(facecolor=_style.panel(), alpha=0.3))
            h.append(hh)
        if autoplace is None:
            autoplace = (not manual) and (n <= self._p_autoplace_max)
        if autoplace:
            self._place_p_values(h)
        return h

    def plot_threshold(self, color=None):
        color = _style.ink(color)
        ax,zc,spmi = self.ax, self.spm.zc, self.spm
        if (zc is None) or (not np.isfinite(zc)):  # fdr inference with nothing rejected
            return []
        if spmi.roi is None:
            h      = []
            if spmi.dirn in [0,1,None]:
                h.append( ax.axhline(zc) )
            if spmi.dirn in [0,-1]:
                h.append( ax.axhline(-zc) )
        else:
            if spmi.roi.dtype == bool:
                zz     = np.ma.masked_array([zc]*spmi.Q, np.logical_not(spmi.roi))
                h      = [ax.plot(self.x, zz)]
                if spmi._two_tailed:
                    h.append( ax.plot(self.x, -zz) )
            else:  # directional ROI
                h          = []
                if np.any(spmi.roi>0):
                    zz     = np.ma.masked_array([zc]*spmi.Q, np.logical_not(spmi.roi>0))
                    h.append( ax.plot(self.x, zz) )
                if np.any(spmi.roi<0):
                    zz     = np.ma.masked_array([-zc]*spmi.Q, np.logical_not(spmi.roi<0))
                    h.append( ax.plot(self.x, zz) )
        plt.setp(h, color=color, lw=1, linestyle='--')
        return h

    def plot_threshold_label(self, lower=False, pos=None, **kwdargs):
        spmi      = self.spm
        if 'color' not in kwdargs.keys():
            kwdargs.update( dict(color=_style.accent()) )
        if (spmi.zc is None) or (not np.isfinite(spmi.zc)):
            return None
        s         = r'$\alpha$=%.2f:  $%s_c$=%.3f' %(spmi.alpha, self._get_statstr(), spmi.zc)
        if pos is not None:
            x,y   = pos
            return self.ax.text(x, y, s, **kwdargs)
        y0,y1     = self.ax.get_ylim()
        if lower and spmi._two_tailed:
            y     = -spmi.zc + 0.005*(y1-y0)
        else:
            y     = spmi.zc + 0.005*(y1-y0)
        from matplotlib.text import Text
        plotter   = self
        class _AutoPlacedLabel(Text):
            #  placed again at every draw so that the final axes size is used
            def draw(self, renderer):
                if self.get_visible():
                    x = plotter._threshold_label_x(self, y, renderer=renderer)
                    if x != self.get_position()[0]:
                        self.set_x( x )
                super().draw(renderer)
        kw        = dict(verticalalignment='baseline', horizontalalignment='left', transform=self.ax.transData, clip_on=False)
        kw.update( kwdargs )
        h         = _AutoPlacedLabel(self.x.min(), y, s, **kw)
        self.ax._add_text( h )
        h.set_x( self._threshold_label_x(h, y) )
        return h

    _p_autoplace_max = 2     # automatic placement is attempted for at most this many clusters


