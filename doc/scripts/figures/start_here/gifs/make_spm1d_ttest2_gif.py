'''
Generate spm1d_ttest2_light.gif and spm1d_ttest2_dark.gif: two CSV files and a two-sample t test in Jupyter.

    python make_spm1d_ttest2_gif.py [--scale SCALE]
'''
import io, os, re
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import spm1d
from PIL import Image, ImageDraw, ImageFont
import argparse
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--scale', type=float, default=1.0, help='width scale factor (default: 1.0, i.e. 760 px)')
args = ap.parse_args()

from _gif import write_pair


#  the two CSV files that the New users pages offer for download
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'source', 'start_here', 'data')
y0 = np.loadtxt(os.path.join(DATA, 'group0.csv'), delimiter=',')
y1 = np.loadtxt(os.path.join(DATA, 'group1.csv'), delimiter=',')

# real figures from spm1d
def render(plotfn):   # render a matplotlib figure in memory (no files are written)
    fig = plt.figure(figsize=(5.2, 2.8), dpi=100)
    ax = plt.axes()
    plotfn(ax)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')
def f_meansd(ax):
    spm1d.plot.plot_mean_sd(y0, ax=ax)
    spm1d.plot.plot_mean_sd(y1, ax=ax, linecolor='r', facecolor='r')
    ax.relim(); ax.autoscale()   # spm1d 0.4.55 keeps the first group's y limits
def f_spmi(ax):
    spm = spm1d.stats.ttest2(y1, y0)
    spmi = spm.inference(0.05)
    spmi.plot(ax=ax)
FIG1 = render(f_meansd)
FIG2 = render(f_spmi)

W, H = 760, 600
F = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', '')   # DejaVu fonts bundled with matplotlib
mono = ImageFont.truetype(F+'DejaVuSansMono.ttf', 14)
sans = ImageFont.truetype(F+'DejaVuSans.ttf', 13)
sanss = ImageFont.truetype(F+'DejaVuSans.ttf', 12)
sansb = ImageFont.truetype(F+'DejaVuSans-Bold.ttf', 13)
BG, BAR, GRAY, BORDER = (255,255,255), (243,243,243), (120,120,120), (207,207,207)
KW, STR, TXT = (0,128,0), (186,33,33), (0,0,0)
DESK = (214,222,232)

frames = []
def add(img, ms): frames.append((img.copy(), ms))

# ---- scene 1: two spreadsheet windows ----
def sheet(g, x0, y0_, name, Y):
    ww, rh, hw, cw = 640, 26, 112, 74
    ncol = 6
    hh = 30 + rh*(1+Y.shape[0]) + 1
    g.rectangle([x0+4, y0_+5, x0+ww+4, y0_+hh+5], fill=(170,178,190))   # shadow
    g.rectangle([x0, y0_, x0+ww, y0_+hh], fill=BG, outline=(150,150,150))
    g.rectangle([x0, y0_, x0+ww, y0_+30], fill=(232,232,232), outline=(150,150,150))
    for k,c in enumerate([(255,95,87),(254,188,46),(40,200,64)]):
        g.ellipse([x0+12+k*20, y0_+9, x0+24+k*20, y0_+21], fill=c)
    tw = sansb.getlength(name); g.text((x0+ww/2-tw/2, y0_+8), name, font=sansb, fill=TXT)
    gy = y0_+30
    g.rectangle([x0+1, gy, x0+ww-1, gy+rh], fill=(240,240,240))
    g.rectangle([x0+1, gy, x0+hw, gy+rh*(1+Y.shape[0])], fill=(240,240,240))
    for j in range(ncol+1):
        cx = x0+hw+j*cw
        lab = f'Point {j}' if j < ncol else '...'
        lw = sanss.getlength(lab)
        g.text((cx+cw/2-lw/2, gy+6), lab, font=sanss, fill=(60,60,60))
        g.line([cx, gy, cx, gy+rh*(1+Y.shape[0])], fill=BORDER)
    for i in range(Y.shape[0]+1):
        g.line([x0+1, gy+rh*(i+1), x0+ww-1, gy+rh*(i+1)], fill=BORDER)
    for i in range(Y.shape[0]):
        ry = gy+rh*(i+1)
        g.text((x0+8, ry+6), f'Observation {i+1}', font=sanss, fill=(60,60,60))
        for j in range(ncol):
            s = f'{Y[i,j]:.3f}'
            sw = sanss.getlength(s)
            g.text((x0+hw+(j+1)*cw-6-sw, ry+6), s, font=sanss, fill=TXT)
        g.text((x0+hw+ncol*cw+cw/2-6, ry+6), '...', font=sanss, fill=GRAY)
def desk(n):
    im = Image.new('RGB', (W, H), DESK); g = ImageDraw.Draw(im)
    if n >= 1: sheet(g, 30, 40, 'group0.csv', y0)
    if n >= 2: sheet(g, 90, 270, 'group1.csv', y1)
    return im
add(desk(1), 1600)
add(desk(2), 3200)

# ---- scene 2: Jupyter notebook ----
cells = [["import numpy as np",
          "import spm1d",
          "",
          "y0 = np.loadtxt('group0.csv', delimiter=',')",
          "y1 = np.loadtxt('group1.csv', delimiter=',')"],
         ["spm1d.plot.plot_mean_sd(y0)",
          "spm1d.plot.plot_mean_sd(y1, linecolor='r', facecolor='r')"],
         ["spm = spm1d.stats.ttest2(y1, y0)",
          "spmi = spm.inference(0.05)",
          "spmi.plot()"]]
outs = [None, FIG1, FIG2]
LH, CX, TOP = 21, 92, 16
def colour_tokens(line):
    for tok in re.findall(r"'[^']*'?|\w+|\s+|.", line):
        yield tok, (KW if tok == 'import' else STR if tok.startswith("'") else TXT)
def page(state, scroll):
    # state: list per cell of (nchars, ran); None = cell not present
    im = Image.new('RGB', (W, 1800), BG); g = ImageDraw.Draw(im)
    y = TOP; active = None
    for k,(code, st) in enumerate(zip(cells, state)):
        if st is None: break
        nch, ran = st
        h = len(code)*LH + 16
        g.rectangle([84, y, W-16, y+h], fill=(247,247,247), outline=BORDER if ran else (66,165,245))
        g.text((18, y+10), f'[{k+1}]:' if ran else '[ ]:', font=mono, fill=(48,63,159))
        left = nch; last = (CX, y+10)
        for i, line in enumerate(code):
            if left < 0: break
            part = line[:left]; left -= len(line)+1
            x = CX
            for tok, c in colour_tokens(part):
                g.text((x, y+10+i*LH), tok, font=mono, fill=c); x += mono.getlength(tok)
            last = (x, y+10+i*LH)
        if not ran: active = last
        y += h + 12
        if ran and outs[k] is not None:
            im.paste(outs[k], (CX, y)); y += outs[k].height + 12
    if active: g.rectangle([active[0]+1, active[1]+1, active[0]+2, active[1]+17], fill=TXT)
    view = Image.new('RGB', (W, H), BG)
    view.paste(im.crop((0, scroll, W, scroll+H-35)), (0, 35))
    gv = ImageDraw.Draw(view)
    gv.rectangle([0,0,W,34], fill=BAR); gv.text((14,9), 'ttest2.ipynb', font=sansb, fill=TXT)
    gv.text((W-120,9), 'Python 3', font=sans, fill=GRAY); gv.line([0,34,W,34], fill=BORDER)
    return view, y

def total(code): return sum(len(l)+1 for l in code)
state = [None]*3; scroll = 0
for k, code in enumerate(cells):
    state[k] = (0, False)
    # scroll so the new cell and its output fit
    full = [(total(c), True) for c in cells[:k+1]]
    _, ybottom = page(full, 0)
    need = max(0, ybottom - (H-35) + 4)
    while scroll < need:
        scroll = min(need, scroll+55); add(page(state, scroll)[0], 60)
    add(page(state, scroll)[0], 400)
    ends = np.cumsum([len(l)+1 for l in code]); n = 0; T = total(code)
    while n < T:
        nxt = min(T, n+3)
        hit = [e for e in ends if n < e <= nxt]
        if hit: nxt = hit[0]
        n = nxt; state[k] = (n, False)
        add(page(state, scroll)[0], 200 if hit else 65)
    add(page(state, scroll)[0], 400)
    state[k] = (T, True)
    add(page(state, scroll)[0], 2500 if outs[k] is not None else 500)
frames[-1] = (frames[-1][0], 5000)

write_pair(frames, [frames[1][0], frames[20][0], frames[-1][0], page([(0,False)], 0)[0]], 'spm1d_ttest2', (round(W*args.scale), round(H*args.scale)))
