'''
Generate install_light.gif and install_dark.gif: installing spm1d from a notebook in JupyterLab.

    python make_install_gif.py [--scale SCALE]
'''
import io, math, os, sys
import matplotlib
from PIL import Image, ImageDraw, ImageFont
import argparse
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--scale', type=float, default=1.0, help='width scale factor (default: 1.0, i.e. 760 px)')
args = ap.parse_args()

from _gif import write_pair

VERSION  = '0.5.0'
WHEEL_MB = 8.5
PY       = '.../site-packages'

W, H = 760, 600
F = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', '')   # DejaVu fonts bundled with matplotlib
mono  = ImageFont.truetype(F+'DejaVuSansMono.ttf', 14)
monos = ImageFont.truetype(F+'DejaVuSansMono.ttf', 11)
sans  = ImageFont.truetype(F+'DejaVuSans.ttf', 13)
sanss = ImageFont.truetype(F+'DejaVuSans.ttf', 12)
sansb = ImageFont.truetype(F+'DejaVuSans-Bold.ttf', 13)
sansl = ImageFont.truetype(F+'DejaVuSans.ttf', 17)
TXT, GRAY, BORDER = (33,33,33), (110,110,110), (224,224,224)
BLUE, ORANGE = (25,118,210), (243,119,38)
PROMPT = (48,63,159)

frames = []
def add(im, ms): frames.append((im, ms))

def cursor(g, x, y):
    g.polygon([(x,y),(x,y+18),(x+5,y+14),(x+9,y+22),(x+12,y+20),(x+8,y+13),(x+14,y+13)], fill=(255,255,255), outline=(0,0,0))

def window(tabname, kernel=False):
    im = Image.new('RGB', (W,H), (255,255,255)); g = ImageDraw.Draw(im)
    # app window title bar
    g.rectangle([0,0,W,28], fill=(232,232,232))
    for k,c in enumerate([(255,95,87),(254,188,46),(40,200,64)]):
        g.ellipse([12+k*20, 8, 24+k*20, 20], fill=c)
    tw = sansb.getlength('JupyterLab'); g.text((W/2-tw/2, 6), 'JupyterLab', font=sansb, fill=TXT)
    # menu bar
    g.rectangle([0,28,W,54], fill=(255,255,255)); g.line([0,54,W,54], fill=BORDER)
    g.ellipse([12,33,30,51], outline=ORANGE, width=3)
    x = 44
    for m in ['File','Edit','View','Run','Kernel','Tabs','Settings','Help']:
        g.text((x,35), m, font=sanss, fill=TXT); x += sanss.getlength(m)+18
    # left sidebar
    g.rectangle([0,55,34,H], fill=(238,238,238)); g.line([34,55,34,H], fill=BORDER)
    for k in range(4): g.rounded_rectangle([9,70+k*36,25,86+k*36], 3, outline=(150,150,150), width=2)
    # tab bar
    g.rectangle([35,55,W,83], fill=(238,238,238)); g.line([35,83,W,83], fill=BORDER)
    g.rectangle([36,56,206,83], fill=(255,255,255)); g.line([36,56,206,56], fill=BLUE, width=2)
    g.text((48,62), tabname, font=sanss, fill=TXT)
    if kernel:
        g.rectangle([35,84,W,110], fill=(255,255,255)); g.line([35,110,W,110], fill=BORDER)
        for k, s in enumerate(['+', '✂', '▶', '■', '↻']):
            g.text((50+k*28, 88), s, font=sans, fill=GRAY)
        g.text((W-185, 90), 'Python 3 (ipykernel)', font=sanss, fill=TXT)
        g.ellipse([W-30, 92, W-18, 104], outline=GRAY, width=2)
    return im, g

def launcher(mouse=None, pressed=False):
    im, g = window('Launcher')
    g.text((60,104), 'Notebook', font=sansl, fill=TXT)
    tiles = [('Notebook', 'Python 3', '(ipykernel)')]
    tx, ty = 60, 136
    g.rounded_rectangle([tx,ty,tx+112,ty+126], 4, fill=(232,240,254) if pressed else (255,255,255), outline=(190,190,190))
    g.rounded_rectangle([tx+31,ty+16,tx+81,ty+66], 6, fill=(255,255,255), outline=ORANGE, width=3)
    g.text((tx+44,ty+30), 'py', font=sansl, fill=ORANGE)
    g.text((tx+28,ty+82), 'Python 3', font=sanss, fill=TXT); g.text((tx+21,ty+98), '(ipykernel)', font=sanss, fill=TXT)
    g.text((60,290), 'Console', font=sansl, fill=TXT)
    g.rounded_rectangle([60,322,172,380], 4, fill=(255,255,255), outline=(190,190,190))
    g.text((88,344), 'Python 3', font=sanss, fill=TXT)
    g.text((60,400), 'Other', font=sansl, fill=TXT)
    for k, s in enumerate(['Terminal','Text File','Markdown File']):
        x = 60+k*124
        g.rounded_rectangle([x,432,x+112,490], 4, fill=(255,255,255), outline=(190,190,190))
        g.text((x+56-sanss.getlength(s)/2,454), s, font=sanss, fill=TXT)
    if mouse: cursor(g, *mouse)
    return im

def wrap(line, width):
    # wrap long output lines the way the notebook does
    out = []
    while monos.getlength(line) > width:
        n = len(line)
        while monos.getlength(line[:n]) > width: n -= 1
        out.append(line[:n]); line = line[n:]
    return out + [line]

def notebook(cells, cursor_on=None, kernel_busy=False):
    im, g = window('Untitled.ipynb', kernel=True)
    if kernel_busy: g.ellipse([W-30, 92, W-18, 104], fill=GRAY)
    y = 124
    for k, c in enumerate(cells):
        lines = c['code']; ch = max(1,len(lines))*20 + 14
        active = c.get('active', False)
        if active: g.rectangle([38,y-2,42,y+ch+2], fill=BLUE)
        g.text((48, y+8), c.get('prompt','[ ]:'), font=mono, fill=PROMPT)
        g.rectangle([110,y,W-14,y+ch], fill=(245,245,245), outline=BLUE if (active and cursor_on is not None) else BORDER)
        for i, l in enumerate(lines): g.text((118, y+7+i*20), l, font=mono, fill=TXT)
        if active and cursor_on is not None:
            l = lines[-1] if lines else ''
            x = 118 + mono.getlength(l); yy = y+7+(max(1,len(lines))-1)*20
            g.rectangle([x+1,yy+1,x+2,yy+17], fill=TXT)
        y += ch + 8
        for o in c.get('out', []):
            if isinstance(o, tuple):   # progress bar
                frac, txt = o
                g.rectangle([118,y+6,118+220,y+9], fill=(220,220,220))
                g.rectangle([118,y+6,118+int(220*frac),y+9], fill=(114,159,207) if frac < 1 else (78,154,6))
                g.text((348,y), txt, font=monos, fill=TXT)
                y += 15
            else:
                for part in wrap(o, W-140):
                    g.text((118,y), part, font=monos, fill=TXT); y += 15
        y += 10
    return im

# ---- open a notebook from the JupyterLab launcher ----
add(launcher(), 1400)
path = [(520,420),(380,330),(240,260),(130,215)]
for p in path: add(launcher(mouse=p), 90)
add(launcher(mouse=path[-1]), 400)
add(launcher(mouse=path[-1], pressed=True), 350)

def typing(cells_before, text_lines, prompt='[ ]:'):
    full = '\n'.join(text_lines); n = 0
    while n <= len(full):
        add(notebook(cells_before + [dict(code=full[:n].split('\n'), active=True)], cursor_on=True), 80)
        n += 2

add(notebook([dict(code=[''], active=True)], cursor_on=True), 900)
cmd1 = ['pip install spm1d']
typing([], cmd1)
add(notebook([dict(code=cmd1, active=True)], cursor_on=True), 700)

# ---- pip install with realistic delay (Shift+Enter runs the cell) ----
pip_lines = ['Collecting spm1d',
             f'  Downloading spm1d-{VERSION}-py3-none-any.whl.metadata (878 bytes)']
dl_line = f'Downloading spm1d-{VERSION}-py3-none-any.whl ({WHEEL_MB} MB)'
req = [f'Requirement already satisfied: {p} in {PY} (from spm1d)' for p in ('numpy','scipy','matplotlib','h5py')]
deps = ['Collecting rft1d (from spm1d)',
        '  Downloading rft1d-0.2.8-py3-none-any.whl (40 kB)',
        'Collecting formulaic (from spm1d)',
        '  Downloading formulaic-1.2.2-py3-none-any.whl (119 kB)']

def run_frame(out):
    return notebook([dict(code=cmd1, prompt='[*]:', out=out), dict(code=[''], active=True)], kernel_busy=True)
for k in range(6): add(run_frame([]), 120)
add(run_frame(pip_lines[:1]), 700)
add(run_frame(pip_lines), 400)
add(run_frame(pip_lines + [dl_line]), 300)
for k in range(1, 11):
    frac = k/10
    rate = 6.0 + 2.5*k
    eta = (1-frac)*WHEEL_MB/rate
    add(run_frame(pip_lines + [dl_line, (frac, f'{frac*WHEEL_MB:.1f}/{WHEEL_MB} MB {rate:.1f} MB/s eta 0:00:0{int(math.ceil(eta))}')]), 160)
done_dl = pip_lines + [dl_line, (1.0, f'{WHEEL_MB}/{WHEEL_MB} MB 31.0 MB/s eta 0:00:00')]
for k in (1, 2, 3, 4): add(run_frame(done_dl + deps[:k]), 250)
done_dl = done_dl + deps
for k in range(1, 5): add(run_frame(done_dl + req[:k]), 250)
for k in range(12): add(run_frame(done_dl + req + ['Installing collected packages: rft1d, formulaic, spm1d']), 120)
final_out = done_dl + req + ['Installing collected packages: rft1d, formulaic, spm1d', f'Successfully installed formulaic-1.2.2 rft1d-0.2.8 spm1d-{VERSION}']
c1 = dict(code=cmd1, prompt='[1]:', out=final_out)
add(notebook([c1, dict(code=[''], active=True)], cursor_on=True), 1600)

# ---- print the version ----
cmd2 = ['import spm1d', 'print( spm1d.__version__ )']
typing([c1], cmd2)
add(notebook([c1, dict(code=cmd2, active=True)], cursor_on=True), 600)
for k in range(5): add(notebook([c1, dict(code=cmd2, prompt='[*]:')], kernel_busy=True), 120)
add(notebook([c1, dict(code=cmd2, prompt='[2]:', out=[VERSION]), dict(code=[''], active=True)], cursor_on=True), 5000)

write_pair(frames, [frames[0][0], frames[40][0], frames[-1][0]], 'install', (round(W*args.scale), round(H*args.scale)))
