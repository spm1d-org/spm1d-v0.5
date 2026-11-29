'''
Generate install_colab_light.gif and install_colab_dark.gif: installing spm1d in Google Colab.

    python make_install_colab_gif.py [--scale SCALE]
'''
import io, math, os, sys
import matplotlib
from PIL import Image, ImageDraw, ImageFont
import argparse
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--scale', type=float, default=1.0, help='width scale factor (default: 1.0, i.e. 760 px)')
args = ap.parse_args()

from _gif import write_pair


VERSION = '0.5.0'
WHEEL_MB = 8.5
PY = '/usr/local/lib/python3.12/dist-packages'

W, H = 760, 600
F = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', '')   # DejaVu fonts bundled with matplotlib
mono = ImageFont.truetype(F+'DejaVuSansMono.ttf', 14)
monos = ImageFont.truetype(F+'DejaVuSansMono.ttf', 11)
sans = ImageFont.truetype(F+'DejaVuSans.ttf', 13)
sanss = ImageFont.truetype(F+'DejaVuSans.ttf', 12)
sansl = ImageFont.truetype(F+'DejaVuSans.ttf', 17)
TXT, GRAY, BORDER = (32,33,36), (95,99,104), (218,220,224)
ORANGE, BLUE = (249,171,0), (26,115,232)

frames = []
def add(im, ms): frames.append((im, ms))

def chrome(g, title):
    g.rectangle([0,0,W,32], fill=(222,225,230))
    g.rounded_rectangle([10,6,260,32], 8, fill=(255,255,255))
    g.text((22,11), f'{title} - Colab', font=sanss, fill=TXT)
    g.rectangle([0,32,W,64], fill=(255,255,255))
    g.rounded_rectangle([60,37,W-20,59], 11, fill=(241,243,244))
    g.text((78,40), 'colab.research.google.com', font=sanss, fill=GRAY)
    for k in range(3): g.ellipse([12+k*15,44,20+k*15,52], fill=(170,170,170))
    g.line([0,64,W,64], fill=BORDER)

MENU = ['File','Edit','View','Insert','Runtime','Tools','Help']
def header(g, name, menu_open=False):
    g.rectangle([0,65,W,128], fill=(255,255,255))
    g.polygon([(18,80),(30,74),(30,104),(18,98)], fill=ORANGE); g.polygon([(34,74),(46,80),(46,98),(34,104)], fill=ORANGE)
    g.text((60,72), name, font=sansl, fill=TXT)
    x = 60
    for m in MENU:
        if menu_open and m == 'File': g.rectangle([x-5,96,x+sanss.getlength(m)+5,116], fill=(232,234,237))
        g.text((x,99), m, font=sanss, fill=TXT); x += sanss.getlength(m)+16
    g.text((W-100,84), 'Connected', font=sanss, fill=GRAY)
    g.rectangle([0,128,W,156], fill=(255,255,255)); g.line([0,128,W,128], fill=BORDER); g.line([0,156,W,156], fill=BORDER)
    g.text((20,134), '+ Code    + Text', font=sanss, fill=TXT)

def runbtn(g, x, y, state, t=0):
    # state: 'idle', 'running', 'done'
    if state == 'running':
        g.ellipse([x,y,x+24,y+24], outline=(200,200,200), width=3)
        a = (t*45) % 360
        g.arc([x,y,x+24,y+24], a, a+100, fill=BLUE, width=3)
        g.rectangle([x+8,y+8,x+15,y+15], fill=TXT)
    else:
        g.ellipse([x,y,x+24,y+24], fill=(255,255,255), outline=(160,160,160))
        g.polygon([(x+9,y+6),(x+9,y+18),(x+19,y+12)], fill=TXT)

def notebook(name, cells, cursor=None, menu_open=False):
    im = Image.new('RGB', (W,H), (255,255,255)); g = ImageDraw.Draw(im)
    chrome(g, name); header(g, name, menu_open)
    y = 172
    for c in cells:
        lines = c['code']; ch = max(1,len(lines))*20 + 16
        g.rectangle([48,y,W-16,y+ch], fill=(247,248,249), outline=(66,133,244) if c.get('active') else BORDER)
        runbtn(g, 14, y+(ch-24)//2 if len(lines)>1 else y+4, c.get('state','idle'), c.get('t',0))
        if c.get('label'): g.text((14, y+ch+2), c['label'], font=monos, fill=GRAY)
        for i, l in enumerate(lines): g.text((60, y+8+i*20), l, font=mono, fill=TXT)
        if c.get('active') and cursor is not None:
            l = lines[-1] if lines else ''
            x = 60 + mono.getlength(l); yy = y+8+(max(1,len(lines))-1)*20
            g.rectangle([x+1,yy+1,x+2,yy+17], fill=TXT)
        y += ch + 6
        for o in c.get('out', []):
            if isinstance(o, tuple):   # progress bar
                frac, txt = o
                g.rectangle([60,y+6,60+220,y+9], fill=(220,220,220))
                g.rectangle([60,y+6,60+int(220*frac),y+9], fill=(114,159,207) if frac < 1 else (78,154,6))
                g.text((290,y), txt, font=monos, fill=TXT)
            else:
                g.text((60,y), o, font=monos, fill=TXT)
            y += 15
        y += 14
    return im

# ---- browser: google.com, navigate to Colab, click New notebook ----
def cursor(g, x, y):
    g.polygon([(x,y),(x,y+18),(x+5,y+14),(x+9,y+22),(x+12,y+20),(x+8,y+13),(x+14,y+13)], fill=(255,255,255), outline=(0,0,0))
def browser(tab, url, url_active=False):
    im = Image.new('RGB', (W,H), (255,255,255)); g = ImageDraw.Draw(im)
    g.rectangle([0,0,W,32], fill=(222,225,230))
    g.rounded_rectangle([10,6,260,32], 8, fill=(255,255,255))
    g.text((22,11), tab, font=sanss, fill=TXT)
    g.rectangle([0,32,W,64], fill=(255,255,255))
    for k in range(3): g.ellipse([12+k*15,44,20+k*15,52], fill=(170,170,170))
    g.rounded_rectangle([60,37,W-20,59], 11, fill=(255,255,255) if url_active else (241,243,244), outline=BLUE if url_active else None, width=2)
    g.text((78,40), url, font=sanss, fill=TXT if url_active else GRAY)
    if url_active:
        x = 78 + sanss.getlength(url); g.rectangle([x+1,41,x+2,56], fill=TXT)
    g.line([0,64,W,64], fill=BORDER)
    return im, g
def google(url, url_active=False, mouse=None):
    im, g = browser('Google', url, url_active)
    big = ImageFont.truetype(F+'DejaVuSans.ttf', 52)
    tw = big.getlength('Google'); g.text((W/2-tw/2, 170), 'Google', font=big, fill=(110,110,110))
    g.rounded_rectangle([150,262,W-150,306], 22, outline=BORDER, fill=(255,255,255), width=1)
    if mouse: cursor(g, *mouse)
    return im
URL = 'colab.research.google.com'
add(google('google.com'), 1400)
for k in (420, 300, 160): add(google('google.com', mouse=(k, 30+k//8)), 90)
add(google('google.com', mouse=(160, 50)), 300)
for n in range(0, len(URL)+1, 2): add(google(URL[:n], True), 70)
add(google(URL, True), 600)
def colab_start(mouse=None, pressed=False):
    im, g = browser('Welcome To Colab - Colab', URL)
    header(g, 'Welcome To Colab')
    g.rectangle([0,157,W,H], fill=(120,120,120))
    g.rectangle([80,190,W-80,470], fill=(255,255,255))
    g.text((104,206), 'Open notebook', font=sansl, fill=TXT)
    for i, s in enumerate(['Examples','Recent','Google Drive','GitHub','Upload']):
        g.text((104+i*105, 244), s, font=sanss, fill=BLUE if i == 1 else GRAY)
    g.line([104,264,W-104,264], fill=BORDER)
    g.text((104,290), 'Search notebooks', font=sanss, fill=GRAY); g.line([104,310,W-104,310], fill=BORDER)
    bx = [104,420,250,452]
    g.rounded_rectangle(bx, 4, fill=(232,240,254) if pressed else (255,255,255), outline=BORDER)
    g.text((118,428), '+  New notebook', font=sans, fill=BLUE)
    g.text((W-160,428), 'Cancel', font=sans, fill=BLUE)
    if mouse: cursor(g, *mouse)
    return im
add(colab_start(), 1200)
path = [(600,360),(450,400),(300,425),(200,438)]
for p in path: add(colab_start(mouse=p), 90)
add(colab_start(mouse=path[-1]), 400)
add(colab_start(mouse=path[-1], pressed=True), 350)

NAME = 'Untitled0.ipynb'
def typing(cells_before, text_lines, label=None):
    out = []
    full = '\n'.join(text_lines); n = 0
    while n <= len(full):
        cur = full[:n].split('\n')
        out.append(notebook(NAME, cells_before + [dict(code=cur, active=True)], cursor=True))
        n += 2
    return out
add(notebook(NAME, [dict(code=[''], active=True)], cursor=True), 900)
for im in typing([], ['pip install spm1d']): add(im, 80)
cmd1 = ['pip install spm1d']
add(notebook(NAME, [dict(code=cmd1, active=True)], cursor=True), 600)

# ---- pip install with realistic delay ----
pip_lines = ['Collecting spm1d',
             f'  Downloading spm1d-{VERSION}-py3-none-any.whl.metadata (878 bytes)']
req = [f'Requirement already satisfied: {p} in {PY} (from spm1d)' for p in ('numpy','scipy','matplotlib','h5py')]
deps = ['Collecting rft1d (from spm1d)',
        '  Downloading rft1d-0.2.8-py3-none-any.whl (40 kB)',
        'Collecting formulaic (from spm1d)',
        '  Downloading formulaic-1.2.2-py3-none-any.whl (119 kB)']

t = 0
def run_frame(out, state='running'):
    global t; t += 1
    return notebook(NAME, [dict(code=cmd1, active=True, state=state, t=t, out=out)])
for k in range(10): add(run_frame([]), 120)                  # connecting / starting
add(run_frame(pip_lines[:1]), 700)
add(run_frame(pip_lines), 400)
add(run_frame(pip_lines + [f'Downloading spm1d-{VERSION}-py3-none-any.whl ({WHEEL_MB} MB)']), 300)
dl = pip_lines + [f'Downloading spm1d-{VERSION}-py3-none-any.whl ({WHEEL_MB} MB)']
for k in range(1, 11):
    frac = k/10
    rate = 6.0 + 2.5*k
    eta = (1-frac)*WHEEL_MB/rate
    add(run_frame(dl + [(frac, f'{frac*WHEEL_MB:.1f}/{WHEEL_MB} MB {rate:.1f} MB/s eta 0:00:0{int(math.ceil(eta))}')]), 160)
done_dl = dl + [(1.0, f'{WHEEL_MB}/{WHEEL_MB} MB 31.0 MB/s eta 0:00:00')]
for k in (1, 2, 3, 4): add(run_frame(done_dl + deps[:k]), 250)
done_dl = done_dl + deps
for k in range(1, 5): add(run_frame(done_dl + req[:k]), 250)
add(run_frame(done_dl + req + ['Installing collected packages: rft1d, formulaic, spm1d']), 120)
for k in range(12): add(run_frame(done_dl + req + ['Installing collected packages: rft1d, formulaic, spm1d']), 120)
final_out = done_dl + req + ['Installing collected packages: rft1d, formulaic, spm1d', f'Successfully installed formulaic-1.2.2 rft1d-0.2.8 spm1d-{VERSION}']
c1 = dict(code=cmd1, state='done', label='', out=final_out)
add(notebook(NAME, [c1]), 1600)

# ---- print the version ----
cmd2 = ['import spm1d', 'print( spm1d.__version__ )']
c1s = dict(c1, out=final_out)
for im in typing([c1s], cmd2): add(im, 80)
add(notebook(NAME, [c1s, dict(code=cmd2, active=True)], cursor=True), 600)
for k in range(6): add(notebook(NAME, [c1s, dict(code=cmd2, active=True, state='running', t=k)]), 120)
add(notebook(NAME, [c1s, dict(code=cmd2, active=True, state='done', out=[VERSION])]), 5000)

write_pair(frames, [frames[0][0], frames[30][0], frames[70][0], frames[-1][0]], 'install_colab', (round(W*args.scale), round(H*args.scale)))
