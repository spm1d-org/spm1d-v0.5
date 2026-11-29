'''
Generate upload_colab_light.gif and upload_colab_dark.gif: uploading two CSV files to Google Colab and loading them.

    python make_upload_colab_gif.py [--scale SCALE]
'''
import io, os
import matplotlib
from PIL import Image, ImageDraw, ImageFont
import argparse
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--scale', type=float, default=1.0, help='width scale factor (default: 1.0, i.e. 760 px)')
args = ap.parse_args()

from _gif import write_pair

VERSION = '0.5.0'

W, H = 760, 520
F = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', '')   # DejaVu fonts bundled with matplotlib
mono  = ImageFont.truetype(F+'DejaVuSansMono.ttf', 14)
monos = ImageFont.truetype(F+'DejaVuSansMono.ttf', 11)
sans  = ImageFont.truetype(F+'DejaVuSans.ttf', 13)
sanss = ImageFont.truetype(F+'DejaVuSans.ttf', 12)
sansb = ImageFont.truetype(F+'DejaVuSans-Bold.ttf', 13)
sansl = ImageFont.truetype(F+'DejaVuSans.ttf', 17)
TXT, GRAY, BORDER = (32,33,36), (95,99,104), (218,220,224)
ORANGE, BLUE = (249,171,0), (26,115,232)
NAME = 'Untitled0.ipynb'

frames = []
def add(im, ms): frames.append((im, ms))

def cursor(g, x, y):
    g.polygon([(x,y),(x,y+18),(x+5,y+14),(x+9,y+22),(x+12,y+20),(x+8,y+13),(x+14,y+13)], fill=(255,255,255), outline=(0,0,0))

def chrome(g):
    g.rectangle([0,0,W,32], fill=(222,225,230))
    g.rounded_rectangle([10,6,260,32], 8, fill=(255,255,255))
    g.text((22,11), f'{NAME} - Colab', font=sanss, fill=TXT)
    g.rectangle([0,32,W,64], fill=(255,255,255))
    g.rounded_rectangle([60,37,W-20,59], 11, fill=(241,243,244))
    g.text((78,40), 'colab.research.google.com', font=sanss, fill=GRAY)
    for k in range(3): g.ellipse([12+k*15,44,20+k*15,52], fill=(170,170,170))
    g.line([0,64,W,64], fill=BORDER)

def header(g):
    g.rectangle([0,65,W,128], fill=(255,255,255))
    g.polygon([(18,80),(30,74),(30,104),(18,98)], fill=ORANGE); g.polygon([(34,74),(46,80),(46,98),(34,104)], fill=ORANGE)
    g.text((60,72), NAME, font=sansl, fill=TXT)
    x = 60
    for m in ['File','Edit','View','Insert','Runtime','Tools','Help']:
        g.text((x,99), m, font=sanss, fill=TXT); x += sanss.getlength(m)+16
    g.text((W-100,84), 'Connected', font=sanss, fill=GRAY)
    g.rectangle([0,128,W,156], fill=(255,255,255)); g.line([0,128,W,128], fill=BORDER); g.line([0,156,W,156], fill=BORDER)
    g.text((54,134), '+ Code    + Text', font=sanss, fill=TXT)

FOLDER_ICON = (12, 282)       # top-left of the Files icon in the left bar
UPLOAD_ICON = (56, 186)       # top-left of the upload icon in the Files panel
def folder_glyph(g, x, y, color=GRAY, w=16):
    g.rectangle([x, y+3, x+w, y+14], outline=color, width=2); g.rectangle([x, y, x+6, y+3], fill=color)
def file_glyph(g, x, y, color=GRAY):
    g.polygon([(x,y),(x+9,y),(x+13,y+4),(x+13,y+16),(x,y+16)], outline=color, width=2)

def leftbar(g, files_open):
    g.rectangle([0,157,40,H], fill=(255,255,255)); g.line([40,157,40,H], fill=BORDER)
    for k in range(4):   # table of contents, find, variables, secrets
        g.rounded_rectangle([13,180+k*34,27,194+k*34], 3, outline=(150,150,150), width=2)
    if files_open: g.rounded_rectangle([6,FOLDER_ICON[1]-7,34,FOLDER_ICON[1]+21], 6, fill=(232,240,254))
    folder_glyph(g, *FOLDER_ICON, color=BLUE if files_open else GRAY)

def files_panel(g, files, uploading=False, hover_upload=False):
    g.rectangle([41,157,270,H], fill=(255,255,255)); g.line([270,157,270,H], fill=BORDER)
    g.text((54,164), 'Files', font=sansb, fill=TXT)
    ux, uy = UPLOAD_ICON
    if hover_upload:
        g.rounded_rectangle([ux-6,uy-5,ux+20,uy+21], 4, fill=(232,234,237))
    file_glyph(g, ux, uy); g.line([ux+6,uy+12,ux+6,uy+6], fill=GRAY, width=2); g.polygon([(ux+3,uy+8),(ux+6,uy+4),(ux+9,uy+8)], fill=GRAY)
    folder_glyph(g, ux+34, uy+1); g.text((ux+68,uy-1), '↻', font=sans, fill=GRAY); folder_glyph(g, ux+100, uy+1)
    if hover_upload:
        g.rounded_rectangle([ux-4,uy+26,ux+166,uy+48], 4, fill=(60,64,67))
        g.text((ux+4,uy+30), 'Upload to session storage', font=sanss, fill=(255,255,255))
    y = 230
    for name in ['..', 'sample_data'] + files:
        if name.endswith('.csv'):
            file_glyph(g, 58, y)
            if uploading: g.arc([238,y,252,y+14], 0, 270, fill=BLUE, width=2)
        else:
            folder_glyph(g, 56, y+1)
        g.text((80,y), name, font=sanss, fill=TXT); y += 26

def runbtn(g, x, y, state, t=0):
    if state == 'running':
        g.ellipse([x,y,x+24,y+24], outline=(200,200,200), width=3)
        a = (t*45) % 360
        g.arc([x,y,x+24,y+24], a, a+100, fill=BLUE, width=3)
        g.rectangle([x+8,y+8,x+15,y+15], fill=TXT)
    else:
        g.ellipse([x,y,x+24,y+24], fill=(255,255,255), outline=(160,160,160))
        g.polygon([(x+9,y+6),(x+9,y+18),(x+19,y+12)], fill=TXT)

def screen(cells, files_open=False, files=(), uploading=False, hover_upload=False, cursor_on=False, mouse=None):
    im = Image.new('RGB', (W,H), (255,255,255)); g = ImageDraw.Draw(im)
    chrome(g); header(g); leftbar(g, files_open)
    if files_open: files_panel(g, list(files), uploading, hover_upload)
    x0 = 282 if files_open else 54
    y = 172
    for c in cells:
        lines = c['code']; ch = max(1,len(lines))*20 + 16
        g.rectangle([x0+34,y,W-16,y+ch], fill=(247,248,249), outline=(66,133,244) if c.get('active') else BORDER)
        runbtn(g, x0+2, y+4, c.get('state','idle'), c.get('t',0))
        for i, l in enumerate(lines): g.text((x0+46, y+8+i*20), l, font=mono, fill=TXT)
        if c.get('active') and cursor_on:
            l = lines[-1] if lines else ''
            x = x0+46 + mono.getlength(l); yy = y+8+(max(1,len(lines))-1)*20
            g.rectangle([x+1,yy+1,x+2,yy+17], fill=TXT)
        y += ch + 6
        for o in c.get('out', []):
            g.text((x0+46,y), o, font=monos, fill=TXT); y += 15
        y += 14
    if mouse: cursor(g, *mouse)
    return im, g

def file_dialog(im, selected=(), mouse=None, open_pressed=False):
    im = im.copy(); g = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 150, 150, 650, 440
    g.rectangle([x0+4,y0+5,x1+4,y1+5], fill=(150,150,150))
    g.rectangle([x0,y0,x1,y1], fill=(255,255,255), outline=(150,150,150))
    g.rectangle([x0,y0,x1,y0+30], fill=(236,236,236))
    g.text((x0+(x1-x0)/2-sansb.getlength('Open')/2, y0+8), 'Open', font=sansb, fill=TXT)
    g.rectangle([x0+1,y0+31,x0+130,y1-50], fill=(246,246,246))
    for k, s in enumerate(['Desktop', 'Documents', 'Downloads']):
        if s == 'Downloads': g.rounded_rectangle([x0+6,y0+42+k*26,x0+124,y0+62+k*26], 4, fill=(220,220,224))
        g.text((x0+16,y0+45+k*26), s, font=sanss, fill=TXT)
    for k, s in enumerate(['group0.csv', 'group1.csv']):
        ry = y0+42+k*28
        if s in selected: g.rectangle([x0+140,ry-3,x1-10,ry+21], fill=(26,115,232))
        c = (255,255,255) if s in selected else TXT
        file_glyph(g, x0+150, ry+1, color=c); g.text((x0+174,ry+2), s, font=sans, fill=c)
    g.line([x0,y1-50,x1,y1-50], fill=BORDER)
    g.rounded_rectangle([x1-190,y1-38,x1-110,y1-12], 5, outline=(180,180,180), fill=(255,255,255))
    g.text((x1-172,y1-32), 'Cancel', font=sans, fill=TXT)
    g.rounded_rectangle([x1-96,y1-38,x1-16,y1-12], 5, fill=(14,90,200) if open_pressed else BLUE)
    g.text((x1-72,y1-32), 'Open', font=sans, fill=(255,255,255))
    if mouse: cursor(g, *mouse)
    return im

def reminder(im, mouse=None, pressed=False):
    im = im.copy(); g = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 180, 220, 620, 360
    g.rectangle([x0+3,y0+4,x1+3,y1+4], fill=(160,160,160))
    g.rectangle([x0,y0,x1,y1], fill=(255,255,255), outline=BORDER)
    g.text((x0+20,y0+18), 'Reminder', font=sansl, fill=TXT)
    g.text((x0+20,y0+56), 'Uploaded files are deleted when this runtime is recycled.', font=sanss, fill=TXT)
    g.rounded_rectangle([x1-80,y1-42,x1-20,y1-14], 4, fill=(232,240,254) if pressed else (255,255,255))
    g.text((x1-60,y1-36), 'OK', font=sans, fill=BLUE)
    if mouse: cursor(g, *mouse)
    return im

def glide(path, render, ms=90):
    for p in path: add(render(p), ms)

# ---- notebook with spm1d already installed ----
c1 = dict(code=['pip install spm1d'], out=[f'Successfully installed spm1d-{VERSION}'])
add(screen([c1])[0], 1400)

# ---- open the Files panel ----
fx, fy = FOLDER_ICON[0]+8, FOLDER_ICON[1]+8
glide([(400,420),(220,360),(80,310),(fx,fy)], lambda p: screen([c1], mouse=p)[0])
add(screen([c1], mouse=(fx,fy))[0], 350)
add(screen([c1], files_open=True, mouse=(fx,fy))[0], 1000)

# ---- click the upload icon ----
ux, uy = UPLOAD_ICON[0]+7, UPLOAD_ICON[1]+8
glide([(30,250),(45,210),(ux,uy)], lambda p: screen([c1], files_open=True, mouse=p)[0])
add(screen([c1], files_open=True, hover_upload=True, mouse=(ux,uy))[0], 1100)
base = screen([c1], files_open=True)[0]

# ---- choose both CSV files in the file dialog ----
add(file_dialog(base), 900)
glide([(420,300),(360,220),(340,198)], lambda p: file_dialog(base, mouse=p))
add(file_dialog(base, selected=['group0.csv'], mouse=(340,198)), 600)
add(file_dialog(base, selected=['group0.csv'], mouse=(340,226)), 300)
add(file_dialog(base, selected=['group0.csv','group1.csv'], mouse=(340,226)), 800)
glide([(450,320),(560,400),(594,414)], lambda p: file_dialog(base, selected=['group0.csv','group1.csv'], mouse=p))
add(file_dialog(base, selected=['group0.csv','group1.csv'], mouse=(594,414), open_pressed=True), 300)

# ---- acknowledge the reminder, then the files upload ----
add(reminder(base), 1400)
glide([(520,400),(565,332)], lambda p: reminder(base, mouse=p))
add(reminder(base, mouse=(565,332), pressed=True), 300)
for k in range(6): add(screen([c1], files_open=True, files=['group0.csv','group1.csv'], uploading=True)[0], 150)
add(screen([c1], files_open=True, files=['group0.csv','group1.csv'])[0], 1400)

# ---- load the files in a new cell ----
files = ['group0.csv','group1.csv']
cmd2 = ['import numpy as np',
        "y0 = np.loadtxt('group0.csv', delimiter=',')",
        "y1 = np.loadtxt('group1.csv', delimiter=',')",
        'print( y0.shape, y1.shape )']
full = '\n'.join(cmd2); n = 0
while n <= len(full):
    add(screen([c1, dict(code=full[:n].split('\n'), active=True)], files_open=True, files=files, cursor_on=True)[0], 70)
    n += 3
add(screen([c1, dict(code=cmd2, active=True)], files_open=True, files=files, cursor_on=True)[0], 600)
for k in range(5): add(screen([c1, dict(code=cmd2, active=True, state='running', t=k)], files_open=True, files=files)[0], 120)
add(screen([c1, dict(code=cmd2, active=True, out=['(6, 101) (6, 101)'])], files_open=True, files=files)[0], 5000)

write_pair(frames, [frames[0][0], frames[20][0], frames[-1][0]], 'upload_colab', (round(W*args.scale), round(H*args.scale)))
