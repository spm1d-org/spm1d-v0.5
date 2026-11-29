'''
Generate all four animated GIFs.

    python make_all.py [--scale SCALE]

The GIFs are install (JupyterLab), install_colab (Google Colab), upload_colab
(uploading CSV files to Google Colab) and spm1d_ttest2 (a two-sample t test).
Each is written as a light and dark pair (see _gif.py).
'''
import argparse, os, subprocess, sys

SCRIPTS = ['make_install_gif.py', 'make_install_colab_gif.py', 'make_upload_colab_gif.py', 'make_spm1d_ttest2_gif.py']

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--scale', type=float, default=1.0, help='width scale factor passed to each script (default: 1.0, i.e. 760 px)')
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
for s in SCRIPTS:
    subprocess.run([sys.executable, os.path.join(here, s), '--scale', str(args.scale)], check=True)
