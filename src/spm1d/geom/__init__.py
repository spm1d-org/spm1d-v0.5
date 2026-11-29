'''
Geometry of 1D fields: smoothness estimates, resel counts and suprathreshold
clusters.
'''

# Copyright (C) 2026  Todd Pataky

from . _clusters import assemble_clusters
from . _label import bwlabel
from . _metrics import trapz
from . _smoothness import estimate_fwhm, estimate_fwhm_mv, resel_counts, resel_counts_mv, fwhm2lkc, lkc2resels, lkc2fwhm, resels2lkc


#  an unknown public name raises SPM1DAttributeError with a suggestion (see spm1d._attr)
from .. _attr import module_getattr as _module_getattr
__getattr__ = _module_getattr( __name__, globals() )
