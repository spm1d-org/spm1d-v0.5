
# Copyright (C) 2026  Todd Pataky

from . _general import p_corrected_bonf, p_critical_bonf, p_corrected_dirn
from . _rft import rft
from . _fdr import fdr
from . _bonf import bonf
from . _uncorr import uncorr
from . _param import param


#  an unknown public name raises SPM1DAttributeError with a suggestion (see spm1d._attr)
from .. _attr import module_getattr as _module_getattr
__getattr__ = _module_getattr( __name__, globals() )
