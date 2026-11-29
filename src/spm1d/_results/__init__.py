'''
Result classes.
'''

# Copyright (C) 2026  Todd Pataky

from . spm import SPM0D, SPM1D
from . spmi import SPMi0D, SPMi1D
from . lists import SPMList, SPMiList, SPMPostHocList, SPMPostHocListMV
from . effectsize import EffectSize
from . ci import (CIOneSample0D, CIOneSample1D, CIPairedSample0D, CIPairedSample1D,
    CITwoSample0D, CITwoSample1D, CIPairedDifference0D, CIPairedDifference1D,
    CITwoSampleDifference0D, CITwoSampleDifference1D)
from . diagnostics import SphericityResults0D, SphericityResults1D, SphericityResultsList, EqVarResults0D, EqVarResults1D
