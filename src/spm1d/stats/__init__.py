'''
Statistics module.

Dependent variable **Y** is a NumPy array with dimensions J observations, Q
field nodes and I vector components.

* Univariate 0D tests take **Y** as ( J x 1 )
* Multivariate 0D tests take **Y** as ( J x I )
* Univariate 1D tests take **Y** as ( J x Q )
* Multivariate 1D tests take **Y** as ( J x Q x I )
'''

# Copyright (C) 2026  Todd Pataky


from . _t import ttest, ttest_paired, ttest2, regress
from . _ci import ci_onesample, ci_pairedsample, ci_twosample

from . _f import anova1,anova1rm,anova2,anova2rm,anova2nested,anova2onerm,anova3,anova3nested,anova3onerm,anova3tworm,anova3rm,ancova
from . _glm.ui import glm, formula

#  Assumption tests live in the private _diag package and are run through
#  result methods. normality is the deprecated v0.4 namespace.
from . import normality

from . _mv import cca, hotellings, hotellings_paired, hotellings2, manova1, manova2, manova3, mancova

from . _var import eqvartest

from . import c

#  nonparam is exported so that every v0.4 name raises a message naming the
#  route to use.
from . import nonparam


#  An unknown public name raises SPM1DAttributeError with a suggestion (see spm1d._attr).
from .. _attr import module_getattr as _module_getattr
__getattr__ = _module_getattr( __name__, globals(), hints={
    'normality_residuals' : 'The normality test is run with the "test_normality" method of a result: spm1d.stats.ttest2(...).test_normality().',
    'spher'               : 'The sphericity test is run with the "test_sphericity" method of a repeated-measures result: spm1d.stats.anova1rm(...).test_sphericity().',
    'eqvar'               : 'The equal-variance test is run with the "test_eqvar" method of a result: spm1d.stats.anova1(...).test_eqvar().',
} )
