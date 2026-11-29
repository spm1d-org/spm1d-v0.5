
'''
Plotting functions.

These functions are also available as result methods:

=========================  =====================
===============================
spm1d.plot                 SPM method            SPM inference method
=========================  =====================
===============================
plot_spm                   plot
plot_spm_design            plot_design           plot_design
plot_spmi                                        plot
plot_spmi_p_values                               plot_p_values
plot_spmi_threshold_label                        plot_threshold_label
plot_cluster_patches                             plot_cluster_patches
plot_cluster_bars                                plot_cluster_bars
plot_cluster_bars_colorsplit                     (SPMList)
plot_cluster_bars_colorsplit
plot_effectsize                                  (EffectSize) plot
plot_ci, plot_ci_0d                              (CI) plot
=========================  =====================
===============================

Other functions are available only through **spm1d.plot**:

- plot_cluster_barh
- plot_ci_multisample, plot_ci_multisample_0d
- plot_design, plot_variance_components
- plot_effect, plot_effects
- plot_errorcloud, plot_mean_sd
- plot_roi
- plot_validation, plot_validation_multi
'''

# Copyright (C) 2026  Todd Pataky

from . _anova import _plot_F_list
from . _ci import plot_ci_0d, plot_ci_multisample_0d, plot_ci, plot_ci_multisample
from . _clusters import plot_cluster_bars, plot_cluster_bars_colorsplit, plot_cluster_barh, plot_cluster_patches
from . _desc import plot_mean_sd
from . _design import plot_spm_design, plot_design, plot_variance_components
from . _effects import plot_effect, plot_effects
from . _effectsize import plot_effectsize
from . _roi import plot_roi
from . _spm import plot_spm, plot_spmi, plot_spmi_p_values, plot_spmi_threshold_label
from . _util import plot_errorcloud
from . _val import plot_validation, plot_validation_multi


#  an unknown public name raises SPM1DAttributeError with a suggestion (see spm1d._attr)
from .. _attr import module_getattr as _module_getattr
__getattr__ = _module_getattr( __name__, globals() )
