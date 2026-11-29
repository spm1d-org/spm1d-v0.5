---
html_theme.sidebar_secondary.remove: true
---

# API

- {doc}`All functions <all_functions>`
- {doc}`All classes <all_classes>`

```{toctree}
:hidden:
:maxdepth: 1

all_functions
all_classes
classes
errors
settings
univariate
multivariate
formulas
spm1d_stats_c
prob
random_data
io
plot
misc
```

## {doc}`Univariate procedures <univariate>`

- {ref}`t tests and regression <api-univariate-ttests>`
  - {func}`~spm1d.stats.ttest`
  - {func}`~spm1d.stats.ttest_paired`
  - {func}`~spm1d.stats.ttest2`
  - {func}`~spm1d.stats.regress`
- {ref}`ANOVA <api-univariate-anova>`
  - {func}`~spm1d.stats.anova1`
  - {func}`~spm1d.stats.anova1rm`
  - {func}`~spm1d.stats.anova2`
  - {func}`~spm1d.stats.anova2nested`
  - {func}`~spm1d.stats.anova2onerm`
  - {func}`~spm1d.stats.anova2rm`
  - {func}`~spm1d.stats.anova3`
  - {func}`~spm1d.stats.anova3nested`
  - {func}`~spm1d.stats.anova3onerm`
  - {func}`~spm1d.stats.anova3rm`
  - {func}`~spm1d.stats.anova3tworm`
- {ref}`ANCOVA <api-univariate-ancova>`
  - {func}`~spm1d.stats.ancova`
- {ref}`GLM <api-univariate-glm>`
  - {func}`~spm1d.stats.glm`
- {ref}`Equal variance <api-univariate-eqvar>`
  - {func}`~spm1d.stats.eqvartest`
- {ref}`Confidence intervals <api-univariate-ci>`
  - {func}`~spm1d.stats.ci_onesample`
  - {func}`~spm1d.stats.ci_pairedsample`
  - {func}`~spm1d.stats.ci_twosample`

## {doc}`Multivariate procedures <multivariate>`

- {ref}`Hotelling's T² <api-multivariate-hotellings>`
  - {func}`~spm1d.stats.hotellings`
  - {func}`~spm1d.stats.hotellings_paired`
  - {func}`~spm1d.stats.hotellings2`
- {ref}`MANOVA <api-multivariate-manova>`
  - {func}`~spm1d.stats.manova1`
  - {func}`~spm1d.stats.manova2`
  - {func}`~spm1d.stats.manova3`
- {ref}`MANCOVA <api-multivariate-mancova>`
  - {func}`~spm1d.stats.mancova`
- {ref}`CCA <api-multivariate-cca>`
  - {func}`~spm1d.stats.cca`
- {ref}`Multivariate GLM <api-multivariate-glm>`
  - {func}`~spm1d.stats.formula`

## All spm1d.stats procedures

- {func}`~spm1d.stats.ancova`
- {func}`~spm1d.stats.anova1`
- {func}`~spm1d.stats.anova1rm`
- {func}`~spm1d.stats.anova2`
- {func}`~spm1d.stats.anova2nested`
- {func}`~spm1d.stats.anova2onerm`
- {func}`~spm1d.stats.anova2rm`
- {func}`~spm1d.stats.anova3`
- {func}`~spm1d.stats.anova3nested`
- {func}`~spm1d.stats.anova3onerm`
- {func}`~spm1d.stats.anova3rm`
- {func}`~spm1d.stats.anova3tworm`
- {func}`~spm1d.stats.cca`
- {func}`~spm1d.stats.ci_onesample`
- {func}`~spm1d.stats.ci_pairedsample`
- {func}`~spm1d.stats.ci_twosample`
- {func}`~spm1d.stats.eqvartest`
- {func}`~spm1d.stats.formula`
- {func}`~spm1d.stats.glm`
- {func}`~spm1d.stats.hotellings`
- {func}`~spm1d.stats.hotellings2`
- {func}`~spm1d.stats.hotellings_paired`
- {func}`~spm1d.stats.mancova`
- {func}`~spm1d.stats.manova1`
- {func}`~spm1d.stats.manova2`
- {func}`~spm1d.stats.manova3`
- {func}`~spm1d.stats.regress`
- {func}`~spm1d.stats.ttest`
- {func}`~spm1d.stats.ttest2`
- {func}`~spm1d.stats.ttest_paired`

## Results

Every public attribute, property and method of the objects the procedures return is documented on these pages. The first five groups are on the {doc}`classes` page.

- {ref}`SPM objects <api-classes-spm>`: {class}`~spm1d._results.spm.SPM1D`, {class}`~spm1d._results.spm.SPM0D`, {class}`~spm1d._results.spmi.SPMi1D`, {class}`~spm1d._results.spmi.SPMi0D`, {class}`~spm1d._results.lists.SPMList`, {class}`~spm1d._results.lists.SPMiList`, {class}`~spm1d._results.lists.SPMPostHocList`, {class}`~spm1d._results.lists.SPMPostHocListMV`
- {ref}`Clusters <api-classes-clusters>`: {class}`~spm1d.geom._clusters.cluster.ClusterWithInference`, {class}`~spm1d.geom._clusters.wrapped.WrappedClusterWithInference`
- {ref}`Effect sizes <api-classes-effectsize>`: {class}`~spm1d._results.effectsize.EffectSize`
- {ref}`Assumption test results <api-classes-assumptions>`: {class}`~spm1d._results.diagnostics.SphericityResults1D`, {class}`~spm1d._results.diagnostics.SphericityResults0D`, {class}`~spm1d._results.diagnostics.SphericityResultsList`, {class}`~spm1d._results.diagnostics.EqVarResults1D`, {class}`~spm1d._results.diagnostics.EqVarResults0D`
- {ref}`Confidence intervals <api-classes-ci>`: the `CI*` classes
- {doc}`random_data`: the generator classes, {class}`~spm1d.rng.Dataset`, {class}`~spm1d.rng.Design`
- {doc}`settings`: {class}`~spm1d._settings.SPM1DSettings` (`spm1d.settings`) and {class}`~spm1d._support.Config`

## Plotting

- {func}`~spm1d.plot.plot_ci`
- {func}`~spm1d.plot.plot_ci_0d`
- {func}`~spm1d.plot.plot_ci_multisample`
- {func}`~spm1d.plot.plot_ci_multisample_0d`
- {func}`~spm1d.plot.plot_cluster_barh`
- {func}`~spm1d.plot.plot_cluster_bars`
- {func}`~spm1d.plot.plot_cluster_bars_colorsplit`
- {func}`~spm1d.plot.plot_cluster_patches`
- {func}`~spm1d.plot.plot_design`
- {func}`~spm1d.plot.plot_effect`
- {func}`~spm1d.plot.plot_effects`
- {func}`~spm1d.plot.plot_effectsize`
- {func}`~spm1d.plot.plot_errorcloud`
- {func}`~spm1d.plot.plot_mean_sd`
- {func}`~spm1d.plot.plot_roi`
- {func}`~spm1d.plot.plot_spm`
- {func}`~spm1d.plot.plot_spm_design`
- {func}`~spm1d.plot.plot_spmi`
- {func}`~spm1d.plot.plot_spmi_p_values`
- {func}`~spm1d.plot.plot_spmi_threshold_label`
- {func}`~spm1d.plot.plot_validation`
- {func}`~spm1d.plot.plot_validation_multi`
- {func}`~spm1d.plot.plot_variance_components`

<br>
<br>
