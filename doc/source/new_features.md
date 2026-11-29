# New features

**spm1d** 0.5 is a ground-up reimplementation of **spm1d** 0.4 that imports faster, executes more efficiently, improves accuracy, and functions more generally. In addition to many behind-the-scenes changes, there are several new user-facing functions and features. 

Main new features:

- n-way ANOVA and ANCOVA with corrections ℹ️ for unequal variances and non-sphericity  {doc}`➔ ANOVA <gallery/new_features/covariance_models>` {doc}`➔ ANCOVA <gallery/new_features/ancova>`
- n-way MANOVA and MANCOVA (between-subject only) {doc}`➔ <gallery/new_features/manova>`
- R-style formulas:  `y ~ group * condition` {doc}`➔ <gallery/new_features/formulas>`
- Automated post hoc tests {doc}`➔ <gallery/new_features/posthoc>`
- Effect-sizes for all designs {doc}`➔ <gallery/new_features/effect_size>`
- p-values for non-significant results for clearer reporting {doc}`➔ <gallery/new_features/p_zmax>`
- Improved cluster plotting options {doc}`➔ <gallery/new_features/cluster_plots>`
- New inference method: false discovery rate {doc}`➔ <gallery/new_features/inference_methods>`
- Normality and sphericity tests {doc}`➔ normality <gallery/new_features/normality>` {doc}`➔ sphericity <gallery/new_features/sphericity>`
- Directional inference: one-tailed inference in either direction {doc}`➔ <gallery/new_features/directional>`
- Region-of-interest support for all designs {doc}`➔ <gallery/new_features/roi>`
- Random datasets for all designs to support simulation and validation {doc}`➔ <gallery/new_features/rng>`
- Results I/O:  save and load results in HDF5 format {doc}`➔ <gallery/new_features/saving>`

<br>


```{dropdown} ℹ️ Unequal variances and non-sphericity corrections
These heteroscedasticity and non-sphericity corrections apply only to between-subjects designs and to one-way repeated-measures designs. In **spm1d** 0.5 multi-factor repeated-measures designs (`anova2rm`, `anova2onerm`, `anova3rm`, `anova3onerm` and `anova3tworm`) assume sphericity and equal variances. Corrections for arbitrary designs are planned for a future **spm1d** release after sufficient testing and validation are conducted. See {doc}`theory/multifactor_rm` for more details.  
```
<br>


The links above provide brief overviews in the [gallery](/gallery/index). For more details use the search bar to search the documentation by keyword.

<br>

Running these examples requires the [jiku-data](https://github.com/jiku-pro/jiku-data) package:

```bash
pip install "spm1d[data]"
```

For the changes from version 0.4 see the [Migrating from 0.4](start_here/migration.md) page.

<br>
<br>

