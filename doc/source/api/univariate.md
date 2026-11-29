# Univariate procedures

Univariate dependent variables must be arranged as `(J,)` arrays for 0D data or as `(J, Q)` arrays for 1D data, where `J` is the number of observations and `Q` the number of domain nodes.

(api-univariate-ttests)=
## t tests and regression

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: ttest
.. autofunction:: ttest_paired
.. autofunction:: ttest2
.. autofunction:: regress
```

(api-univariate-anova)=
## ANOVA

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: anova1
.. autofunction:: anova1rm
.. autofunction:: anova2
.. autofunction:: anova2nested
.. autofunction:: anova2onerm
.. autofunction:: anova2rm
.. autofunction:: anova3
.. autofunction:: anova3nested
.. autofunction:: anova3onerm
.. autofunction:: anova3rm
.. autofunction:: anova3tworm
```

(api-univariate-ancova)=
## ANCOVA

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: ancova
```

(api-univariate-glm)=
## GLM

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: glm
```

(api-univariate-eqvar)=
## Equal variance

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: eqvartest
```

(api-univariate-ci)=
## Confidence intervals

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: ci_onesample
.. autofunction:: ci_pairedsample
.. autofunction:: ci_twosample
```

<br>
<br>
