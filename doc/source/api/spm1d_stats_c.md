# spm1d.stats.c

The `spm1d.stats.c` module provides an alternative, uniform call signature to most procedures in **spm1d.stats**. All **spm1d.stats.c** procedures are called as:

```python
spm1d.stats.c.TESTNAME( y, x, **kwargs )
```

where `y` and `x` are the dependent and independent variables, respectively:

- `y` is a `(J,)`  `(J,Q)`,  `(J,I)` or `(J,Q,I)`  array for univariate 0D, univariate 1D, multivariate 0D and multivariate 1D data, respectively.
- `x` is a `(J,)` array for a single factor or a `(J,nfactors)` array with one column per factor.

<br>

## Functions

```{eval-rst}
.. currentmodule:: spm1d.stats.c

.. autofunction:: ttest
.. autofunction:: ttest2
.. autofunction:: ttest_paired
.. autofunction:: regress
.. autofunction:: hotellings
.. autofunction:: hotellings2
.. autofunction:: hotellings_paired
.. autofunction:: cca
.. autofunction:: ancova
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
.. autofunction:: mancova
.. autofunction:: manova1
.. autofunction:: manova2
.. autofunction:: manova3
.. autofunction:: normality
```

<br>
<br>
