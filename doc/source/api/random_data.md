# Random data

The `spm1d.rng` module generates random 0D and 1D datasets with user-specified means, variances, smoothness and non-sphericity for most functions in `spm1d.stats`. Each function returns a single dataset whose outputs can be submitted directly to the corresponding `spm1d.stats` procedure. Classes (e.g., `spm1d.rng.ANOVA1RM`) are also available to iteratively generate many datasets from a single model.


## RNG functions

```{eval-rst}
.. currentmodule:: spm1d.rng

.. autofunction:: ttest
.. autofunction:: ttest_paired
.. autofunction:: ttest2
.. autofunction:: regress
.. autofunction:: anova
.. autofunction:: anova1
.. autofunction:: anova1rm
.. autofunction:: anova2
.. autofunction:: anova2onerm
.. autofunction:: anova2rm
.. autofunction:: anova3
.. autofunction:: anova3onerm
.. autofunction:: anova3rm
.. autofunction:: anova3tworm
.. autofunction:: ancova
.. autofunction:: hotellings
.. autofunction:: hotellings_paired
.. autofunction:: hotellings2
.. autofunction:: manova1
.. autofunction:: manova2
.. autofunction:: manova3
.. autofunction:: mancova
.. autofunction:: cca
```

## Utilities

```{eval-rst}
.. currentmodule:: spm1d.rng

.. autofunction:: compound_symmetry
.. autofunction:: ar1
.. autofunction:: epsilon
.. autofunction:: from_epsilon
.. autofunction:: estimate_fwhm
.. autofunction:: estimate_lkc
.. autofunction:: fwhm2lkc
.. autofunction:: lkc2fwhm
```

## Generator classes

```{eval-rst}
.. currentmodule:: spm1d.rng

.. autoclass:: ANOVA
   :members:
   :exclude-members: __init__, __new__

.. autoclass:: ANCOVA
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: Regression
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: TTEST
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: TTEST_PAIRED
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: TTEST2
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA1
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA1RM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA2
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA2RM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA2ONERM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA3
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA3RM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA3ONERM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. autoclass:: ANOVA3TWORM
   :members:
   :inherited-members:
   :exclude-members: __init__, __new__

.. data:: CLASSIC

   Generator class of each classic design name, from ``'ttest'`` to
   ``'regress'``. The functions above are built from it.

.. autoclass:: Dataset
   :members:
   :exclude-members: __init__, __new__

.. autoclass:: Design
   :members:
   :exclude-members: __init__, __new__
```

<br>
<br>
