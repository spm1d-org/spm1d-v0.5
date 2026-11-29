# Miscellaneous

## Field geometry

`spm1d.geom` contains functions for calculating geometrical properties of 1D fields including smoothness and morphological labeling (bwlabel).

```python
from spm1d.geom import estimate_fwhm, estimate_fwhm_mv

fwhm    = estimate_fwhm( r )        # r:  (J,Q) array of univariate residuals
fwhm_mv = estimate_fwhm_mv( rmv )   # rmv:  (J,Q,I) array of multivariate residuals
```

```{eval-rst}
.. currentmodule:: spm1d.geom

.. autofunction:: estimate_fwhm

.. autofunction:: estimate_fwhm_mv

.. autofunction:: resel_counts

.. autofunction:: resel_counts_mv

.. autofunction:: fwhm2lkc

.. autofunction:: lkc2fwhm

.. autofunction:: lkc2resels

.. autofunction:: resels2lkc

.. autofunction:: bwlabel

.. autofunction:: assemble_clusters
```

## Other utilities

These functions are in the `spm1d.util` module.

```python
from spm1d.util import smooth, isequal
```

```{eval-rst}
.. currentmodule:: spm1d.util

.. autofunction:: smooth

.. autofunction:: isequal
```

<br>
<br>
