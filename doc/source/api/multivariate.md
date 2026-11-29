# Multivariate procedures

Multivariate data should be arranged as `(J, I)` arrays for 0D data or `(J, Q, I)` arrays for 1D data, where `J` is the number of observations, `Q` the number of domain nodes and `I` the number of vector components. Effects tested using Wilks' Λ (i.e., MANOVA, MANCOVA and CCA effects) are reported as Rao's F statistic. Refer to {doc}`/theory/multivariate` for details.

(api-multivariate-hotellings)=
## Hotelling's T²

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: hotellings
.. autofunction:: hotellings_paired
.. autofunction:: hotellings2
```

(api-multivariate-manova)=
## MANOVA

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: manova1
.. autofunction:: manova2
.. autofunction:: manova3
```

(api-multivariate-mancova)=
## MANCOVA

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: mancova
```

(api-multivariate-cca)=
## CCA

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: cca
```

(api-multivariate-glm)=
## Multivariate GLM

<br>

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: formula
   :no-index:
```

<br>
<br>
