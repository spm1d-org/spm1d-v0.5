# Formulas

Every design in `spm1d.stats` can be specified with an R-style model formula through `spm1d.stats.formula`:

```python
data = dict( y=y, A=A, B=B, SUBJ=SUBJ )
FF   = spm1d.stats.formula( 'y ~ A * B', data, subject='SUBJ' )
```

In addition to covering the `spm1d.stats` procedures, formulas can be used to specify several other designs (e.g., two-way ANOVA without an interaction term or ANCOVA with several covariates).

## Variables

Each variable in `data` is an array with one entry per observation. The dependent variable `y` has one row per observation with shape `(J,)` or `(J,Q)` for univariate data and `(J,I)` or `(J,Q,I)` for multivariate data. How a variable enters the model depends on its values:

- **integer, boolean or string values** are interpreted as a **factor** (one level per distinct value)
- **float values** are interpreted as a **covariate** (a continuous regressor)

An integer-valued covariate (e.g., a count or a score) must therefore be converted to floats with `x.astype(float)`. Otherwise it is interpreted as a factor with one level per distinct value.

## Terms

| operator | meaning | example |
|---|---|---|
| `+` | add a term | `'y ~ A + B'` main effects of A and B |
| `*` | main effects and their interaction | `'y ~ A * B'` A, B and A×B |
| `:` | interaction only | `'y ~ A + B + A:B'` (same as `'y ~ A * B'`) |
| `/` | nesting | `'y ~ A / B'` B nested within A |

## Outputs

When the formula corresponds to an `spm1d.stats` procedure that output is identical. Any other formula specifies a general fixed-effects design. The result is a list with one F test per term adjusted for all other terms. For example, `'y ~ A + x1 + x2'` yields tests of A, x1 and x2, and `'y ~ A * b'` yields tests of A, b and the A×b interaction (i.e., different slopes for each level of A). These general designs are available only for independent observations; arbitrary within-subject models via the `subject` keyword argument cannot be specified in **spm1d** 0.5.


## Repeated measures

Repeated-measures factors are identified with the `subject` keyword argument. A factor is regarded as a within-subject factor when the same subjects appear at more than one of its levels. Whether a formula describes a between-subject, mixed or fully repeated-measures design therefore depends only on how the subjects are distributed over the factor levels.

For example, in the following code snippet the formula corresponds to `spm1d.stats.anova2rm` if subjects appear at all levels of A and B, or as `anova2onerm` if each subject appears at one level of A.

```python
data = dict( y=y, A=A, B=B, SUBJ=SUBJ )
FF   = spm1d.stats.formula( 'y ~ A * B', data, subject='SUBJ' )
```


## t tests and regression

There are no formulas specifically for t tests. A formula with a two-level factor specifies a one-way ANOVA whose F statistic is the square of the t statistic. One-tailed t tests therefore have no formula equivalent.

| procedure | formula | `subject=` |
|---|---|---|
| `ttest( y )` | — | |
| `ttest2( y1, y0 )` | `'y ~ A'` (two-level A) | |
| `ttest_paired( y1, y0 )` | `'y ~ A'` (two-level A) | `'SUBJ'` |
| `regress( y, x )` | `'y ~ x'` (float-valued x) | |

<br>

Below is an example two-sample t test and its corresponding formula:

```python
import numpy as np
import spm1d
import jikudata as jd

dataset = jd.SimulatedTwoLocalMax()           # 1D two-sample dataset
y, A    = dataset.y, dataset.x                # (12,101) responses, (12,) group labels (0 or 1)

t = spm1d.stats.ttest2( y[A == 0], y[A == 1] )
F = spm1d.stats.formula( 'y ~ A', dict( y=y, A=A ) )   # SPM1DUserWarning (below)
print( F.fn_name )                            # formula
print( np.allclose( t.z**2, F.z ) )           # True:  F = t² at every node
print( t.df, F.df )                           # identical degrees of freedom
```

```{code-block} text
:class: spm1d-warning

SPM1DUserWarning: A one-way ANOVA with two levels is equivalent to a two-sample t test (ttest2) under the same assumptions. The F statistic is equal to the square of the t statistic. The simpler test (spm1d.stats.ttest2) is recommended.
```



## ANOVA

| procedure | formula | `subject=` |
|---|---|---|
| `anova1( y, A )` | `'y ~ A'` | |
| `anova1rm( y, A, SUBJ )` | `'y ~ A'` | `'SUBJ'` |
| `anova2( y, A, B )` | `'y ~ A * B'` | |
| `anova2rm( y, A, B, SUBJ )` | `'y ~ A * B'` | `'SUBJ'` (A and B within) |
| `anova2onerm( y, A, B, SUBJ )` | `'y ~ A * B'` | `'SUBJ'` (B within) |
| `anova2nested( y, A, B )` | `'y ~ A / B'` | |
| `anova3( y, A, B, C )` and its repeated-measures variants | `'y ~ A * B * C'` | as above |
| `anova3nested( y, A, B, C )` | `'y ~ A / B / C'` | |

<br>

Below is an example mixed design along with its corresponding formula:

```python
dataset    = jd.SPM1D_ANOVA2ONERM_2x3()       # 1D two-way ANOVA, repeated measures on factor B
y          = dataset.y                        # (54,101)
A, B, SUBJ = dataset.x.T                      # (54,) each

FF  = spm1d.stats.anova2onerm( y, A, B, SUBJ )
FF2 = spm1d.stats.formula( 'y ~ A * B', dict( y=y, A=A, B=B, SUBJ=SUBJ ), subject='SUBJ' )
print( FF2.fn_name )                                                # formula
print( [ f.name for f in FF2 ] )                                    # ['Main A', 'Main B', 'Interaction A:B']
print( all( np.allclose( f.z, g.z )  for f, g in zip( FF, FF2 ) ) )   # True
```


## ANCOVA

| model | formula |
|---|---|
| `ancova( y, A, x )` | `'y ~ A + x'` |
| several covariates | `'y ~ A + x1 + x2'` |
| several factors and a covariate | `'y ~ A * B + x'` |
| different slopes for each level of A | `'y ~ A * x'` |

<br>

`'y ~ A + x'` is the formula version of ANCOVA and, like `spm1d.stats.ancova`, tests the group effect only. All other formulas are general fixed-effects designs that test every term and therefore also yield a test of each covariate.


```python
dataset = jd.DatariumAnxiety()                # 0D one-way ANCOVA
y       = dataset.y                           # (45,)
A, x    = dataset.x.T                         # group labels and the covariate, both float-valued

F  = spm1d.stats.ancova( y, A, x )
F2 = spm1d.stats.formula( 'y ~ A + x', dict( y=y, A=A.astype(int), x=x ) )   # A as integers:  a factor;  x stays float:  a covariate
print( F2.fn_name )                           # formula
print( np.isclose( F.z, F2.z ), F.df == F2.df )   # True True
```


## Multivariate procedures

The `spm1d.stats.formula` function conducts multivariate analysis when the dependent variable is multivariate, with array shapes of `(J,I)` or `(J,Q,I)` for 0D and 1D data, respectively, where `I` is the number of vector components. For 0D data `multivariate=True` must also be used to distinguish the dependent variable shape from the univariate 1D shape `(J,Q)`.

Every term is tested with Wilks' Λ adjusted for the other terms and is reported as Rao's F. Multivariate formulas are available only for independent observations; thus one-sample and paired Hotelling's tests have no formula equivalents. A multivariate formula with more than one term returns a list with one entry per term. A one-term formula returns a single object.

| procedure | formula |
|---|---|
| `hotellings( Y )`, `hotellings_paired( YA, YB )` | — |
| `hotellings2( YA, YB )` | `'Y ~ A'` (two-level A) |
| `manova1( Y, A )` | `'Y ~ A'` |
| `manova2( Y, A, B )` | `'Y ~ A * B'` |
| `manova3( Y, A, B, C )` | `'Y ~ A * B * C'` |
| `mancova( Y, A, x )` | `'Y ~ A + x'` |
| `cca( Y, x )` | `'Y ~ x'` (float-valued x) |

```python
import warnings
warnings.filterwarnings( "ignore", category=spm1d.exceptions.SPM1DDimensionWarning )

dataset = jd.MASS_CrabsTwoWay()               # 0D two-way MANOVA, five responses
Y       = dataset.y                           # (200,5)
A, B    = dataset.x.T                         # (200,) each

FF  = spm1d.stats.manova2( Y, A, B )
FF2 = spm1d.stats.formula( 'Y ~ A * B', dict( Y=Y, A=A, B=B ), multivariate=True )   # 0D:  multivariate=True
print( all( np.isclose( f.z, g.z )  for f, g in zip( FF, FF2 ) ) )   # True:  the same Rao's F for A, B and AB
```

```python
d0 = dict( Y=Y, A=A, B=B )
d1 = dict( Y=Y, A=A, x=x )
FF = spm1d.stats.formula( 'Y ~ A * B', d0 )                     # 1D:  Y is (J,Q,I);  same as manova2( Y, A, B )
FF = spm1d.stats.formula( 'Y ~ A + x', d1, multivariate=True )  # 0D:  Y is (J,I);  same as mancova( Y, A, x )
```

## Function

```{eval-rst}
.. currentmodule:: spm1d.stats

.. autofunction:: formula
```

## Related

- The {ref}`GLM <api-univariate-glm>` section of the univariate procedures page describes the `glm` procedure, including its design-matrix form.

<br>
<br>
