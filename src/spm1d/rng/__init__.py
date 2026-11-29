'''
spm1d.rng: random number generation for 0D and 1D experimental datasets

**spm1d.rng** generates random ANOVA, ANCOVA and regression datasets with known
true parameters for validating analysis procedures. It controls:

* **sample size** --- observations per group, subjects and replicates
* **data type** --- 0D (scalar) or 1D (continuum) data
* **factors** --- any number of discrete factors (any subset of which may be
repeated-measures factors) plus any number of continuous covariates
* **1D smoothness** --- as a FWHM or a Lipschitz-Killing curvature (LKC)
* **true means and variances** --- a mean and a standard deviation per cell
* **non-sphericity** --- compound symmetry, AR(1), a target Greenhouse-Geisser
epsilon or an explicit covariance matrix

Generator objects are best for simulation loops:

>>> from spm1d import rng
>>> g = rng.ANOVA((2, 3), rm='B', nsubj=8, mu=[[0, 0, 1], [0, 0, 1]], sd=1)
>>> y, A, B, SUBJ = g.random().astuple()

Functions are convenient for single datasets:

>>> y, A, B, SUBJ = rng.anova2onerm(nlevels=(2, 3), nsubj=8, Q=101, fwhm=20)
'''

# Copyright (C) 2026  Todd Pataky

from . import _cov, _design, _fields, _classic, _generators
from . _cov import ar1, compound_symmetry, epsilon, from_epsilon
from . _design import Design
from . _fields import estimate_fwhm, estimate_lkc, fwhm2lkc, lkc2fwhm
from . _errors import SPM1DRngError
from .. _attr import module_getattr as _module_getattr
from . _classic import (ANOVA1, ANOVA1RM, ANOVA2, ANOVA2ONERM, ANOVA2RM,
                       ANOVA3, ANOVA3ONERM, ANOVA3RM, ANOVA3TWORM, CLASSIC,
                       TTEST, TTEST2, TTEST_PAIRED)
from . _generators import ANCOVA, ANOVA, Dataset, Regression


#  Docstring examples of the one-shot functions, keyed by name, appended by
#  _make_function and _make_mv_function below.
_EXAMPLES = {
    'anova': '''
    :Example:

        A random 1D dataset from a 2 x 3 design with factor B within subjects
        (eight subjects per level of A) analyzed with spm1d.stats.anova2onerm.

        >>> import spm1d
        >>> y, A, B, SUBJ = spm1d.rng.anova( nlevels=(2, 3), rm='B', nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, A.shape, B.shape, SUBJ.shape )
        (48, 101) (48,) (48,) (48,)
        >>> spmi = spm1d.stats.anova2onerm( y, A, B, SUBJ ).inference( 0.05 )

''',
    'ttest': '''
    :Example:

        A random 1D dataset (eight observations, 101 nodes, FWHM 20) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y,  = spm1d.rng.ttest( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (8, 101)
        >>> spmi = spm1d.stats.ttest( y ).inference( 0.05 )

''',
    'ttest2': '''
    :Example:

        A random 1D dataset (two groups of eight) analyzed with the spm1d.stats
        procedure of the same name.

        >>> import spm1d
        >>> y0, y1 = spm1d.rng.ttest2( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y0.shape, y1.shape )
        (8, 101) (8, 101)
        >>> spmi = spm1d.stats.ttest2( y0, y1 ).inference( 0.05 )

''',
    'ttest_paired': '''
    :Example:

        A random 1D dataset (eight subjects, two conditions) analyzed with the
        spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y0, y1 = spm1d.rng.ttest_paired( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y0.shape, y1.shape )
        (8, 101) (8, 101)
        >>> spmi = spm1d.stats.ttest_paired( y0, y1 ).inference( 0.05 )

''',
    'regress': '''
    :Example:

        A random 1D dataset (12 observations and one independent variable)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, x = spm1d.rng.regress( J=12, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, x.shape )
        (12, 101) (12,)
        >>> spmi = spm1d.stats.regress( y, x ).inference( 0.05 )

''',
    'anova1': '''
    :Example:

        A random 1D dataset (three groups of eight) analyzed with the
        spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A = spm1d.rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, A.shape )
        (24, 101) (24,)
        >>> spmi = spm1d.stats.anova1( y, A ).inference( 0.05 )

''',
    'anova1rm': '''
    :Example:

        A random 1D dataset (eight subjects, three conditions) analyzed with
        the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, SUBJ = spm1d.rng.anova1rm( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (24, 101)
        >>> spmi = spm1d.stats.anova1rm( y, A, SUBJ ).inference( 0.05 )

''',
    'anova2': '''
    :Example:

        A random 1D dataset (2 x 3 design, five observations per cell) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (30, 101)
        >>> spmi = spm1d.stats.anova2( y, A, B ).inference( 0.05 )

''',
    'anova2onerm': '''
    :Example:

        A random 1D dataset (2 x 3 mixed design, five subjects per group)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, SUBJ = spm1d.rng.anova2onerm( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (30, 101)
        >>> spmi = spm1d.stats.anova2onerm( y, A, B, SUBJ ).inference( 0.05 )

''',
    'anova2rm': '''
    :Example:

        A random 1D dataset (2 x 3 repeated-measures design, five subjects)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, SUBJ = spm1d.rng.anova2rm( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (30, 101)
        >>> spmi = spm1d.stats.anova2rm( y, A, B, SUBJ ).inference( 0.05 )

''',
    'anova3': '''
    :Example:

        A random 1D dataset (2 x 2 x 2 design, five observations per cell)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, C = spm1d.rng.anova3( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (40, 101)
        >>> spmi = spm1d.stats.anova3( y, A, B, C ).inference( 0.05 )

''',
    'anova3onerm': '''
    :Example:

        A random 1D dataset (2 x 2 x 2 mixed design, five subjects per cell)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3onerm( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (40, 101)
        >>> spmi = spm1d.stats.anova3onerm( y, A, B, C, SUBJ ).inference( 0.05 )

''',
    'anova3rm': '''
    :Example:

        A random 1D dataset (2 x 2 x 2 repeated-measures design, five subjects)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3rm( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (40, 101)
        >>> spmi = spm1d.stats.anova3rm( y, A, B, C, SUBJ ).inference( 0.05 )

''',
    'anova3tworm': '''
    :Example:

        A random 1D dataset (2 x 2 x 2 mixed design, five subjects per group)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3tworm( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (40, 101)
        >>> spmi = spm1d.stats.anova3tworm( y, A, B, C, SUBJ ).inference( 0.05 )

''',
    'ancova': '''
    :Example:

        A random 1D dataset (three groups of eight and one covariate) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, x = spm1d.rng.ancova( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, A.shape, x.shape )
        (24, 101) (24,) (24,)
        >>> spmi = spm1d.stats.ancova( y, A, x ).inference( 0.05 )

''',
    'hotellings': '''
    :Example:

        A random 1D dataset (eight observations, three components) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y,  = spm1d.rng.hotellings( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (8, 101, 3)
        >>> spmi = spm1d.stats.hotellings( y ).inference( 0.05 )

''',
    'hotellings2': '''
    :Example:

        A random 1D dataset (two groups of eight, three components) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y0, y1 = spm1d.rng.hotellings2( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y0.shape, y1.shape )
        (8, 101, 3) (8, 101, 3)
        >>> spmi = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )

''',
    'hotellings_paired': '''
    :Example:

        A random 1D dataset (eight subjects, two conditions, three components)
        analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y0, y1 = spm1d.rng.hotellings_paired( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y0.shape, y1.shape )
        (8, 101, 3) (8, 101, 3)
        >>> spmi = spm1d.stats.hotellings_paired( y0, y1 ).inference( 0.05 )

''',
    'manova1': '''
    :Example:

        A random 1D dataset (three groups of eight, three components) analyzed
        with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A = spm1d.rng.manova1( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (24, 101, 3)
        >>> spmi = spm1d.stats.manova1( y, A ).inference( 0.05 )

''',
    'manova2': '''
    :Example:

        A random 1D dataset (2 x 3 design, three components) analyzed with the
        spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B = spm1d.rng.manova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (30, 101, 3)
        >>> spmi = spm1d.stats.manova2( y, A, B ).inference( 0.05 )

''',
    'manova3': '''
    :Example:

        A random 1D dataset (2 x 2 x 2 design, three components) analyzed with
        the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, B, C = spm1d.rng.manova3( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape )
        (40, 101, 3)
        >>> spmi = spm1d.stats.manova3( y, A, B, C ).inference( 0.05 )

''',
    'mancova': '''
    :Example:

        A random 1D dataset (three groups of eight, three components, one
        covariate) analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, A, x = spm1d.rng.mancova( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, x.shape )
        (24, 101, 3) (24,)
        >>> spmi = spm1d.stats.mancova( y, A, x ).inference( 0.05 )

''',
    'cca': '''
    :Example:

        A random 1D dataset (12 observations, three components, one independent
        variable) analyzed with the spm1d.stats procedure of the same name.

        >>> import spm1d
        >>> y, x = spm1d.rng.cca( J=12, Q=101, fwhm=20, seed=0 )
        >>> print( y.shape, x.shape )
        (12, 101, 3) (12,)
        >>> spmi = spm1d.stats.cca( y, x ).inference( 0.05 )

''',
}


def _construct(cls, name, *args, **kwargs):
    '''
    Build a generator. Unknown keywords raise SPM1DRngError.
    '''
    try:
        return cls(*args, **kwargs)
    except TypeError as e:
        msg = str( e )
        if 'unexpected keyword' in msg:
            key = msg.split("'")[-2] if "'" in msg else '?'
            raise SPM1DRngError( f'spm1d.rng.{name}() has no keyword argument "{key}".' ) from None
        raise SPM1DRngError( f'spm1d.rng.{name}(): {msg}' ) from None


def _first_paragraph(cls):
    '''
    First paragraph of a generator class's docstring.
    '''
    if not cls.__doc__:
        return ''
    para = cls.__doc__.strip().split('\n\n')[0]
    return ''.join( f'    {line.strip()}\n' for line in para.splitlines() )


def _make_function(name, cls):
    '''Build a function wrapper around a generator class.'''
    def fn(*args, **kwargs):
        return _construct(cls, name, *args, **kwargs).random().astuple()
    fn.__name__ = name
    fn.__qualname__ = name
    fn.__doc__ = (
        f'Generate one random dataset from **{cls.__name__}**.\n\n'
        + _first_paragraph(cls)
        + f'\n    :Parameters:\n\n'
        f'    - The arguments of :class:`spm1d.rng.{cls.__name__}`. Use that class\n'
        f'      directly to draw many datasets from one model\n\n'
        f'    :Returns:\n\n'
        f'    - The data as a tuple ``(Y, *factors, *covariates, SUBJ)``\n'
        f'      omitting whatever the design does not contain\n'
        + _EXAMPLES.get(name, ''))
    return fn


def _make_mv_function(name, cls, ncomp=3):
    '''
    Build a function wrapper for multivariate data with ``ncomp`` components.
    '''
    def fn(*args, **kwargs):
        kwargs.setdefault('ncomp', ncomp)
        return _construct(cls, name, *args, **kwargs).random().astuple()
    fn.__name__ = name
    fn.__qualname__ = name
    fn.__doc__ = (
        f'Generate one random multivariate dataset from **{cls.__name__}**.\n\n'
        f'    :Parameters:\n\n'
        f'    - The arguments of :class:`spm1d.rng.{cls.__name__}`. *ncomp* is the\n'
        f'      number of vector components (default {ncomp})\n\n'
        f'    :Returns:\n\n'
        f'    - The data as the tuple that the spm1d.stats procedure of the same\n'
        f'      name takes\n'
        + _EXAMPLES.get(name, ''))
    return fn


ttest        = _make_function('ttest', TTEST)
ttest2       = _make_function('ttest2', TTEST2)
ttest_paired = _make_function('ttest_paired', TTEST_PAIRED)
anova1      = _make_function('anova1', ANOVA1)
anova1rm    = _make_function('anova1rm', ANOVA1RM)
anova2      = _make_function('anova2', ANOVA2)
anova2rm    = _make_function('anova2rm', ANOVA2RM)
anova2onerm = _make_function('anova2onerm', ANOVA2ONERM)
anova3      = _make_function('anova3', ANOVA3)
anova3rm    = _make_function('anova3rm', ANOVA3RM)
anova3onerm = _make_function('anova3onerm', ANOVA3ONERM)
anova3tworm = _make_function('anova3tworm', ANOVA3TWORM)
anova       = _make_function('anova', ANOVA)
ancova      = _make_function('ancova', ANCOVA)
regress     = _make_function('regress', Regression)
#  Multivariate counterparts with a component axis.
hotellings        = _make_mv_function('hotellings', TTEST)
hotellings2       = _make_mv_function('hotellings2', TTEST2)
hotellings_paired = _make_mv_function('hotellings_paired', TTEST_PAIRED)
manova1           = _make_mv_function('manova1', ANOVA1)
manova2           = _make_mv_function('manova2', ANOVA2)
manova3           = _make_mv_function('manova3', ANOVA3)
mancova           = _make_mv_function('mancova', ANCOVA)
cca               = _make_mv_function('cca', Regression)


__all__ = [
    # generator classes
    'ANOVA', 'ANCOVA', 'Regression', 'Dataset', 'Design',
    'ANOVA1', 'ANOVA1RM', 'ANOVA2', 'ANOVA2RM', 'ANOVA2ONERM',
    'ANOVA3', 'ANOVA3RM', 'ANOVA3ONERM', 'ANOVA3TWORM',
    'TTEST', 'TTEST2', 'TTEST_PAIRED',
    # functions
    'ttest', 'ttest2', 'ttest_paired',
    'anova', 'anova1', 'anova1rm', 'anova2', 'anova2rm', 'anova2onerm',
    'anova3', 'anova3rm', 'anova3onerm', 'anova3tworm', 'ancova', 'regress',
    'hotellings', 'hotellings2', 'hotellings_paired', 'manova1', 'manova2', 'manova3',
    'mancova', 'cca',
    # errors
    'SPM1DRngError',
    # covariance and smoothness helpers
    'ar1', 'compound_symmetry', 'from_epsilon', 'epsilon',
    'fwhm2lkc', 'lkc2fwhm', 'estimate_fwhm', 'estimate_lkc',
]


__getattr__ = _module_getattr( __name__, globals() )
