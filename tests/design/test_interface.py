'''
The design-layer interface.
'''

import numpy as np
import pytest

import spm1d
from spm1d.stats._glm.design import designs as D
from spm1d.stats._glm.design import from_name, DesignBuilder, VarianceComponents
from spm1d.stats._glm.design import testnames as _testnames      # not a test, despite the name


TEMPLATES = {
    'ttest'        : dict(n=10),
    'ttest2'       : dict(n=(6, 8)),
    'regress'      : dict(n=10),
    'ancova'       : dict(nlevels=3, n=5),
    'anova1'       : dict(nlevels=3, n=5),
    'anova1rm'     : dict(nlevels=3, nsubj=4),
    'anova2'       : dict(nlevels=(3, 2), n=4),
    'anova2nested' : dict(nlevels=(3, 2), n=4),
    'anova2onerm'  : dict(nlevels=(2, 3), nsubj=4),
    'anova2rm'     : dict(nlevels=(2, 3), nsubj=4),
    'anova3'       : dict(nlevels=(2, 2, 3), n=2),
    'anova3nested' : dict(nlevels=(2, 2, 3), n=2),
    'anova3onerm'  : dict(nlevels=(2, 2, 3), nsubj=4),
    'anova3tworm'  : dict(nlevels=(2, 2, 3), nsubj=4),
    'anova3rm'     : dict(nlevels=(2, 2, 3), nsubj=4),
}


def test_every_registered_name_has_a_template():
    assert set( _testnames() ) == set( TEMPLATES )


@pytest.mark.parametrize('name', sorted(TEMPLATES))
def test_terms_cover_the_design_matrix(name):
    d     = from_name( name, **TEMPLATES[name] )
    terms = d.terms
    assert list( terms ) == [n for n, _ in d._column_blocks()]
    stops = [sl.stop for sl in terms.values()]
    starts = [sl.start for sl in terms.values()]
    assert starts[0] == 0
    assert stops[-1] == d.X.shape[1]
    assert starts[1:] == stops[:-1]                     # contiguous, in order
    for n, sl in terms.items():
        assert d.X[:, sl].shape[1] == sl.stop - sl.start


def test_terms_name_the_factors():
    d = from_name( 'anova2', nlevels=(3, 2), n=4 )
    assert list( d.terms ) == ['A', 'B', 'AB', 'intercept']
    assert d.terms['A'] == slice( 0, 2 )                  # effects coding, nA - 1 columns
    assert np.all( d.X[:, d.terms['intercept']] == 1 )


def test_value_equality():
    rng = np.random.default_rng( 0 )
    A   = np.repeat( [0, 1, 2], 8 )
    B   = np.tile( [0, 1], 12 )
    assert D.ANOVA2( A, B ) == D.ANOVA2( A, B )
    assert D.ANOVA2( A, B ) != D.ANOVA2( A, np.tile([0, 1, 1, 0], 6) )
    assert D.ANOVA2( A, B ) != D.ANOVA1( A )
    y   = rng.standard_normal( 24 )
    assert from_name( 'anova1', nlevels=3, n=8 ) == spm1d.stats.anova1( y, A ).design


def test_builder_equals_the_procedure_design():
    rng = np.random.default_rng( 1 )
    y   = rng.standard_normal( 24 )
    x   = rng.standard_normal( 24 )
    A   = np.repeat( [0, 1, 2], 8 )
    c   = np.tile( [0, 1, 2], 8 )
    S   = np.repeat( np.arange(8), 3 )
    g   = np.repeat( [0, 1], 12 )
    b   = DesignBuilder( dict(cond=c, subject=S, A=A, x=x, g=g) )
    assert b.build( 'anova1rm', 'cond', 'subject' ) == spm1d.stats.anova1rm( y, c, S ).design
    assert b.build( 'anova1', 'A' )                 == spm1d.stats.anova1( y, A ).design
    assert b.build( 'ancova', 'A', covariate='x' )  == spm1d.stats.ancova( y, A, x ).design
    assert b.build( 'regress', covariate='x' )      == spm1d.stats.regress( y, x ).design
    assert b.build( 'ttest2', 'g' )                 == spm1d.stats.ttest2( y[g == 0], y[g == 1] ).design


def test_builder_accepts_any_mapping():
    class Table(object):                                 # duck-typed:  only __getitem__ and iteration
        def __init__(self, **cols):
            self._c = cols
        def __getitem__(self, k):
            return self._c[k]
        def __iter__(self):
            return iter( self._c )
    A = np.repeat( [0, 1, 2], 4 )
    t = Table( A=list(A) )
    assert DesignBuilder( t ).build( 'anova1', 'A' ) == D.ANOVA1( A )
    with pytest.raises( KeyError ):
        DesignBuilder( t ).build( 'anova1', 'B' )
    with pytest.raises( ValueError ):
        DesignBuilder( t ).build( 'anova1', 'A', 'A' )


def test_variance_components_are_labelled():
    d  = from_name( 'anova1rm', nlevels=3, nsubj=4 )
    QQ = d.get_variance_model()
    assert isinstance( QQ, VarianceComponents )
    assert isinstance( QQ, list )                        # a drop-in for the bare list
    assert len( QQ.labels ) == len( QQ ) == 6
    assert QQ.labels[:3] == ['A=0', 'A=1', 'A=2']
    assert QQ.labels[3].startswith( 'SUBJ:' )
    assert QQ.J == d.J
    d2 = from_name( 'anova2', nlevels=(2, 2), n=3 )
    assert d2.get_variance_model().labels == ['cell=(0, 0)', 'cell=(0, 1)', 'cell=(1, 0)', 'cell=(1, 1)']
    assert from_name( 'ttest2', n=(3, 4) ).get_variance_model().labels == ['A=0', 'A=1']
    assert d.get_variance_model( 'iid' ) is None
    with pytest.raises( ValueError ):
        VarianceComponents( QQ, labels=['too', 'few'] )


def test_variance_component_labels_survive_a_round_trip():
    rng = np.random.default_rng( 2 )
    t   = spm1d.stats.anova1rm( rng.standard_normal(30), np.tile([0, 1, 2], 10), np.repeat(np.arange(10), 3), cov_model='unstructured' )
    assert t._model.QQ.labels[:3] == ['A=0', 'A=1', 'A=2']
    back = type( t )._from_dict( t._to_dict() )
    assert back._model.QQ.labels == t._model.QQ.labels


def test_plots_draw():
    import matplotlib
    matplotlib.use( 'Agg' )
    import matplotlib.pyplot as plt
    d  = from_name( 'anova2rm', nlevels=(2, 3), nsubj=3 )
    fig, ax = plt.subplots()
    im = d.plot( ax=ax )
    assert im.get_array().shape == d.X.shape
    assert len( ax.lines ) == len( d.terms ) - 1          # one boundary between each pair of terms
    AX = from_name( 'anova1rm', nlevels=3, nsubj=3 ).get_variance_model().plot()
    assert len( AX ) == 6
    plt.close( 'all' )
