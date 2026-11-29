import os
import spm1d
import jikudata as jd


def _assert(fpath, obj):
    with open(fpath, 'r') as f:   s = f.read()
    assert obj.__repr__().strip() == s
    


dir0 = os.path.join(   os.path.dirname( __file__ ), 'expected'   )

def _assert_all(dataset):
    fname   = f'{dataset.name}.txt'
    spmi    = dataset.run()
    _assert(   os.path.join(dir0, 'spmi', fname )  , spmi )
    _assert(   os.path.join(dir0, 'contrasts', fname )  , spmi.design.contrasts )
    _assert(   os.path.join(dir0, 'design', fname )  , spmi.design )
    _assert(   os.path.join(dir0, 'fit', fname )  , spmi.fit )
    _assert(   os.path.join(dir0, 'model', fname )  , spmi._model )
    if dataset.dim==1:
        _assert(   os.path.join(dir0, 'clusters', fname )  , spmi.clusters )
        _assert(   os.path.join(dir0, 'smooth', fname )  , spmi._sm )
    _assert(   os.path.join(dir0, 'teststat', fname )  , spmi._teststat )


def test_jikudata():
    for d in jd.datasets.iter_all():
        if d.params is None:
            continue
        if getattr(d.params, 'result', None) is not None:
            continue
        if d.params.testname in ['ttest', 'ttest_paired', 'ttest2', 'regress']:
            _assert_all( d )

