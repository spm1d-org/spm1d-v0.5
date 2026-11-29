import os
import spm1d
import jikudata as jd


dir0 = os.path.join(   os.path.dirname( __file__ ), 'expected'   )

def write_repr(fpath, obj):
    with open(fpath, 'w') as f:
        f.write( obj.__repr__().strip() )

def write_expected(d):
    spmi  = d.run()
    fname = f'{d.name}.txt'
    write_repr(os.path.join(dir0, 'contrasts', fname ), spmi.design.contrasts)
    write_repr(os.path.join(dir0, 'design', fname ), spmi.design)
    if spmi.isanova:
        write_repr(os.path.join(dir0, 'factors', fname ), spmi.design.factors)
    write_repr(os.path.join(dir0, 'fit', fname ), spmi.fit)
    write_repr(os.path.join(dir0, 'model', fname ), spmi._model)
    if d.dim==1:
        write_repr(os.path.join(dir0, 'smooth', fname ), spmi._sm)
        write_repr(os.path.join(dir0, 'clusters', fname ), spmi.clusters)
    write_repr(os.path.join(dir0, 'spmi', fname ), spmi)
    write_repr(os.path.join(dir0, 'teststat', fname ), spmi._teststat)
    


for d in jd.datasets.iter_all():
    if (d.params is not None) and (d.params.result is None) and (d.params.testname in ['ttest', 'ttest_paired', 'ttest2', 'regress']):
        print( d.name )
        write_expected( d )


