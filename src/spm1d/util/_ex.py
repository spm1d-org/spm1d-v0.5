
'''
Example datasets and statistical tests.
'''

# Copyright (C) 2026  Todd Pataky


def run_example(testname, dim=0):
    import jikudata as jd
    dataset = jd.get_datasets(testname, dim)[0]
    args    = (dataset.y,) + tuple(dataset.x.T)
    kwargs  = dataset.params.kwargs
    fn      = eval(  f'stats.{testname}'  )
    spm     = fn( *args, **kwargs )
    return dataset,args,kwargs,spm

