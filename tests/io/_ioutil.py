import os
import tempfile

import spm1d


_TMPDIR = None


def _clean_wd():
    global _TMPDIR
    if _TMPDIR is not None:
        _TMPDIR.cleanup()
        _TMPDIR = None


def _init_wd():
    global _TMPDIR
    if _TMPDIR is None:
        _TMPDIR = tempfile.TemporaryDirectory( prefix='spm1d_io_test_' )
    return _TMPDIR.name


def _assert_save_load_reexec(spm):
    dir0    = _init_wd()
    fpath   = os.path.join(dir0, 'data.h5')
    spm.save_h5(fpath, with_args=True)
    spm1    = spm1d.io.load(fpath)
    spm2    = spm1._reexec()
    assert spm == spm1
    assert spm == spm2
    


def _test_save_load_reexec_0d(spm):
    spmi0 = spm.inference(0.05, method='param')
    spmi1 = spm.inference(0.05, method='perm', nperm=100)
    _assert_save_load_reexec( spm )
    _assert_save_load_reexec( spmi0 )
    _assert_save_load_reexec( spmi1 )


def _test_save_load_reexec_1d(spm):
    spmi0 = spm.inference(0.05, method='rft')
    spmi1 = spm.inference(0.05, method='perm', nperm=100)
    spmi2 = spm.inference(0.05, method='fdr')
    spmi3 = spm.inference(0.05, method='bonf')
    spmi4 = spm.inference(0.05, method='uncorr')
    _assert_save_load_reexec( spm )
    _assert_save_load_reexec( spmi0 )
    _assert_save_load_reexec( spmi2 )
    _assert_save_load_reexec( spmi3 )
    _assert_save_load_reexec( spmi4 )
    