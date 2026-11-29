import pytest
import spm1d.stats.c
import jikudata as jd


def test_ttest2anova1_0d():
    datasets = jd.get_datasets(testname='ttest2', dim=0)
    for dataset in datasets:
        y,x      = dataset.y, dataset.x
        t        = spm1d.stats.c.ttest2(y, x)
        with pytest.warns(UserWarning, match='two levels'):
            f    = spm1d.stats.c.anova1(y, x)
        assert t.z**2  == pytest.approx(f.z, abs=1e-9)


def test_ttest2anova1_1d():
    datasets = jd.get_datasets(testname='ttest2', dim=1)
    for dataset in datasets:
        y,x      = dataset.y, dataset.x
        t        = spm1d.stats.c.ttest2(y, x)
        with pytest.warns(UserWarning, match='two levels'):
            f    = spm1d.stats.c.anova1(y, x)
        assert t.z**2  == pytest.approx(f.z, abs=1e-9)
