'''
The print_zc_comparison method of inference results, the print_summary method
of post hoc lists and the dfs property.
'''

import numpy as np
import pytest
import rft1d

import spm1d


A_3 = np.repeat(np.arange(3), 6)


def _y1(seed=0):
    np.random.seed(seed)
    y = rft1d.randn1d(18, 101, 10.0, pad=True)
    y[A_3 == 2] += 3.0                       # posthoc() needs a rejected omnibus test
    return y


def _printed(capsys, spmi, *others, **kw):
    assert spmi.print_zc_comparison(*others, **kw) is None
    return capsys.readouterr().out


def test_one_row_per_analysis(capsys):
    F  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc(), labels=['omnibus'] )
    assert len( [l for l in s.splitlines() if l and not l.startswith('-')][:5] ) == 5
    for lab in ('omnibus', 'A0 - A1', 'A0 - A2', 'A1 - A2'):
        assert lab in s


def test_the_posthoc_labels_are_used_automatically(capsys):
    F  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc() )
    assert 'A0 - A2' in s


def test_the_columns_are_present(capsys):
    F = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    s = _printed( capsys, F.inference(0.05) )
    for col in ('STAT', 'df', 'FWHM', 'resels', 'zc'):
        assert col in s


def test_a_shared_fit_is_reported_as_commensurable(capsys):
    F  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc(), labels=['omnibus'] )
    assert 'FWHM is identical across rows' in s
    assert 'FWHM DIFFERS' not in s


def test_separate_fits_are_reported_as_not_commensurable(capsys):
    y  = _y1()
    F  = spm1d.stats.anova1( y, A_3, cov_model='iid' )
    t2 = spm1d.stats.ttest2( y[A_3 == 0], y[A_3 == 1], cov_model='iid' )
    s  = _printed( capsys, F.inference(0.05), t2.inference(0.05),
                   labels=['omnibus', 'subset'] )
    assert 'FWHM DIFFERS across rows' in s


def test_the_cluster_caveat_appears_when_thresholds_differ(capsys):
    F  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc(), labels=['omnibus'] )
    assert 'Cluster-level p values are not comparable' in s


def test_no_cluster_caveat_in_0d(capsys):
    y  = np.random.default_rng(0).standard_normal(18)
    y[A_3 == 2] += 3.0
    F  = spm1d.stats.anova1( y, A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc(), labels=['omnibus'] )
    assert 'Cluster-level' not in s
    assert 'FWHM' in s          # the column is still there, showing "-"


def test_0d_shows_a_dash_for_the_field_columns(capsys):
    y = np.random.default_rng(0).standard_normal(18)
    s = _printed( capsys, spm1d.stats.anova1(y, A_3, cov_model='iid').inference(0.05) )
    assert ' - ' in s or s.rstrip().endswith('-') or '-  ' in s


def test_labels_may_be_shorter_than_the_arguments(capsys):
    F  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    s  = _printed( capsys, Fi, Fi.posthoc(), labels=['omnibus'] )
    assert 'omnibus' in s


def test_results_before_inference_have_no_comparison():
    F = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    with pytest.raises( spm1d.exceptions.SPM1DAttributeError ):
        F.print_zc_comparison()


def test_the_v04_utility_name_points_at_the_method():
    with pytest.raises( spm1d.exceptions.SPM1DAttributeError, match='print_zc_comparison' ):
        spm1d.util.threshold_table


def test_posthoc_summary_1d(capsys):
    Fi  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' ).inference(0.05)
    phi = Fi.posthoc( correction='bonf' )
    assert phi.print_summary() is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == 'SPM post hoc list  (factor A, correction bonf)'
    assert lines[1] == '    df   = %s' % phi[0].dfs
    assert lines[2] == '    FWHM = %.4f' % phi[0].fwhm
    assert lines[3] == '    zc   = %.4f' % phi[0].zc
    assert lines[4] == 'Comparisons (T):'
    for line, lab, ti in zip( lines[5:], phi.labels, phi ):
        assert line.startswith( '    %s   zmax=' % lab )
        assert line.endswith( 'h0reject=%s' % ti.h0reject )


def test_posthoc_summary_0d_has_no_fwhm(capsys):
    y  = np.random.default_rng(0).standard_normal(18)
    y[A_3 == 2] += 3.0
    Fi = spm1d.stats.anova1( y, A_3, cov_model='iid' ).inference(0.05)
    Fi.posthoc( correction='bonf' ).print_summary()
    out = capsys.readouterr().out
    assert 'FWHM' not in out
    assert 'zc   = ' in out and 'Comparisons (T):' in out


def test_dfs_is_df_as_a_string():
    y  = _y1()
    F  = spm1d.stats.anova1( y, A_3, cov_model='iid' )
    Fi = F.inference(0.05)
    assert F.dfs == Fi.dfs == '(2, 15)'
    assert Fi.posthoc()[0].dfs == '(1, 15)'
    assert F.effect_size().dfs == '(2, 15)'
    assert spm1d.stats.ci_onesample( y ).dfs == '(1, 17)'
    assert spm1d.stats.anova1( y, A_3 ).test_eqvar().dfs == '(1, 2)'
