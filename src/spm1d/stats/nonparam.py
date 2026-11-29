
'''
Deprecated v0.4 nonparametric procedures. Use ``method='perm'`` instead:

    >>> t  = spm1d.stats.ttest2(yA, yB)
    >>> ti = t.inference(0.05, method="perm", nperm=1000)
'''

# Copyright (C) 2026  Todd Pataky


_PERM = ('anova1', 'anova1rm', 'anova2', 'anova2nested', 'anova2onerm',
         'anova2rm', 'anova3', 'anova3nested', 'anova3onerm', 'anova3tworm',
         'anova3rm', 'regress', 'ttest', 'ttest_paired', 'ttest2',
         'cca', 'hotellings', 'hotellings_paired', 'hotellings2', 'manova1')

_CI   = ('ci_onesample', 'ci_pairedsample', 'ci_twosample')


def _redirect(name):
    def f(*args, **kwargs):
        msg  = (f'Nonparametric permutation analysis is no longer available '
                f'through "spm1d.stats.nonparam.{name}". Instead access '
                f'permutation inference using "method=\'perm\'" when calling '
                f'"inference".\n')
        msg += 'For example:\n'
        msg += f'      spm  = spm1d.stats.{name}(...)\n'
        msg += '      spmi = spm.inference(0.05, method="perm", nperm=1000)\n'
        msg += ('\nNote that anova1rm, anova2 and anova3 must impose '
                'cov_model="iid" for method="perm", for example:\n\n'
                '      spm  = spm1d.stats.anova2(y, A, B, cov_model="iid")\n'
                '      spmi = spm.inference(0.05, method="perm", nperm=1000)')
        from .. exceptions import SPM1DNotImplementedError
        raise SPM1DNotImplementedError(msg)
    f.__name__ = name
    f.__doc__  = (f'Not available. Use spm1d.stats.{name}(...).inference('
                  f'alpha, method="perm").')
    return f


def _unported(name):
    def f(*args, **kwargs):
        msg  = (f'"spm1d.stats.nonparam.{name}" was not ported to v0.5, and '
                f'there is no equivalent.\n')
        msg += f'The parametric interval is available as "spm1d.stats.{name}".'
        from .. exceptions import SPM1DNotImplementedError
        raise SPM1DNotImplementedError(msg)
    f.__name__ = name
    f.__doc__  = (f'Not ported, and no equivalent. The parametric interval is '
                  f'spm1d.stats.{name}.')
    return f


for _n in _PERM:
    globals()[_n] = _redirect(_n)
for _n in _CI:
    globals()[_n] = _unported(_n)
del _n
