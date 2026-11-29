'''
Ordering of the gallery examples within each section.

The examples in each section are listed explicitly, in the order in which
they are presented;  any example not listed is placed after the listed
examples, ordered by file name.
'''

import os


NEW_FEATURES = [
    'covariance_models',
    'ancova',
    'manova',
    'cluster_plots',
    'formulas',
    'posthoc',
    'effect_size',
    'p_zmax',
    'inference_methods',
    'normality',
    'sphericity',
    'directional',
    'roi',
    'rng',
    'saving',
    'mv_smoothness',
]

T_TESTS = [
    'ttest',
    'ttest2',
    'ttest_paired',
]

ANOVA = [
    'anova1',
    'anova1rm',
    'anova2',
    'anova3',
]

REGRESSION = [
    'regress',
    'ancova_exam_scores',
    'random_effects',
]

MULTIVARIATE = [
    'hotellings',
    'hotellings2',
    'manova1',
    'cca',
]

NONPARAMETRIC = [
    'permutation',
    'nperm',
    'nonnormal',
    'data2d',
]

ORDER = {
    'new_features'  : NEW_FEATURES,
    't_tests'       : T_TESTS,
    'anova'         : ANOVA,
    'regression'    : REGRESSION,
    'multivariate'  : MULTIVARIATE,
    'nonparametric' : NONPARAMETRIC,
}


class SectionOrder:
    def __init__(self, src_dir):
        self.src_dir = src_dir

    def __call__(self, filename):
        name  = os.path.splitext( os.path.basename( filename ) )[0]
        order = ORDER.get( os.path.basename( os.path.normpath( self.src_dir ) ), [] )
        if name in order:
            return ( order.index( name ), name )
        return ( len( order ), name )
