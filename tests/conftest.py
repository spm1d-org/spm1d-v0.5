'''
Test-suite-wide configuration.
'''


def pytest_configure(config):
    config.addinivalue_line( 'filterwarnings', 'ignore::spm1d.exceptions.SPM1DUncorrWarning' )
