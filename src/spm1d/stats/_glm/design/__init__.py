

'''
Experimental designs.
'''

# Copyright (C) 2026  Todd Pataky


__all__ = ['designs', 'factors', 'contrasts', 'varcomp', 'build', 'formula',
           'from_name', 'from_formula', 'DesignBuilder', 'testnames', 'VarianceComponents']

from . import contrasts
from . import factors
from . import varcomp
from . import designs
from . import build
from . build import from_name, DesignBuilder, testnames
from . import formula
from . formula import from_formula
from . varcomp import VarianceComponents
