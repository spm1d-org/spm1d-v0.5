

'''
spm1D: A Python package for 1D Statistical Parametric Mapping

Useful references include:

[1] Statistical Parametric Mapping: The Analysis of Functional Brain Images
Karl Friston, John Ashburner, Stefan Kiebel, Thomas Nichols, William Penny
(Editors)
Elsevier, London, 2007

[2] Wellcome Trust Center for Neuroimaging SPM homepage:
www.fil.ion.ucl.ac.uk/spm/

[3] Pataky TC (2016). RFT1D: Smooth one-dimensional random field upcrossing
probabilities in Python, Journal of Statistical Software 71(7), 1–22.
DOI: 10.18637/jss.v071.i07

'''

# Copyright (C) 2026  Todd Pataky


__version__ = '0.5.0rc1'


__all__ = ['exceptions', 'geom', 'io', 'prob', 'plot', 'rng', 'stats', 'util', 'settings', 'get_config']

from . import exceptions
from . import geom
from . import io
from . import prob
from . import plot
from . import rng
from . import stats
from . _support import get_config
from . import util
from . _settings import settings


