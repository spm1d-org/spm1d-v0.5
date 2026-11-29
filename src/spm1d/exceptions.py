'''
spm1d warning and error classes.
'''

# Copyright (C) 2026  Todd Pataky

class SPM1DDeprecationWarning( DeprecationWarning ):
    '''
    Warning for a v0.4 name or argument to be removed in a later version.
    '''
    pass


class SPM1DUserWarning( UserWarning ):
    '''
    Base class of spm1d advisory warnings.
    '''
    pass


class SPM1DError( ValueError ):
    '''
    Base class of spm1d errors.
    '''
    pass


class SPM1DZeroVarianceError( SPM1DError ):
    '''
    Zero-variance node inside the search region. Subclass of SPM1DError.
    '''
    pass


class SPM1DSingleObservationError( SPM1DError ):
    '''
    Dependent variable with only one observation. Subclass of SPM1DError.
    '''
    pass


class SPM1DPostHocError( SPM1DError ):
    '''
    Requested post hoc analysis is not available. Subclass of SPM1DError.
    '''
    pass


class SPM1DInfiniteSmoothnessError( SPM1DError ):
    '''
    Residuals are constant along the domain (infinite smoothness). Subclass of
    SPM1DError.
    '''
    pass


class SPM1DTypeError( SPM1DError, TypeError ):
    '''
    Argument has the wrong type. Subclass of SPM1DError and TypeError.
    '''
    pass


class SPM1DKeywordError( SPM1DError ):
    '''
    Keyword argument not accepted by the procedure or inference method.
    Subclass of SPM1DError.
    '''
    pass


class SPM1DNotImplementedError( SPM1DError, NotImplementedError ):
    '''
    Requested feature is not available in spm1d. Subclass of SPM1DError and
    NotImplementedError.
    '''
    pass


class SPM1DAttributeError( SPM1DError, AttributeError ):
    '''
    spm1d object or module lacks the requested attribute. Subclass of
    SPM1DError and AttributeError.
    '''
    def __init__(self, msg='', name=None, obj=None):
        SPM1DError.__init__( self, msg )
        try:
            AttributeError.__init__( self, msg, name=name, obj=obj )
        except TypeError:   # Python < 3.10
            AttributeError.__init__( self, msg )

    def __str__(self):
        return self.args[0] if self.args else ''


class SPM1DKeyError( SPM1DError, KeyError ):
    '''
    Requested label not found in list. Subclass of SPM1DError and KeyError.
    '''
    def __str__(self):
        return self.args[0] if self.args else ''


class SPM1DDimensionWarning( SPM1DUserWarning ):
    '''
    A 1D dependent variable looks like a single continuum rather than a sample
    of scalars.
    '''
    pass


class SPM1DUncorrWarning( SPM1DUserWarning ):
    '''
    Uncorrected inference was requested for 1D data.
    '''
    pass


class SPM1DNonSphericityWarning( SPM1DUserWarning ):
    '''
    Non-sphericity correction requested for a design with few subjects.
    '''
    pass


class SPM1DDeveloperWarning( SPM1DUserWarning ):
    '''
    Warning raised by v0.4 comparison tools in spm1d.util._v4.
    '''
    pass

class SPM1DRngError( SPM1DError ):
    '''
    Invalid argument to a spm1d.rng generator. Subclass of SPM1DError.
    '''
    pass


class SPM1DFileError( SPM1DError ):
    '''
    File passed to spm1d.io.load is not a valid spm1d results file. Subclass of
    SPM1DError.
    '''
    pass


class SPM1DInternalError( SPM1DError, RuntimeError ):
    '''
    Internal consistency check failure indicating a bug in spm1d. Subclass of
    SPM1DError and RuntimeError.
    '''
    pass
