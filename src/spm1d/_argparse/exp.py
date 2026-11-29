
# Copyright (C) 2026  Todd Pataky

from .. exceptions import SPM1DDeprecationWarning, SPM1DError, SPM1DTypeError


class ExpectedArgument(object):
    def __init__(self, name):
        self.badvalues   = None
        self.name        = name
        self.open_range  = False   # True means the range bounds themselves are excluded
        self.range       = None
        self.values      = None
        self.type        = None
        
    
    def _msg_badvalue(self, x):
        return f'Invalid value: {x}; argument "{self.name}" must not be one of: {self.badvalues}'
    def _msg_range(self, x):
        return f'Invalid value: {x}; argument "{self.name}" must have a value in the {"open " if self.open_range else ""}range: {self.range}'
    def _msg_type(self, x):
        t = self.type if isinstance(self.type, tuple) else (self.type,)
        return f'Invalid type: {type(x).__name__}; argument "{self.name}" must be of type: {" or ".join(tt.__name__ for tt in t)}'
    def _msg_value(self, x):
        return f'Invalid value: {x}; argument "{self.name}" value must be one of: {self.values}'
    
    def append_values(self, x):
        self.values += x
    
    def parse_badvalues(self, x):
        if self.badvalues is not None:
            if x in self.badvalues:
                raise SPM1DError( self._msg_badvalue(x) )
    
    def parse_range(self, x):
        if self.range is not None:
            x0,x1        = self.range
            bad          = ((x<=x0) or (x>=x1)) if self.open_range else ((x<x0) or (x>x1))
            if bad:
                raise SPM1DError( self._msg_range(x) )

    def parse_type(self, x):
        if self.type is not None:
            t = self.type if isinstance(self.type, tuple) else (self.type,)
            #  bool is an int subclass.
            if (isinstance(x, bool) and (bool not in t)) or not isinstance(x, self.type):
                raise SPM1DTypeError( self._msg_type(x) )

    def parse_value(self, x):
        if self.values is not None:
            #  bool is an int subclass.
            isbool = isinstance(x, bool) and not any( isinstance(v, bool) for v in self.values )
            if isbool or (x not in self.values):
                raise SPM1DError( self._msg_value(x) )

    def set(self, values=None, type=None, range=None, badvalues=None, open_range=False):
        self.open_range = bool( open_range )
        if values is not None:
            self.values  = values 
        if type is not None:
            self.type    = type
        if range is not None:
            self.range   = range
        if badvalues is not None:
            self.badvalues = badvalues
    def set_values(self, values):
        self.values  = values
    


class ExpectedKeywordArgument(ExpectedArgument):
    def __init__(self, name, default=None):
        super().__init__(name)
        self.default     = default
        self.warning_msg = None
    
    def _msg_badvalue(self, x):
        return f'Invalid keyword argument value: "{self.name}={x}"; value must not be one of: {self.badvalues}'
    def _msg_range(self, x):
        return f'Invalid keyword argument value: "{self.name}={x}"; value must be in the {"open " if self.open_range else ""}range: {self.range}'
    def _msg_type(self, x):
        t = self.type if isinstance(self.type, tuple) else (self.type,)
        return f'Invalid type: {type(x).__name__}; keyword argument "{self.name}" must have a value of type: {" or ".join(tt.__name__ for tt in t)}'
    def _msg_value(self, x):
        return f'Invalid keyword argument value: "{self.name}={x}"; value must be one of: {self.values}'

    
        
    def set_deprecated_warning(self, msg):
        self.warning_msg = msg
        
    def warn(self):
        if self.warning_msg is not None:
            from .. _settings import settings, _user_stacklevel
            settings._warn_once( self.warning_msg, SPM1DDeprecationWarning, stacklevel=_user_stacklevel() + 1 )

