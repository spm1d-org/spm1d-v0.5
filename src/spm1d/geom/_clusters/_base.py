

'''
Cluster base class.
'''

# Copyright (C) 2026  Todd Pataky


from abc import ABCMeta, abstractmethod, abstractproperty
from copy import deepcopy


class _Cluster(metaclass=ABCMeta):

    _InferenceClass = None

    #: True for clusters wrapping around the ends of a circular domain.
    iswrapped       = False

    _Q              = None

    _x              = None

    #: Test statistic values at cluster nodes including the two interpolated
    #: threshold end points.
    z               = None

    _u              = None

    #: Cluster sign: 1 (``z > zc``) or -1 (``z < -zc``).
    sign            = None

    def __repr__(self):
        from ... util._rpr import DisplayParams
        dp      = DisplayParams( self )
        dp.add_default_header()
        dp.add( 'centroid', dp.fmt['tuple2str'] )
        dp.add( 'endpoints', dp.fmt['tuple2str'] )
        dp.add( 'extent', '%.3f' )
        dp.add( 'height', '%.3f' )
        dp.add( 'integral', '%.3f' )
        dp.add( 'iswrapped', '%s' )
        dp.add( 'max', '%.3f' )
        dp.add( 'min', '%.3f' )
        dp.add( 'nnodes', '%d' )
        dp.add( 'sign', '%d' )
        return dp.asstr()


    @property
    def _bbar(self):
        '''
        Segment ``(start, width)`` in matplotlib broken_barh form.
        '''
        x0, x1 = self.endpoints
        return x0, x1 - x0

    @property
    def _bbars(self):
        '''
        All broken_barh segments of the cluster (two for a wrapped cluster).
        '''
        return [ self._bbar ]

    @property
    def _isinference(self):
        return isinstance(self, _WithInference)

    def _as_inference_cluster(self, x, p, metric_type=None):
        c = deepcopy( self )
        c.__class__ = self._InferenceClass
        c._set_inference_params(x, p, metric_type)
        return c

    @abstractmethod
    def _asarray(self):
        pass

    @abstractproperty
    def centroid(self):
        '''
        Cluster centroid ``(x, z)``.
        '''
        pass

    @abstractproperty
    def endpoints(self):
        '''
        Interpolated start and end positions ``(x0, x1)`` of the cluster.
        '''
        pass

    @abstractproperty
    def _endpoints_preinterp(self):
        pass

    @abstractproperty
    def extent(self):
        '''
        Cluster width ``x1 - x0``.
        '''
        pass

    @abstractproperty
    def height(self):
        '''
        Least extreme value in the cluster (same as ``min``).
        '''
        pass

    @abstractproperty
    def integral(self):
        '''
        Area between the test statistic and the threshold over the cluster.
        '''
        pass

    @abstractproperty
    def max(self):
        '''
        Most extreme test statistic value in the cluster.
        '''
        pass

    @abstractproperty
    def min(self):
        '''
        Least extreme test statistic value in the cluster.
        '''
        pass

    @abstractproperty
    def nnodes(self):
        '''
        Number of domain nodes in the cluster.
        '''
        pass


class _WithInference(object):

    #: Size measure the cluster-level p-value was computed from. Resel extent
    #: for ``rft``, the value of the ``metric_type`` metric for ``perm`` and
    #: None for ``fdr``.
    metric      = None

    #: Cluster-level p-value. This is the probability that a null field would
    #: produce a cluster at least this large. None for ``fdr`` inference.
    p           = None

    #: Name of ``metric``. This is ``"extent_resels"`` for ``rft``, the
    #: permutation ``metric`` (``"max"``, ``"extent"`` or ``"integral"``) for
    #: ``perm`` and None for ``fdr``.
    metric_type = None


    def __repr__(self):
        from ... util._rpr import DisplayParams
        s       = super().__repr__()
        dp      = DisplayParams( self )
        dp.add_header('Inference')
        dp.add( 'metric', '%.5f' )
        dp.add( 'metric_type' )
        dp.add( 'p',  dp.fmt['p2string5'])
        return s + dp.asstr()

    def _set_inference_params(self, metric, p, metric_type=None):
        #: Cluster size measure for the cluster-level p value.
        self.metric           = metric
        #: Cluster-level p value (None for ``fdr`` inference).
        self.p                = p
        #: Name of ``metric``: ``"extent_resels"`` (``rft``), ``"max"``,
        #: ``"extent"`` or ``"integral"`` (``perm``) or None (``fdr``).
        self.metric_type      = metric_type


