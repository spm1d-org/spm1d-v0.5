# Copyright (C) 2026  Todd Pataky

from ... geom import assemble_clusters


class _Metric(object):
    '''
    Base class of permutation cluster metrics.
    '''

    single_cluster_metric_label = ''

    def get_all_cluster_metrics(self, z, zc, dirn=0, circular=False):
        clusters = assemble_clusters(z, zc, dirn=dirn, circular=circular)
        return [self.get_single_cluster_metric(c) for c in clusters]

    def get_max_metric(self, z, zc, dirn=0, circular=False):
        x = self.get_all_cluster_metrics(z, zc, dirn, circular)
        return 0 if (len(x)==0) else max(x)

    def get_single_cluster_metric(self, cluster):
        raise NotImplementedError


class MaxClusterExtent(_Metric):

    single_cluster_metric_label = 'extent'

    def get_single_cluster_metric(self, cluster):
        return cluster.extent


class MaxClusterHeight(_Metric):

    single_cluster_metric_label = 'height'

    def get_single_cluster_metric(self, cluster):
        return abs( cluster.max )


class MaxClusterIntegral(_Metric):

    single_cluster_metric_label = 'integral'

    def get_single_cluster_metric(self, cluster):
        return cluster.integral


metric_dict  = {
    'MaxClusterExtent'   : MaxClusterExtent(),
    'MaxClusterHeight'   : MaxClusterHeight(),
    'MaxClusterIntegral' : MaxClusterIntegral()
    }
