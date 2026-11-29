
# Copyright (C) 2026  Todd Pataky

import numpy as np


class _KnownSmoothnessResult(object):
    '''
    h0reject and p_zmax of a 1D test statistic at a known smoothness.
    '''
    def __init__(self, spm, alpha, fwhm):
        import rft1d
        calc = { 'T': rft1d.t, 'F': rft1d.f, 'T2': rft1d.T2, 'X2': rft1d.chi2 }[ spm.STAT ]
        z    = np.asarray( spm.z, dtype=float )
        Q    = z.size
        if spm.STAT == 'T':
            df, zmax, a = spm.df[1], np.abs( z ).max(), 0.5 * alpha
        elif spm.STAT == 'X2':
            df, zmax, a = spm.df[1], z.max(), alpha
        else:
            df, zmax, a = spm.df, z.max(), alpha
        self.dim      = 1
        self.zc       = float( calc.isf( a, df, Q, fwhm ) )
        self.zmax     = float( zmax )
        p             = float( calc.sf( zmax, df, Q, fwhm ) )
        self.p_zmax   = min( 1.0, 2 * p ) if (spm.STAT == 'T') else p
        self.h0reject = bool( zmax > self.zc )


class FPRValidator(object):
    '''
    False positive rate of an spm1d procedure on null data using known
    smoothness ``fwhm`` for 1D data.
    '''

    def __init__(self, fn, rng, alpha=0.05, valtype='h0', u=None, tol=None, nsd=3.0, fwhm=None):
        if valtype not in ('h0', 'p', 'z'):
            from ... exceptions import SPM1DError
            raise SPM1DError('valtype must be one of: "h0", "p" or "z"')
        self.alpha         = alpha   # false positive rate (FPR)
        self.fn            = fn      # an spm1d.stats lambda function that accepts only y
        self.rng           = rng     # random dataset generator
        self.fwhm          = None if (fwhm is None) else float( fwhm )   # the known smoothness of 1D data
        self.valtype       = valtype # results type, "z" for the test statistic or "p" for the p-value
        self.u             = None    # critical threshold (required when valtype="z", otherwise ignored)
        self.results       = None    # simulation results
        #  None derives the tolerance from the simulation size
        #  (SimulationResults.tol).
        self._tol          = tol
        self.nsd           = nsd     # tolerance in Monte Carlo standard errors
        if self.valtype=='z':
            if isinstance(u, (int,float,list,tuple)):
                self.u     = u
            else:
                from ... exceptions import SPM1DError
                raise SPM1DError('When valtype is "z", the critical threshold "u" must also be specified')

    def __repr__(self):
        s  =  'FPRValidator\n'
        s += f'  fn       = {self.fn}\n'
        s += f'  rng      = {self.rng}\n'
        s += f'  alpha    = {self.alpha}\n'
        u  = None if self.u is None else f'{self._ustr}'
        s += f'  u        = {u}\n'
        s += f'  valtype  = {self.valtype}\n'
        s += f'  tol      = {self._tolstr}\n'
        if self.hasresults:
            s += self.results.__repr__()
        return s


    def _infer(self, spm):
        '''
        Null hypothesis decision and p value at the known smoothness.
        '''
        if isinstance(spm, list):
            return [ self._infer( s )  for s in spm ]
        if spm.dim == 0:
            return spm.inference( self.alpha )
        if self.fwhm is None:
            from ... exceptions import SPM1DError
            raise SPM1DError(
                'FPRValidator needs the known smoothness of the generated 1D data: '
                'pass fwhm=<the generator\'s FWHM>.' )
        return _KnownSmoothnessResult( spm, self.alpha, self.fwhm )

    def _running_fpr(self, z):
        '''
        Current false positive rate.
        '''
        z = np.asarray(z, dtype=float)
        if self.valtype == 'h0':
            return float( np.mean(z) )
        if self.valtype == 'p':
            return float( np.mean(z < self.alpha) )
        if self.u is None:
            return None
        return float( np.mean(z > np.asarray(self.u, dtype=float)) )

    @property
    def _tolstr(self):
        if self._tol is not None:
            return f'{self._tol} (fixed)'
        t = self.tol
        if t is None:
            return f'derived from niter ({self.nsd:g} x Monte Carlo SE)'
        return f'{t:.5f} ({self.nsd:g} x Monte Carlo SE)'

    @property
    def _ustr(self):
        if isinstance(self.u, (int,float)):
            s = f'{self.u:.3f}'
        else:
            s = str(  np.around(self.u, 3)  )
        return s


    @property
    def fpr(self):
        return self.results.fpr if self.hasresults else None

    @property
    def hasresults(self):
        return self.results is not None

    @property
    def isvalid(self):
        if self.hasresults:
            if hasattr(self.results, 'isvalid_omnibus'):
                v = self.results.isvalid_omnibus
            else:
                v = self.results.isvalid
        else:
            v     = None
        return v

    @property
    def isvalid_omnibus(self):
        if self.hasresults and hasattr(self.results, 'isvalid_omnibus'):
            return self.results.isvalid_omnibus
        else:
            return None

    def plot_results(self):
        '''
        Plot the simulation results (see :func:`spm1d.plot.plot_validation`).

        :Returns:

        - None

        :Example:

            >>> import numpy as np
            >>> import spm1d
            >>> fn  = lambda y: spm1d.stats.ttest( y, 0 )
            >>> rng = lambda: np.random.randn( 8 )
            >>> validator = spm1d.util._val.FPRValidator( fn, rng )
            >>> validator.sim( niter=200, progress_bar=False )
            >>> validator.plot_results()
        '''
        self.results.plot()

    def sim(self, niter=1000, progress_bar=True):
        '''
        Run the simulation.

        :Parameters:

        - *niter* --- number of datasets (default 1000)
        - *progress_bar* --- if True (default), show a progress bar

        :Returns:

        - None. Results are stored in ``results`` and summarized by ``fpr`` and
          ``isvalid``

        :Example:

            >>> import numpy as np
            >>> import spm1d
            >>> fn  = lambda y: spm1d.stats.ttest( y, 0 )
            >>> rng = lambda: np.random.randn( 8 )
            >>> validator = spm1d.util._val.FPRValidator( fn, rng )
            >>> validator.sim( niter=200, progress_bar=False )
            >>> print( validator.results.n )
            200
        '''
        if progress_bar:
            from .. _prog import FPRProgressBar as ProgressBar
        else:
            from .. _prog import DummyFPRProgressBar as ProgressBar

        z    = []
        with ProgressBar(niter=niter, good_range=(0.035, 0.065)) as progress:
            while not progress.finished:
                spm = self.sim_single()
                if self.valtype in ('h0', 'p'):
                    spm = self._infer( spm )
                if self.valtype == 'h0':
                    if isinstance(spm, list):
                        zz  = [s.h0reject  for s in spm]
                    else:
                        zz  = spm.h0reject
                if self.valtype == 'p':
                    if isinstance(spm, list):
                        zz  = [s.p if (s.dim == 0) else s.p_zmax  for s in spm]
                    else:
                        zz  = spm.p if (spm.dim == 0) else spm.p_zmax
                elif self.valtype=='z':
                    if isinstance(spm, list):
                        zz = [s.z if (s.dim == 0) else s.z.max()  for s in spm]
                    else:
                        zz = spm.z if (spm.dim == 0) else spm.z.max()
                z.append( zz )
                
                progress.update( self._running_fpr(z) )

        z            = np.asarray(z)
        if z.ndim == 2:
            from . _results import SimulationResultsMultiContrast
            self.results = SimulationResultsMultiContrast(z, self)
        else:
            from . _results import SimulationResults
            self.results = SimulationResults(z, self)

    def sim_single(self):
        '''
        Run the procedure on one random dataset.

        :Returns:

        - SPM (or list of SPMs) returned by ``fn`` for one dataset from ``rng``

        :Example:

            >>> import numpy as np
            >>> import spm1d
            >>> fn  = lambda y: spm1d.stats.ttest( y, 0 )
            >>> rng = lambda: np.random.randn( 8 )
            >>> validator = spm1d.util._val.FPRValidator( fn, rng )
            >>> print( type( validator.sim_single() ).__name__ )
            SPM0D
        '''
        y   = self.rng()
        spm = self.fn(y)
        return spm

    @property
    def tol(self):
        '''
        Validation tolerance.
        '''
        if self._tol is not None:
            return self._tol
        if self.hasresults:
            return self.results.tol
        return None

