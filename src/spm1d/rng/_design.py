'''
Balanced experimental designs with any number of factors and covariates.
'''

# Copyright (C) 2026  Todd Pataky

from __future__ import annotations

import itertools

import numpy as np
from . import _errors


def factor_labels(n):
    '''Default factor labels: ``'A'``, ``'B'``, ``'C'``, ...'''
    return [chr(ord('A') + i) for i in range(int(n))]


def parse_rm(rm, labels):
    '''
    Normalize a repeated-measures specification to a list of factor labels.

    :Parameters:

    - *rm* --- ``None`` (all factors), ``''`` (none), a string of labels
      (``'AB'``), a sequence of labels or a sequence of indices
    - *labels* --- all factor labels
    '''
    if rm is None:
        return list(labels)
    if isinstance(rm, str):
        rm = list(rm)
    out = []
    for r in rm:
        if isinstance(r, str):
            if r not in labels:
                raise _errors.SPM1DRngError(f'Unknown repeated-measures factor {r!r}; expected one of {labels}.')
            out.append(r)
        else:
            i = int(r)
            if not (0 <= i < len(labels)):
                raise _errors.SPM1DRngError(f'Factor index {i} is out of range for {len(labels)} factor(s).')
            out.append(labels[i])
    return [s for s in labels if s in out]


class Design:
    '''
    A balanced experimental design.

    :Parameters:

    - *nlevels* --- number of levels of each discrete factor such as ``(2,
      3)``. Use ``()`` for regression designs.
    - *rm* --- repeated-measures factors as labels (``'AB'``) or indices (``[0,
      1]``). ``None`` (default) means all factors and ``''`` means none.
    - *nsubj* --- subjects per between-subject group (repeated-measures
      designs) or observations per cell (between-subject designs). A scalar
      gives a balanced design. A sequence gives unequal sample sizes.
    - *nrep* --- observations per subject per cell (repeated-measures designs)
    - *labels* --- factor labels (default: ``'A'``, ``'B'``, ...)

    :Attributes:

    - *factors* --- list of (J,1) integer level vectors
    - *SUBJ* --- (J,1) integer subject labels if present, otherwise ``None``
    - *J* --- number of observations
    - *cell* --- (J,1) index of each observation's cell (all factors)
    - *rmcell* --- (J,1) index of each observation's repeated-measures cell
    '''

    def __init__(self, nlevels, rm=None, nsubj=10, nrep=1, labels=None):
        #: Number of levels of each factor.
        self.nlevels  = tuple(int(n) for n in nlevels)
        if any(n < 1 for n in self.nlevels):
            raise _errors.SPM1DRngError(f'Every factor must have at least one level; the given nlevels is {self.nlevels}.')
        if (len(self.nlevels) > 1) and any(n < 2 for n in self.nlevels):
            raise _errors.SPM1DRngError(f'Every factor of a multi-factor design must have at least two levels; the given nlevels is {self.nlevels}.')
        #: Number of factors.
        self.nfactors = len(self.nlevels)
        #: Factor labels (``"A"``, ``"B"``, ...).
        self.labels   = list(labels) if labels is not None else factor_labels(self.nfactors)
        if len(self.labels) != self.nfactors:
            raise _errors.SPM1DRngError(f'Number of labels ({len(self.labels)}) must equal the number '
                             f'of factors ({self.nfactors}).')
        #: Labels of the repeated-measures factors.
        self.rm_labels   = parse_rm(rm, self.labels) if self.nfactors else []
        #: Labels of the between-subjects factors.
        self.btwn_labels = [s for s in self.labels if s not in self.rm_labels]
        #: Number of subjects (or observations) in each between-subjects group.
        self.nsubj       = self._parse_nsubj(nsubj)
        #: Observations per subject per repeated-measures cell.
        self.nrep        = int(nrep)
        if self.nrep < 1:
            raise _errors.SPM1DRngError('"nrep" must be at least 1.')
        #: Factor level vectors (one ``(J,)`` integer array per factor) and
        #: subject labels (``(J,)`` array if present, otherwise None).
        self.factors, self.SUBJ = self._build()
        #: Number of observations.
        self.J = int(self.factors[0].size) if self.factors else int(sum(self.nsubj))

    def __repr__(self):
        s = 'x'.join(str(n) for n in self.nlevels) or 'no factors'
        return (f'Design({s}, rm={"".join(self.rm_labels) or "none"}, J={self.J}, '
                f'subjects={self.nsubjects})')


    def _build(self):
        if self.nfactors == 0:
            return [], None
        btwn = [i for i, s in enumerate(self.labels) if s in self.btwn_labels]
        wthn = [i for i, s in enumerate(self.labels) if s in self.rm_labels]
        rows, subj = [], 0
        for gi, bcombo in enumerate(itertools.product(*[range(self.nlevels[i]) for i in btwn])):
            for _ in range(self.nsubj[gi]):
                for wcombo in itertools.product(*[range(self.nlevels[i]) for i in wthn]):
                    for _ in range(self.nrep):
                        row = [0] * self.nfactors
                        for i, v in zip(btwn, bcombo):
                            row[i] = v
                        for i, v in zip(wthn, wcombo):
                            row[i] = v
                        rows.append(row + [subj])
                subj += 1
        X = np.asarray(rows, dtype=int)
        return [X[:, i] for i in range(self.nfactors)], (X[:, -1] if self.is_rm else None)

    def _parse_nsubj(self, nsubj):
        '''
        Sample size per between-subject group as a list (scalar for balanced
        designs).
        '''
        ngroups = int(np.prod([self.nlevels[self.labels.index(s)]
                               for s in self.btwn_labels])) if self.btwn_labels else 1
        if np.ndim(nsubj) == 0:
            n = [int(nsubj)] * ngroups
        else:
            n = [int(v) for v in nsubj]
            if len(n) != ngroups:
                raise _errors.SPM1DRngError(f'"nsubj" must be a scalar or have one value per '
                                 f'between-subject group ({ngroups}); the given nsubj has {len(n)} values.')
        if any(v < 2 for v in n):
            raise _errors.SPM1DRngError(f'"nsubj" values must all be at least 2; the given nsubj is {n}.')
        return n


    @property
    def balanced(self):
        '''True if every between-subject group has the same sample size.'''
        return len(set(self.nsubj)) == 1

    @property
    def cell(self):
        '''Index of each observation's cell in the full factorial design.'''
        if self.nfactors == 0:
            return np.zeros(self.J, dtype=int)
        return np.ravel_multi_index([f for f in self.factors], self.nlevels)

    @property
    def is_rm(self):
        '''
        True if the design contains at least one repeated-measures factor.
        '''
        return bool(self.rm_labels)

    @property
    def ncells(self):
        '''Number of cells of the full factorial design.'''
        return int(np.prod(self.nlevels)) if self.nfactors else 1

    @property
    def nrmcells(self):
        '''Number of repeated-measures cells (1 if there are none).'''
        return int(np.prod(self.rm_nlevels)) if self.rm_labels else 1

    @property
    def nsubjects(self):
        '''Number of distinct subjects (0 for a between-subjects design).'''
        return 0 if self.SUBJ is None else int(np.unique(self.SUBJ).size)

    def replicate(self):
        '''
        Index of each observation within its subject and repeated-measures
        cell.

        :Returns:

        - (J,) integer array (0 for the first observation, 1 for the second and
          so on)

        :Example:

            >>> import spm1d
            >>> design = spm1d.rng.Design( (2, 3), rm='A', nsubj=4, nrep=2 )
            >>> print( design.replicate()[:6] )
            [0 1 0 1 0 1]
        '''
        out = np.zeros(self.J, dtype=int)
        if not self.is_rm:
            return out
        seen = {}
        for i, (s, c) in enumerate(zip(self.SUBJ, self.rmcell)):
            key = (int(s), int(c))
            out[i] = seen.get(key, 0)
            seen[key] = out[i] + 1
        return out

    @property
    def rm_nlevels(self):
        '''Number of levels of each repeated-measures factor.'''
        return [self.nlevels[self.labels.index(s)] for s in self.rm_labels]

    @property
    def rmcell(self):
        '''Index of each observation's repeated-measures cell.'''
        if not self.rm_labels:
            return np.zeros(self.J, dtype=int)
        idx = [self.factors[self.labels.index(s)] for s in self.rm_labels]
        return np.ravel_multi_index(idx, tuple(self.rm_nlevels))


def covariate_values(J, ncov, kind='normal', rng=None, values=None):
    '''
    Generate or validate continuous covariate values.

    :Parameters:

    - *J* --- number of observations
    - *ncov* --- number of covariates
    - *kind* --- ``'normal'`` (mean 0, unit variance) or ``'uniform'`` (on
      [0,1])
    - *rng* --- a **numpy.random.Generator**
    - *values* --- explicit (J,ncov) values overriding *kind*

    :Returns:

    - A (J,ncov) array.
    '''
    J, ncov = int(J), int(ncov)
    if values is not None:
        X = np.asarray(values, dtype=float)
        X = X.reshape(J, -1) if X.ndim == 1 else X
        if X.shape != (J, ncov):
            raise _errors.SPM1DRngError(f'Covariate values must have shape ({J}, {ncov}); the given values have shape {X.shape}.')
        return X
    rng = rng if rng is not None else np.random.default_rng()
    kind = str(kind).lower()
    if kind == 'normal':
        return rng.standard_normal((J, ncov))
    if kind == 'uniform':
        return rng.random((J, ncov))
    raise _errors.SPM1DRngError(f"Unknown covariate kind {kind!r}; expected 'normal' or 'uniform'.")
