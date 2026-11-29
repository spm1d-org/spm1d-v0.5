
'''
Progress bars for notebooks and terminals.
'''

# Copyright (C) 2026  Todd Pataky

import sys


class DummyFPRProgressBar( object ):
    def __init__(self, niter, good_range=(0.04,0.06)):
        self.i     = 0
        self.niter = niter

    def __enter__(self):
        return self
        
    def __exit__(self, *args):
        pass
        
    @property
    def finished(self):
        return self.i >= self.niter
    
    def update(self, fpr):
        self.i += 1


def FPRProgressBar(niter=100, good_range=(0.04, 0.06)):
    '''
    Progress bar for false positive rate validations.
    '''
    if in_notebook():
        try:
            return NotebookFPRProgressBar( niter, good_range )
        except Exception:
            pass          # IPython present but display unavailable. Fall through
    try:
        from rich.progress import Progress
    except ImportError:
        return DummyFPRProgressBar( niter, good_range )

    class _FPRProgressBar( Progress ):
        def __init__(self, niter=100, good_range=(0.04, 0.06)):
            super().__init__()
            self._advance    = 1
            self._good_range = good_range
            self._niter      = niter
            self._task_id    = self.add_task("[grey]FPR = 0.000", total=niter)
            self._task       = self.tasks[ self._task_id ]

        def update(self, fpr):
            x0,x1 = self._good_range
            if fpr is None:                 # no rate to show, progress only
                self._task.description = "[grey]Simulating"
            else:
                color = 'green' if (x0 < fpr < x1 ) else 'red'
                self._task.description = f"[{color}]FPR = {fpr:.4f}"
            super().update(self._task_id, advance=self._advance)

    return _FPRProgressBar( niter, good_range )


class TerminalProgressBar(object):
    '''
    Terminal progress bar.
    '''

    def __init__(self, width=50, iterations=100, label='Simulating'):
        self._n      = max(1, int(iterations))
        self._width  = max(1, int(width))
        self._label  = label
        self._every  = max(1, self._n // self._width)
        self._draw( 0 )

    def _draw(self, i):
        k   = (self._width * i) // self._n
        bar = '#' * k + ' ' * (self._width - k)
        sys.stdout.write( f'\r{self._label} [{bar}] {100 * i // self._n:3d}%' )
        sys.stdout.flush()

    def destroy(self):
        self._draw( self._n )
        sys.stdout.write( '\n' )
        sys.stdout.flush()

    def update(self, i):
        i += 1
        if (i % self._every == 0) or (i >= self._n):
            self._draw( min(i, self._n) )


class NullProgressBar(object):
    '''
    Progress bar that does nothing.
    '''
    def destroy(self):
        pass
    def update(self, i):
        pass


class NotebookProgressBar(object):
    '''
    Progress bar for IPython and Jupyter.
    '''

    def __init__(self, width=50, iterations=100, label='Simulating'):
        from IPython.display import display, HTML
        self._n      = max(1, int(iterations))
        self._label  = label
        self._i      = 0
        self._every  = max(1, self._n // max(1, int(width)))
        self._HTML   = HTML
        self._handle = display( self._html(0), display_id=True )


    def _html(self, i):
        pct = 100.0 * i / self._n
        return self._HTML(
            '<div style="font-family:system-ui,sans-serif;font-size:12px;'
            'display:flex;align-items:center;gap:8px">'
            f'<span style="min-width:7em">{self._label}</span>'
            f'<progress value="{i}" max="{self._n}" style="width:260px"></progress>'
            f'<span style="min-width:4em;text-align:right">{pct:.0f}%</span>'
            '</div>' )

    def _redraw(self, i):
        if self._handle is not None:
            self._handle.update( self._html(i) )


    def destroy(self):
        self._redraw( self._n )
        self._handle = None

    def update(self, i):
        self._i = i + 1
        if (self._i % self._every == 0) or (self._i >= self._n):
            self._redraw( min(self._i, self._n) )


class NotebookFPRProgressBar(object):
    '''
    False positive rate progress bar for IPython and Jupyter.
    '''

    def __init__(self, niter=100, good_range=(0.04, 0.06), width=50):
        from IPython.display import display, HTML
        self.i       = 0
        self.niter   = max(1, int(niter))
        self._good   = good_range
        self._fpr    = 0.0
        self._every  = max(1, self.niter // max(1, int(width)))
        self._HTML   = HTML
        self._handle = display( self._html(), display_id=True )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._redraw()


    def _html(self):
        x0,x1 = self._good
        if self._fpr is None:               # no rate to show, progress only
            color, label = 'inherit', 'Simulating'
        else:
            color = 'green' if (x0 < self._fpr < x1) else 'red'
            label = f'FPR = {self._fpr:.4f}'
        pct   = 100.0 * self.i / self.niter
        return self._HTML(
            '<div style="font-family:system-ui,sans-serif;font-size:12px;'
            'display:flex;align-items:center;gap:8px">'
            f'<span style="min-width:7em;color:{color}">{label}</span>'
            f'<progress value="{self.i}" max="{self.niter}" style="width:260px"></progress>'
            f'<span style="min-width:4em;text-align:right">{pct:.0f}%</span>'
            '</div>' )

    def _redraw(self):
        if self._handle is not None:
            self._handle.update( self._html() )


    @property
    def finished(self):
        return self.i >= self.niter

    def update(self, fpr):
        self.i   += 1
        self._fpr = fpr
        if (self.i % self._every == 0) or (self.i >= self.niter):
            self._redraw()


def in_notebook():
    '''
    True if running in Jupyter.
    '''
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except Exception:
        return False
    if shell is None:
        return False
    #  ZMQInteractiveShell is Jupyter or qtconsole. TerminalInteractiveShell is
    #  plain "ipython" at a prompt. That handles carriage control fine.
    return shell.__class__.__name__ == 'ZMQInteractiveShell'


def _isatty():
    try:
        return bool( sys.stdout.isatty() )
    except Exception:
        return False


def ProgressBar(width=50, iterations=100, label='Simulating'):
    '''
    Progress bar for the current environment.
    '''
    from .. _settings import settings
    if not settings.progress_on:
        return NullProgressBar()
    if in_notebook():
        try:
            return NotebookProgressBar(width, iterations, label)
        except Exception:
            pass          # IPython present but display unavailable. Fall through
    if _isatty():
        return TerminalProgressBar(width, iterations, label)
    return NullProgressBar()
