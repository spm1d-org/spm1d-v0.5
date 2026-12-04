#  Sphinx configuration for the spm1d documentation.
#
#  The documentation source lives next to the code it documents;  the build
#  output (doc/build/html) is uploaded as a workflow artifact and assembled
#  into the site by the site repository.  Nothing built is tracked here.

import os
import re
import sys
import warnings
from datetime import date


_HERE = os.path.dirname( os.path.abspath(__file__) )
_SRC  = os.path.abspath( os.path.join(_HERE, '..', '..', 'src') )

#  autodoc imports the package, so the in-tree source must be importable
#  whether or not spm1d is installed in the build environment
sys.path.insert(0, _SRC)

#  local extensions (see doc/source/_ext)
sys.path.insert(0, os.path.join(_HERE, '_ext'))

#  gallery output shows warnings with the script path;  the home folder is
#  printed as ~ so that no local user name appears in the docs
_formatwarning = warnings.formatwarning
def _formatwarning_home(message, category, filename, lineno, line=None):
    return _formatwarning( message, category, filename.replace( os.path.expanduser('~'), '~', 1 ), lineno, line )
warnings.formatwarning = _formatwarning_home



# ---------------------------------------------------------------------
#  project
# ---------------------------------------------------------------------

def _read_version():
    fpath = os.path.join(_SRC, 'spm1d', '__init__.py')
    with open(fpath) as f:
        s = f.read()
    return re.search( r"__version__\s*=\s*['\"]([^'\"]+)['\"]", s ).group(1)


project   = 'spm1d'
author    = 'Todd Pataky'
copyright = f'{date.today().year}, Todd Pataky'
release   = _read_version()                        # e.g. 0.5.0
version   = '.'.join( release.split('.')[:2] )     # e.g. 0.5



# ---------------------------------------------------------------------
#  general
# ---------------------------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'matplotlib.sphinxext.plot_directive',
    'myst_parser',
    'sphinx_copybutton',
    'sphinx_design',
    'sphinx_gallery.gen_gallery',
    'deprecated_args',
]

#  arguments every procedure accepts but no longer documents as current;  the
#  extension marks them in the rendered signatures (see _ext/deprecated_args.py)
deprecated_args = ['roi', 'equal_var']

#  copy button:  for doctest-style examples copy only the code, without the
#  ">>> " / "... " prompts and without the printed output, so that the copied
#  text runs unchanged in a script or a notebook cell
copybutton_prompt_text           = r'>>> |\.\.\. '
copybutton_prompt_is_regexp      = True
copybutton_only_copy_prompt_lines = True
copybutton_remove_prompts        = True

from sphinx_gallery.sorting import ExplicitOrder

#  The gallery:  every script under gallery_src/ is run at build time, its
#  figure (or the image given in sphinx_gallery_thumbnail_path) becomes the
#  thumbnail, and the rendered pages are written to gallery/ (generated, not
#  tracked).  The order within each section is set in _ext/gallery_order.py.
sphinx_gallery_conf = {
    'examples_dirs'            : 'gallery_src',
    'gallery_dirs'             : 'gallery',
    'filename_pattern'         : r'\.py$',
    'subsection_order'         : ExplicitOrder([ 'gallery_src/new_features', 'gallery_src/t_tests', 'gallery_src/regression', 'gallery_src/anova',
                                                 'gallery_src/multivariate', 'gallery_src/nonparametric' ]),
    'within_subsection_order'  : 'gallery_order.SectionOrder',
    'download_all_examples'    : False,
    'show_signature'           : False,
    'remove_config_comments'   : True,
    'thumbnail_size'           : (400, 280),
    'image_srcset'             : ['2x'],
    'capture_repr'             : (),        # no "Out: Text(...)" after a set_title
    'min_reported_time'        : 60,
    'write_computation_times'  : False,
    'backreferences_dir'       : 'gallery/backreferences',
    'doc_module'               : ('spm1d',),
    #  every figure as a light and dark pair (see _ext/scraper_lightdark.py)
    'image_scrapers'           : ('scraper_lightdark.scraper',),
}

#  both parsers are active:  MyST Markdown for prose, reStructuredText for
#  anything that is easier to express as rst
source_suffix = {
    '.md'  : 'markdown',
    '.rst' : 'restructuredtext',
}

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'gallery_src']
templates_path   = ['_templates']

myst_enable_extensions = [
    'amsmath',
    'colon_fence',
    'deflist',
    'dollarmath',
    'smartquotes',
    'substitution',
]

myst_substitutions = {'release': release}

#  slugged anchors for h1-h3, so pages can link to their own sections
myst_heading_anchors = 3

autosummary_generate  = True
autodoc_member_order  = 'bysource'
autodoc_typehints     = 'none'
#  object names without their module path:  "ttest", not "spm1d.stats.ttest"
add_module_names      = False
#  result classes are not constructed by users:  no constructor signature
autodoc_class_signature = 'separated'
napoleon_google_docstring    = True
napoleon_numpy_docstring     = True

intersphinx_mapping = {
    'python'     : ('https://docs.python.org/3', None),
    'numpy'      : ('https://numpy.org/doc/stable', None),
    'scipy'      : ('https://docs.scipy.org/doc/scipy', None),
    'matplotlib' : ('https://matplotlib.org/stable', None),
}
#  give up on an inventory that does not arrive (the default waits forever);
#  the build then continues without links into that project
intersphinx_timeout = 10

plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats     = False
plot_formats = [('png', 150)]



# ---------------------------------------------------------------------
#  HTML
# ---------------------------------------------------------------------

html_theme       = 'sphinx_book_theme'
html_title       = f'spm1d {version}'
html_static_path = ['_static']
html_extra_path  = []

html_css_files   = ['spm1d.css']
#  contents sidebar entries show the member name only, not "Class.member"
toc_object_entries_show_parents = 'hide'
html_js_files    = ['theme-toggle.js', 'sidebar-nav.js', 'toc-toggle.js', 'toc-scroll.js']
html_favicon     = '_static/favicon.png'
html_show_sourcelink = False

html_theme_options = {
    'logo' : {
        'image_light' : '_static/logo.png',
        'image_dark'  : '_static/logo-dark.png',
        'alt_text'    : 'spm1d',
    },
    'repository_url'        : 'https://github.com/spm1d-org/spm1d-v0.5',
    'repository_branch'     : 'main',
    'path_to_docs'          : 'doc/source',
    #  the repository link is visible from the issues page itself
    'use_repository_button' : False,
    'use_issues_button'     : False,
    'use_download_button'   : False,
    'use_fullscreen_button' : False,
    #  the wordmark links home;  a sidebar entry for it as well is redundant
    'home_page_in_toc'      : False,
    'show_navbar_depth'     : 1,
    'show_toc_level'        : 2,
    #  search lives in the sidebar;  no second copy in the header bar
    'navbar_persistent'     : [],
    'footer_content_items'  : ['copyright'],
}


def _refresh_static_thumbnails(app):
    #  sphinx-gallery regenerates an example's thumbnail only when the example
    #  itself changes;  an updated "sphinx_gallery_thumbnail_path" image would
    #  otherwise be ignored.  Drop the example's md5 stamp when its thumbnail
    #  image is newer than the generated thumbnail, so the example is rebuilt.
    import glob
    src_dir = os.path.join(_HERE, 'gallery_src')
    out_dir = os.path.join(_HERE, 'gallery')
    for script in glob.glob(os.path.join(src_dir, '*', '*.py')):
        with open(script) as f:
            m = re.search(r"^#\s*sphinx_gallery_thumbnail_path\s*=\s*['\"](.+?)['\"]", f.read(), re.M)
        if m is None:
            continue
        image   = os.path.join(_HERE, m.group(1))
        section = os.path.basename(os.path.dirname(script))
        name    = os.path.splitext(os.path.basename(script))[0]
        thumb   = os.path.join(out_dir, section, 'images', 'thumb', f'sphx_glr_{name}_thumb.png')
        md5     = os.path.join(out_dir, section, f'{name}.py.md5')
        if (not os.path.exists(image)) or (os.path.getmtime(script) > os.path.getmtime(image)):
            _render_thumbnail(name)              # the script is newer than its thumbnail image:  re-render it
        #  The md5 stamp is rewritten whenever the example runs, so comparing with it
        #  as well ends the cycle even when the generated thumbnail is not rewritten.
        if os.path.exists(md5) and os.path.exists(image) and (os.path.getmtime(image) > os.path.getmtime(md5)) and (not os.path.exists(thumb) or os.path.getmtime(image) > os.path.getmtime(thumb)):
            os.remove(md5)
            if os.path.exists(thumb):
                os.remove(thumb)                 # regenerated from the updated image when the example runs


def _render_thumbnail(name):
    #  the thumbnail images under _static/thumbs are rendered from the example
    #  scripts by ../make_thumbs.py;  call the function for one example
    import importlib.util
    spec = importlib.util.spec_from_file_location('make_thumbs', os.path.join(_HERE, '..', 'make_thumbs.py'))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import io, contextlib
    for attr in dir(mod):
        if attr.startswith('thumb_') and attr.split('_', 2)[-1] == name:
            print(f'rendering thumbnail: {name}')
            with contextlib.redirect_stdout(io.StringIO()):   # the example's own printout
                getattr(mod, attr)()
            import matplotlib.pyplot as plt
            plt.close('all')                     # otherwise sphinx-gallery shows the leftover figure in the example's first code block
            return


def _tidy_gallery_pages(app):
    #  Rearrange each generated example page:  drop the "Go to the end" note,
    #  move the download links to the top (beneath the title), drop the zip
    #  download, and shorten the link text to the file name.  sphinx-gallery
    #  rewrites a page only when its example changes, so the rearrangement is
    #  marked and applied once per page.
    import glob
    MARK = '.. tidied\n'
    for rst in glob.glob( os.path.join( _HERE, 'gallery', '*', '*.rst' ) ):
        with open( rst ) as f:
            s = f.read()
        if ('sphx-glr-footer-example' not in s) or s.startswith( MARK ):
            continue
        s = re.sub( r'\.\. only:: html\n\n    \.\. note::\n        :class: sphx-glr-download-link-note\n(?:(?:        .*)?\n)+', '', s )
        i = s.index( '.. _sphx_glr_download_' )
        lines, j = s[i:].split( '\n' ), 3            # label, blank, ".. only:: html"
        while j < len( lines ) and (lines[j] == '' or lines[j].startswith( ' ' )):
            j += 1
        footer, s = '\n'.join( lines[:j] ), s[:i] + '\n'.join( lines[j:] )
        footer = re.sub( r'\n    \.\. container:: sphx-glr-download sphx-glr-download-zip\n\n      :download:`[^`]*`\n', '\n', footer )
        footer = re.sub( r':download:`Download (?:Jupyter notebook|Python source code): (\S+) <', r':download:`Download  \1 <', footer )
        m = re.search( r'\n(\S[^\n]*)\n(=+)\n', s )            # the title and its underline
        s = s[:m.end()] + '\n' + footer.rstrip() + '\n\n' + s[m.end():]
        with open( rst, 'w' ) as f:
            f.write( MARK + s )

def _copy_update_notebooks(app, exception):
    '''Copy the notebooks in updates/ and their rendered pages into the built site.'''
    import glob, shutil
    if (exception is not None) or (app.builder.format != 'html'):
        return
    dst = os.path.join( app.outdir, 'updates' )
    os.makedirs( dst, exist_ok=True )
    for ext in ('html', 'ipynb'):
        for fpath in glob.glob( os.path.join( _HERE, 'updates', '*.' + ext ) ):
            shutil.copy( fpath, dst )

def setup(app):
    app.connect( 'build-finished', _copy_update_notebooks )
    #  priority 400:  before sphinx-gallery generates the gallery
    app.connect( 'builder-inited', _refresh_static_thumbnails, priority=400 )
    #  priority 600:  after sphinx-gallery has written the gallery pages
    app.connect( 'builder-inited', _tidy_gallery_pages, priority=600 )
    #  light and dark thumbnails on the gallery index pages (see _ext/scraper_lightdark.py)
    from scraper_lightdark import dark_thumbnails
    app.connect( 'builder-inited', dark_thumbnails, priority=600 )
