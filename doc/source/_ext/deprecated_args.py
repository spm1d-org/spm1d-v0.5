'''
Signature and parameter-list styling for the API pages.

Two things, both for autodoc signatures:

- private arguments (a leading underscore, e.g. "_fwhm_method") are dropped
  from the rendered signature;  they are implementation details that the
  functions accept but the public API does not document.

- deprecated arguments are marked:  the argument in the signature and its
  line in the ":Parameters:" list get the class "deprecated-arg", which the
  stylesheet renders in red (struck through in the signature, with a hover
  note).  An argument counts as deprecated when its Parameters line says so
  within its first few words, or -- for functions only, since a method may
  take the same name legitimately -- when it is named in the
  "deprecated_args" configuration value (for procedures whose docstring does
  not list it).

Deprecated functions, methods and properties are marked too:  their
signature gets the class "deprecated-member" and the suffix " — DEPRECATED".
An object counts as deprecated when its description starts with "Deprecated"
or with a "No longer available" warning. List items of the form
"name — DEPRECATED" (e.g. on the All functions page) get the class
"deprecated-arg".

Usage, in conf.py:

    extensions      = [..., 'deprecated_args']
    deprecated_args = ['roi', 'equal_var']
'''

# Copyright (C) 2026  Todd Pataky


import re
from docutils import nodes
from sphinx import addnodes


def _split_top_level(s):
    '''Split a signature body on commas that are not inside brackets or quotes.'''
    parts, depth, quote, cur = [], 0, None, ''
    for ch in s:
        if quote:
            cur += ch
            if ch == quote:
                quote = None
            continue
        if ch in '\'"':
            quote = ch
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append( cur )
            cur = ''
        else:
            cur += ch
    if cur.strip():
        parts.append( cur )
    return [p.strip() for p in parts]


def _drop_private(app, what, name, obj, options, signature, return_annotation):
    if not signature or not signature.startswith('('):
        return None
    params = _split_top_level( signature[1:-1] )
    kept   = [p for p in params if not p.lstrip('*').startswith('_')]
    if len(kept) == len(params):
        return None
    return '(' + ', '.join( kept ) + ')', return_annotation


_LEAD = re.compile( r'^\s*(\w+)\s*[—–-]+\s*(.{0,90})', re.S )


_MEMBER = re.compile( r'^\s*(warning\s*)?(deprecated\b|no longer available\b)', re.I )
_ITEM   = re.compile( r'^\s*\S+ — DEPRECATED\s*$' )
_SIG    = (addnodes.desc_name, addnodes.desc_parameterlist, addnodes.desc_returns)


def _mark_member(desc):
    content = next( iter( desc.findall( addnodes.desc_content ) ), None )
    if content is None or not _MEMBER.match( content.astext() ):
        return
    for sig in desc.children:
        if not isinstance( sig, addnodes.desc_signature ):
            continue
        sig['classes'].append( 'deprecated-member' )
        i = max( [k for k,c in enumerate( sig.children ) if isinstance(c, _SIG)], default=len(sig.children)-1 )
        sig.insert( i+1, nodes.inline( ' — DEPRECATED', ' — DEPRECATED', classes=['deprecated-suffix'] ) )


def _mark_deprecated(app, doctree, docname):
    for li in doctree.findall( nodes.list_item ):
        if _ITEM.match( li.astext() ):
            li['classes'].append( 'deprecated-arg' )
    configured = set( app.config.deprecated_args )
    for desc in doctree.findall( addnodes.desc ):
        _mark_member( desc )
        #  the configured names are the procedures' (functions');  a method of
        #  the same name may take the argument legitimately (SPM.inference(roi=))
        names = set( configured ) if desc.get('objtype') == 'function' else set()
        #  the Parameters list:  "- *name* --- DEPRECATED ..." / "deprecated here"
        for li in desc.findall( nodes.list_item ):
            m = _LEAD.match( li.astext() )
            if m and 'deprecated' in m.group(2).lower():
                names.add( m.group(1) )
                li['classes'].append( 'deprecated-arg' )
        if not names:
            continue
        #  the signature(s)
        #  the HTML writer emits a fixed <em class="sig-param"> for a parameter
        #  node, ignoring its classes, so the mark goes on a span inside it
        for param in list( desc.findall( addnodes.desc_parameter ) ):
            pname = param.astext().split('=')[0].split(':')[0].strip().lstrip('*')
            if pname in names:
                span = nodes.inline( '', '', *param.children, classes=['deprecated-arg'] )
                param.clear()
                param += span


def setup(app):
    app.add_config_value( 'deprecated_args', [], 'env' )
    app.connect( 'autodoc-process-signature', _drop_private )
    app.connect( 'doctree-resolved', _mark_deprecated )
    return {'version': '1.0', 'parallel_read_safe': True, 'parallel_write_safe': True}
