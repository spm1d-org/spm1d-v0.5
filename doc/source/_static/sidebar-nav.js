/*  The sidebar lists sub-pages one level deep at most:  second-level entries
 *  (API and Theory pages) are plain links, and the Gallery entry is a plain
 *  link too, since its sections are laid out on the gallery page itself.
 *  API and Theory groups are marked by section labels and dividers.  */
document.addEventListener( 'DOMContentLoaded', function () {
	document.querySelectorAll( '.bd-sidenav li.toctree-l2 > details' ).forEach( function ( d ) { d.remove(); } );
	document.querySelectorAll( '.bd-sidenav li.toctree-l1 > a' ).forEach( function ( a ) {
		if ( a.pathname.endsWith( '/gallery/index.html' ) )
			a.parentElement.querySelectorAll( ':scope > details' ).forEach( function ( d ) { d.remove(); } );
	} );
	//  clicking a menu entry on its own page toggles its sub-menu instead of
	//  reloading the page (the first click navigates there and expands it)
	document.querySelectorAll( '.bd-sidenav li > a' ).forEach( function ( a ) {
		var details = a.parentElement.querySelector( ':scope > details' );
		if ( !details )
			return;
		a.addEventListener( 'click', function ( e ) {
			if ( a.getAttribute( 'href' ) === '#' || a.pathname === window.location.pathname ) {
				e.preventDefault();
				details.open = !details.open;
			}
		} );
	} );
	//  a divider line below these entries closes each API and Theory group;  a link's
	//  pathname is used rather than its href because the current page's
	//  entry links to "#"
	var DIVIDER_AFTER = [ '/api/settings', '/api/spm1d_stats_c', '/api/misc',
	                      '/theory/smoothing', '/theory/effectsize', '/theory/posthoc', '/theory/multifactor_rm', '/theory/references' ];
	//  a section label above these entries
	var LABEL_BEFORE = { '/api/all_functions': 'Reference', '/api/univariate': 'Hypothesis tests', '/api/prob': 'Utilities',
	                     '/theory/registration': 'Processing', '/theory/glm': 'Statistics', '/theory/inference': 'Inference', '/theory/normality': 'Diagnostics', '/theory/data2d': 'Other' };
	document.querySelectorAll( '.bd-sidenav li.toctree-l2 > a' ).forEach( function ( a ) {
		var path = a.pathname.replace( /\.html$/, '' );
		if ( DIVIDER_AFTER.some( function ( p ) { return path.endsWith( p ); } ) )
			a.parentElement.classList.add( 'spm1d-divider-after' );
		Object.keys( LABEL_BEFORE ).forEach( function ( p ) {
			if ( !path.endsWith( p ) )
				return;
			var li = document.createElement( 'li' );
			li.className = 'toctree-l2 spm1d-section';
			var label = document.createElement( 'span' );
			label.className   = 'spm1d-section-label';
			label.textContent = LABEL_BEFORE[ p ];
			li.appendChild( label );
			a.parentElement.before( li );
		} );
	} );
} );
