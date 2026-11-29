/*  The theme highlights the entry of the in-page table of contents (right-hand
 *  sidebar) whose section is near the top of the window.  Short sections at
 *  the end of a page never scroll that far, so their entries were never
 *  highlighted.  When the page is scrolled to the bottom, highlight the last
 *  entry instead.  */
document.addEventListener( 'DOMContentLoaded', function () {
	var nav = document.querySelector( '#pst-page-toc-nav' );
	if ( !nav )
		return;
	var links   = Array.from( nav.querySelectorAll( 'a.nav-link' ) );
	var entries = Array.from( nav.querySelectorAll( '.toc-entry' ) );
	if ( links.length === 0 )
		return;
	var last = links[ links.length - 1 ];
	function activate( link ) {
		links.forEach( function ( a ) {
			var on = ( a === link );
			a.classList.toggle( 'active', on );
			if ( on )
				a.setAttribute( 'aria-current', 'true' );
			else
				a.removeAttribute( 'aria-current' );
		} );
		entries.forEach( function ( li ) {
			li.classList.toggle( 'active', li.contains( link ) );
		} );
	}
	function update() {
		var bottom = window.innerHeight + window.scrollY;
		if ( bottom >= document.documentElement.scrollHeight - 2 )
			activate( last );
	}
	window.addEventListener( 'scroll', update, { passive : true } );
} );
