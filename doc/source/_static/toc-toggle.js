/*  The in-page table of contents (right-hand sidebar) can be collapsed:  a
 *  button in its header hides it, a small tab at the right edge brings it
 *  back, and the choice is remembered for the session.  */
document.addEventListener( 'DOMContentLoaded', function () {
	var toc = document.querySelector( '.bd-sidebar-secondary' );
	if ( !toc )
		return;
	var KEY = 'spm1d-toc-collapsed';
	function collapsed() {
		try { return sessionStorage.getItem( KEY ) === '1'; } catch ( e ) { return false; }
	}
	function set( state ) {
		document.body.classList.toggle( 'toc-collapsed', state );
		try { sessionStorage.setItem( KEY, state ? '1' : '0' ); } catch ( e ) {}
	}
	var hide = document.createElement( 'button' );
	hide.className = 'toc-toggle toc-toggle--hide';
	hide.type      = 'button';
	hide.title     = 'Hide the contents';
	hide.setAttribute( 'aria-label', 'Hide the contents' );
	hide.textContent = '×';
	hide.addEventListener( 'click', function () { set( true ); } );
	toc.insertBefore( hide, toc.firstChild );
	var show = document.createElement( 'button' );
	show.className = 'toc-toggle toc-toggle--show';
	show.type      = 'button';
	show.title     = 'Show the contents';
	show.setAttribute( 'aria-label', 'Show the contents' );
	show.textContent = 'Contents';
	show.addEventListener( 'click', function () { set( false ); } );
	document.body.appendChild( show );
	set( collapsed() );
} );
