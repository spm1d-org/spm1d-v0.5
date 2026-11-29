/*  Single-push light/dark toggle.
 *
 *  The stock color-mode control is a dropdown with three entries (system,
 *  light, dark).  This turns the button into a plain toggle: one push swaps
 *  light and dark, and the menu never opens.
 *
 *  The menu is kept in the DOM but hidden, because its buttons carry the
 *  theme's own click handlers -- the toggle dispatches a click on the one it
 *  wants rather than reimplementing the mode change.
 */

(function () {
	'use strict';

	function install() {
		var box = document.querySelector('.theme-switch-container');
		if (!box)  return;
		var button = box.querySelector('.theme-switch-button');
		var menu   = box.querySelector('.dropdown-menu');
		if (!button || !menu)  return;
		if (button.dataset.singlePush === 'yes')  return;
		button.dataset.singlePush = 'yes';

		//  stop the dropdown from opening;  Bootstrap dispatches on the
		//  attribute, so removing it is enough
		button.removeAttribute('data-bs-toggle');
		button.classList.remove('dropdown-toggle');
		box.classList.remove('dropdown');

		button.addEventListener('click', function (ev) {
			ev.preventDefault();
			ev.stopPropagation();
			var dark   = document.documentElement.dataset.theme === 'dark';
			var wanted = dark ? 'light' : 'dark';
			var target = menu.querySelector('.theme-change-button[data-mode="' + wanted + '"]');
			if (target)  target.click();
		});
	}

	if (document.readyState === 'loading') {
		document.addEventListener('DOMContentLoaded', install);
	} else {
		install();
	}
})();
