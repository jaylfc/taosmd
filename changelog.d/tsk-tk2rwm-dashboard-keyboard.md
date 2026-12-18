### Fixed

- Dashboard sidebar: the arrow-key tab handler was passed to the nav item but never forwarded to the tab button, so Up/Down did not move between views. Attach it with roving tabindex (`role="tablist"`/`role="tab"`), `aria-selected`/`aria-current`, plus Home/End so the sidebar is fully keyboard navigable.

### Added

- Dashboard Memory Explorer: keyboard path for the graph canvas -- arrow keys pan, plus/minus zoom, Tab and Shift+Tab move focus between entity nodes (each with an accessible name), Enter opens a node's details, Escape clears the selection, and the canvas carries `aria-describedby` instructions. Selection is exposed through the existing `GET /graph` path the view already uses (documented in docs/dashboard.md).
