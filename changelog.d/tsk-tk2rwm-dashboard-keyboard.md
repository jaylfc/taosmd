### Fixed

- Dashboard sidebar: the Up and Down keys now move between views, and Home and End go to the first and last. The key handler existed but was never connected, so the keys did nothing. The list is now a single Tab stop instead of one per view.

### Added

- Memory Explorer works without a mouse. A new `Entity` list above the graph opens any entity shown, and with the graph focused the arrow keys move the view, `+` and `-` zoom, `0` resets and Escape clears the selection. Tab always leaves the graph.

  WHY: moving, zooming and opening an entity were possible only with a pointer, so keyboard and screen reader users could not use the graph.

- The dashboard has component tests (`npm test` in `dashboard/`), and CI runs them with a type check and build.

### How to use

Open the dashboard, go to Memory Explorer and press Tab to reach the `Entity` list, then the graph. All keys are listed in `docs/dashboard.md`. Nothing to configure, and the HTTP API is unchanged (`GET /graph` returns the same entities).

### Upgrade notes

Reload the page after upgrading. No data changes.

### Known limitations

The graph shows only the most connected entities when there are many, and the `Entity` list holds the same ones. Choosing an entity highlights it but does not move the view to it. When focus is in the graph, a screen reader passes the arrow keys to the graph instead of using them for reading.
