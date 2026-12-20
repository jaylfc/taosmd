# Dashboard keyboard use

The dashboard is the page `taosmd serve` shows in a browser.

## Sidebar

The list of views is one Tab stop.

| Key | Action |
|---|---|
| Down or Right, Up or Left | Open the next or previous view. The list wraps. |
| Home, End | Open the first or last view. |
| Tab | Leave the list. |

## Memory Explorer

**Entity list.** The `Entity` list above the graph holds every entity the graph shows, in name order. Choosing one opens its details, the same as clicking it.

**Graph.** The graph is one Tab stop. With it focused:

| Key | Action |
|---|---|
| Arrow keys | Move the view. |
| `+` (or `=`), `-` | Zoom in or out. |
| `0` | Reset position and zoom. |
| Escape | Clear the selected entity. |
| Tab | Leave the graph. |

## For scripts and agents

The controls have stable ids: `tab-home`, `tab-memory`, `tab-explorer` and so on for the views, `entity-picker` for the list and `knowledge-graph` for the graph. Which entity is selected lives only in the page. The entities and relations come from `GET /graph`, so an agent can read the same data without the page.
