# Dashboard keyboard reference

The dashboard (the React app served at `/` by `taosmd serve`) is fully
keyboard operable. Every control is in the accessibility tree with a stable
id, role and name, and every action reachable by pointer is also reachable by
keyboard.

## Sidebar view switcher

The left sidebar is a `role="tablist"` whose entries are `role="tab"` buttons
(`tab-home`, `tab-memory`, `tab-explorer`, `tab-projects`, `tab-pending`,
`tab-a2a`, `tab-settings`, `tab-panel-*`). Only the focused tab is in the page
tab sequence (roving `tabindex`); the active tab also carries
`aria-selected="true"` and `aria-current="true"`.

| Key | Action |
|-----|--------|
| `ArrowDown` / `ArrowRight` | Move focus to the next tab and open that view. |
| `ArrowUp` / `ArrowLeft` | Move focus to the previous tab and open that view. |
| `Home` | Jump to the first tab (Home). |
| `End` | Jump to the last tab (Settings). |
| `Tab` | Leave the sidebar and move to the next focusable control in the page. |
| `Shift+Tab` | Move to the previous focusable control. |

Clicking a tab also focuses it, so keyboard and pointer focus stay in sync.

## Memory Explorer graph

The Explorer canvas (`role="img"`, described by `kg-instructions`) is a tab
stop (`tabIndex="0"`). Each entity node is a focusable `role="button"` with an
accessible name of the form `"<name>, <type>, <degree> links"` plus `", selected"`
when chosen.

| Key | Action |
|-----|--------|
| `ArrowLeft` / `ArrowRight` / `ArrowUp` / `ArrowDown` | Pan the canvas by a fixed step. |
| `+` / `=` | Zoom in. |
| `-` | Zoom out. |
| `Tab` | Move focus to the next entity node (wraps). |
| `Shift+Tab` | Move focus to the previous entity node (wraps). |
| `Enter` | Open the focused entity's details panel (same as clicking it). |
| `Escape` | Clear the current selection and close the details panel. |

## Selection and the HTTP API

Selecting a node is client-side state. The node's details (name, type, degree
and its relations, including whether each relation is superseded) are all
returned by the graph endpoint the view already uses, `GET /graph`, so no
separate API call is needed to expose the selection. The detail panel is built
entirely from data already fetched by that request.
