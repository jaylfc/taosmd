### Fixed

- `merge_vectors` no longer re-hides a vector row that was restored locally: when merging a row that exists locally, a peer's hidden state only hides the local row if the local row has no later `restored` audit entry; only a later local `restored` overrides an older peer hide. When both sides have the row hidden, the merge takes `min(local valid_to, peer valid_to)` so both peers converge on the same closure time whichever merges first, and the row is hidden either way. Text and embedding are never changed in this path.
- Every hide a merge applies is now written to `supersede_audit` with reason `sync` and the peer id (when available), and the merge result reports how many rows it hid via the new `hid` result key.
