### Fixed

- `merge_vectors` no longer re-hides a vector row that was restored locally: when merging a row that exists locally, a peer's hidden state only hides the local row if the local row has no later `restored` audit entry (the latest local hide/restore timestamp wins over an older peer state). Text and embedding are never changed in this path.
- Every hide a merge applies is now written to `supersede_audit` with reason `sync` and the peer id (when available), and the merge result reports how many rows it hid via the new `hid` result key.
