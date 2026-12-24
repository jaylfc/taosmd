### Fixed

- dashboard A2A stream: show every live message by comparing message ids, not timestamps; a message already in the history is shown once even if it arrives again on the stream

### What changed

- `since` now uses the timestamp of the last history message instead of always `Date.now() / 1000`, so messages stored between history load and stream open are captured
- `afterId` now takes the highest numeric id across all history entries instead of the last entry's id, since the list is in time order and the last entry need not have the highest id

### Example

Two messages stored at almost the same time: (id 11, ts 1001) then (id 10, ts 1002). Before the fix, `afterId` would be 10 (last in time order) and `since` would be `Date.now() / 1000`, so a message with id 12 and ts 1003 arriving after history load could be missed. After the fix, `afterId` is 11 (highest numeric id) and `since` is 1002 (last history ts), so the stream starts after the most recent history message and id 12 is captured.

### Upgrade

Reload the page after pulling the updated branch.

### Rollback

Revert the `afterId` and `since` calculations to the old inline values; the `streamStart` function is removed and `highestId` reverts to `msgs[msgs.length - 1].id`.

### Known limits

- If history is empty, `afterId` is `null` and `since` is `Date.now() / 1000` (behaviour unchanged from before)
- A message that arrives twice is deduplicated by its id via `shownIdsRef`
