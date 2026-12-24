### Fixed

- **`prefer_verified="strict"` no longer shows a turn whose facts are not stored yet.** When the facts (claims) of a turn cannot be written, the turn is kept and noted, and taOSmd adds them later. Until then a strict search showed the turn, because a turn without claims counts as plain text. Now it counts as unverified when its text has a fact, and a strict search leaves it out.

  Example: "Alice uses Python." is stored while `claims.db` is locked. Before, `search("Alice", agent="a", prefer_verified="strict")` returned it. Now it does not, the same as after its claim is written, until `taosmd verify` has checked it.

  A turn without any fact in its text ("yes please do") stays in a strict search, as before. The default mode `prefer_verified` and a search with the gate off show the same as before.

### Upgrade and rollback

- Nothing to switch on and nothing to convert. Going back to the previous release brings the old behaviour back.

### Known limitations

- When the list of waiting turns cannot be read, the search still answers: it shows such turns as before and logs a warning.
- A turn found only in the archive, because its vector could not be written either, is not checked and can still be in a strict search, as before. It is checked again once its vector is restored.
