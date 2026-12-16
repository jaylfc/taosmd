### Fixed

- `taosmd migrate --import-legacy SRC --data-dir DEST --apply`: free space is
  checked against the nearest existing ancestor of DEST before DEST is
  created, so a refusal for lack of space leaves no empty DEST behind.
- Refusal for a non-directory DEST (regular file, FIFO, socket, or dangling
  symlink) now says only "not a directory" instead of "regular file".
