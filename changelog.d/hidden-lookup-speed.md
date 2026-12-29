### Changed

- A search stays as fast as before when many memories are hidden or many entries have older versions. What a search must leave out is now kept in memory. After a write only the new rows are read.
  - **Measured on an Orange Pi 5 Plus** with 20,000 stored entry versions, 15,000 of them outdated: a search takes 0.23 s, the same as before hidden memories were left out. Without this change it took 0.60 s. Sending one changed entry takes 0.10 s.
  - **Also right with several processes:** a memory that another process hides, restores, adds, deletes or merges is noticed at the next search.
  - **How to use it:** nothing to set, no stored data changes. An older version opens the same store.
  - **Limits:** the first search after a start reads all rows once. A `sync` merge done by an older version of taOSmd while the server runs, which changes only the `forget_after` of a memory, is noticed after a restart.
