### Changed

- `taosmd migrate --probe` names `taosmd migrate --convert-vectors` in the note for a legacy JSON vector store (`legacy marker without dense_format (JSON vectors); supported as is, not an error. To shrink the store about 4x, run: taosmd migrate --convert-vectors (makes a verified backup first; older releases cannot read the store afterwards).`).
