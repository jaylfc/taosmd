### Changed

- `taosmd migrate --probe` names the conversion command in the legacy JSON vector store reason: run `taosmd migrate --convert-vectors` to shrink the store about 4x (it makes a verified backup first; older releases cannot read the store afterwards).
