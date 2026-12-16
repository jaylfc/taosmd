### Fixed

- one unreadable archive file no longer aborts the whole legacy id map pass. The other rows are mapped, the unreadable ones are retried on the next open, and the map watermark can no longer move past an unmapped legacy row (a store left in that state repairs itself on open). rebuild() now refuses with a clear error, before changing anything, while legacy rows point at unreadable files.
