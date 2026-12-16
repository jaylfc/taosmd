### Fixed

- GPU lease: when ``gpu.require_lease`` is on and no ``gpu.lease_url`` is configured, ``VectorMemory`` no longer falls back to a hard-coded ``http://localhost:8000/lease``. It now raises a ``ValueError`` naming the ``gpu.lease_url`` setting to configure. An explicitly injected lease client still takes precedence with no URL set, so ``require_lease`` alone no longer forces a localhost fallback.
