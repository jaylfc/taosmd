### Fixed

- GPU lease: `VectorMemory` no longer falls back to a hard-coded `http://localhost:8000/lease` when `gpu.require_lease` is on and no lease URL is configured.

  With `gpu.require_lease` on (the `gpu` section of `config.json`, or `TAOSMD_GPU_REQUIRE_LEASE`), `VectorMemory` builds a lease client so that GPU embedding only runs while a lease is held. When no lease URL was set, that client quietly pointed at port 8000 on localhost, which on most hosts is either nothing or an unrelated service, so the lease check failed in confusing ways or talked to the wrong process.

  The lease URL is now read from `TAOSMD_GPU_LEASE_URL`, then `gpu.lease_url` in `config.json` (`taosmd.config.set_gpu_lease_url(url)` writes it). If neither is set, constructing `VectorMemory` raises `ValueError` with the message `gpu.require_lease is on but gpu.lease_url is not configured`. A lease client passed in explicitly (`VectorMemory(..., lease_client=...)`) still takes precedence and needs no URL. With `require_lease` off nothing changes.

  Breaking change: an install that had `require_lease` on, no URL set, and really did run its lease service at `http://localhost:8000/lease` now fails at start-up instead of working by accident. Set the URL explicitly to keep the old behaviour, for example `TAOSMD_GPU_LEASE_URL=http://localhost:8000/lease`, or turn `gpu.require_lease` off if no lease is wanted.
