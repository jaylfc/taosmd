### Fixed

- GPU lease gate (`taosmd/gpu_lease.py`, `resolve_device`): when a lease is required (`gpu.require_lease` true in config, set with `taosmd.config.set_gpu_require_lease(True)`, or the `TAOSMD_GPU_REQUIRE_LEASE` environment variable, which wins over config), a lease client that has no `check()` method is now treated as "no lease held" for an explicit GPU device such as `cuda:0`, so the model loads on CPU. Before this, that case raised `AttributeError` while loading the embedder, even though the `auto` device already fell back to CPU for the same client. Both paths now behave the same way: no proof of a lease means no GPU.

  Why: the gate exists so a shared GPU is only used while a lease is held. A gate that crashes on an unexpected client is neither safe nor predictable; failing closed to CPU keeps the process working and keeps it off the GPU.

  How to see it: with `require_lease` on and no working lease client, the embedder reports device `cpu`. Nothing changes when `require_lease` is off, or when the client's `check()` returns true.

  Upgrade and rollback: no configuration change is needed. Rolling back restores the `AttributeError` for clients without `check()`.

- Tests only: positive lease tests (a held lease keeps the requested GPU device), deterministic lease fixtures that never reach the network, and an assertion that the lease job id is logged.
