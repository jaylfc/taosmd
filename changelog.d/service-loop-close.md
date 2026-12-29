### Fixed

- Stopping the server ends the calls that are still open. Before, a call that was open at that moment was left behind: its caller waited for ever, and a lock it held stayed locked for the rest of the process.
  - **Who notices it:** programs that start and stop a taOSmd server inside their own process, and test runs, which could hang. `taosmd serve` as a process of its own ended either way.
  - **How it works now:** open calls and background jobs get up to 3 seconds to end and clean up. Their callers get a `RuntimeError`. A folder index that is running is ended too: the collection then has the status `error` with the text "index again" and can be started again. Before, it stayed `indexing`, and every new start was refused with 409.
  - **Upgrade and rollback:** nothing to set, no stored data changes.
  - **Limits:** a server process that is killed cannot clean up, so a collection it was indexing still stays `indexing`.
