### Added

- Archive: secrets in raw archive lines are now sealed (encrypted) instead of being stripped for good.

  WHY: the archive is the word-for-word record, but a password or token in a message was replaced by `[REDACTED:<kind>]` before it was written, so the original text was lost, including ordinary words that only looked like a secret.

  WHAT: each record with a secret gets its own key. The secret is encrypted into the same line with AES-256-GCM, and that key is locked with a hybrid X25519 + ML-KEM-768 key kept in `keys/`, beside `archive-index.db`. The line number, time, event type, agent, app, project and the visible text are all protected: if one is changed, the secret does not open.

  WHAT YOU SEE: nothing different. Search, the dashboard, the API and exports still show the redacted text.

- If the hybrid lock cannot run on a machine, the record's key is locked with a local AES-256 key and moved to the hybrid lock by itself later. If that fails too, the secret is redacted as before and the line is marked `"sealing": "unavailable"`. A message is never refused because of sealing.

- `/health` has a new field `sealing`: `ready`, `spooled` (the hybrid lock does not work, or some keys still wait to be moved to it), `unavailable` or `unknown` (no store open yet). `sealing_redacted` is true when a secret was blanked for good since the server started.

- `GET /stats` has a new block `sealing`: the state, how many records had a secret blanked for good (`redacted_total`), when that last happened (`last_redacted_at`), and how many keys still wait for the hybrid lock (`waiting_for_rewrap`). `unsynced_key_dirs` is above 0 while the disk has not confirmed a new key folder. The total is kept across restarts. If you set a server token, this route needs it; without one it is open, like every other route.

- A store remembers which install key it sealed with. If `keys/` is missing or holds another key, new secrets are locked with a local key until the right folder is back, and no new install key is made. When the old one is gone for good, `await archive.accept_install_key()` in Python goes on with a new key; old key files and logs in its way are renamed to `*.given-up`, not deleted.

- `taosmd migrate --import-legacy` says when the source has a `keys/` folder, which it does not copy.

### Changed

- Secrets are now found in every text field of a record, not only `content`, `text`, `msg`, `query`, `body` and the summary.
- Breaking: `archive.record()` raises `TypeError` before any write when `data` is not a dict.
- `cryptography` 50.0.0 or newer is required (it was 42). Version 47 has the ML-KEM classes but cannot run them.

### How to use

Nothing to switch on. To read a sealed record, pass the raw archive line, as a dict, to `await archive.reveal(line)` in Python. There is no HTTP, MCP or bus route for it, on purpose. `archive.sealing_status()` gives the state, the reason, how to fix it, and how many records were sealed, spooled and redacted since the store was opened.

### Upgrade notes

- Backups: a copy you want to restore from must include the new `keys/` folder, and must then be protected like the keys themselves. A copy to share or keep off-site should leave `keys/` out; it shows the redacted text only and cannot open the sealed secrets. When you restore, put `keys/` back beside `archive-index.db` before you start taosmd.
- Make a backup with taosmd stopped, or from a file system snapshot, so that `keys/` and `archive/` are from the same moment. An older `keys/` cannot open the secrets of newer records.
- Treat `keys/` like a private key. Anyone with a copy of both the archive and `keys/` can read the sealed secrets.
- Lines written before this change stay as they are; what was redacted then cannot be recovered.
- To go back to an older version, install it: it reads the new lines and shows the redacted text. Keep `keys/`.

### Known limitations

- Deleting `archive-index.db` resets `redacted_total` and the remembered install key.
- Only values are covered. A secret used as a field name in `data` stays readable, as before this change.
- There is no ready-made `cryptography` wheel for Intel Macs, 32-bit Windows or 32-bit ARM with musl (Alpine); there it has to be built from source.
- The dashboard does not show the sealing state yet. The reason and the fix are available in Python only.
