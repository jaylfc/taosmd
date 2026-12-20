"""Small taOS GPU lease client.

A lease gate for local GPU models. Against a configured lease URL it offers:

* ``check()``  - is a lease currently held?
* ``claim()``  - acquire a lease for this run.
* ``renew()``  - keep a held lease alive.
* ``release()`` - give the lease back.

All methods are synchronous and fail closed (return False) on any network or
parse error, so a down or missing lease service never silently permits GPU use.
The class is intentionally a tiny plain object so tests can inject a fake
(``check`` returning True/False) without touching the network.

No taOS detection: nothing in taosmd core imports or uses this module unless a
config setting (``gpu.require_lease``) opts in. Standalone behaviour is
unchanged.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import urllib.parse

logger = __import__("logging").getLogger(__name__)


class GpuLeaseClient:
    """Client for the taOS GPU lease service.

    Args:
        lease_url: Base URL of the lease service, e.g. ``"http://taos:8000/lease"``.
    """

    def __init__(self, lease_url: str):
        self.lease_url = lease_url.rstrip("/")

    def _post(self, path: str, timeout: float = 10.0) -> bool:
        url = f"{self.lease_url}{path}"
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                if resp.status != 200:
                    return False
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                except (ValueError, UnicodeDecodeError):
                    return False
                if not isinstance(payload, dict):
                    return False
                return payload.get("ok") is True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def check(self) -> bool:
        """True if a lease is currently held."""
        return self._post("/check")

    def claim(self) -> bool:
        """Acquire a lease. True on success."""
        return self._post("/claim")

    def renew(self) -> bool:
        """Renew a held lease. True on success."""
        return self._post("/renew")

    def release(self) -> bool:
        """Release a held lease. True on success."""
        return self._post("/release")


def resolve_device(preferred_device, require_lease: bool, lease_client) -> str:
    """Resolve the device to load a local model on.

    When ``require_lease`` is True and a GPU device is requested, GPU is only
    used when a lease is held (``lease_client.check()`` is True); otherwise the
    load falls back to CPU. When ``require_lease`` is False, or no GPU device
    is requested, ``preferred_device`` is returned unchanged.

    Pure (no network): the caller is responsible for injecting a lease client
    (a fake in tests, a real :class:`GpuLeaseClient` in production). A ``None``
    lease client under ``require_lease`` counts as "no lease held".
    """
    if not require_lease:
        return preferred_device

    is_gpu = (
        preferred_device is not None
        and preferred_device != "cpu"
        and not str(preferred_device).startswith("cpu")
    )

    if preferred_device == "auto":
        if lease_client is not None and hasattr(lease_client, "check") and lease_client.check():
            return "auto"
        return "cpu"

    if is_gpu and lease_client is not None and hasattr(lease_client, "check") and lease_client.check():
        return preferred_device
    if is_gpu:
        return "cpu"
    return preferred_device


__all__ = ["GpuLeaseClient", "resolve_device"]
