"""Tests for taosmd.vector_memory: GPU lease URL resolution and require_lease gate."""

from __future__ import annotations

import sys

import pytest

from taosmd.gpu_lease import GpuLeaseClient
from taosmd.vector_memory import VectorMemory


def _make_vmem(
    tmp_path, monkeypatch, *, gpu_require_lease, lease_client=None, lease_url=None
):
    """VectorMemory built with gpu_require_lease set explicitly (config bypassed)."""
    monkeypatch.setitem(sys.modules, "bm25s", None)

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    if lease_url is not None:
        from taosmd import config as cfg

        cfg.set_gpu_lease_url(lease_url, data_dir=str(data_dir))

    return VectorMemory(
        db_path=str(tmp_path / "vec.db"),
        embed_mode="local",
        local_model="all-MiniLM-L6-v2",
        data_dir=str(data_dir),
        gpu_require_lease=gpu_require_lease,
        lease_client=lease_client,
    )


class TestVectorMemoryLeaseUrl:
    """Tests that require_lease without a configured URL raises instead of falling back to localhost."""

    def test_require_lease_on_no_url_no_client_raises(self, tmp_path, monkeypatch):
        """require_lease=True, no URL, no injected client -> ValueError naming
        gpu.lease_url and the config dir that was read."""
        monkeypatch.delenv("TAOSMD_GPU_LEASE_URL", raising=False)
        data_dir = tmp_path / "taosmd"
        with pytest.raises(ValueError) as exc:
            _make_vmem(tmp_path, monkeypatch, gpu_require_lease=True)
        msg = str(exc.value)
        assert "gpu.lease_url" in msg
        assert str(data_dir) in msg, f"expected the config dir {data_dir} in: {msg}"

    def test_require_lease_on_no_url_injected_client_used(self, tmp_path, monkeypatch):
        """require_lease=True, no URL, injected client -> no error, that client is used."""
        monkeypatch.delenv("TAOSMD_GPU_LEASE_URL", raising=False)
        fake = object()
        vmem = _make_vmem(
            tmp_path, monkeypatch, gpu_require_lease=True, lease_client=fake
        )
        assert vmem._lease_client is fake

    def test_require_lease_on_url_configured_builds_client(self, tmp_path, monkeypatch):
        """require_lease=True, URL configured -> GpuLeaseClient with that URL."""
        monkeypatch.delenv("TAOSMD_GPU_LEASE_URL", raising=False)
        vmem = _make_vmem(
            tmp_path,
            monkeypatch,
            gpu_require_lease=True,
            lease_url="http://taos:8000/lease",
        )
        assert isinstance(vmem._lease_client, GpuLeaseClient)
        assert vmem._lease_client.lease_url == "http://taos:8000/lease"

    def test_require_lease_off_no_client_built(self, tmp_path, monkeypatch):
        """require_lease=False -> no GpuLeaseClient is auto-built."""
        monkeypatch.delenv("TAOSMD_GPU_LEASE_URL", raising=False)
        vmem = _make_vmem(tmp_path, monkeypatch, gpu_require_lease=False)
        assert vmem._lease_client is None
