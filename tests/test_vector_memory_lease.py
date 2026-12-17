"""Tests for taosmd.vector_memory: GPU lease auto-build."""

from __future__ import annotations

import sys

from tests.test_embed_device import _install_sentence_transformers_fake

from taosmd.gpu_lease import resolve_device

from unittest.mock import patch


from taosmd.vector_memory import VectorMemory


def _make_vmem_with_lease_autobuild(tmp_path, monkeypatch, gpu_require_lease=True):
    """VectorMemory with gpu_require_lease=True and no injected lease_client."""
    monkeypatch.setitem(sys.modules, "bm25s", None)

    device_capture = {}
    _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

    # Monkeypatch config to return a lease URL
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    cfg.set_gpu_lease_url("http://taos:8000/lease", data_dir=str(data_dir))

    vmem = VectorMemory(
        db_path=str(tmp_path / "vec.db"),
        embed_mode="local",
        local_model="all-MiniLM-L6-v2",
        data_dir=str(data_dir),
        gpu_require_lease=gpu_require_lease,
        # lease_client not provided - should be auto-built
    )
    import asyncio
    asyncio.run(vmem.init())
    return vmem


class TestVectorMemoryLeaseAutoBuild:
    """Tests that VectorMemory auto-builds GpuLeaseClient when require_lease is set."""

    def test_auto_build_lease_client(self, tmp_path, monkeypatch):
        """With require_lease=True and no lease_client, GpuLeaseClient is auto-built."""
        vmem = _make_vmem_with_lease_autobuild(tmp_path, monkeypatch)
        assert vmem._lease_client is not None
        from taosmd.gpu_lease import GpuLeaseClient
        assert isinstance(vmem._lease_client, GpuLeaseClient)

    def test_auto_build_lease_client_uses_config_url(self, tmp_path, monkeypatch):
        """Auto-built GpuLeaseClient uses the configured lease URL."""
        vmem = _make_vmem_with_lease_autobuild(tmp_path, monkeypatch)
        assert vmem._lease_client.lease_url == "http://taos:8000/lease"

    def test_no_auto_build_when_require_lease_false(self, tmp_path, monkeypatch):
        """With require_lease=False, no GpuLeaseClient is auto-built."""
        from taosmd import config as cfg

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_gpu_lease_url("http://taos:8000/lease", data_dir=str(data_dir))

        vmem = VectorMemory(
            db_path=str(tmp_path / "vec.db"),
            embed_mode="local",
            local_model="all-MiniLM-L6-v2",
            data_dir=str(data_dir),
            gpu_require_lease=False,
            # lease_client not provided
        )
        import asyncio
        asyncio.run(vmem.init())
        assert vmem._lease_client is None

def test_lease_client_enables_device_resolution(tmp_path, monkeypatch):
    """With auto-built lease client, resolve_device checks the lease."""
    vmem = _make_vmem_with_lease_autobuild(tmp_path, monkeypatch)

    # Mock the lease check to return True
    with patch.object(vmem._lease_client, "check", return_value=True):
        device = resolve_device("auto", vmem._gpu_require_lease, vmem._lease_client)
        assert device == "auto"

    # Mock the lease check to return False
    with patch.object(vmem._lease_client, "check", return_value=False):
        device = resolve_device("auto", vmem._gpu_require_lease, vmem._lease_client)
        assert device == "cpu"