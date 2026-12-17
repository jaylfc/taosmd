"""Tests for embed_device setting in VectorMemory and CrossEncoderReranker."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import numpy as np


def _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture: dict):
    """Install a fake sentence_transformers module that captures the device argument."""
    fake_torch = MagicMock()
    fake_torch.__version__ = "2.0.0"
    fake_torch.cuda.is_available.return_value = True
    fake_torch.no_grad = lambda: MagicMock(
        __enter__=lambda s: None, __exit__=lambda s, *a: None
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeSentenceTransformer:
        def __init__(self, model_id, revision=None, device=None):
            self.init_kwargs = {
                "model_id": model_id,
                "revision": revision,
                "device": device,
            }
            device_capture["device"] = device
            self.encode_calls = []

        def eval(self):
            return self

        def encode(self, inputs, normalize_embeddings=True):
            self.encode_calls.append(inputs)
            n = len(inputs)
            return np.array([[3.0, 4.0]] * n, dtype=np.float32)

    fake_st = MagicMock()
    fake_st.__version__ = "0.1.0"
    fake_st.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    fake_hf = MagicMock()
    fake_hf.snapshot_download = lambda model_id, **kwargs: str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    return fake_st


class TestVectorMemoryEmbedDevice:
    """Tests for embed_device parameter in VectorMemory."""

    def test_embed_device_auto_default(self, tmp_path, monkeypatch):
        """Default embed_device is 'auto' and passes no device kwarg to ST."""
        from taosmd.vector_memory import VectorMemory

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
        )
        import asyncio
        asyncio.run(vmem.init())

        assert device_capture["device"] is None

    def test_embed_device_cpu_explicit(self, tmp_path, monkeypatch):
        """Explicit embed_device='cpu' should be passed to SentenceTransformer."""
        from taosmd.vector_memory import VectorMemory

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
            embed_device="cpu",
        )
        import asyncio
        asyncio.run(vmem.init())

        assert device_capture["device"] == "cpu"

    def test_embed_device_cuda_explicit(self, tmp_path, monkeypatch):
        """Explicit embed_device='cuda:0' should be passed to SentenceTransformer."""
        from taosmd.vector_memory import VectorMemory

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
            embed_device="cuda:0",
        )
        import asyncio
        asyncio.run(vmem.init())

        assert device_capture["device"] == "cuda:0"

    def test_embed_device_from_config(self, tmp_path, monkeypatch):
        """embed_device should be read from config when not explicitly provided."""
        from taosmd.vector_memory import VectorMemory
        from taosmd import config as cfg

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cuda:1", data_dir=str(data_dir))

        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
            data_dir=str(data_dir),  # pass data_dir so config is read from there
            # embed_device not explicitly provided
        )
        import asyncio
        asyncio.run(vmem.init())

        assert device_capture["device"] == "cuda:1"

    def test_explicit_embed_device_overrides_config(self, tmp_path, monkeypatch):
        """Explicit embed_device should override config."""
        from taosmd.vector_memory import VectorMemory
        from taosmd import config as cfg

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cuda:1", data_dir=str(data_dir))

        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
            data_dir=str(data_dir),
            embed_device="cpu",  # explicit override
        )
        import asyncio
        asyncio.run(vmem.init())

        assert device_capture["device"] == "cpu"


class TestCrossEncoderRerankerEmbedDevice:
    """Tests for embed_device mapping to ONNX Runtime provider in CrossEncoderReranker."""

    def test_embed_device_auto_defaults_to_cpu_provider(self, tmp_path):
        """embed_device='auto' should default to CPUExecutionProvider (today's behaviour)."""
        from taosmd.cross_encoder import CrossEncoderReranker

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()

        reranker = CrossEncoderReranker(data_dir=str(data_dir))
        assert reranker._provider == "CPUExecutionProvider"

    def test_embed_device_cpu_maps_to_cpu_provider(self, tmp_path):
        """embed_device='cpu' should map to CPUExecutionProvider."""
        from taosmd.cross_encoder import CrossEncoderReranker
        from taosmd import config as cfg

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cpu", data_dir=str(data_dir))

        reranker = CrossEncoderReranker(data_dir=str(data_dir))
        assert reranker._provider == "CPUExecutionProvider"

    def test_embed_device_cuda_maps_to_cuda_provider(self, tmp_path):
        """embed_device='cuda:0' should map to CUDAExecutionProvider."""
        from taosmd.cross_encoder import CrossEncoderReranker
        from taosmd import config as cfg

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cuda:0", data_dir=str(data_dir))

        reranker = CrossEncoderReranker(data_dir=str(data_dir))
        assert reranker._provider == "CUDAExecutionProvider"

    def test_explicit_provider_overrides_embed_device(self, tmp_path):
        """Explicit provider should override embed_device config."""
        from taosmd.cross_encoder import CrossEncoderReranker
        from taosmd import config as cfg

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cuda:0", data_dir=str(data_dir))

        reranker = CrossEncoderReranker(provider="CPUExecutionProvider", data_dir=str(data_dir))
        assert reranker._provider == "CPUExecutionProvider"

    def test_config_provider_role_overrides_embed_device(self, tmp_path):
        """cross_encoder_provider config role should override embed_device."""
        from taosmd.cross_encoder import CrossEncoderReranker
        from taosmd import config as cfg

        data_dir = tmp_path / "taosmd"
        data_dir.mkdir()
        cfg.set_embed_device("cuda:0", data_dir=str(data_dir))
        cfg.set_model_role("cross_encoder_provider", "CPUExecutionProvider", data_dir=str(data_dir))

        reranker = CrossEncoderReranker(data_dir=str(data_dir))
        assert reranker._provider == "CPUExecutionProvider"


class TestEmbedDeviceUnderLease:
    """auto under require_lease must never reach SentenceTransformer as device='auto'.

    'auto' is not a torch device string; the real library rejects it. With a
    lease held, auto means 'let the library pick', so no device kwarg is passed.
    """

    class _Lease:
        def __init__(self, held):
            self.held = held

        def check(self):
            return self.held

    def _run(self, tmp_path, monkeypatch, held, embed_device="auto"):
        from taosmd.vector_memory import VectorMemory

        device_capture = {}
        _install_sentence_transformers_fake(monkeypatch, tmp_path, device_capture)
        vmem = VectorMemory(
            db_path=tmp_path / "vm.db",
            embed_mode="local",
            local_model="test-model",
            embed_device=embed_device,
            gpu_require_lease=True,
            lease_client=self._Lease(held),
        )
        import asyncio
        asyncio.run(vmem.init())
        return device_capture["device"]

    def test_auto_with_lease_held_passes_no_device(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, held=True) is None

    def test_auto_without_lease_falls_back_to_cpu(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, held=False) == "cpu"

    def test_cuda_with_lease_held_reaches_st_as_cuda(self, tmp_path, monkeypatch):
        """Explicit cuda:0 with the lease held reaches SentenceTransformer as cuda:0."""
        assert self._run(tmp_path, monkeypatch, held=True, embed_device="cuda:0") == "cuda:0"

    def test_cuda_without_lease_becomes_cpu(self, tmp_path, monkeypatch):
        """Explicit cuda:0 without the lease falls back to cpu."""
        assert self._run(tmp_path, monkeypatch, held=False, embed_device="cuda:0") == "cpu"
