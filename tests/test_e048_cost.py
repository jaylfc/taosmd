"""Tests for benchmarks/e048/cost.py (fakes: no network, no GPU, no torch)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.e048.cost import (
    cosine_ranking,
    dequantize_int8_per_vector,
    measure_cost,
    quantize_int8_per_vector,
)


class CostEmbedder:
    """Deterministic embedder: one-hot per item index, caption i -> item i."""

    def __init__(self, dim=4):
        self.dim = dim
        self.name = "cost-test-embedder"
        self.modality = "image"

    def embed_items(self, paths):
        vecs = []
        for i, _path in enumerate(paths):
            v = [0.0] * self.dim
            v[i % self.dim] = 1.0
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)

    def embed_queries(self, texts):
        vecs = []
        for text in texts:
            idx = int(text.split()[-1])
            v = [0.0] * self.dim
            v[idx % self.dim] = 1.0
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


def cost_factory(**kwargs):
    return CostEmbedder(**kwargs)


def _write_manifest(tmp_path, n=6):
    manifest = tmp_path / "manifest.jsonl"
    items = []
    for i in range(n):
        dummy = tmp_path / f"item{i}.txt"
        dummy.write_text(f"content {i}")
        items.append({"id": f"item{i}", "path": str(dummy), "captions": [f"cap {i}"]})
    manifest.write_text("\n".join(json.dumps(it) for it in items) + "\n")
    return manifest


import json  # noqa: E402


def test_int8_round_trip_preserves_cosine_ranking():
    """Int8 symmetric per-vector round trip keeps the known cosine order."""
    item_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.6, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    quantized, scales = quantize_int8_per_vector(item_vecs)
    deq = dequantize_int8_per_vector(quantized, scales)

    order = cosine_ranking(query, deq)
    assert list(order) == [0, 1, 2]

    # Dequantized vectors keep the known cosines: 1.0 > 0.8 > 0.6.
    scores = deq @ query
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.8, abs=1e-2)
    assert scores[2] == pytest.approx(0.6, abs=1e-2)


def test_measure_cost_end_to_end(tmp_path):
    manifest = _write_manifest(tmp_path, n=6)

    result = measure_cost(CostEmbedder(), cost_factory, {"dim": 4}, manifest)

    # No torch in this environment -> no CUDA -> peak VRAM is null, never a fake number.
    assert result["peak_vram_bytes"] is None
    assert result["cold_load_seconds"] >= 0.0
    assert result["images_per_second_batch32"] > 0.0
    assert result["dim"] == 4
    # bytes per vector: fp32 = 4*4 = 16, fp16 = 4*2 = 8, int8 = 4 + 4 (scale).
    assert result["bytes_per_vector"] == {"fp32": 16, "fp16": 8, "int8": 8}
    # One-hot captions match their own items exactly; quantisation is exact too.
    assert result["recall_at_5_fp16"] == 1.0
    assert result["recall_at_5_int8"] == 1.0


def test_measure_cost_peak_vram_when_cuda_faked(monkeypatch, tmp_path):
    import types

    manifest = _write_manifest(tmp_path, n=2)

    fake_torch = types.ModuleType("torch")

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def max_memory_allocated():
            return 1234567

    fake_torch.cuda = FakeCuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    result = measure_cost(CostEmbedder(), cost_factory, {"dim": 4}, manifest)
    assert result["peak_vram_bytes"] == 1234567
