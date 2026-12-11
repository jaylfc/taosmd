"""Cost measurements for E-048 benchmarks.

Measures peak VRAM, cold load time, throughput at batch 32, bytes per vector
at fp32/fp16/int8, and Recall@5 recomputed from fp16 and int8 copies of the
same item vectors. All values go into the results file. No GPU is required;
figures are null where the underlying hardware is unavailable.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from benchmarks.e048.retrieval import load_manifest, recall_at_k


def _normalise_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return (arr / norms).astype(np.float32)


def quantize_int8_per_vector(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-vector int8 quantization.

    Returns (quantized int8 array, float32 scale per vector).
    """
    abs_max = np.abs(vecs).max(axis=1, keepdims=True)
    abs_max = np.where(abs_max == 0, 1.0, abs_max)
    scales = (abs_max / 127.0).astype(np.float32)
    quantized = np.clip(np.round(vecs / scales), -127, 127).astype(np.int8)
    return quantized, scales


def dequantize_int8_per_vector(quantized: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (quantized.astype(np.float32) * scales).astype(np.float32)


def cosine_ranking(query: np.ndarray, item_vecs: np.ndarray) -> np.ndarray:
    """Item indices sorted by descending cosine similarity to ``query``."""
    scores = item_vecs @ query
    return np.argsort(-scores, kind="stable")


def _peak_vram_bytes() -> int | None:
    """Peak VRAM allocated on CUDA, or None when CUDA is not in use."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def measure_cost(
    embedder,
    factory,
    factory_kwargs: dict | None,
    manifest_path: str | Path,
) -> dict:
    """Measure cost figures for an embedder run over a manifest.

    Args:
        embedder: MediaEmbedder instance already used for the benchmark run.
        factory: embedder factory used to construct a fresh instance for the
            cold-load measurement.
        factory_kwargs: kwargs passed to ``factory``.
        manifest_path: path to the JSONL manifest the run used.

    Returns:
        dict with peak_vram_bytes, cold_load_seconds,
        images_per_second_batch32, bytes_per_vector, dim,
        recall_at_5_fp16 and recall_at_5_int8.
    """
    factory_kwargs = factory_kwargs or {}
    manifest_path = Path(manifest_path)
    entries = load_manifest(manifest_path)

    item_paths = [entry["path"] for entry in entries]
    captions = []
    query_item_indices = []
    for idx, entry in enumerate(entries):
        if entry.get("distractor", False):
            continue
        for caption in entry["captions"]:
            captions.append(caption)
            query_item_indices.append(idx)
    query_item_index = np.array(query_item_indices, dtype=np.int64)

    # Peak VRAM sampled after the embeddings are in memory.
    peak_vram_bytes = _peak_vram_bytes()

    # Cold load: constructor start to the first embedding returned.
    start = time.perf_counter()
    fresh = factory(**factory_kwargs)
    if item_paths:
        _ = fresh.embed_items(item_paths[:1])
    elif captions:
        _ = fresh.embed_queries(captions[:1])
    cold_load_seconds = time.perf_counter() - start

    # Images per second at batch 32.
    start = time.perf_counter()
    batch = []
    for i, path in enumerate(item_paths):
        batch.append(path)
        if len(batch) >= 32 or i == len(item_paths) - 1:
            embedder.embed_items(batch)
            batch = []
    elapsed = time.perf_counter() - start
    images_per_second = (len(item_paths) / elapsed) if elapsed > 0 else 0.0

    # Embed item and query vectors for the byte and recall figures.
    if item_paths:
        item_vecs = embedder.embed_items(item_paths)
    else:
        item_vecs = np.zeros((0, 0), dtype=np.float32)
    dim = int(item_vecs.shape[1]) if item_vecs.ndim == 2 else 0
    if captions and item_vecs.ndim == 2 and item_vecs.shape[0] > 0:
        query_vecs = embedder.embed_queries(captions)
    else:
        query_vecs = np.zeros((0, dim), dtype=np.float32)

    bytes_per_vector = {
        "fp32": dim * 4,
        "fp16": dim * 2,
        # int8: one byte per element plus one float32 scale per vector.
        "int8": dim + 4,
    }

    # Recall@5 recomputed from fp16 and int8 copies of the same item vectors.
    recall_at_5_fp16 = _recall_at_k_from_copy(
        query_vecs, item_vecs, query_item_index, copy_dtype=np.float16, k=5
    )
    if item_vecs.size:
        quantized, scales = quantize_int8_per_vector(item_vecs)
        item_vecs_int8 = dequantize_int8_per_vector(quantized, scales)
    else:
        item_vecs_int8 = item_vecs
    recall_at_5_int8 = _recall_at_k_from_copy(
        query_vecs, item_vecs_int8, query_item_index, k=5
    )

    return {
        "peak_vram_bytes": peak_vram_bytes,
        "cold_load_seconds": cold_load_seconds,
        "images_per_second_batch32": images_per_second,
        "bytes_per_vector": bytes_per_vector,
        "dim": dim,
        "recall_at_5_fp16": float(recall_at_5_fp16),
        "recall_at_5_int8": float(recall_at_5_int8),
    }


def _recall_at_k_from_copy(
    query_vecs: np.ndarray,
    item_vecs_copy: np.ndarray,
    query_item_index: np.ndarray,
    copy_dtype: np.dtype | None = None,
    k: int = 5,
) -> float:
    if len(query_item_index) == 0:
        return 0.0
    item_arr = np.asarray(item_vecs_copy, dtype=np.float32)
    if copy_dtype is not None:
        item_arr = item_arr.astype(copy_dtype).astype(np.float32)
    item_normed = _normalise_rows(item_arr)
    metrics = recall_at_k(query_vecs, item_normed, query_item_index, ks=(k,))
    return float(metrics[f"R@{k}"])
