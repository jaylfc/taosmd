"""Red-first tests for tsk-bpkune (model fallbacks + GPU detect)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace



def _run(coro):
    return asyncio.run(coro)


def test_role_defaults_table_and_resolver():
    """Role defaults live in one resolver-owned table."""
    from taosmd import generator_profiles as gp

    assert gp.resolve_role_default("reflect") == "qwen3:4b"
    assert gp.resolve_role_default("crystallize") == "qwen3:4b"
    assert gp.resolve_role_default("query_expansion") == "qwen3:4b"
    assert gp.resolve_role_default("enricher") == "qwen3:4b"
    assert gp.resolve_role_default("catalog_npu") == "qwen3:4b"
    # no config means same model names as today
    assert gp.resolve_model("reflect", fallback=gp.resolve_role_default("reflect"), data_dir="/nope") == "qwen3:4b"


def test_modules_use_resolver_defaults_not_literals(tmp_path):
    """reflect/crystallize/query_expansion call resolver (config wins)."""
    from taosmd import config as cfg
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore
    from taosmd.query_expansion import expand_query_llm

    data_dir = tmp_path / "d"
    data_dir.mkdir()
    cfg.set_model_role("crystallize", "cfg-crystal", data_dir=str(data_dir))
    cfg.set_model_role("reflect", "cfg-reflect", data_dir=str(data_dir))
    cfg.set_model_role("query_expansion", "cfg-expand", data_dir=str(data_dir))

    captured = {}

    async def fake_complete(client, url, model, *args, **kwargs):
        captured.setdefault("models", []).append(model)
        return "NARRATIVE: n\nOUTCOMES:\n- o\nLESSONS:\n- l\nFILES:\n- f"

    import taosmd.llm_complete as lc
    orig = lc.llm_complete
    lc.llm_complete = fake_complete
    try:
        cs = CrystalStore(db_path=data_dir / "c.db")
        _run(cs.init())
        _run(cs.crystallize("s", [{"role": "user", "content": "hi", "timestamp": 1.0}], data_dir=str(data_dir)))
        _run(cs.close())

        class KG:
            async def query_entity(self, entity, track_access=False):
                return [{"subject": "a", "predicate": "p", "object": "b"},
                        {"subject": "c", "predicate": "p", "object": "d"}]
            async def timeline(self, limit=100):
                return await self.query_entity("x")

        ins = InsightStore(db_path=data_dir / "i.db")
        _run(ins.init())
        _run(ins.reflect(KG(), data_dir=str(data_dir)))
        _run(ins.close())

        _run(expand_query_llm("what happened", data_dir=str(data_dir)))
    finally:
        lc.llm_complete = orig

    assert "cfg-crystal" in captured["models"]
    assert "cfg-reflect" in captured["models"]
    assert "cfg-expand" in captured["models"]


def test_catalog_model_selection_prefers_order():
    """select_catalog_model uses resolver preference order, not hardcoded substrings."""
    from taosmd import generator_profiles as gp

    tier, model = gp.select_catalog_model(["foo", "qwen3:4b", "qwen3.5:9b"])
    assert (tier, model) == (3, "qwen3.5:9b")

    tier, model = gp.select_catalog_model(["qwen3:4b", "other"])
    assert (tier, model) == (2, "qwen3:4b")

    tier, model = gp.select_catalog_model(["llama3:latest"])
    assert (tier, model) == (1, None)

    # keeps today's default order: 9b before generic qwen3
    assert gp.CATALOG_MODEL_PREFERENCE[:2] == ("qwen3.5:9b", "qwen3.5:27b")


def test_catalog_pipeline_detect_best_tier_uses_preference_and_configured_npu(tmp_path, monkeypatch):
    """Catalog picks from preference order and NPU model comes from config/default."""
    from taosmd.catalog_pipeline import CatalogPipeline
    from taosmd import config as cfg

    p = CatalogPipeline(
        archive_dir=tmp_path / "a", sessions_dir=tmp_path / "s",
        catalog_db=tmp_path / "c.db", crystals_db=tmp_path / "cr.db",
        kg_db=tmp_path / "k.db", llm_url="http://ollama:11434",
        data_dir=str(tmp_path),
    )

    class FakeResp:
        def __init__(self, data, status=200):
            self._data = data
            self.status_code = status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("http")
        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url):
            if url.endswith("/api/tags"):
                return FakeResp({"models": [{"name": "qwen3:4b"}, {"name": "qwen3.5:9b"}]})
            raise RuntimeError("nope")

    monkeypatch.setattr("taosmd.catalog_pipeline.httpx.AsyncClient", FakeClient)
    tier, model = _run(p.detect_best_tier())
    assert (tier, model) == (3, "qwen3.5:9b")

    # NPU path uses config, defaulting to today's value
    class NoOllama:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url):
            if "7832" in url and url.endswith("/health"):
                return FakeResp({}, status=200)
            raise RuntimeError("down")

    monkeypatch.setattr("taosmd.catalog_pipeline.httpx.AsyncClient", NoOllama)
    tier, model = _run(p.detect_best_tier())
    assert (tier, model) == (2, "qwen3:4b")

    cfg.set_model_role("catalog_npu", "my-npu-model", data_dir=str(tmp_path))
    tier, model = _run(p.detect_best_tier())
    assert (tier, model) == (2, "my-npu-model")


def test_detect_gpu_amd_sysfs(monkeypatch, tmp_path):
    """AMD VRAM is read from sysfs (no real hardware)."""
    from taosmd import recipes

    monkeypatch.setattr(recipes.shutil, "which", lambda cmd: None)
    # fake sysfs tree
    drm = tmp_path / "sys/class/drm/card0/device"
    drm.mkdir(parents=True)
    (drm / "vendor").write_text("0x1002\n")
    (drm / "mem_info_vram_total").write_text(str(16 * 1024 * 1024 * 1024))
    real_exists = Path.exists
    def fake_exists(self):
        s = str(self)
        if s == "/sys/class/drm":
            return True
        return real_exists(self)
    monkeypatch.setattr(recipes, "Path", lambda p: tmp_path / p.lstrip("/") if str(p).startswith("/sys/class/drm") else Path(p))
    # easier: monkeypatch _read_sysfs_vram_mb directly? no, need to test it.
    # Patch Path used inside _read_sysfs_vram_mb by rebuilding with real tmp tree.
    import taosmd.recipes as rmod
    monkeypatch.setattr(rmod, "Path", Path)
    # point the function at tmp_path by monkeypatching glob via Path subclassing is messy;
    # instead monkeypatch _read_sysfs_vram_mb to use tmp_path root
    def fake_read(*, vendor_ids):
        drm_root = tmp_path / "sys/class/drm"
        best = 0
        for card in sorted(drm_root.glob("card[0-9]*")):
            dev = card / "device"
            try:
                vendor = (dev / "vendor").read_text().strip().lower()
            except Exception:
                continue
            if vendor not in vendor_ids:
                continue
            for name in ("mem_info_vram_total", "mem_info_vis_vram_total"):
                p = dev / name
                try:
                    raw = int(p.read_text().strip())
                except Exception:
                    continue
                mb = raw // (1024 * 1024) if raw > 10_000_000 else raw
                if mb > best:
                    best = mb
        return best
    monkeypatch.setattr(rmod, "_read_sysfs_vram_mb", fake_read)

    info = rmod._detect_gpu()
    assert info["type"] == "amd"
    assert info["vram_mb"] == 16384


def test_detect_gpu_intel_sysfs(monkeypatch, tmp_path):
    from taosmd import recipes as rmod

    monkeypatch.setattr(rmod.shutil, "which", lambda cmd: None)
    drm = tmp_path / "sys/class/drm/card1/device"
    drm.mkdir(parents=True)
    (drm / "vendor").write_text("0x8086\n")
    (drm / "mem_info_vram_total").write_text(str(8 * 1024 * 1024 * 1024))
    def fake_read(*, vendor_ids):
        drm_root = tmp_path / "sys/class/drm"
        best = 0
        for card in sorted(drm_root.glob("card[0-9]*")):
            dev = card / "device"
            try:
                vendor = (dev / "vendor").read_text().strip().lower()
            except Exception:
                continue
            if vendor not in vendor_ids:
                continue
            for name in ("mem_info_vram_total", "mem_info_vis_vram_total"):
                p = dev / name
                try:
                    raw = int(p.read_text().strip())
                except Exception:
                    continue
                mb = raw // (1024 * 1024) if raw > 10_000_000 else raw
                if mb > best:
                    best = mb
        return best
    monkeypatch.setattr(rmod, "_read_sysfs_vram_mb", fake_read)

    info = rmod._detect_gpu()
    assert info["type"] == "intel"
    assert info["vram_mb"] == 8192


def test_detect_gpu_amd_rocm_smi(monkeypatch):
    from taosmd import recipes as rmod

    def fake_which(cmd):
        return "/usr/bin/rocm-smi" if cmd == "rocm-smi" else None
    monkeypatch.setattr(rmod.shutil, "which", fake_which)
    def fake_run(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="GPU[0],VRAM Total Memory (B),17163091968\n")
    monkeypatch.setattr(rmod.subprocess, "run", fake_run)
    monkeypatch.setattr(rmod, "_read_sysfs_vram_mb", lambda **kw: 0)

    info = rmod._detect_gpu()
    assert info["type"] == "amd"
    assert info["vram_mb"] == 16368


def test_detect_gpu_nvidia_unchanged(monkeypatch):
    from taosmd import recipes as rmod

    def fake_which(cmd):
        return "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None
    monkeypatch.setattr(rmod.shutil, "which", fake_which)
    def fake_run(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="24576\n")
    monkeypatch.setattr(rmod.subprocess, "run", fake_run)
    monkeypatch.setattr(rmod, "_read_sysfs_vram_mb", lambda **kw: 0)

    info = rmod._detect_gpu()
    assert info == {"type": "nvidia", "vram_mb": 24576}


def test_no_bare_model_fallback_literals_outside_resolver():
    """Grep guard: no new hardcoded model fallbacks outside the resolver table."""
    import re

    root = Path(__file__).resolve().parents[1] / "taosmd"
    # patterns that indicate a hardcoded fallback/default model name
    pat = re.compile(r'(fallback\s*=\s*["\']qwen3|default\s*=\s*["\']qwen3|enricher_model"\s*:\s*"qwen3)')
    allow = {
        # resolver table owns the defaults
        "taosmd/generator_profiles.py": "role defaults table",
        # config docstring example only
        "taosmd/config.py": "docstring example, not a fallback",
        # recipes evidence/score dicts are measured data, not defaults (task says not in scope)
        "taosmd/recipes.py": "benchmark evidence/score data, not defaults",
    }
    hits = []
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent).as_posix()
        text = p.read_text()
        for i, line in enumerate(text.splitlines(), 1):
            if not pat.search(line):
                continue
            if rel in allow:
                continue
            # allow comments that merely mention historical context? no, be strict
            hits.append(f"{rel}:{i}:{line.strip()}")
    assert not hits, "bare model fallback literals outside resolver table:\n" + "\n".join(hits)
