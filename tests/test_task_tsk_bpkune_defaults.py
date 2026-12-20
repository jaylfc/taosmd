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
    assert gp.resolve_role_default("verify") == "qwen3:4b-instruct-2507"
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
    """select_catalog_model keeps master's two-pass tiering (tier 3 anywhere first)."""
    from taosmd import generator_profiles as gp

    # a tier-3 model anywhere in the list wins, as on master
    tier, model = gp.select_catalog_model(["foo", "qwen3:4b", "qwen3.5:9b"])
    assert (tier, model) == (3, "qwen3.5:9b")

    tier, model = gp.select_catalog_model(["qwen3:4b", "other"])
    assert (tier, model) == (2, "qwen3:4b")

    tier, model = gp.select_catalog_model(["llama3:latest"])
    assert (tier, model) == (1, None)

    # review examples: prefix match, so "my-qwen3-x" does not match
    tier, model = gp.select_catalog_model(["my-qwen3-x"])
    assert (tier, model) == (1, None)

    # review examples: first list-order match, not the longest preference
    tier, model = gp.select_catalog_model(["qwen3:4b", "qwen3.5-turbo"])
    assert (tier, model) == (2, "qwen3:4b")

    # tier 3 when the first matching model matches a tier-3 preference
    tier, model = gp.select_catalog_model(["qwen3.5:9b", "qwen3:4b"])
    assert (tier, model) == (3, "qwen3.5:9b")

    # keeps today's default order: 9b before generic qwen3
    assert gp.CATALOG_MODEL_PREFERENCE[:2] == ("qwen3.5:9b", "qwen3.5:27b")


def test_catalog_model_selection_honors_custom_tier3():
    """A custom tier-3 set is honoured, not just CATALOG_TIER3_PREFERENCES."""
    from taosmd import generator_profiles as gp

    # default: qwen3 is tier 2 (substring matches on qwen3.5:9b / qwen3.5:27b only)
    assert gp.select_catalog_model(["qwen3:4b"]) == (2, "qwen3:4b")

    # declaring qwen3 tier-3 promotes it to tier 3
    assert gp.select_catalog_model(["qwen3:4b"], tier3=("qwen3",)) == (3, "qwen3:4b")

    # membership ignores case, like the match against served names
    assert gp.select_catalog_model(
        ["qwen3:4b"], preference=("qwen3",), tier3=("Qwen3",)
    ) == (3, "qwen3:4b")

    # removing qwen3.5:9b from the tier-3 set demotes it to tier 2
    assert gp.select_catalog_model(["qwen3.5:9b"], tier3=("qwen3.5:27b",)) == (2, "qwen3.5:9b")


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
    assert (tier, model) == (3, "qwen3.5:9b")  # tier 3 anywhere wins, as on master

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


def test_detect_gpu_amd_sysfs(tmp_path):
    """AMD VRAM is read from sysfs via the real helper (no real hardware)."""
    from taosmd import recipes as rmod

    drm = tmp_path / "sys/class/drm/card0/device"
    drm.mkdir(parents=True)
    (drm / "vendor").write_text("0x1002\n")
    (drm / "mem_info_vram_total").write_text(str(16 * 1024 * 1024 * 1024))

    drm_root = tmp_path / "sys/class/drm"
    assert rmod._read_sysfs_vram_mb(vendor_ids={"0x1002"}, drm_root=drm_root) == 16384
    # a non-matching vendor yields 0
    assert rmod._read_sysfs_vram_mb(vendor_ids={"0x8086"}, drm_root=drm_root) == 0


def test_detect_gpu_intel_sysfs(tmp_path):
    """Intel VRAM is read from sysfs via the real helper (no real hardware)."""
    from taosmd import recipes as rmod

    drm = tmp_path / "sys/class/drm/card1/device"
    drm.mkdir(parents=True)
    (drm / "vendor").write_text("0x8086\n")
    (drm / "mem_info_vram_total").write_text(str(8 * 1024 * 1024 * 1024))

    drm_root = tmp_path / "sys/class/drm"
    assert rmod._read_sysfs_vram_mb(vendor_ids={"0x8086"}, drm_root=drm_root) == 8192
    # a non-matching vendor yields 0
    assert rmod._read_sysfs_vram_mb(vendor_ids={"0x1002"}, drm_root=drm_root) == 0


def test_detect_gpu_amd_amd_smi_mib(monkeypatch):
    """amd-smi reports MiB and is used as-is (no bytes heuristic)."""
    from taosmd import recipes as rmod

    def fake_which(cmd):
        return "/usr/bin/amd-smi" if cmd == "amd-smi" else None
    monkeypatch.setattr(rmod.shutil, "which", fake_which)
    def fake_run(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="GPU[0],VRAM Total Memory (MiB),8192\n")
    monkeypatch.setattr(rmod.subprocess, "run", fake_run)
    monkeypatch.setattr(rmod, "_read_sysfs_vram_mb", lambda **kw: 0)

    info = rmod._detect_gpu()
    assert info["type"] == "amd"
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


def test_verify_model_default_respects_config(tmp_path, monkeypatch):
    """verify --model resolves from the config 'verify' role at run time."""
    from taosmd import config as cfg
    from taosmd.cli import _verify_cmd
    import taosmd.claims.verify_pass as verify_pass_mod
    import taosmd.claims.verifier as verifier_mod

    data_dir = tmp_path / "d"
    data_dir.mkdir()
    cfg.set_model_role("verify", "my-verifier", data_dir=str(data_dir))

    captured = {}

    class FakeVerifier:
        def __init__(self, client, ollama_url, model, timeout=60.0, **kwargs):
            captured["model"] = model

        def verify(self, claim_text, span_texts):
            return ("supported", "fake")

    async def fake_verify_pass(store, verifier, fetch_spans, batch=100):
        return 0

    monkeypatch.setattr(verifier_mod, "LocalEntailmentVerifier", FakeVerifier)
    monkeypatch.setattr(verify_pass_mod, "verify_pass", fake_verify_pass)

    args = SimpleNamespace(
        cmd="verify", data_dir=str(data_dir), ollama_url="http://localhost:11434",
        model=None, batch=100,
    )
    _verify_cmd(args)
    assert captured["model"] == "my-verifier"


def test_no_bare_model_fallback_literals_outside_resolver():
    """Grep guard: no new hardcoded model fallbacks outside the resolver table."""
    import re

    root = Path(__file__).resolve().parents[1] / "taosmd"
    # A model-like literal is a quoted name:tag (e.g. llama3.1:8b, gemma4:e2b)
    # used as fallback= / default= / enricher_model. Matches any model tag,
    # not just qwen3, so new hardcoded fallbacks fail CI. URLs (contain ://
    # after the scheme) are not model tags and are excluded.
    pat = re.compile(
        r'(fallback\s*=\s*["\'](?!.*://)[A-Za-z0-9._-]+:[A-Za-z0-9._:+/-]*["\']'
        r'|default\s*=\s*["\'](?!.*://)[A-Za-z0-9._-]+:[A-Za-z0-9._:+/-]*["\']'
        r'|"enricher_model"\s*:\s*"(?!.*://)[A-Za-z0-9._-]+:[A-Za-z0-9._:+/-]*")'
    )
    # Per-line allowlist: intentional, documented model literals that are not
    # new role-default fallbacks. Each entry needs a reason; whole-file
    # allowlists (notably taosmd/recipes.py) are not allowed.
    allow = {
        "taosmd/emem_event_lift.py:140": "documented prior pass-2 default for resolve_memory_model",
    }
    hits = []
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent).as_posix()
        text = p.read_text()
        for i, line in enumerate(text.splitlines(), 1):
            if not pat.search(line):
                continue
            key = f"{rel}:{i}"
            if key in allow:
                continue
            # allow comments that merely mention historical context? no, be strict
            hits.append(f"{rel}:{i}:{line.strip()}")
    assert not hits, "bare model fallback literals outside resolver table:\n" + "\n".join(hits)


class TestSelectCatalogModelMatchesMaster:
    """select_catalog_model must keep master's Ollama tiering exactly.

    Master scanned the whole list for a tier-3 model first (substring match on
    qwen3.5:9b / qwen3.5:27b), then for a tier-2 model (name starting with
    qwen3). Ollama's /api/tags order is not a preference order.
    """

    def test_tier3_later_in_list_beats_tier2_earlier(self):
        from taosmd import generator_profiles as gp

        assert gp.select_catalog_model(["qwen3:4b", "qwen3.5:9b"]) == (3, "qwen3.5:9b")

    def test_namespaced_tier3_name_is_tier3(self):
        from taosmd import generator_profiles as gp

        name = "hf.co/someone/qwen3.5:9b"
        assert gp.select_catalog_model([name]) == (3, name)

    def test_tag_extended_tier3_name_is_tier3(self):
        from taosmd import generator_profiles as gp

        name = "qwen3.5:9b-instruct-q4_K_M"
        assert gp.select_catalog_model([name]) == (3, name)

    def test_tier2_and_none(self):
        from taosmd import generator_profiles as gp

        assert gp.select_catalog_model(["llama3.1:8b", "qwen3:4b"]) == (2, "qwen3:4b")
        assert gp.select_catalog_model(["llama3.1:8b"]) == (1, None)
