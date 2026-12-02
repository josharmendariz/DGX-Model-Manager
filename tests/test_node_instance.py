"""Second-node support: per-node served alias, Tailscale-only publish binding, and
litellm.mode=off so only one DMM owns the shared LiteLLM routes.

No GPU or docker: launches use `#!/bin/bash` stubs, and the profile guard is run with
plain bash.
"""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from fastapi import HTTPException

import app as appmod

REPO = Path(__file__).resolve().parent.parent
NODE_AWARE_PROFILES = sorted(
    (REPO / "profiles" / "vLLM").glob("start_hf_*qwen3.8-27b*.sh"))
TS_BINDING = "100.88.4.126:8000"


# ── config parsing ────────────────────────────────────────────────────────────

def test_node_env_absent_is_empty():
    assert appmod._resolve_node_env({}) == {}
    assert appmod._resolve_node_env({"node": {}}) == {}


def test_node_env_valid_values_map_to_script_variables():
    env = appmod._resolve_node_env(
        {"node": {"served_alias": "qwen3.8-27b", "publish_binding": TS_BINDING}})
    assert env == {"DMM_SERVED_ALIAS": "qwen3.8-27b", "VLLM_PUBLISH_BINDING": TS_BINDING}


@pytest.mark.parametrize("alias", ["", "a b", "$(id)", "-lead", "x" * 129, 7])
def test_node_env_rejects_bad_alias(alias):
    with pytest.raises(SystemExit):
        appmod._resolve_node_env({"node": {"served_alias": alias}})


@pytest.mark.parametrize("binding", [
    "8000",                 # every interface is the default, not something to configure
    "0.0.0.0:8000",
    "192.168.68.68:8000",   # LAN, not tailnet
    "100.128.0.1:8000",     # just outside 100.64.0.0/10
    "100.63.255.1:8000",
    "100.88.4.126:9000",    # wrong port
    "100.88.4.126",
])
def test_node_env_rejects_non_tailscale_binding(binding):
    with pytest.raises(SystemExit):
        appmod._resolve_node_env({"node": {"publish_binding": binding}})


def test_explicit_litellm_mode_parsing():
    assert appmod._resolve_explicit_litellm_mode({}) is None
    assert appmod._resolve_explicit_litellm_mode({"litellm": {"mode": "off"}}) == "off"
    assert appmod._resolve_explicit_litellm_mode({"litellm": {"mode": "k8s"}}) == "k8s"
    # A typo must not leave a second node able to overwrite the shared routes.
    assert appmod._resolve_explicit_litellm_mode({"litellm": {"mode": "of"}}) == "off"


def test_litellm_mode_is_inferred_as_before_when_not_configured(monkeypatch):
    monkeypatch.setattr(appmod, "_LITELLM_MODE_EXPLICIT", None)
    monkeypatch.setattr(appmod, "_litellm_k8s", {"enabled": True})
    assert appmod._litellm_mode() == "k8s"
    monkeypatch.setattr(appmod, "_litellm_k8s", {})
    assert appmod._litellm_mode() == "systemd"


def test_explicit_mode_wins_over_litellm_k8s(monkeypatch):
    monkeypatch.setattr(appmod, "_LITELLM_MODE_EXPLICIT", "off")
    monkeypatch.setattr(appmod, "_litellm_k8s", {"enabled": True})
    assert appmod._litellm_mode() == "off"


# ── litellm.mode=off never writes or restarts ────────────────────────────────

@pytest.fixture
def litellm_off(tmp_path, monkeypatch):
    source = tmp_path / "router.yaml"
    source.write_text("model_list: []\n")
    monkeypatch.setattr(appmod, "LITELLM_CONFIG", source)
    monkeypatch.setattr(appmod, "_LITELLM_MODE_EXPLICIT", "off")
    monkeypatch.setattr(appmod, "_litellm_k8s", {"enabled": True})
    calls = []

    async def run(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(appmod, "_run", run)
    return source, calls


def test_off_restart_backend_refuses_without_commands(litellm_off):
    _, calls = litellm_off
    ok, detail = asyncio.run(appmod._restart_litellm_backend())
    assert ok is False and "litellm.mode=off" in detail
    assert calls == []


def test_off_drift_check_is_disabled_and_reads_nothing(litellm_off):
    _, calls = litellm_off
    assert asyncio.run(appmod._check_litellm_config_drift()) == "disabled"
    assert calls == []


@pytest.mark.parametrize("endpoint", ["apply_litellm_wildcard", "restart_litellm"])
def test_off_mutating_endpoints_409_before_touching_anything(litellm_off, endpoint):
    source, calls = litellm_off
    before = source.read_bytes()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(getattr(appmod, endpoint)())
    assert exc.value.status_code == 409
    assert source.read_bytes() == before
    assert calls == []


def test_config_endpoint_reports_mode_and_node(monkeypatch):
    monkeypatch.setattr(appmod, "_LITELLM_MODE_EXPLICIT", "off")
    monkeypatch.setattr(appmod, "NODE_LAUNCH_ENV", {"DMM_SERVED_ALIAS": "qwen3.8-27b"})
    cfg = asyncio.run(appmod.get_config())
    assert cfg["litellm"] == {"mode": "off"}
    assert cfg["node"] == {"served_alias": "qwen3.8-27b", "publish_binding": "8000"}


# ── launch: node env reaches the script; unaware profiles are refused ────────

def _stub(tmp_path, body):
    p = tmp_path / "stub.sh"
    p.write_text("#!/bin/bash\n" + body)
    p.chmod(0o755)
    return p


def test_unconfigured_node_accepts_any_script(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "NODE_LAUNCH_ENV", {})
    appmod._require_node_aware_script(str(_stub(tmp_path, "docker run -p 8000:8000\n")))


def test_configured_node_refuses_hardcoded_script(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "NODE_LAUNCH_ENV",
                        {"DMM_SERVED_ALIAS": "qwen3.8-27b", "VLLM_PUBLISH_BINDING": TS_BINDING})
    script = _stub(tmp_path, 'served "${DMM_SERVED_ALIAS:-vllm-active}"\n-p 8000:8000\n')
    with pytest.raises(HTTPException) as exc:
        appmod._require_node_aware_script(str(script))
    assert exc.value.status_code == 409
    assert "VLLM_PUBLISH_BINDING" in exc.value.detail
    assert "DMM_SERVED_ALIAS" not in exc.value.detail


def test_engine_start_refuses_before_admission_or_popen(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "NODE_LAUNCH_ENV", {"DMM_SERVED_ALIAS": "qwen3.8-27b"})
    script = _stub(tmp_path, "exit 0\n")
    profile = {"id": "p1", "name": "Stub", "script": str(script), "vram_gb": 10.0}
    seen = []

    async def admit(*a, **kw):
        seen.append("admit")
    monkeypatch.setattr(appmod, "_vram_admission_check", admit)
    monkeypatch.setattr(appmod.subprocess, "Popen", lambda *a, **kw: seen.append("popen"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(appmod._engine_start(
            "p1", lambda: [profile], "vLLM", engine_key="vllm", force=True))
    assert exc.value.status_code == 409
    assert seen == []


def test_spawn_env_carries_node_identity_and_overrides_win(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "NODE_LAUNCH_ENV",
                        {"DMM_SERVED_ALIAS": "qwen3.8-27b", "VLLM_PUBLISH_BINDING": TS_BINDING})
    captured = {}

    class FakeProc:
        pid = 4242

    def popen(argv, **kw):
        captured.update(kw["env"])
        return FakeProc()
    monkeypatch.setattr(appmod.subprocess, "Popen", popen)

    async def no_prior(_c):
        return ""
    monkeypatch.setattr(appmod, "_prior_container_id", no_prior)
    monkeypatch.setattr(appmod, "_INFLIGHT", {})
    script = _stub(tmp_path, "exit 0\n")
    profile = {"id": "p1", "name": "Stub", "script": str(script), "vram_gb": 10.0}
    asyncio.run(appmod._spawn_launch(
        "vllm", "vLLM", "p1", profile, str(script), "p1", str(tmp_path / "l.log"),
        None, {}, {"VLLM_PUBLISH_BINDING": "127.0.0.1:18000"}))
    assert captured["DMM_SERVED_ALIAS"] == "qwen3.8-27b"
    # The overnight runner's loopback isolation must still win over the node binding.
    assert captured["VLLM_PUBLISH_BINDING"] == "127.0.0.1:18000"


# ── profile scripts and the generator share one guard ─────────────────────────

def test_the_five_qwen27b_profiles_are_found():
    assert len(NODE_AWARE_PROFILES) == 5, [p.name for p in NODE_AWARE_PROFILES]


@pytest.mark.parametrize("path", NODE_AWARE_PROFILES, ids=lambda p: p.name)
def test_node_aware_profile_carries_guard_alias_and_binding(path):
    text = path.read_text()
    assert appmod._NODE_ENV_GUARD in text, "guard copy drifted from app._NODE_ENV_GUARD"
    assert '"${DMM_SERVED_ALIAS:-vllm-active}"' in text
    assert '-p "${VLLM_PUBLISH_BINDING:-8000}:8000"' in text
    assert "-p 8000:8000" not in text
    served = [line for line in text.splitlines() if "--served-model-name" in line]
    assert served and all(not line.rstrip(" \\").endswith(" vllm-active") for line in served)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    # Node-aware also means DMM's own launch check accepts it on a configured node.
    assert all(var in text for var in ("DMM_SERVED_ALIAS", "VLLM_PUBLISH_BINDING"))


def _run_guard(env):
    return subprocess.run(["bash", "-c", appmod._NODE_ENV_GUARD + "echo OK\n"],
                          env={"PATH": "/usr/bin:/bin", **env},
                          capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("env", [
    {},
    {"VLLM_PUBLISH_BINDING": "8000"},
    {"VLLM_PUBLISH_BINDING": "127.0.0.1:18000"},
    {"VLLM_PUBLISH_BINDING": TS_BINDING},
    {"DMM_SERVED_ALIAS": "qwen3.8-27b"},
    {"DMM_SERVED_ALIAS": "unsloth/Qwen3.8-27B-NVFP4"},
])
def test_guard_accepts(env):
    r = _run_guard(env)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr


@pytest.mark.parametrize("env,message", [
    ({"VLLM_PUBLISH_BINDING": "0.0.0.0:18000"}, "Invalid VLLM_PUBLISH_BINDING"),
    ({"VLLM_PUBLISH_BINDING": "0.0.0.0:8000"}, "Invalid VLLM_PUBLISH_BINDING"),
    ({"VLLM_PUBLISH_BINDING": "192.168.68.68:8000"}, "Invalid VLLM_PUBLISH_BINDING"),
    ({"VLLM_PUBLISH_BINDING": "100.88.4.126:18000"}, "Invalid VLLM_PUBLISH_BINDING"),
    ({"DMM_SERVED_ALIAS": "a b"}, "Invalid DMM_SERVED_ALIAS"),
    ({"DMM_SERVED_ALIAS": "$(id)"}, "Invalid DMM_SERVED_ALIAS"),
])
def test_guard_rejects(env, message):
    r = _run_guard(env)
    assert r.returncode == 2 and message in r.stderr


def test_generated_script_is_node_aware(tmp_path):
    model_dir = tmp_path / "flat-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "torch_dtype": "bfloat16"}))
    (model_dir / "model.safetensors").write_bytes(b"weights")
    _, script, _ = appmod._build_vllm_profile_script(model_dir, "Acme/Flat")
    assert appmod._NODE_ENV_GUARD in script
    assert '"${DMM_SERVED_ALIAS:-vllm-active}"' in script
    assert '-p "${VLLM_PUBLISH_BINDING:-8000}:8000"' in script
    assert "-p 8000:8000" not in script
    path = tmp_path / "gen.sh"
    path.write_text(script)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


def _loopback(env):
    r = subprocess.run(["bash", "-c", "set -u\n" + appmod._NODE_ENV_GUARD + 'printf "%s " "${PUBLISH_LOOPBACK[@]}"\n'],
                       env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, timeout=10)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_tailscale_bound_node_also_publishes_loopback():
    assert _loopback({"VLLM_PUBLISH_BINDING": TS_BINDING}) == ["-p", "127.0.0.1:8000:8000"]


@pytest.mark.parametrize("env", [
    {},
    {"VLLM_PUBLISH_BINDING": "8000"},                       # single node: already on every interface
    {"VLLM_PUBLISH_BINDING": "127.0.0.1:18000"},            # overnight runner isolation binding
    {"VLLM_PUBLISH_BINDING": TS_BINDING, "DMM_PUBLISH_LOOPBACK": "0"},
])
def test_no_extra_loopback_publish(env):
    assert _loopback(env) == []


def test_generated_script_passes_the_loopback_publish_to_docker(tmp_path):
    model_dir = tmp_path / "flat-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "torch_dtype": "bfloat16"}))
    (model_dir / "model.safetensors").write_bytes(b"weights")
    _, script, _ = appmod._build_vllm_profile_script(model_dir, "Acme/Flat")
    assert '-p "${VLLM_PUBLISH_BINDING:-8000}:8000" "${PUBLISH_LOOPBACK[@]}"' in script


@pytest.mark.parametrize("path", NODE_AWARE_PROFILES, ids=lambda p: p.name)
def test_node_aware_profile_passes_the_loopback_publish_to_docker(path):
    assert '-p "${VLLM_PUBLISH_BINDING:-8000}:8000" "${PUBLISH_LOOPBACK[@]}"' in path.read_text()
