#!/usr/bin/env python3
"""
DGX Model Manager
Unified web UI for managing models across Ollama, SGLang, vLLM, and LiteLLM.
Run via systemd: model-manager.service
"""

import asyncio
import difflib
import fnmatch
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import platform
import re as _re
import shlex
import socket
import subprocess
import sys
import shutil
import time as _time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, Optional
from urllib.parse import urlparse

import httpx
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

from discord_notify import send_discord_alert

# ─── Logging ─────────────────────────────────────────────────────────────────

class _MemoryHandler(logging.Handler):
    """Ring-buffer log handler that stores last N entries in memory."""
    def __init__(self, maxlen: int = 500):
        super().__init__()
        self.buffer: deque[dict] = deque(maxlen=maxlen)
        self.maxlen = maxlen

    def emit(self, record: logging.LogRecord):
        self.buffer.append({
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "func": record.funcName or "",
            "msg": self.format(record),
        })

    def get_entries(self, level: str = None, search: str = None, limit: int = 200) -> list[dict]:
        _levels = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
        min_level = _levels.get(level, 0) if level else 0
        entries = list(self.buffer)
        if min_level:
            entries = [e for e in entries if _levels.get(e["level"], 0) >= min_level]
        if search:
            s = search.lower()
            entries = [e for e in entries if s in e["msg"].lower() or s in e["logger"].lower()]
        return entries[-limit:]

    def clear(self):
        self.buffer.clear()

_log_handler = _MemoryHandler(maxlen=500)
_log_handler.setFormatter(logging.Formatter("%(message)s"))
_logger = logging.getLogger("dgx")
_logger.setLevel(logging.DEBUG)
_logger.addHandler(_log_handler)
for _uv in ("uvicorn", "uvicorn.error"):
    logging.getLogger(_uv).addHandler(_log_handler)

_APP_START = _time.monotonic()
_APP_START_UTC = datetime.now(timezone.utc).isoformat()

# ─── Config ───────────────────────────────────────────────────────────────────

HOME             = Path.home()
_APP_DIR         = Path(__file__).resolve().parent
CUSTOM_DIRS_FILE = _APP_DIR / "custom_dirs.json"

# Load app config — resolved relative to app.py's directory
_CONFIG_FILE = _APP_DIR / "config.json"
_app_config: dict = {}
if _CONFIG_FILE.exists():
    try:
        _app_config = json.loads(_CONFIG_FILE.read_text())
    except Exception as e:
        print(f"WARNING: failed to parse {_CONFIG_FILE}: {e} — starting with defaults", flush=True)

APP_PORT = _app_config.get("app", {}).get("port", 8090)
APP_HOST = _app_config.get("app", {}).get("host", "0.0.0.0")


def _hash_key(key: str) -> str:
    """SHA-256 hash of an API key."""
    return hashlib.sha256(key.encode()).hexdigest()


# API key stored as hash — never plaintext
_raw_key = _app_config.get("app", {}).get("api_key", "")
if _raw_key and len(_raw_key) != 64:
    # Legacy plaintext key found — hash it on first load
    _API_KEY_HASH = _hash_key(_raw_key)
else:
    _API_KEY_HASH = _raw_key  # already a hash (or empty)

# Service URLs — loaded from config.json with sensible defaults
_svc = _app_config.get("services", {})
OLLAMA_BASE    = _svc.get("ollama_base",  "http://127.0.0.1:11434")
LITELLM_BASE   = _svc.get("litellm_base", "http://127.0.0.1:4000")

# Paths — loaded from config.json with sensible defaults
_paths = _app_config.get("paths", {})
LITELLM_CONFIG    = Path(os.path.expanduser(_paths.get("litellm_config", "~/litellm/litellm_config.yaml")))
HF_CACHE_DIR      = Path(os.path.expanduser(_paths.get("hf_cache", "~/.cache/huggingface/hub")))

# LiteLLM backend mode — when litellm runs inside Kubernetes (fed by a
# configmap) instead of a systemd unit, restarts must sync the config file
# into the configmap and roll the deployment. Opt in via config.json:
#   "litellm_k8s": {"enabled": true, "namespace": "llm-inference",
#                   "configmap": "litellm-config", "configmap_key": "config.yaml",
#                   "deployment": "litellm"}
_litellm_k8s = _app_config.get("litellm_k8s", {})

# Which LiteLLM backend this instance may write and restart, from config.json
# "litellm": {"mode": ...}:
#   "k8s"     sync LITELLM_CONFIG into the configmap and roll the deployment (needs litellm_k8s)
#   "systemd" restart the local `litellm` unit (upstream behaviour)
#   "off"     never write the config and never restart anything. For a second inference
#             node whose routes are owned by another DMM: two instances writing one
#             ConfigMap would silently overwrite each other's routes.
# Absent: "k8s" when litellm_k8s.enabled, else "systemd", so existing configs keep
# their behaviour. An unrecognised value fails closed to "off".
_LITELLM_MODES = ("k8s", "systemd", "off")


def _resolve_explicit_litellm_mode(cfg: dict) -> str | None:
    """The configured mode, None when absent. Validated once at startup."""
    mode = (cfg.get("litellm") or {}).get("mode")
    if mode is None:
        return None
    if mode not in _LITELLM_MODES:
        _logger.error("config litellm.mode=%r is not one of %s; treating as 'off'",
                      mode, ", ".join(_LITELLM_MODES))
        return "off"
    return mode


_LITELLM_MODE_EXPLICIT = _resolve_explicit_litellm_mode(_app_config)


def _litellm_mode() -> str:
    """Effective mode. Inferred from litellm_k8s at call time when not configured."""
    if _LITELLM_MODE_EXPLICIT is not None:
        return _LITELLM_MODE_EXPLICIT
    return "k8s" if _litellm_k8s.get("enabled") else "systemd"

# Per-node launch identity, from config.json "node". Lets a second Spark run the same
# profiles without colliding with the first. Both values reach profile scripts as
# environment variables, and both are unset by default, so a single-node install
# behaves exactly as before.
#   served_alias     -> DMM_SERVED_ALIAS: the generic alias profiles serve next to the
#                       model's real names (default "vllm-active"). LiteLLM routes by
#                       alias, so two nodes serving "vllm-active" are indistinguishable.
#   publish_binding  -> VLLM_PUBLISH_BINDING: where the container publishes :8000. Only
#                       a Tailscale address (100.64.0.0/10) on port 8000 is accepted,
#                       matching the allow-list in the profile scripts; "8000" (every
#                       interface) stays the default.
_NODE_ALIAS_RE = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_NODE_BINDING_RE = _re.compile(
    r"^100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}:8000$")


def _resolve_node_env(cfg: dict) -> dict[str, str]:
    """Validated launch environment for this node. Raises SystemExit on a bad value:
    a typo here would otherwise publish on every interface or serve the wrong alias."""
    node = cfg.get("node") or {}
    env: dict[str, str] = {}
    alias = node.get("served_alias")
    if alias is not None:
        if not isinstance(alias, str) or not _NODE_ALIAS_RE.match(alias):
            raise SystemExit(f"config node.served_alias={alias!r} is invalid "
                             "(letters, digits, . _ / -; max 128)")
        env["DMM_SERVED_ALIAS"] = alias
    binding = node.get("publish_binding")
    if binding is not None:
        if not isinstance(binding, str) or not _NODE_BINDING_RE.match(binding):
            raise SystemExit(f"config node.publish_binding={binding!r} is invalid "
                             "(expected <tailscale-ip>:8000)")
        env["VLLM_PUBLISH_BINDING"] = binding
    return env


NODE_LAUNCH_ENV = _resolve_node_env(_app_config)

# Dashboards — the tab lists every web UI actually running on this box, found
# by discovery (host TCP listeners + Kubernetes NodePorts, see _discover_sites).
# The "sites" array in config.json is an *overlay*, not the list: entries with a
# "port" rename/describe/group a discovered port, and entries with a verbatim
# "url" pin something discovery cannot see (a UI on another host).
#   {"name": "...", "desc": "...", "group": "...", "port": 3000}  — resolved
#   against app.sites_base (falls back to app.host, then the request host), or
#   {"name": "...", "url": "http://other-host:1234"}              — verbatim, or
#   {"name": "...", "host": "controlplane", "port": 8787}  — port on a named
#     host from the top-level "hosts" map (name → hostname/IP).
# Optional "scheme" (default "http") applies to port-based entries. A missing
# or empty array is normal — discovery still fills the tab.
_SITES = _app_config.get("sites") or []
_SITES_BASE = _app_config.get("app", {}).get("sites_base", "")
_SITES_HOSTS = _app_config.get("hosts") or {}

# Discovery knobs, all optional (config.json "sites_discovery"):
#   enabled       turn auto-discovery off and fall back to the "sites" array
#   kubernetes    probe NodePort services via kubectl (skipped if it fails)
#   ttl_s         cache lifetime; the tab re-probes ~40 ports per refresh
#   probe_timeout_s / exclude_ports / include_ports
#   exclude_services  suppress a k8s service by "namespace/name" (or bare
#                 name) — survives a NodePort reassignment, unlike a port
_SITES_DISCOVERY = _app_config.get("sites_discovery") or {}

# ─── Engine Registry ─────────────────────────────────────────────────────────
# Data-driven engine definitions — add a new engine by adding an entry here.
# Each engine gets: /api/{key}/profiles, /api/{key}/status, /api/{key}/start,
# /api/{key}/stop routes auto-generated, plus a tab, sidebar item, status pill,
# and settings card in the frontend.

_ENGINES = {
    "sglang": {
        "name": "SGLang",
        "description": "High-performance LLM inference engine (Docker)",
        "icon": "\U0001f680",
        "default_base": "http://127.0.0.1:30000",
        "config_key": "sglang_base",
        "script_dir_default": "SGLang",
        "script_dir_config_key": "sglang_scripts",
        "health_path": "/health",
        "models_path": "/v1/models",
        "docker_filter": "sglang",
    },
    "vllm": {
        "name": "vLLM",
        "description": "Production LLM inference engine (Docker)",
        "icon": "\u26a1",
        "default_base": "http://127.0.0.1:8000",
        "config_key": "vllm_base",
        "script_dir_default": "vLLM",
        "script_dir_config_key": "vllm_scripts",
        "health_path": "/health",
        "models_path": "/v1/models",
        "docker_filter": "vllm",
    },
    "llamacpp": {
        "name": "llama.cpp",
        "description": "GGUF model inference engine",
        "icon": "\U0001f999",
        "default_base": "http://127.0.0.1:8080",
        "config_key": "llamacpp_base",
        "script_dir_default": "llama.cpp",
        "script_dir_config_key": "llamacpp_scripts",
        "health_path": "/health",
        "models_path": "/v1/models",
        "docker_filter": "llamacpp",
    },
    "localai": {
        "name": "LocalAI",
        "description": "Multi-modal AI engine \u2014 LLM, TTS, STT, image gen (Docker)",
        "icon": "\U0001f916",
        "default_base": "http://127.0.0.1:9090",
        "config_key": "localai_base",
        "script_dir_default": "LocalAI",
        "script_dir_config_key": "localai_scripts",
        "health_path": "/readyz",
        "models_path": "/v1/models",
        "docker_filter": "local-ai",
    },
    "comfyui": {
        "name": "ComfyUI",
        "description": "Image generation workflow engine (Docker)",
        "icon": "\U0001f3a8",
        "default_base": "http://127.0.0.1:8188",
        "config_key": "comfyui_base",
        "script_dir_default": "ComfyUI",
        "script_dir_config_key": "comfyui_scripts",
        "health_path": "/",
        "models_path": None,
        "docker_filter": "comfyui",
        "webui": True,
    },
}

# Build derived state from registry + config
_engine_bases: dict[str, str] = {}
_engine_dirs: dict[str, Path] = {}
for _ek, _ev in _ENGINES.items():
    _engine_bases[_ek] = _svc.get(_ev["config_key"], _ev["default_base"])
    _engine_dirs[_ek] = HOME / _paths.get(_ev["script_dir_config_key"], _ev["script_dir_default"])


# ─── Auth ─────────────────────────────────────────────────────────────────────

_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


_TRUTHY_ENV = ("1", "true", "yes", "on")


def _allow_unauth() -> bool:
    """True only when MODEL_MANAGER_ALLOW_UNAUTH is an explicit truthy value.

    A bare presence test treated `=0`, `=false` and `=` as "accept the risk" — the
    opposite of what anyone writing those means. Anything outside the allow-list is
    "not acknowledged", so a typo fails closed.
    """
    return os.environ.get("MODEL_MANAGER_ALLOW_UNAUTH", "").strip().lower() in _TRUTHY_ENV


def _auth_open_unauthenticated() -> bool:
    """True when no key is set AND we are bound somewhere other than loopback.

    Reads the module globals at call time rather than caching: PUT /api/config mutates
    _API_KEY_HASH through a `global` statement, and the next request must see it.
    """
    return not _API_KEY_HASH and APP_HOST not in _LOOPBACK_HOSTS


async def verify_auth(request: Request):
    """Check the API key on mutating endpoints. Four states:

      1. Key set + valid Bearer header      → allow.
      2. Key set + missing/wrong header     → 401.
      3. No key, bound to loopback          → allow (local-only deployments are fine).
      4. No key, bound to a real interface  → 503, unless MODEL_MANAGER_ALLOW_UNAUTH is
         set, in which case allow but log every unauthenticated mutation. Never silent.

    Bootstrap consequence of state 4: with the 503 active, PUT /api/config cannot install
    the first API key from a remote host. That is intentional — an endpoint that lets an
    unauthenticated caller set the credential is not a fix. Bootstrap by setting
    app.api_key in config.json, or by reaching the UI over loopback.
    """
    if not _API_KEY_HASH:
        if not _auth_open_unauthenticated():
            return  # loopback-only deployment
        if not _allow_unauth():
            raise HTTPException(
                503,
                f"Refusing to serve a mutating request: bound to {APP_HOST} with no API "
                "key configured. Set app.api_key in config.json (or via the UI over "
                "loopback), or set MODEL_MANAGER_ALLOW_UNAUTH=1 to accept the risk.")
        _logger.warning("UNAUTHENTICATED mutating request allowed by "
                        "MODEL_MANAGER_ALLOW_UNAUTH: %s %s",
                        request.method, request.url.path)
        return
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        incoming_hash = _hash_key(auth[7:])
        if hmac.compare_digest(incoming_hash, _API_KEY_HASH):
            return
    _logger.warning("Auth rejected: %s %s", request.method, request.url.path)
    raise HTTPException(401, "Invalid or missing API key")


def _get_local_ip() -> str:
    """Best-effort LAN IP detection."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _get_total_memory_gb() -> int:
    """Total system memory in GB."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024 / 1024)
    except Exception:
        pass
    return 0


# Admission works in ONE unit: binary GiB (2**30 bytes). /proc/meminfo reports KiB, so
# `kB / 1024 / 1024` is already GiB; vLLM's own logs ("Available KV cache memory: N GiB")
# use the same unit. Decimal-GB sizes (file sizes / 1e9) must never meet these numbers.
_GIB = 1024 ** 3

# GB10 MemTotal (127535252 kB, measured on gb10 2026-10-18). Used only when
# /proc/meminfo cannot be read, so a footprint is never computed against zero.
_POOL_GIB_FALLBACK = 121.6


def _meminfo_gib(key: str) -> Optional[float]:
    """One /proc/meminfo field in GiB, or None if unreadable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


def _mem_total_gib() -> float:
    """MemTotal in GiB — the pool vLLM's --gpu-memory-utilization is a fraction of."""
    total = _meminfo_gib("MemTotal")
    return total if total else _POOL_GIB_FALLBACK


def _get_available_memory_gib() -> float:
    """Currently-available system memory in GiB, from /proc/meminfo MemAvailable.

    On the GB10 (DGX Spark) the GPU and system RAM are ONE ~121 GB unified pool,
    and nvidia-smi reports memory as N/A on this hardware — so MemAvailable is
    the only trustworthy signal of how much room a new model actually has. Note
    that vLLM's --gpu-memory-utilization reserves a fraction of this whole pool,
    yet that reservation never appears in the container's RSS or docker stats, so
    a running engine's real footprint is unmeasurable and must be estimated from
    profile metadata (see _vram_admission_check).
    """
    return _meminfo_gib("MemAvailable") or 0.0

# ─── Models ───────────────────────────────────────────────────────────────────

class PullRequest(BaseModel):
    name: str

class EngineStartRequest(BaseModel):
    profile: str
    force: bool = False
    # llama.cpp only: names an entry in config.json llamacpp.recipes. One profile script
    # covers the whole quant ladder, so the quant/ctx/spec choice is a request parameter
    # rather than a script per combination.
    recipe: Optional[str] = None
    # vLLM only: per-launch tuning knobs. Transient by design — nothing is written to
    # the script on disk, so an override cannot outlive the launch that asked for it.
    overrides: Optional[dict] = None

class OllamaStopRequest(BaseModel):
    name: str

class CreateVLLMProfileRequest(BaseModel):
    path: str
    model_name: Optional[str] = None

class HFDownloadRequest(BaseModel):
    repo_id: str
    local_dir: Optional[str] = None
    ignore_patterns: Optional[list[str]] = None
    allow_patterns: Optional[list[str]] = None

class ApplyRecRequest(BaseModel):
    id: str
    profile: str
    confirm: bool = False

# ─── Helpers ──────────────────────────────────────────────────────────────────

async def _run(*cmd: str, timeout: float = 30) -> subprocess.CompletedProcess:
    """Run a subprocess without blocking the event loop."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return subprocess.CompletedProcess(cmd, 1, b"", b"timed out")
    return subprocess.CompletedProcess(
        cmd, proc.returncode or 0,
        stdout.decode() if stdout else "",
        stderr.decode() if stderr else "",
    )


async def service_ok(base: str, path: str = "/health") -> bool:
    try:
        r = await _http.get(base + path, timeout=3.0)
        return r.status_code < 400 or r.status_code in (401, 403)
    except Exception:
        return False


def load_litellm_config() -> dict:
    if LITELLM_CONFIG.exists():
        with open(LITELLM_CONFIG) as f:
            return yaml.safe_load(f) or {}
    return {}


def save_litellm_config(cfg: dict):
    with open(LITELLM_CONFIG, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


async def _restart_litellm_backend() -> tuple[bool, str]:
    """Restart LiteLLM after a config change.

    k8s mode: sync LITELLM_CONFIG into the configmap, then roll the deployment
    (the pod mounts the configmap read-only, so a file write alone is invisible
    to the cluster). systemd mode: restart the systemd unit (upstream behavior).
    off mode: refuse; another node owns LiteLLM.
    """
    if _litellm_mode() == "off":
        return False, "LiteLLM is managed by another node on this install (litellm.mode=off)"
    if _litellm_mode() == "k8s":
        ns  = _litellm_k8s.get("namespace", "default")
        cm  = _litellm_k8s.get("configmap", "litellm-config")
        key = _litellm_k8s.get("configmap_key", "config.yaml")
        dep = _litellm_k8s.get("deployment", "litellm")
        r = await _run("kubectl", "create", "configmap", cm, "-n", ns,
                       f"--from-file={key}={LITELLM_CONFIG}",
                       "--dry-run=client", "-o", "yaml", timeout=15)
        if r.returncode != 0:
            return False, f"configmap render failed: {r.stderr.strip()}"
        proc = await asyncio.create_subprocess_exec(
            "kubectl", "apply", "-f", "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        _, err = await proc.communicate(r.stdout.encode())
        if proc.returncode != 0:
            return False, f"configmap apply failed: {err.decode().strip()}"
        r2 = await _run("kubectl", "rollout", "restart", f"deployment/{dep}", "-n", ns, timeout=15)
        if r2.returncode != 0:
            return False, f"rollout restart failed: {r2.stderr.strip()}"
        return True, "configmap synced + deployment rolled"
    result = await _run("sudo", "systemctl", "restart", "litellm", timeout=15)
    if result.returncode != 0:
        hint = " — configure passwordless sudo (see Settings or the banner on this tab)" if "password" in result.stderr.lower() else ""
        return False, result.stderr.strip() + hint
    return True, "systemd unit restarted"


async def _check_litellm_config_drift() -> str:
    """Report startup drift without syncing, restarting, or exposing config values.

    Compare parsed YAML so comments and mapping order do not create false alarms.
    An unavailable comparison must not be reported as a match. Kubernetes failures
    may contain credentials or config text, so only fixed diagnostics are logged.
    """
    if _litellm_mode() != "k8s":
        return "disabled"
    try:
        source = yaml.safe_load(LITELLM_CONFIG.read_text(encoding="utf-8"))
        if not isinstance(source, dict) or not source:
            _logger.warning("LiteLLM config drift check unavailable: source is not a nonempty YAML mapping")
            return "unavailable"
        result = await _run(
            "kubectl", "get", "configmap",
            _litellm_k8s.get("configmap", "litellm-config"),
            "-n", _litellm_k8s.get("namespace", "default"),
            "-o", "json", timeout=5,
        )
        if result.returncode != 0:
            _logger.warning("LiteLLM config drift check unavailable: ConfigMap read failed")
            return "unavailable"
        text = json.loads(result.stdout).get("data", {}).get(
            _litellm_k8s.get("configmap_key", "config.yaml"))
        if not isinstance(text, str):
            _logger.warning("LiteLLM config drift check unavailable: ConfigMap key is missing or invalid")
            return "unavailable"
        deployed = yaml.safe_load(text)
        if not isinstance(deployed, dict) or not deployed:
            _logger.warning("LiteLLM config drift check unavailable: ConfigMap value is not a nonempty YAML mapping")
            return "unavailable"
        if source != deployed:
            _logger.warning("LiteLLM config drift detected: source file differs from ConfigMap; "
                            "no changes applied. Review the intended source before an explicit sync/restart.")
            return "drift"
    except Exception:
        # Parser errors can embed config lines; never include exception text.
        _logger.warning("LiteLLM config drift check unavailable: source or ConfigMap could not be read or parsed")
        return "unavailable"
    _logger.info("LiteLLM config drift check: source file matches ConfigMap")
    return "match"


def _regen_source_dir(text: str) -> str | None:
    """The `# Auto-generated … from:` launch dir, read from text we already hold.

    Deliberately string-only: `_parse_script_meta` sits on the hot list path and must not
    stat the filesystem (T-04-08), so this does NOT check that the directory still
    exists. A vanished dir surfaces as an error from `from-hf` at click time rather than
    as a stat per profile per list render.
    """
    lines = (text or "").splitlines()[:20]
    for idx, line in enumerate(lines):
        if line.strip().startswith(_GENERATED_FROM_MARKER):
            if idx + 1 < len(lines) and lines[idx + 1].startswith("# "):
                candidate = lines[idx + 1][2:].strip()
                return candidate or None
    return None


def _parse_script_meta(script_path: Path) -> dict:
    """Derive profile metadata from a start_*.sh script.

    Optional header comments (in the first 20 lines) override defaults:
        # Name: Mistral Small 4
        # Description: 119B NVFP4 quantized
        # VRAM: 119
    Falls back to a human-readable name derived from the filename.
    """
    name = description = None
    vram_gb = None
    derived = recommended = generated_at = None
    warnings: list = []
    meta_error = None

    def _json_header(prefix: str, raw: str):
        """Parse one JSON header. An unparseable header is a DEFECT, not a fallback
        (04-CONTEXT.md locked decision) — it must be visible, never swallowed."""
        nonlocal meta_error
        try:
            return json.loads(raw)
        except Exception as exc:
            if meta_error is None:
                meta_error = f"{prefix} header is not valid JSON: {exc}"
            return None

    text = ""
    try:
        text = script_path.read_text()
    except Exception:
        pass

    try:
        for line in text.splitlines()[:20]:
            line = line.strip()
            if line.startswith("# Name:"):
                name = line[7:].strip()
            elif line.startswith("# Description:"):
                description = line[14:].strip()
            elif line.startswith("# VRAM:"):
                # GiB by convention (05-01). Decimals are accepted: an int()-only
                # parse silently dropped a `# VRAM: 91.2` header to "unmetered".
                raw = line[7:].strip().upper().removesuffix("GIB").rstrip("GB").strip()
                if _re.fullmatch(r"[0-9]+", raw):
                    vram_gb = int(raw)
                elif _re.fullmatch(r"[0-9]+\.[0-9]+", raw):
                    vram_gb = float(raw)
            elif line.startswith("# Derived:"):
                parsed = _json_header("# Derived:", line[10:].strip())
                derived = parsed if isinstance(parsed, dict) else derived
                if parsed is not None and not isinstance(parsed, dict) and meta_error is None:
                    meta_error = "# Derived: header is not a JSON object"
            elif line.startswith("# Recommended:"):
                parsed = _json_header("# Recommended:", line[14:].strip())
                recommended = parsed if isinstance(parsed, dict) else recommended
            elif line.startswith("# Warnings:"):
                parsed = _json_header("# Warnings:", line[11:].strip())
                if isinstance(parsed, list):
                    warnings = [str(w) for w in parsed]
                elif parsed is not None and meta_error is None:
                    meta_error = "# Warnings: header is not a JSON array"
            elif line.startswith("# Generated:"):
                generated_at = line[12:].strip() or None
    except Exception:
        pass

    if not name:
        stem = script_path.stem  # e.g. "start_mistral_small4"
        if stem.startswith("start_"):
            stem = stem[6:]
        name = stem.replace("_", " ").replace("-", " ").title()

    return {
        "id":          script_path.stem,
        "name":        name,
        "script":      str(script_path),
        "description": description or f"Script: {script_path.name}",
        "vram_gb":     vram_gb,
        # 04-02 (Option A): everything the profile card needs comes from the script
        # text itself. Deliberately NO filesystem or config.json read here — this
        # function sits on `_scan_profiles`, the hot list path (threat T-04-08).
        "derived":       derived,
        "recommended":   recommended,
        "warnings":      warnings,
        "generated_at":  generated_at,
        "meta_error":    meta_error,
        # 04-03: the card picks a state from `classification`; `flags` gives a
        # legacy script parsed values to render read-only (or `unparseable`).
        "classification": _classify_script(text),
        "flags":          _parse_script_flags(text),
        # 04-03 follow-up: the launch dir to regenerate FROM, or None when regenerating
        # would not be safe. `from-hf` refuses (409) when the target script does not
        # already reference the dir, which is exactly the hand-written case — and there
        # a "Regenerate" button would offer to discard tuning it cannot reproduce. So
        # the affordance is only offered where the script names its own source.
        "regen_path":     _regen_source_dir(text),
        # Placeholder-only: the defaults baked into `${VLLM_X:-N}`. See
        # `_parse_templated_defaults` for why this is not folded into `flags`.
        "script_defaults": _parse_templated_defaults(text),
    }


def _scan_profiles(engine_key: str) -> list:
    """Scan ~/{engine_dir}/start_*.sh and return profile list."""
    d = _engine_dirs.get(engine_key)
    if not d or not d.exists():
        return []
    return [_parse_script_meta(s) for s in sorted(d.glob("start_*.sh"))]

# ─── HF Inventory helpers ──────────────────────────────────────────────────────

def _load_custom_dirs() -> list:
    if CUSTOM_DIRS_FILE.exists():
        try:
            return json.loads(CUSTOM_DIRS_FILE.read_text())
        except Exception:
            pass
    return []

def _save_custom_dirs(dirs: list) -> None:
    CUSTOM_DIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_DIRS_FILE.write_text(json.dumps(dirs))

def _dir_size_gb(path: Path) -> float:
    try:
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / 1e9, 2)
    except Exception:
        return 0.0

# ── Name-token tables ─────────────────────────────────────────────────────────
# Checked in order; most-specific entries must come first.
_NAME_DTYPE_TOKENS: list[tuple[str, str]] = [
    # Exact tokens after splitting on [-_. ]
    ("nvfp4",    "FP4"),  ("fp4",      "FP4"),
    ("fp8e4m3",  "FP8"),  ("fp8e5m2",  "FP8"),  ("fp8",  "FP8"),
    ("bfloat16", "BF16"), ("bf16",     "BF16"),
    ("float16",  "FP16"), ("fp16",     "FP16"),  ("f16",  "FP16"),
    ("float32",  "FP32"), ("fp32",     "FP32"),  ("f32",  "FP32"),
    ("awq",      "INT4"), ("gptq",     "INT4"),  ("bnb4", "INT4"),
    ("int4",     "INT4"), ("q4",       "INT4"),
    ("int8",     "INT8"), ("q8",       "INT8"),
    ("gguf",     "GGUF"),
]

_NAME_REASONING_TOKENS: frozenset[str] = frozenset({
    "r1", "qwq", "thinking", "cot", "reasoning",
    "reflect", "deepthink", "thinker", "o1",
})

_NAME_VISION_TOKENS: frozenset[str] = frozenset({
    "vl", "vision", "visual", "pixtral", "llava", "cogvlm",
    "idefics", "flamingo", "qwenvl", "internvl", "phi4mm",
})
# Substrings that don't tokenise cleanly but signal vision
_NAME_VISION_SUBSTR: tuple[str, ...] = (
    "llava", "qwen-vl", "cogvlm", "phi-4-mm", "internvl",
)

_NAME_AUDIO_TOKENS: frozenset[str] = frozenset({
    "audio", "whisper", "speech", "asr", "voice", "tts",
    "hubert", "wav2vec", "wav2vec2", "wavlm",
})

_NAME_EMBED_TOKENS: frozenset[str] = frozenset({
    "embed", "embedding", "embeddings",
    "e5", "bge", "gte", "nomic", "mxbai",
    "minilm", "sbert",
})

_NAME_MOE_TOKENS: frozenset[str] = frozenset({"moe", "mixture"})

_KNOWN_MOE_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen2_moe", "mixtral", "deepseek_v2", "deepseek_v3",
    "olmoe", "phimoe", "jetmoe",
})


def _tokenize(name: str) -> frozenset[str]:
    """Split model name into lowercase tokens on -, _, ., space."""
    return frozenset(_re.split(r"[-_.\s]+", name.lower()))


def _infer_from_name(model_name: str) -> dict:
    """
    Last-resort inference from model name tokens and substrings.

    Returns a dict with keys:
      dtype            str | None   — e.g. "FP4", "BF16"
      is_moe           bool | None  — True if MoE signal found; None = no signal
      is_reasoning     bool | None
      extra_modalities list[str]    — e.g. ["Image", "Embedding"]
      params_b         float | None — parameter count in billions
    """
    tokens = _tokenize(model_name)
    name_lower = model_name.lower()

    # ── Dtype ────────────────────────────────────────────────────────────────
    dtype = None
    for tok, d in _NAME_DTYPE_TOKENS:
        if tok in tokens:
            dtype = d
            break
    # GGUF-style quant suffixes:  Q4_K_M, Q5_K_S, IQ3_XXS …
    if dtype is None:
        m = _re.search(r"\bq(\d)_k_[a-z]+\b", name_lower)
        if m:
            dtype = "INT4" if int(m.group(1)) <= 4 else "INT8"
        elif _re.search(r"\biq\d", name_lower):
            dtype = "INT4"

    # ── MoE ──────────────────────────────────────────────────────────────────
    is_moe: Optional[bool] = None
    if tokens & _NAME_MOE_TOKENS:
        is_moe = True
    # "235B-A22B" style (total params - active params) notation
    elif _re.search(r"\d+b-?a\d+b", name_lower):
        is_moe = True

    # ── Reasoning ────────────────────────────────────────────────────────────
    is_reasoning: Optional[bool] = None
    if tokens & _NAME_REASONING_TOKENS:
        is_reasoning = True

    # ── Modalities ───────────────────────────────────────────────────────────
    extra_modalities: list[str] = []
    if (tokens & _NAME_VISION_TOKENS
            or any(s in name_lower for s in _NAME_VISION_SUBSTR)):
        extra_modalities.append("Image")
    if tokens & _NAME_AUDIO_TOKENS:
        extra_modalities.append("Audio")
    if tokens & _NAME_EMBED_TOKENS:
        extra_modalities.append("Embedding")

    # ── Params ───────────────────────────────────────────────────────────────
    params_b: Optional[float] = None
    m2 = _re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?:[^a-z]|$)", model_name)
    if m2:
        params_b = float(m2.group(1))

    return {
        "dtype":            dtype,
        "is_moe":           is_moe,
        "is_reasoning":     is_reasoning,
        "extra_modalities": extra_modalities,
        "params_b":         params_b,
    }


_script_content_cache: dict[str, str] = {}

def _check_script_xref(model_name: str, all_profiles: list) -> tuple[bool, Optional[str]]:
    """Check if any engine script references this model name."""
    name_lower = model_name.lower()
    search_term = name_lower.replace("-", "_")
    for p, engine_label in all_profiles:
        script_path = p["script"]
        if script_path not in _script_content_cache:
            try:
                _script_content_cache[script_path] = Path(script_path).read_text().lower()
            except Exception:
                _script_content_cache[script_path] = ""
        content = _script_content_cache[script_path]
        if name_lower in content or search_term in content:
            return True, engine_label
    return False, None


def _script_model_dir(script_path: str, model_dirs: list[Path]) -> Optional[Path]:
    """Inverse of _check_script_xref: which model directory does this script launch?

    Matches on the cache directory name (models--owner--name) and on the bare
    owner/name, since hand-written profiles reference a resolved snapshot path
    rather than a repo id. Returns the longest match: `Qwen3-8B` is a substring
    of `Qwen3-8B-FP8`, and the shorter name would otherwise win arbitrarily.
    """
    try:
        content = _script_content_cache.get(script_path)
        if content is None:
            content = Path(script_path).read_text().lower()
            _script_content_cache[script_path] = content
    except Exception:
        return None

    best: Optional[Path] = None
    for d in model_dirs:
        stem = d.name
        # A short name is not evidence: generic path components match everything.
        if len(stem) < 8:
            continue
        needles = [stem.lower()]
        if stem.startswith("models--"):
            needles.append(stem[8:].replace("--", "/").lower())
        if any(n in content for n in needles):
            if best is None or len(d.name) > len(best.name):
                best = d
    return best


_DTYPE_MAP = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16",
              "float8":  "FP8",  "float4":  "FP4"}
_BYTES_PER_DTYPE = {"FP32": 4, "FP16": 2, "BF16": 2, "FP8": 1,
                    "FP4": 0.5, "INT4": 0.5, "INT8": 1}

_PIPELINE_TO_TASK = {
    "text-generation": "Text Gen", "text2text-generation": "Text Gen",
    "image-text-to-text": "Vision LLM", "visual-question-answering": "Vision LLM",
    "feature-extraction": "Embedding", "sentence-similarity": "Embedding",
    "automatic-speech-recognition": "STT", "text-to-speech": "TTS",
    "text-to-image": "Image Gen", "image-to-image": "Image Gen",
    "text-to-video": "Video Gen", "text-to-audio": "Audio Gen",
    "image-classification": "Image Class.", "audio-classification": "Audio Class.",
    "translation": "Translation", "summarization": "Summarization",
    "fill-mask": "Fill Mask", "zero-shot-classification": "Classification",
    "object-detection": "Object Detection", "image-segmentation": "Segmentation",
}

def _task_from_modalities(modalities: list[str]) -> str:
    """Derive a task label from modality list when no pipeline_tag is available."""
    if "Embedding" in modalities:
        return "Embedding"
    if "Audio" in modalities and "Image" not in modalities:
        return "Audio"
    if "Image" in modalities:
        return "Vision LLM"
    return "Text Gen"

def _detect_format(dir_path: Path, is_hf_cache: bool = False) -> str:
    """Detect model file format from directory contents."""
    scan_dir = dir_path
    if is_hf_cache:
        snaps = dir_path / "snapshots"
        if snaps.exists():
            for s in sorted(snaps.iterdir()):
                if s.is_dir():
                    scan_dir = s
                    break
    try:
        for f in scan_dir.iterdir():
            n = f.name.lower()
            if n.endswith(".safetensors") or n.endswith(".safetensors.index.json"):
                return "safetensors"
            if n.endswith(".gguf"):
                return "gguf"
        for f in scan_dir.iterdir():
            if f.name.lower().endswith(".bin"):
                return "pytorch"
    except Exception:
        pass
    return "unknown"


def _infer_from_config(config: dict, name_hints: dict) -> dict:
    """Infer dtype, MoE, reasoning, and modalities from a model's config.json + name hints.

    Returns {dtype, is_moe, is_reasoning, modalities}.
    """
    # ── Dtype ────────────────────────────────────────────────────────────────
    raw_dtype = config.get("torch_dtype", "")
    dtype = _DTYPE_MAP.get(raw_dtype, raw_dtype.upper() if raw_dtype else None)

    quant = config.get("quantization_config", {}) or {}
    qt = str(quant.get("quant_type", quant.get("quant_method", ""))).lower()
    bits = quant.get("bits", 0) or quant.get("num_bits", 0)
    if "fp4" in qt or "nvfp4" in qt:
        dtype = "FP4"
    elif "fp8" in qt:
        dtype = "FP8"
    elif "int4" in qt or bits == 4 or quant.get("load_in_4bit"):
        dtype = "INT4"
    elif "int8" in qt or bits == 8 or quant.get("load_in_8bit"):
        dtype = "INT8"

    if not dtype or dtype == "Unknown":
        dtype = name_hints["dtype"] or "Unknown"
    elif name_hints["dtype"] in ("FP4", "INT4", "FP8", "INT8") and dtype in ("FP32", "FP16", "BF16"):
        dtype = name_hints["dtype"]

    # ── Architecture / MoE ───────────────────────────────────────────────────
    archs = config.get("architectures", [])
    arch_str = " ".join(archs).lower()
    is_moe = (
        config.get("num_experts") is not None
        or config.get("num_local_experts") is not None
        or config.get("num_experts_per_tok") is not None
        or "moe" in arch_str
        or config.get("model_type", "").lower() in _KNOWN_MOE_MODEL_TYPES
        or bool(name_hints["is_moe"])
    )

    # ── Reasoning ────────────────────────────────────────────────────────────
    is_reasoning = config.get("is_thinking", False) or bool(name_hints["is_reasoning"])

    # ── Modalities ───────────────────────────────────────────────────────────
    modalities: list[str] = ["Text"]
    if (config.get("vision_config") is not None
            or "vision" in arch_str or "llava" in arch_str
            or "Image" in name_hints["extra_modalities"]):
        modalities.append("Image")
    if (config.get("audio_config") is not None
            or "audio" in arch_str or "whisper" in arch_str
            or "Audio" in name_hints["extra_modalities"]):
        modalities.append("Audio")
    if "Embedding" in name_hints["extra_modalities"]:
        modalities.append("Embedding")

    return {"dtype": dtype, "is_moe": is_moe, "is_reasoning": is_reasoning,
            "modalities": modalities, "arch_str": arch_str}


# ── Derived launch spec: attention topology and KV sizing ────────────────────
# Layer types that hold NO KV cache at all: their state is a fixed-size recurrent tensor,
# independent of context length. Mis-filing one of these as attention is what produces the
# 4-11x overestimate the naive num_hidden_layers count gives on every hybrid model here.
_KV_STATELESS_LAYER_TYPES = frozenset({"linear_attention", "mamba", "recurrent"})
# Nemotron's hybrid_override_pattern alphabet: M = Mamba, E = MLP/expert, * = attention.
# Only '*' carries KV, so len(pattern) - count('*') is a stateless count, NOT a sliding one.
_PATTERN_FULL_CHAR = "*"
_PATTERN_STATELESS_CHARS = frozenset({"M", "E"})


def _as_int(value, default: int = 0) -> int:
    """Coerce a vendor-authored config value to int, falling back instead of raising."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_attention_topology(config: dict) -> dict:
    """Classify a model's layers into full / bounded / stateless KV from its parsed config.

    WHY this exists: a naive `num_hidden_layers` KV estimate overestimates by 4-11x on every
    hybrid model on this box, because most of their layers hold no KV cache at all. A
    recommender without this classification refuses context that is actually free — an
    88-layer Nemotron carries only 8 attention layers, and a 40-layer Qwen3.6 only 10.

    There are THREE KV classes, not two:
      full      — grows with context: bytes/token x max_model_len
      bounded   — capped by a sliding window: bytes/token x sliding_window
      stateless — zero, a fixed recurrent state (linear_attention, Mamba/expert layers)

    Precedence chain, first hit wins, verified against all 17 configs present here:
      layer_types -> hybrid_override_pattern -> full_attention_interval ->
      sliding_window AND use_sliding_window -> dense.
    The order matters and is not cosmetic: Qwen3.6 and qwen3-next declare BOTH `layer_types`
    and `full_attention_interval`, and only agree by arithmetic luck (48 // 4 == 12).

    Two traps this deliberately guards:
      1. An unrecognized layer type is counted as FULL attention and reported in `warnings`,
         never silently dropped to zero. Over-reserving memory is recoverable; under-reserving
         OOMs at model load, and it is a silent wrong answer rather than a crash.
      2. `sliding_window` is only honoured when `use_sliding_window` is also truthy. Five of
         the seventeen models here declare a window while having the flag false; reading the
         window alone would collapse a 17.2 GB dense KV estimate to near zero.

    Pure: dict in, dict out. No filesystem, network, kernel meminfo or vLLM. Pool size and
    weights are the caller's parameters, not lookups — the whole phase must be verifiable
    with vLLM down.

    Returns {num_hidden_layers, full_attention_layers, bounded_kv_layers, stateless_layers,
    sliding_window, source_field, warnings}. `sliding_window` is the window that applies to
    the bounded layers, or None when no layer is bounded — a dense model's vestigial window is
    deliberately not reported, so a caller cannot multiply by it.
    """
    cfg = config if isinstance(config, dict) else {}
    # VL and nested-text models carry the transformer fields under text_config; read there.
    inner = cfg.get("text_config")
    t = inner if isinstance(inner, dict) and inner else cfg

    declared = _as_int(t.get("num_hidden_layers"))
    warns: list[str] = []
    seen_unknown: set[str] = set()

    def _warn_unknown(label: str) -> None:
        # One warning per distinct unknown type: a 40-layer model of unknown layers should
        # produce one actionable line, not forty.
        if label in seen_unknown:
            return
        seen_unknown.add(label)
        warns.append(f"unknown layer type: {label!r} — counted as full attention")

    def _result(source: str, total: int, full: int, bounded: int, stateless: int,
                window) -> dict:
        return {
            "num_hidden_layers": total,
            "full_attention_layers": full,
            "bounded_kv_layers": bounded,
            "stateless_layers": stateless,
            "sliding_window": window if bounded > 0 else None,
            "source_field": source,
            "warnings": warns,
        }

    # 1. Explicit per-layer list (Qwen3.6, qwen3-next, gpt-oss).
    layer_types = t.get("layer_types")
    if isinstance(layer_types, (list, tuple)) and layer_types:
        full = bounded = stateless = 0
        for entry in layer_types:
            name = str(entry)
            if name == "full_attention":
                full += 1
            elif "sliding" in name:
                bounded += 1
            elif name in _KV_STATELESS_LAYER_TYPES:
                stateless += 1
            else:
                _warn_unknown(name)
                full += 1
        return _result("layer_types", declared or len(layer_types), full, bounded, stateless,
                       _as_int(t.get("sliding_window")) or None)

    # 2. Nemotron-style pattern string.
    pattern = t.get("hybrid_override_pattern")
    if isinstance(pattern, str) and pattern:
        full = stateless = 0
        for ch in pattern:
            if ch == _PATTERN_FULL_CHAR:
                full += 1
            elif ch in _PATTERN_STATELESS_CHARS:
                stateless += 1
            else:
                _warn_unknown(ch)
                full += 1
        return _result("hybrid_override_pattern", declared or len(pattern), full, 0, stateless,
                       None)

    # 3. Every Nth layer is attention; the rest hold no KV.
    interval = _as_int(t.get("full_attention_interval"))
    if interval > 0:
        full = declared // interval
        return _result("full_attention_interval", declared, full, 0, declared - full, None)

    # 4. Uniformly windowed — only when the model actually enables the window.
    window = _as_int(t.get("sliding_window"))
    if window > 0 and t.get("use_sliding_window"):
        return _result("sliding_window", declared, 0, declared, 0, window)

    # 5. Dense fallback: every layer is full attention.
    return _result("dense", declared, declared, 0, 0, None)


def _kv_bytes_per_token(config: dict, kv_dtype_bytes: int = 1) -> dict:
    """Size one model's KV cache from its parsed config, split by how it scales with context.

    per_layer_bytes      = 2 (K and V) x num_key_value_heads x head_dim x kv_dtype_bytes
    full_bytes_per_token = full_attention_layers x per_layer_bytes
    bounded_bytes_total  = bounded_kv_layers x per_layer_bytes x sliding_window

    Note the deliberate asymmetry in those last two, because it is easy to misuse: the first
    is a RATE and the caller multiplies it by max_model_len; the second is already a TOTAL and
    must not be. A windowed layer holds `sliding_window` tokens whether the context is 8k or
    262k, so growing the context does not grow its cost. Stateless layers contribute nothing
    at all — they are excluded by construction in `_resolve_attention_topology`, not by
    falling through an unmatched branch, which is the bug that made the prototype accidentally
    correct.

    `head_dim` falls back to `hidden_size // num_attention_heads` (13 of the 17 models on this
    box derive it that way; only the hybrid Qwen/Nemotron families declare it). The division
    is guarded: a config with zero or no attention heads yields a head_dim of 0 rather than a
    ZeroDivisionError, because these dicts come from vendor-authored files that this codebase
    does not control (T-02-04).

    Pure: dict in, dict out. No filesystem, network, kernel meminfo or vLLM — pool size,
    weight size and context length are the caller's parameters.

    Returns {topology, num_key_value_heads, head_dim, head_dim_source, per_layer_bytes,
    full_bytes_per_token, bounded_bytes_total}.
    """
    cfg = config if isinstance(config, dict) else {}
    inner = cfg.get("text_config")
    t = inner if isinstance(inner, dict) and inner else cfg

    topology = _resolve_attention_topology(cfg)

    attention_heads = _as_int(t.get("num_attention_heads"))
    # Grouped-query attention shrinks the KV width; without it the KV head count is the
    # attention head count.
    kv_heads = _as_int(t.get("num_key_value_heads")) or attention_heads

    head_dim = _as_int(t.get("head_dim"))
    if head_dim > 0:
        head_dim_source = "explicit"
    else:
        head_dim_source = "hidden_size//num_attention_heads"
        head_dim = _as_int(t.get("hidden_size")) // attention_heads if attention_heads > 0 else 0

    per_layer_bytes = 2 * kv_heads * head_dim * _as_int(kv_dtype_bytes)

    return {
        "topology": topology,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "head_dim_source": head_dim_source,
        "per_layer_bytes": per_layer_bytes,
        "full_bytes_per_token": topology["full_attention_layers"] * per_layer_bytes,
        "bounded_bytes_total": (topology["bounded_kv_layers"] * per_layer_bytes
                                * (topology["sliding_window"] or 0)),
    }


def _kv_budget_gb(util: float, pool_gb: float, weights_gb: float,
                  overhead_gb: float = 6.0, resident_gb: float = 0.0) -> float:
    """How many GB of KV cache actually fit at a given --gpu-memory-utilization.

    WHY `resident_gb` exists — do not delete it as padding: on this GB10 the driver reports
    MemFree, not MemAvailable, so every byte the page cache is holding is charged against
    `--gpu-memory-utilization` even though the kernel would evict it on demand. This was
    measured, not assumed: at an unchanged, hand-validated 0.55 on Qwen3.6, the engine had
    25.97 GiB of KV after dropping caches and only 0.19 GiB with ~25 GB still cached, and it
    refused to start while blaming max_model_len. A budget that assumes the whole pool share
    is free will therefore recommend a utilization that works on a freshly-booted box and
    fails on a working one.

    The result is clamped at 0.0: a budget smaller than the model is "no room", never a
    negative number a caller might add to something.

    Pure: scalars in, scalar out. Pool size, weight size and resident bytes are the caller's
    parameters — reading them here would make the whole phase unverifiable with vLLM down.
    """
    return max(0.0, pool_gb * util - resident_gb - weights_gb - overhead_gb)


def _derive_launch_spec(config: dict, weights_gb: float = 0.0, pool_gb: float = 121.0,
                        kv_dtype_bytes: int = 1, overhead_gb: float = 6.0,
                        util_margin: float = 0.04, resident_gb: float = 0.0,
                        requested_context: Optional[int] = None,
                        util_floor: float = 0.10, util_cap: float = 0.95) -> dict:
    """Turn one parsed config.json into the launch numbers vLLM should be started with.

    This is the public entry point of the derived-spec work: layer classification, KV bytes
    per token, the largest context that fits, and the `--gpu-memory-utilization` to request.

        recommended_util = (weights + KV + overhead + resident) / pool + margin

    calibrated against a number a human already measured by hand: qwen3-next-80b-a3b-nvfp4 was
    tuned to 0.55 on this box, and this arithmetic independently derives 0.54. That agreement
    is the evidence the whole approach is sound — if it ever breaks, the formula is wrong, not
    the hand-measured recipe.

    The margin (default 0.04) covers allocator fragmentation and the fact that the pool is
    unified with the OS, so the derived need is a floor rather than an exact requirement.
    The 6 GB default overhead covers CUDA context, captured graphs and activations.

    Every vendor-authored and caller-supplied number is treated as untrusted: non-numeric and
    negative scalars are coerced to 0.0 and NAMED in `warnings` rather than silently zeroed,
    and both divisions are guarded, so a malformed config yields a clamped answer with a trail
    instead of a traceback. `recommended_util` is clamped into [util_floor, util_cap] because
    its consumer hands it to a real launch: an absurd config must not be able to request more
    memory than the box has.

    Warnings collected by the topology resolver are propagated rather than dropped — an
    unrecognized layer type over-reserves memory, and that decision has to stay visible at the
    only layer a caller sees.

    Pure: a dict and scalars in, a dict out. No filesystem, network, kernel meminfo or vLLM.

    Returns the sixteen keys documented in the phase interface, notably `max_model_len` (never
    above the model's declared maximum nor above what fits), `kv_gb` at that length, and
    `recommended_util`.
    """
    cfg = config if isinstance(config, dict) else {}
    inner = cfg.get("text_config")
    t = inner if isinstance(inner, dict) and inner else cfg

    sizing = _kv_bytes_per_token(cfg, kv_dtype_bytes)
    topology = sizing["topology"]
    warnings: list[str] = list(topology.get("warnings") or [])

    def _scalar(value, field: str) -> float:
        """Coerce one caller-supplied GB figure, naming a bad value instead of hiding it."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            warnings.append(f"non-numeric {field}: {value!r} — treated as 0.0")
            return 0.0
        if number != number or number in (float("inf"), float("-inf")):
            warnings.append(f"non-finite {field}: {value!r} — treated as 0.0")
            return 0.0
        if number < 0:
            warnings.append(f"negative {field}: {number} — floored at 0.0")
            return 0.0
        return number

    weights_gb = _scalar(weights_gb, "weights_gb")
    pool_gb = _scalar(pool_gb, "pool_gb")
    overhead_gb = _scalar(overhead_gb, "overhead_gb")
    resident_gb = _scalar(resident_gb, "resident_gb")

    kv_rate = sizing["full_bytes_per_token"]      # a RATE: multiply by context
    bounded_total = sizing["bounded_bytes_total"]  # already a TOTAL: do not
    declared_max_context = _as_int(t.get("max_position_embeddings"))

    # ── Largest context that fits, at the most aggressive utilization allowed ──
    if pool_gb <= 0:
        warnings.append(f"invalid pool_gb: {pool_gb} — no budget can be sized")
        max_fitting_context = 0
    elif kv_rate <= 0:
        # Nothing grows with context: an all-stateless (or empty) model is limited by what it
        # was trained for, not by memory.
        warnings.append("no full-attention layers; context is not KV-bounded")
        max_fitting_context = declared_max_context
    else:
        budget_bytes = _kv_budget_gb(util_cap, pool_gb, weights_gb, overhead_gb,
                                     resident_gb) * 1e9
        max_fitting_context = max(0, int((budget_bytes - bounded_total) // kv_rate))

    max_model_len = min(declared_max_context or max_fitting_context, max_fitting_context)

    if declared_max_context and max_fitting_context < declared_max_context:
        warnings.append(
            f"budget-limited context: {max_fitting_context} tokens fit, "
            f"model declares {declared_max_context}"
        )

    if requested_context is not None:
        requested = max(0, _as_int(requested_context))
        if requested > max_model_len:
            warnings.append(
                f"requested context {requested} exceeds the usable {max_model_len}"
            )
        elif requested > 0:
            max_model_len = requested

    kv_gb = (kv_rate * max_model_len + bounded_total) / 1e9

    if pool_gb <= 0:
        recommended_util = util_cap
    else:
        raw = (weights_gb + kv_gb + overhead_gb + resident_gb) / pool_gb + util_margin
        recommended_util = round(min(util_cap, max(util_floor, round(raw, 2))), 2)

    return {
        "topology": topology,
        "num_hidden_layers": topology["num_hidden_layers"],
        "full_attention_layers": topology["full_attention_layers"],
        "bounded_kv_layers": topology["bounded_kv_layers"],
        "stateless_layers": topology["stateless_layers"],
        "source_field": topology["source_field"],
        "kv_bytes_per_token": kv_rate,
        "bounded_bytes_total": bounded_total,
        "declared_max_context": declared_max_context,
        "max_fitting_context": max_fitting_context,
        "max_model_len": max_model_len,
        "kv_gb": kv_gb,
        "weights_gb": weights_gb,
        "overhead_gb": overhead_gb,
        "recommended_util": recommended_util,
        "warnings": warnings,
    }


def _parse_hf_model_dir(model_dir: Path, all_profiles: list = None) -> dict:
    """Parse a single HF cache model directory (models--owner--name)."""
    stem = model_dir.name
    if stem.startswith("models--"):
        tail = stem[8:]
        parts = tail.split("--", 1)
        owner = parts[0] if len(parts) > 1 else ""
        model_name = parts[1] if len(parts) > 1 else parts[0]
    else:
        owner = ""
        model_name = stem
    full_name = f"{owner}/{model_name}" if owner else model_name
    name_hints = _infer_from_name(model_name)

    # Find config.json inside snapshots/
    config: dict = {}
    snapshots_dir = model_dir / "snapshots"
    snapshot_used: Optional[Path] = None
    if snapshots_dir.exists():
        for snap in sorted(snapshots_dir.iterdir()):
            cfg_path = snap / "config.json"
            if cfg_path.exists():
                try:
                    config = json.loads(cfg_path.read_text())
                    snapshot_used = snap
                    break
                except Exception:
                    pass

    info = _infer_from_config(config, name_hints)
    dtype = info["dtype"]

    # ── Parameter count (HF cache has index files for this) ──────────────────
    params_b: Optional[float] = None
    if name_hints["params_b"] and dtype in ("FP4", "INT4", "FP8", "INT8"):
        params_b = name_hints["params_b"]
    elif snapshot_used:
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx_path = snapshot_used / idx_name
            if idx_path.exists():
                try:
                    idx = json.loads(idx_path.read_text())
                    total_bytes = idx.get("metadata", {}).get("total_size", 0)
                    if total_bytes:
                        bytes_per = _BYTES_PER_DTYPE.get(dtype, 2)
                        params_b = round(total_bytes / bytes_per / 1e9, 1)
                        break
                except Exception:
                    pass
    if params_b is None:
        params_b = name_hints["params_b"]

    # ── Size on disk (blobs dir avoids symlink double-counting) ───────────────
    blobs_dir = model_dir / "blobs"
    if blobs_dir.exists():
        try:
            size_gb = round(
                sum(f.stat().st_size for f in blobs_dir.iterdir() if f.is_file()) / 1e9, 1
            )
        except Exception:
            size_gb = _dir_size_gb(model_dir)
    else:
        size_gb = _dir_size_gb(model_dir)

    has_script, script_engine = _check_script_xref(model_name, all_profiles or [])
    fmt = _detect_format(model_dir, is_hf_cache=True)

    return {
        "name":          model_name,
        "owner":         owner,
        "full_name":     full_name,
        "dir_path":      str(model_dir),
        "dtype":         dtype,
        "params_b":      params_b,
        "model_arch":    "MoE" if info["is_moe"] else "Dense",
        "size_gb":       size_gb,
        "is_reasoning":  info["is_reasoning"],
        "has_script":    has_script,
        "script_engine": script_engine,
        "modalities":    info["modalities"],
        "source":        "hf_cache",
        "format":        fmt,
        "pipeline_tag":  None,
        "task_label":    _task_from_modalities(info["modalities"]),
        "hf_downloads":  None,
        "hf_likes":      None,
    }


def _parse_flat_model_dir(model_dir: Path, all_profiles: list = None) -> dict:
    """Parse a flat model directory (not HF cache format) that contains config.json."""
    stem = model_dir.name
    if "--" in stem:
        parts = stem.split("--", 1)
        owner = parts[0]
        model_name = parts[1]
    else:
        owner = ""
        model_name = stem
    full_name = f"{owner}/{model_name}" if owner else model_name
    name_hints = _infer_from_name(model_name)

    config: dict = {}
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        try:
            config = json.loads(cfg_path.read_text())
        except Exception:
            pass

    info = _infer_from_config(config, name_hints)
    has_script, script_engine = _check_script_xref(model_name, all_profiles or [])
    fmt = _detect_format(model_dir)

    return {
        "name":          model_name,
        "owner":         owner,
        "full_name":     full_name,
        "dir_path":      str(model_dir),
        "dtype":         info["dtype"],
        "params_b":      name_hints["params_b"],
        "model_arch":    "MoE" if info["is_moe"] else "Dense",
        "size_gb":       _dir_size_gb(model_dir),
        "is_reasoning":  info["is_reasoning"],
        "has_script":    has_script,
        "script_engine": script_engine,
        "modalities":    info["modalities"],
        "source":        "custom_dir",
        "format":        fmt,
        "pipeline_tag":  None,
        "task_label":    _task_from_modalities(info["modalities"]),
        "hf_downloads":  None,
        "hf_likes":      None,
    }


def _scan_directory(directory: Path, all_profiles: list = None) -> dict:
    """Scan a directory for models. Returns {path, is_hf_cache, models, scan_error}."""
    models = []
    is_hf_cache = False
    # A dir that will not parse is a DEFECT, not an empty result — dropping it
    # silently makes a model vanish from the UI with nothing to explain it.
    failed: list[str] = []

    if not directory.exists():
        return {"path": str(directory), "is_hf_cache": False, "models": [], "error": "Directory not found"}

    # HF cache format: contains models--* subdirs
    hf_dirs = [d for d in sorted(directory.iterdir()) if d.is_dir() and d.name.startswith("models--")]
    if hf_dirs:
        is_hf_cache = True
        for d in hf_dirs:
            try:
                models.append(_parse_hf_model_dir(d, all_profiles))
            except Exception as e:
                failed.append(d.name)
                _logger.warning("Could not parse model dir %s: %s", d, e)
    # Also scan flat model dirs (subdirs with config.json) even alongside HF cache dirs
    for d in sorted(directory.iterdir()):
        if d.is_dir() and not d.name.startswith("models--") and (d / "config.json").exists():
            try:
                models.append(_parse_flat_model_dir(d, all_profiles))
            except Exception as e:
                failed.append(d.name)
                _logger.warning("Could not parse model dir %s: %s", d, e)

    # Deduplicate: if same full_name appears from both HF cache and flat dir, keep HF cache version
    seen: dict[str, int] = {}
    deduped: list[dict] = []
    for m in models:
        key = m.get("full_name", m["name"]).lower()
        if key in seen:
            # Keep the one with more data (size_gb > 0 preferred)
            existing = deduped[seen[key]]
            if not existing.get("size_gb") and m.get("size_gb"):
                deduped[seen[key]] = m
        else:
            seen[key] = len(deduped)
            deduped.append(m)
    models = deduped

    scan_error = None
    if failed:
        scan_error = f"{len(failed)} model dir(s) failed to parse: {', '.join(failed)}"

    return {"path": str(directory), "is_hf_cache": is_hf_cache, "models": models,
            "scan_error": scan_error}

# ─── HF Metadata cache ──────────────────────────────────────────────────────

HF_META_CACHE_FILE = _APP_DIR / "hf_meta_cache.json"
_HF_META_TTL = 7 * 24 * 3600  # 7 days

def _load_hf_meta_cache() -> dict:
    if HF_META_CACHE_FILE.exists():
        try:
            return json.loads(HF_META_CACHE_FILE.read_text())
        except Exception:
            pass
    return {}

def _save_hf_meta_cache(cache: dict) -> None:
    HF_META_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    HF_META_CACHE_FILE.write_text(json.dumps(cache, indent=1))

async def _fetch_hf_model_meta(owner: str, name: str) -> dict | None:
    """Fetch model metadata from HuggingFace API. Returns cached result or fetches fresh."""
    cache = _load_hf_meta_cache()
    key = f"{owner}/{name}"
    entry = cache.get(key)
    if entry and (_time.time() - entry.get("fetched_at", 0)) < _HF_META_TTL:
        return entry
    try:
        r = await _http.get(f"https://huggingface.co/api/models/{owner}/{name}", timeout=15.0)
        if r.status_code != 200:
            return entry  # return stale cache if available
        d = r.json()
        result = {
            "pipeline_tag": d.get("pipeline_tag"),
            "tags": d.get("tags", [])[:20],
            "downloads": d.get("downloads", 0),
            "likes": d.get("likes", 0),
            "library_name": d.get("library_name"),
            "fetched_at": _time.time(),
        }
        cache[key] = result
        _save_hf_meta_cache(cache)
        return result
    except Exception:
        return entry

# ─── App ──────────────────────────────────────────────────────────────────────

_http: httpx.AsyncClient = None  # type: ignore[assignment]

@asynccontextmanager
async def _lifespan(app):
    global _http
    _http = httpx.AsyncClient(timeout=10.0)
    if APP_HOST not in _LOOPBACK_HOSTS and not _API_KEY_HASH:
        if not _allow_unauth():
            msg = (f"SECURITY WARNING: binding to {APP_HOST} with no API key set — "
                   "the management UI is open to anyone on this network. "
                   "Set an API key in Settings, or set MODEL_MANAGER_ALLOW_UNAUTH=1 to suppress this warning. "
                   "Waiting 10 seconds before accepting connections...")
            _logger.warning(msg)
            print(msg, flush=True)
            await asyncio.sleep(10)
        else:
            msg = "SECURITY NOTICE: no API key set and MODEL_MANAGER_ALLOW_UNAUTH=1 — open access acknowledged."
            _logger.warning(msg)
            print(msg, flush=True)
    drift_status = await _check_litellm_config_drift()
    if drift_status != "disabled":
        # The dgx logger's handler feeds the authenticated UI ring buffer. Emit
        # only the fixed result to stdout as well for systemd rollout verification.
        print(f"LiteLLM config drift startup result: {drift_status}", flush=True)
    alert_task = asyncio.create_task(_alert_loop())
    pin_task = asyncio.create_task(_pinned_autostart())
    _logger.info("App started on port %s", APP_PORT)
    yield
    _logger.info("App shutting down")
    alert_task.cancel()
    pin_task.cancel()
    await _http.aclose()

app = FastAPI(title="DGX Model Manager", lifespan=_lifespan)

# ── Status ────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    # Build parallel health checks for all engines + special services
    check_keys = []
    check_coros = []
    for key, eng in _ENGINES.items():
        check_keys.append(key)
        check_coros.append(service_ok(_engine_bases[key], eng.get("health_path", "/health")))
    check_keys += ["ollama", "litellm"]
    check_coros += [service_ok(OLLAMA_BASE, "/api/tags"), service_ok(LITELLM_BASE, "/v1/models")]
    results = await asyncio.gather(*check_coros)

    status = {}
    for key, ok in zip(check_keys, results):
        entry = {"ok": ok}
        if ok and key in _ENGINES:
            mp = _ENGINES[key].get("models_path")
            if mp:
                try:
                    r = await _http.get(_engine_bases[key] + mp, timeout=3.0)
                    d = r.json().get("data", [])
                    if d:
                        entry["model"] = d[0]["id"]
                except Exception:
                    pass
        status[key] = entry
    # Unified-memory snapshot for the header gauge — cheap /proc/meminfo read.
    status["memory"] = _meminfo_snapshot()
    return status


def _meminfo_snapshot() -> dict:
    vals = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0])
    except Exception as e:
        return {"error": str(e)}

    total = vals.get("MemTotal", 0) / 1024 / 1024
    available = vals.get("MemAvailable", 0) / 1024 / 1024
    used = max(total - available, 0)
    return {
        "total_gb": round(total, 1),
        "available_gb": round(available, 1),
        "used_gb": round(used, 1),
        "used_pct": round((used / total) * 100, 1) if total else 0,
        "swap_total_gb": round(vals.get("SwapTotal", 0) / 1024 / 1024, 1),
        "swap_free_gb": round(vals.get("SwapFree", 0) / 1024 / 1024, 1),
    }


async def _nvidia_compute_apps() -> dict:
    result = await _run(
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
        timeout=5,
    )
    if result.returncode != 0:
        return {"ok": False, "apps": [], "error": (result.stderr or result.stdout).strip()}

    apps = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        try:
            used_mib = int(parts[2])
        except ValueError:
            used_mib = None
        cmdline = ""
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_text(errors="ignore").replace("\0", " ").strip()
        except Exception:
            pass
        apps.append({
            "pid": pid,
            "process": parts[1],
            "used_mib": used_mib,
            "used_gb": round(used_mib / 1024, 1) if used_mib is not None else None,
            "cmd": cmdline[:280],
        })
    apps.sort(key=lambda x: x.get("used_mib") or 0, reverse=True)
    return {"ok": True, "apps": apps, "total_mib": sum(a.get("used_mib") or 0 for a in apps)}


async def _docker_model_containers() -> dict:
    result = await _run("docker", "ps", "--format", "{{json .}}", timeout=5)
    if result.returncode != 0:
        return {"ok": False, "containers": [], "error": (result.stderr or result.stdout).strip()}
    keywords = ("vllm", "ollama", "llama", "sglang", "localai", "local-ai", "comfy", "litellm", "triton", "tgi")
    containers = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        hay = " ".join(str(row.get(k, "")) for k in ("Names", "Image", "Command", "Ports")).lower()
        if not any(k in hay for k in keywords):
            continue
        containers.append({
            "id": row.get("ID", ""),
            "name": row.get("Names", ""),
            "image": row.get("Image", ""),
            "status": row.get("Status", ""),
            "ports": row.get("Ports", ""),
            "command": row.get("Command", ""),
        })
    return {"ok": True, "containers": containers}


def _parse_ollama_ps(stdout: str) -> list[dict]:
    rows = []
    for line in stdout.splitlines()[1:]:
        if not line.strip():
            continue
        parts = _re.split(r"\s{2,}", line.strip())
        if len(parts) >= 6:
            rows.append({
                "name": parts[0],
                "id": parts[1],
                "size": parts[2],
                "processor": parts[3],
                "context": parts[4],
                "until": parts[5],
            })
        elif parts:
            rows.append({"name": parts[0], "raw": line.strip()})
    return rows


async def _ollama_warm_models() -> dict:
    result = await _run("ollama", "ps", timeout=5)
    if result.returncode != 0:
        return {"ok": False, "models": [], "raw": "", "error": (result.stderr or result.stdout).strip()}
    return {"ok": True, "models": _parse_ollama_ps(result.stdout), "raw": result.stdout}


async def _k8s_vllm_deployments() -> dict:
    result = await _run("kubectl", "get", "deploy", "-n", "llm-inference", "-o", "json", timeout=8)
    if result.returncode != 0:
        return {"ok": False, "deployments": [], "error": (result.stderr or result.stdout).strip()}
    try:
        data = json.loads(result.stdout)
    except Exception as e:
        return {"ok": False, "deployments": [], "error": str(e)}
    deployments = []
    for item in data.get("items", []):
        spec = item.get("spec", {})
        status = item.get("status", {})
        tmpl = spec.get("template", {}).get("spec", {})
        containers = tmpl.get("containers", [])
        images = [c.get("image", "") for c in containers]
        name = item.get("metadata", {}).get("name", "")
        if name.startswith("prometheus-"):
            continue
        hay = (name + " " + " ".join(images)).lower()
        if "vllm" not in hay:
            continue
        deployments.append({
            "name": name,
            "replicas": spec.get("replicas", 0),
            "available": status.get("availableReplicas", 0),
            "ready": status.get("readyReplicas", 0),
            "updated": status.get("updatedReplicas", 0),
            "images": images,
        })
    return {"ok": True, "deployments": deployments}


async def _docker_label(container_name: str, label: str) -> Optional[str]:
    """Read one Docker label off a running container, or None if unset/absent."""
    result = await _run(
        "docker", "inspect", "--format", f'{{{{index .Config.Labels "{label}"}}}}',
        container_name, timeout=5)
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value if value and value != "<no value>" else None


async def _identify_active_profile(status: dict, profiles: list[dict]) -> Optional[str]:
    # Primary: the running container's own dgx.profile label — set at launch by
    # the profile script, so it identifies the profile directly rather than
    # inferring it from the served model name (which every profile aliases to
    # the same generic "vllm-active", making name-based matching order-dependent
    # and wrong whenever more than one profile matches).
    container_name = next(
        (i.get("name") for i in status.get("instances", []) if i.get("running")), None)
    if container_name:
        label = await _docker_label(container_name, "dgx.profile")
        if label:
            for p in profiles:
                if p.get("id", "").removeprefix("start_") == label:
                    return p.get("id")
    served = status.get("model") or ""
    if not served:
        return None
    served_l = served.lower()
    for p in profiles:
        try:
            content = Path(os.path.expanduser(p.get("script", ""))).read_text(errors="ignore")
        except Exception:
            content = ""
        if served in content:
            return p.get("id")
    for p in profiles:
        pid = p.get("id", "").lower().removeprefix("start_")
        pname = p.get("name", "").lower()
        if pid and (pid in served_l or served_l in pid or served_l in pname):
            return p.get("id")
    return None


@app.get("/api/warm-models")
async def get_warm_models():
    """Resource-oriented view of currently loaded/warm model runtimes."""
    vllm_profiles = _scan_profiles("vllm")
    vllm_status = await _engine_status(
        _engine_bases["vllm"], _ENGINES["vllm"].get("docker_filter", "vllm"),
        _ENGINES["vllm"].get("health_path", "/health"), _ENGINES["vllm"].get("models_path"))
    active_profile = await _identify_active_profile(vllm_status, vllm_profiles)
    nvidia, docker, ollama, k8s = await asyncio.gather(
        _nvidia_compute_apps(),
        _docker_model_containers(),
        _ollama_warm_models(),
        _k8s_vllm_deployments(),
    )
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "memory": _meminfo_snapshot(),
        "nvidia": nvidia,
        "docker": docker,
        "ollama": ollama,
        "vllm": {
            "status": vllm_status,
            "profiles": vllm_profiles,
            "active_profile": active_profile,
        },
        "kubernetes": k8s,
    }

@app.get("/api/nodeinfo")
async def get_nodeinfo():
    hostname = socket.gethostname()
    ip = _get_local_ip()
    arch = platform.machine()
    mem_gb = _get_total_memory_gb()
    ollama_port = OLLAMA_BASE.rsplit(":", 1)[-1]
    litellm_port = LITELLM_BASE.rsplit(":", 1)[-1]
    # Build services dict from engines + special services
    services = {"ollama": OLLAMA_BASE, "litellm": LITELLM_BASE}
    engine_ports = {}
    for key in _ENGINES:
        services[key] = _engine_bases[key]
        engine_ports[key + "_port"] = _engine_bases[key].rsplit(":", 1)[-1]
    return {
        "hostname": hostname,
        "ip": ip,
        "port": APP_PORT,
        "arch": arch,
        "memory_gb": mem_gb,
        # Legacy per-engine port keys for backward compat
        "sglang_port": engine_ports.get("sglang_port", ""),
        "vllm_port": engine_ports.get("vllm_port", ""),
        "ollama_port": ollama_port,
        "litellm_port": litellm_port,
        "ollama_base": OLLAMA_BASE,
        "services": services,
        "engine_ports": engine_ports,
        # Optional deep-link target for the header memory gauge (Settings-free:
        # set app.grafana_url in config.json; empty string = plain gauge).
        "grafana_url": _app_config.get("app", {}).get("grafana_url", ""),
    }

# ── Dashboards ────────────────────────────────────────────────────────────────
# Live inventory of the web UIs running on this box, consumed by the Dashboards
# tab. Unauthenticated by design, like /api/status.
#
# Discovery is two cheap listings — `ss` for host TCP listeners and `kubectl`
# for NodePort services — followed by one HTTP GET per candidate. The GET is
# what does the real filtering: a port earns a card only by answering with an
# HTML page. That separates dashboards from the many API/metrics ports on this
# host (vLLM, Ollama, node-exporter, traefik) without maintaining a port list,
# and the page's <title> supplies a name for anything the config doesn't cover.
# Ports that answer non-HTML are kept as kind="api" so the UI can offer them
# behind a toggle rather than hiding a running service outright.

_TITLE_RE = _re.compile(r"<title[^>]*>(.*?)</title>", _re.I | _re.S)

# Listeners that are never a dashboard and would waste a probe. Everything else
# has to prove itself by responding — this stays short on purpose.
_DISCOVERY_SKIP_PORTS = {22, 53, 111, 631, 6443, 10250}

# Titles too generic to name a card by — the framework's default, not the app's.
# When one of these comes back, fall through to the k8s service / process name.
_GENERIC_TITLES = {"streamlit", "dashboard", "home", "index", "login", "sign in",
                   "react app", "vite app", "document", "untitled"}

_SITES_CACHE: dict = {"at": 0.0, "payload": None}
_SITES_LOCK = asyncio.Lock()


def _resolve_site_url(site: dict, request_host: str,
                      tailnet: Optional[dict] = None) -> str:
    """Resolve one sites entry to a full URL — verbatim "url" wins, otherwise
    scheme://base:port where base is the entry's "host" → app.sites_base →
    app.host → request host. A named host goes through the "hosts" alias map
    first, then the live tailnet (a machine name → its Tailscale IP today), so
    a tailnet machine needs no hard-coded address anywhere."""
    if site.get("url"):
        return site["url"]
    named = site.get("host")
    tailnet = tailnet or {}
    if named and named not in _SITES_HOSTS and named.lower() not in tailnet:
        # An unmapped "host" still works as a literal hostname, but the key
        # exists for aliases — an unrecognised one is usually a typo or a
        # machine nobody added to the map.
        _logger.warning("Site %r uses unknown host alias %r — using it literally",
                        site.get("name", ""), named)
    host = named or _SITES_BASE or APP_HOST
    if host in _SITES_HOSTS:
        host = _SITES_HOSTS[host]
    elif named and named.lower() in tailnet:
        host = tailnet[named.lower()]
    if not host or host == "0.0.0.0":
        host = request_host or "127.0.0.1"
    return f"{site.get('scheme', 'http')}://{host}:{site.get('port')}"


def _is_loopback(addr: str) -> bool:
    a = addr.split("%")[0]
    return a.startswith("127.") or a == "::1"


def _is_wildcard(addr: str) -> bool:
    return addr in ("0.0.0.0", "::", "*", "")


def _parse_ss_listeners(text: str) -> list[dict]:
    """Parse `ss -tlnpH` rows into {addr, port, proc}. Local address is field 4;
    IPv6 arrives bracketed ([::]:8123) and wildcard binds as *:9090, both of
    which normalise to a wildcard addr. Process names are only visible for our
    own UID — root-owned listeners legitimately come back with proc="".
    """
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        addr, _, port = parts[3].rpartition(":")
        if not port.isdigit():
            continue
        addr = addr.strip("[]")
        m = _re.search(r'\(\("([^"]+)"', line)
        rows.append({"addr": "0.0.0.0" if _is_wildcard(addr) else addr,
                     "port": int(port), "proc": m.group(1) if m else ""})
    return rows


def _parse_nodeport_services(payload: dict) -> list[dict]:
    """Flatten `kubectl get svc -A -o json` down to NodePort exposures."""
    out = []
    for item in payload.get("items", []) or []:
        if item.get("kind", "Service") != "Service":
            continue
        meta = item.get("metadata", {})
        for port in item.get("spec", {}).get("ports", []) or []:
            if port.get("nodePort"):
                out.append({"port": int(port["nodePort"]),
                            "svc": meta.get("name", ""),
                            "namespace": meta.get("namespace", "")})
    return out


async def _discover_listeners() -> dict:
    r = await _run("ss", "-tlnpH", timeout=5)
    if r.returncode != 0:
        return {"ok": False, "rows": [], "error": (r.stderr or r.stdout).strip() or "ss failed"}
    return {"ok": True, "rows": _parse_ss_listeners(r.stdout), "error": ""}


_CONTROL_PLANE_LABELS = ("node-role.kubernetes.io/control-plane",
                         "node-role.kubernetes.io/master")


def _parse_k8s_link_host(payload: dict) -> str:
    """The address NodePort links should use: the control-plane node's
    InternalIP, read from the cluster itself so it follows the node wherever
    it moves. A NodePort is nominally open on every node, but this box can be
    an agent whose cross-node path to the pods does not work (GB10 → the
    controlplane-hosted pods times out), so linking a NodePort to *this* host
    produced dashboard cards that looked fine in config and never loaded."""
    best = ""
    for item in sorted(payload.get("items", []) or [],
                       key=lambda i: i.get("metadata", {}).get("name", "")):
        if item.get("kind") != "Node":
            continue
        labels = item.get("metadata", {}).get("labels", {}) or {}
        if not any(lbl in labels for lbl in _CONTROL_PLANE_LABELS):
            continue
        addrs = {a.get("type"): a.get("address")
                 for a in item.get("status", {}).get("addresses", []) or []}
        best = addrs.get("InternalIP") or addrs.get("ExternalIP") or ""
        if best:
            break
    return best


# Last control-plane address kubectl reported. A kubectl hiccup must not
# send NodePort links back to the wrong machine for one refresh.
_K8S_LINK_HOST_LAST = ""


async def _discover_nodeports() -> dict:
    global _K8S_LINK_HOST_LAST
    r = await _run("kubectl", "get", "svc,nodes", "-A", "-o", "json", timeout=8)
    if r.returncode != 0:
        return {"ok": False, "rows": [], "host": _K8S_LINK_HOST_LAST,
                "error": (r.stderr or r.stdout).strip() or "kubectl failed"}
    try:
        payload = json.loads(r.stdout)
        host = _parse_k8s_link_host(payload) or _K8S_LINK_HOST_LAST
        _K8S_LINK_HOST_LAST = host
        return {"ok": True, "rows": _parse_nodeport_services(payload), "host": host, "error": ""}
    except Exception as e:
        return {"ok": False, "rows": [], "host": _K8S_LINK_HOST_LAST, "error": str(e)}


def _build_candidates(listeners: list[dict], nodeports: list[dict],
                      k8s_host: str = "") -> dict:
    """Collapse both discovery sources into one candidate per port.

    probe_host is where *we* reach it (a wildcard bind is probed on loopback);
    bind_addr is what the browser must use — a service bound only to the tailnet
    address, like this app itself, is unreachable at 127.0.0.1 and its card has
    to link to that address rather than to the configured site base. A
    NodePort is probed and linked on k8s_host (the control-plane node) when
    one is known, for the same reason: that is where it actually answers.
    """
    excluded = _DISCOVERY_SKIP_PORTS | set(_SITES_DISCOVERY.get("exclude_ports") or [])
    forced = set(_SITES_DISCOVERY.get("include_ports") or [])
    excluded_svcs = set(_SITES_DISCOVERY.get("exclude_services") or [])
    include_loopback = bool(_SITES_DISCOVERY.get("include_loopback"))
    cands: dict[int, dict] = {}
    for row in listeners:
        port, addr = row["port"], row["addr"]
        if port in excluded and port not in forced:
            continue
        if _is_loopback(addr) and not include_loopback and port not in forced:
            continue
        c = cands.setdefault(port, {"port": port, "source": "host", "proc": "",
                                    "svc": "", "namespace": "", "bind_addr": ""})
        c["proc"] = c["proc"] or row["proc"]
        # A wildcard bind is the more permissive one — prefer it over an
        # address-specific row for the same port.
        if _is_wildcard(addr):
            c["bind_addr"] = ""
        elif not c["bind_addr"]:
            c["bind_addr"] = addr
    for row in nodeports:
        port = row["port"]
        if port in excluded and port not in forced:
            continue
        # Pop, don't skip: on a k3s node the NodePort is a real listener too, so
        # the pass above already made a candidate for it. Skipping the k8s row
        # would leave that one behind as an unlabelled duplicate card.
        if f"{row['namespace']}/{row['svc']}" in excluded_svcs or row["svc"] in excluded_svcs:
            cands.pop(port, None)
            continue
        c = cands.setdefault(port, {"port": port, "source": "k8s", "proc": "",
                                    "svc": "", "namespace": "", "bind_addr": ""})
        c["source"] = "k8s"
        c["svc"], c["namespace"] = row["svc"], row["namespace"]
        if k8s_host:
            c["bind_addr"] = k8s_host
    for c in cands.values():
        c["probe_host"] = c["bind_addr"] or "127.0.0.1"
    return cands


async def _probe_site(url: str, timeout: float) -> dict:
    """One classified GET. "ui" = answered with HTML, i.e. a page a human can
    open; "api" = answered with JSON/plain text; "down" = nothing there.
    Redirects are followed (Grafana lands on /login) and auth walls still count
    as a UI — Headlamp and Hermes both gate their pages behind one.
    """
    if _http is None:
        return {"kind": "down", "status": 0, "title": "", "url": url}
    try:
        r = await _http.get(url, timeout=timeout, follow_redirects=True)
    except Exception:
        # A plain-HTTP GET against a TLS port fails at the protocol level; the
        # one retry is what keeps HTTPS-only UIs from reading as dead.
        if url.startswith("http://"):
            try:
                r = await _http.get("https://" + url[7:], timeout=timeout, follow_redirects=True)
                url = "https://" + url[7:]
            except Exception:
                return {"kind": "down", "status": 0, "title": "", "url": url}
        else:
            return {"kind": "down", "status": 0, "title": "", "url": url}
    if r.status_code >= 400 and r.status_code not in (401, 403):
        return {"kind": "down", "status": r.status_code, "title": "", "url": url}
    ctype = r.headers.get("content-type", "").lower()
    if "html" not in ctype:
        return {"kind": "api", "status": r.status_code, "title": "", "url": url}
    title = ""
    try:
        m = _TITLE_RE.search(r.text[:8192])
        if m:
            title = _re.sub(r"\s+", " ", m.group(1)).strip()[:60]
    except Exception:
        pass
    return {"kind": "ui", "status": r.status_code, "title": title, "url": url}


def _discovered_name(cand: dict, title: str) -> str:
    """Name a card from the best evidence available: the page's own <title>,
    else the k8s service, else the listening process, else the bare port."""
    clean = title.strip()
    if clean and clean.lower() not in _GENERIC_TITLES \
            and not clean.lower().startswith("directory listing"):
        return clean
    if cand.get("svc"):
        return _re.sub(r"-(svc|service)$", "", cand["svc"])
    if cand.get("proc"):
        return cand["proc"]
    return f"Port {cand['port']}"


async def _discover_sites(request_host: str) -> dict:
    """Full inventory: discovered UIs merged with the config.json overlay.

    Overlay entries matched by port win on name/desc/group (curation beats a
    <title>); config entries with a verbatim url, or whose port is not listening,
    are still listed so a known-but-down dashboard stays visible instead of
    silently vanishing.
    """
    overlay = {}
    pinned = []
    for s in _SITES:
        if not isinstance(s, dict) or not s.get("name"):
            continue
        # A "host" entry names another machine, so its port number says nothing
        # about *this* box — overlaying it would hijack whatever happens to
        # listen on the same port locally. Always pin and probe it separately.
        if s.get("url") or s.get("host"):
            pinned.append(s)
        elif s.get("port"):
            overlay[int(s["port"])] = s

    listeners = {"ok": False, "rows": [], "error": "discovery disabled"}
    nodeports = {"ok": False, "rows": [], "host": "", "error": "disabled"}
    if _SITES_DISCOVERY.get("enabled", True):
        listeners = await _discover_listeners()
        if _SITES_DISCOVERY.get("kubernetes", True):
            nodeports = await _discover_nodeports()

    # An explicit kubernetes_host (alias or address) wins; otherwise the
    # control-plane node the cluster itself reports.
    k8s_host = _SITES_DISCOVERY.get("kubernetes_host") or nodeports.get("host") or ""
    k8s_host = _SITES_HOSTS.get(k8s_host, k8s_host)
    k8s_ports = {row["port"] for row in nodeports["rows"]}

    cands = _build_candidates(listeners["rows"], nodeports["rows"], k8s_host)
    base_host = _SITES_BASE or APP_HOST
    if not base_host or base_host == "0.0.0.0":
        base_host = request_host or "127.0.0.1"
    timeout = float(_SITES_DISCOVERY.get("probe_timeout_s", 2.0))

    ordered = sorted(cands.values(), key=lambda c: c["port"])
    probes = await asyncio.gather(*(
        _probe_site(f"http://{c['probe_host']}:{c['port']}/", timeout) for c in ordered
    ))

    sites, seen_ports = [], set()
    for cand, probe in zip(ordered, probes):
        if probe["kind"] == "down":
            continue
        port = cand["port"]
        seen_ports.add(port)
        conf = overlay.get(port, {})
        link_host = cand["bind_addr"] or base_host
        scheme = "https" if probe["url"].startswith("https://") else conf.get("scheme", "http")
        detail = (f"{cand['namespace']}/{cand['svc']}" if cand.get("svc")
                  else (cand.get("proc") or ""))
        sites.append({
            "name": conf.get("name") or _discovered_name(cand, probe["title"]),
            "desc": conf.get("desc", "") or detail,
            "group": conf.get("group", "") or ("Kubernetes" if cand["source"] == "k8s" else "Host"),
            "url": conf.get("url") or f"{scheme}://{link_host}:{port}",
            "reachable": True,
            "port": port,
            "kind": probe["kind"],
            "source": "config" if conf else cand["source"],
            "detail": detail,
        })

    # Tallied before the overlay leftovers are appended — these numbers describe
    # the sweep, and a pinned remote UI was never part of it.
    counts = {"ui": sum(1 for s in sites if s["kind"] == "ui"),
              "api": sum(1 for s in sites if s["kind"] == "api")}

    # Configured entries discovery couldn't confirm — a remote pin, or a
    # dashboard that is currently down. Probed individually so the dot is honest.
    leftovers = pinned + [s for p, s in overlay.items() if p not in seen_ports]
    if leftovers:
        tailnet = {}
        if any(s.get("host") and s["host"] not in _SITES_HOSTS for s in leftovers):
            tailnet = _tailnet_hosts(await _tailnet_status())

        def resolve(s: dict) -> str:
            # A down NodePort still belongs on the control-plane node — falling
            # back to this box's address would link it somewhere it never was.
            if (not s.get("url") and not s.get("host") and k8s_host
                    and str(s.get("port", "")).isdigit() and int(s["port"]) in k8s_ports):
                return f"{s.get('scheme', 'http')}://{k8s_host}:{s['port']}"
            return _resolve_site_url(s, request_host, tailnet)

        urls = [resolve(s) for s in leftovers]
        checks = await asyncio.gather(*(_site_reachable(u) for u in urls))
        for s, url, ok in zip(leftovers, urls, checks):
            sites.append({
                "name": s["name"], "desc": s.get("desc", ""),
                "group": s.get("group", "") or "Other", "url": url,
                "reachable": ok, "port": s.get("port"), "kind": "ui",
                "source": "config", "detail": "",
            })

    return {
        "sites": sites,
        "discovery": {
            "enabled": bool(_SITES_DISCOVERY.get("enabled", True)),
            "host": {"ok": listeners["ok"], "error": listeners["error"]},
            "kubernetes": {"ok": nodeports["ok"], "error": nodeports["error"],
                           "link_host": k8s_host},
            "candidates": len(cands),
            **counts,
        },
    }


async def _site_reachable(url: str) -> bool:
    """Best-effort probe — mirrors service_ok, but with a shorter timeout so a
    page of dead links can't slow the endpoint. Auth walls still count as up."""
    if _http is None:
        return False
    try:
        r = await _http.get(url, timeout=1.5)
        return r.status_code < 400 or r.status_code in (401, 403)
    except Exception:
        return False


@app.get("/api/sites")
async def get_sites(request: Request, refresh: int = 0):
    """Cached because a full sweep is ~40 HTTP probes; switching tabs shouldn't
    pay for that. The lock collapses concurrent callers onto one sweep."""
    ttl = float(_SITES_DISCOVERY.get("ttl_s", 30))
    async with _SITES_LOCK:
        age = _time.monotonic() - _SITES_CACHE["at"]
        if refresh or _SITES_CACHE["payload"] is None or age > ttl:
            _SITES_CACHE["payload"] = await _discover_sites(request.url.hostname or "")
            _SITES_CACHE["at"] = _time.monotonic()
            age = 0.0
    payload = dict(_SITES_CACHE["payload"])
    payload["cached_age_s"] = round(age, 1)
    return payload


# ── Tailnet ─────────────────────────────────────────────────────────────────
# `tailscale status --json` is the live source for every machine's name,
# Tailscale address, online state and current direct LAN path. The Homelab tab
# and named-host site links both read it, so neither carries addresses that a
# DHCP lease or a re-added node can silently invalidate.

_TAILNET_TTL_S = 30.0
_TAILNET_CACHE: dict = {"at": 0.0, "data": None}


async def _tailnet_status() -> Optional[dict]:
    """Cached `tailscale status --json`, or None when tailscale is unavailable."""
    now = _time.monotonic()
    if _TAILNET_CACHE["at"] and now - _TAILNET_CACHE["at"] < _TAILNET_TTL_S:
        return _TAILNET_CACHE["data"]
    data = None
    try:
        r = await _run("tailscale", "status", "--json", timeout=5)
        if r.returncode == 0:
            data = json.loads(r.stdout)
    except (OSError, ValueError):
        data = None
    _TAILNET_CACHE.update(at=now, data=data)
    return data


def _tailnet_label(peer: dict) -> str:
    """The MagicDNS name (what people type), falling back to the OS hostname —
    an iPhone reports its hostname as "localhost", its DNS label is useful."""
    dns = (peer.get("DNSName") or "").split(".")[0]
    return (dns or peer.get("HostName") or "").lower()


def _tailnet_ipv4(peer: dict) -> str:
    return next((ip for ip in peer.get("TailscaleIPs") or [] if ":" not in ip), "")


def _tailnet_peers(status: Optional[dict]) -> list[dict]:
    """Self first, then every peer, each tagged with "_self"."""
    if not status:
        return []
    out = []
    if status.get("Self"):
        out.append({**status["Self"], "_self": True})
    out += [{**p, "_self": False} for p in (status.get("Peer") or {}).values()]
    return out


def _tailnet_hosts(status: Optional[dict]) -> dict:
    """Machine name (DNS label and OS hostname, lower-cased) → Tailscale IPv4."""
    out: dict[str, str] = {}
    for p in _tailnet_peers(status):
        ip = _tailnet_ipv4(p)
        if not ip:
            continue
        for name in (_tailnet_label(p), (p.get("HostName") or "").lower()):
            if name:
                out.setdefault(name, ip)
    return out


# ── Homelab ─────────────────────────────────────────────────────────────────
# The System > Homelab tab: one row per machine with its LAN and Tailscale
# address, built live from the tailnet — never from a typed-in table, which is
# what this tab used to be and why it showed three dead LAN addresses.
#
#   LAN address  this box: the source address of its default route.
#                peers: Tailscale's current direct path (CurAddr) when it lies
#                on this box's LAN. An idle peer has no direct path, so the
#                last one seen is shown with its date instead of a guess.
#
# config.json "homelab" (all optional):
#   roles         {"machine": "role"} — matched against the MagicDNS name or
#                 the OS hostname
#   offline_days  hide unroled machines offline longer than this (default 14)
#   nodes         legacy [{name, role, local_ip, tailscale_ip}] list: its
#                 roles are honoured, and entries not on the tailnet are shown
#                 as static rows, marked as such

_HOMELAB_CFG = _app_config.get("homelab") or {}
_HOMELAB_DEFAULT_ROLES = {
    "controlplane": "k3s control plane",
    "gb10": "DGX Spark (inference)",
    "dailydriver": "Daily-driver PC",
}
_HOMELAB_SEEN_FILE = _APP_DIR / "homelab_seen.json"
_HOMELAB_SEEN_REWRITE_S = 3600


def _homelab_roles() -> dict:
    roles = dict(_HOMELAB_DEFAULT_ROLES)
    for n in _HOMELAB_CFG.get("nodes") or []:
        if isinstance(n, dict) and n.get("name") and n.get("role"):
            roles[n["name"].lower()] = n["role"]
    for k, v in (_HOMELAB_CFG.get("roles") or {}).items():
        roles[str(k).lower()] = str(v)
    return roles


async def _local_lan() -> tuple[str, Optional[ipaddress.IPv4Network]]:
    """This box's LAN address and network, from its default route."""
    try:
        r = await _run("ip", "-j", "-4", "route", "get", "1.1.1.1", timeout=3)
        route = json.loads(r.stdout)[0] if r.returncode == 0 else {}
        src, dev = route.get("prefsrc", ""), route.get("dev", "")
        if not src:
            return "", None
        r = await _run("ip", "-j", "-4", "addr", "show", "dev", dev, timeout=3)
        for iface in json.loads(r.stdout) if r.returncode == 0 else []:
            for a in iface.get("addr_info") or []:
                if a.get("local") == src:
                    return src, ipaddress.ip_network(f"{src}/{a['prefixlen']}", strict=False)
        return src, None
    except (OSError, ValueError, KeyError, IndexError):
        return "", None


def _peer_lan_ip(peer: dict, lan_net) -> str:
    """The peer's LAN address if Tailscale is talking to it directly over this
    LAN right now; "" when relayed, idle, or the path is off-LAN."""
    cur = peer.get("CurAddr") or ""
    host = cur.rpartition(":")[0] if cur.count(":") == 1 else ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return ""
    if lan_net is not None:
        return host if ip in lan_net else ""
    return host if ip.is_private and ip not in ipaddress.ip_network("100.64.0.0/10") else ""


def _read_homelab_seen() -> dict:
    try:
        return json.loads(_HOMELAB_SEEN_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _build_homelab(status: Optional[dict], self_lan: str, lan_net,
                   seen: dict, now: datetime) -> tuple[list[dict], int, bool]:
    """Rows for the tab, how many long-offline machines were hidden, and
    whether `seen` (last LAN address per machine) changed."""
    roles = _homelab_roles()
    offline_days = float(_HOMELAB_CFG.get("offline_days", 14))
    now_iso = now.isoformat(timespec="seconds")
    rows, hidden, dirty = [], 0, False
    for p in _tailnet_peers(status):
        name = _tailnet_label(p)
        if not name:
            continue
        role = roles.get(name) or roles.get((p.get("HostName") or "").lower(), "")
        online = bool(p["_self"] or p.get("Online"))
        last_seen = "" if online else (p.get("LastSeen") or "")
        if last_seen.startswith("0001-"):
            last_seen = ""
        if not online and not role and last_seen:
            try:
                age_d = (now - datetime.fromisoformat(last_seen.replace("Z", "+00:00"))).days
            except ValueError:
                age_d = 0
            if age_d > offline_days:
                hidden += 1
                continue
        live_ip = self_lan if p["_self"] else _peer_lan_ip(p, lan_net)
        prev = seen.get(name) or {}
        if live_ip:
            stale = prev.get("local_ip") != live_ip
            if not stale:
                try:
                    stale = (now - datetime.fromisoformat(prev["at"])).total_seconds() \
                        > _HOMELAB_SEEN_REWRITE_S
                except (KeyError, ValueError):
                    stale = True
            if stale:
                seen[name] = {"local_ip": live_ip, "at": now_iso}
                dirty = True
        rows.append({
            "name": name, "role": role, "os": p.get("OS") or "",
            "self": p["_self"], "online": online, "last_seen": last_seen,
            "tailscale_ip": _tailnet_ipv4(p),
            "local_ip": live_ip or prev.get("local_ip", ""),
            "local_ip_live": bool(live_ip),
            "local_ip_at": "" if live_ip else prev.get("at", ""),
            "source": "tailscale",
        })
    on_tailnet = {r["name"] for r in rows} | set(_tailnet_hosts(status))
    for n in _HOMELAB_CFG.get("nodes") or []:
        if isinstance(n, dict) and n.get("name") and n["name"].lower() not in on_tailnet:
            rows.append({
                "name": n["name"], "role": n.get("role") or "", "os": "",
                "self": False, "online": None, "last_seen": "",
                "tailscale_ip": n.get("tailscale_ip") or "",
                "local_ip": n.get("local_ip") or "", "local_ip_live": False,
                "local_ip_at": "", "source": "config",
            })
    rows.sort(key=lambda r: (not r["self"], r["online"] is not True, r["name"]))
    return rows, hidden, dirty


@app.get("/api/homelab")
async def get_homelab():
    status = await _tailnet_status()
    self_lan, lan_net = await _local_lan()
    seen = _read_homelab_seen()
    nodes, hidden, dirty = _build_homelab(status, self_lan, lan_net, seen,
                                          datetime.now(timezone.utc))
    if dirty:
        try:
            tmp = _HOMELAB_SEEN_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(seen, indent=2, sort_keys=True))
            tmp.replace(_HOMELAB_SEEN_FILE)
        except OSError as e:
            _logger.warning("Could not save %s: %s", _HOMELAB_SEEN_FILE.name, e)
    return {"nodes": nodes, "hidden": hidden,
            "source": "tailscale" if status else "config",
            "error": "" if status else "tailscale status unavailable"}


# ── Recommendations ─────────────────────────────────────────────────────────
# Layer-2 recommender: diffs the curated Spark-specific KB (recommendations.json)
# against installed vLLM profiles + live memory state. Each KB entry carries a
# `match` rule; only fired recommendations are returned, ranked by severity.

_RECOMMENDATIONS_FILE = _APP_DIR / "recommendations.json"
_MODEL_CAPABILITIES_FILE = _APP_DIR / "model_capabilities.json"
_REC_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _load_recommendations() -> dict:
    try:
        return json.loads(_RECOMMENDATIONS_FILE.read_text())
    except Exception as e:
        _logger.warning("Could not load recommendations.json: %s", e)
        return {"meta": {}, "recommendations": []}


def _load_model_capabilities() -> dict:
    try:
        return json.loads(_MODEL_CAPABILITIES_FILE.read_text())
    except Exception as e:
        _logger.warning("Could not load model_capabilities.json: %s", e)
        return {"meta": {}, "models": []}


_PARSER_NAME_RE = _re.compile(r"^[a-z0-9_.-]{1,64}$")
_PARSER_EMISSION_CONFIDENCE = {
    "recipe-proven", "template-identical-to-recipe-proven",
}


def _capability_entry(info: dict) -> dict | None:
    capabilities = _load_model_capabilities()
    rows = capabilities.get("models", []) if isinstance(capabilities, dict) else []
    if not isinstance(rows, list):
        return None

    name = info.get("name")
    name_key = name.casefold() if isinstance(name, str) else ""
    for row in rows:
        matches = row.get("matches", []) if isinstance(row, dict) else []
        if (name_key and isinstance(matches, list)
                and any(isinstance(match, str) and match.casefold() == name_key
                        for match in matches)):
            return row

    architectures = info.get("architectures", [])
    architecture = (architectures[0]
                    if isinstance(architectures, list) and architectures else None)
    architecture_key = architecture.casefold() if isinstance(architecture, str) else ""
    for row in rows:
        matches = row.get("matches", []) if isinstance(row, dict) else []
        if (architecture_key and isinstance(matches, list)
                and any(isinstance(match, str) and match.casefold() == architecture_key
                        for match in matches)):
            return row
    return None


def _capability_emission_details(
        entry: dict | None) -> tuple[str | None, str | None, tuple[str, ...]]:
    if not isinstance(entry, dict):
        return None, None, ()

    warnings = []
    values = []
    for field in ("tool_call_parser", "reasoning_parser"):
        value = entry.get(field)
        if value is not None and (not isinstance(value, str)
                                  or not _PARSER_NAME_RE.match(value)):
            warnings.append(
                f"capability map {field} is invalid; expected "
                "lowercase letters, digits, dot, underscore or hyphen (max 64)")
            value = None
        values.append(value)

    explicit_emit = entry.get("emit")
    emittable = (explicit_emit if isinstance(explicit_emit, bool)
                 else entry.get("confidence") in _PARSER_EMISSION_CONFIDENCE)
    if not emittable:
        return None, None, tuple(warnings)
    return values[0], values[1], tuple(warnings)


def _capability_emission(entry: dict | None) -> tuple[str | None, str | None]:
    tool_parser, reasoning_parser, _warnings = _capability_emission_details(entry)
    return tool_parser, reasoning_parser


def _profile_script_text(profile: dict) -> str:
    try:
        return Path(os.path.expanduser(profile.get("script", ""))).read_text()
    except Exception:
        return ""


def _eval_profile_match(match: dict, text: str) -> Optional[str]:
    """Return a per-profile 'why it fired' detail, or None if it doesn't fire."""
    mt = match.get("type")
    if mt == "script_contains_any":
        for p in match.get("patterns", []):
            if p in text:
                return f"matches '{p}'"
        return None
    if mt == "script_missing_flag":
        pats = match.get("patterns", [])
        if pats and not any(p in text for p in pats):
            return f"no {pats[0]}"
        return None
    if mt == "moe_backend_not_marlin":
        m = _re.search(r"--moe-backend\s+(\S+)", text)
        if not m:
            return None  # not a MoE profile / no explicit backend
        if any(sig in text for sig in match.get("marlin_signals", [])) or m.group(1) == "marlin":
            return None
        return f"uses --moe-backend {m.group(1)} (not marlin)"
    if mt == "script_low_util":
        m = _re.search(r"--gpu-memory-utilization\s+([0-9.]+)", text)
        if not m:
            return None
        util = float(m.group(1))
        thr = match.get("threshold", 0.6)
        return f"gpu-memory-utilization {util:g} < {thr:g}" if util < thr else None
    if mt == "script_high_num_seqs":
        m = _re.search(r"--max-num-seqs\s+(\d+)", text)
        if not m:
            return None
        seqs = int(m.group(1))
        thr = match.get("threshold", 16)
        return f"max-num-seqs {seqs} > {thr}" if seqs > thr else None
    if mt == "image_tag_suspect":
        for p in match.get("patterns", []):
            if p in text:
                return f"image references '{p}'"
        return None
    return None


@app.get("/api/recommendations")
async def get_recommendations():
    kb = _load_recommendations()
    profiles = _scan_profiles("vllm")
    scripts = {p["id"]: _profile_script_text(p) for p in profiles}
    haystack = " ".join(
        [t.lower() for t in scripts.values()]
        + [f"{p.get('id','')} {p.get('name','')}".lower() for p in profiles])

    fired = []
    for rec in kb.get("recommendations", []):
        match = rec.get("match", {})
        base = {k: rec[k] for k in
                ("id", "kind", "severity", "title", "summary", "action",
                 "sources", "confidence", "download", "apply") if k in rec}
        if match.get("type") == "model_absent":
            signals = match.get("signals", [])
            if not any(s.lower() in haystack for s in signals):
                fired.append({**base, "scope": "global",
                              "fired_for": [],
                              "detail": f"no profile serves {' / '.join(signals)}"})
            continue
        hits = [{"profile": pid, "detail": detail}
                for pid, text in scripts.items()
                if (detail := _eval_profile_match(match, text))]
        if hits:
            fired.append({**base, "scope": "profile", "fired_for": hits})

    fired.sort(key=lambda r: _REC_SEVERITY_ORDER.get(r.get("severity"), 9))
    mem = _meminfo_snapshot()
    return {
        "meta": kb.get("meta", {}),
        "state": {"available_gb": mem.get("available_gb"),
                  "total_gb": mem.get("total_gb")},
        "profiles_checked": len(profiles),
        "recommendations": fired,
    }


# Research-refresh (KB layer 3). The job fetches curated sources, runs a
# synthesis engine (Codex, ~1-2 min), and writes PROPOSED updates for review.
# It never touches the live KB — approval stays a deliberate CLI step
# (research_refresh.py --apply, then formalize each manual match rule). The UI
# only *runs research* and *shows the proposals*; it intentionally cannot apply.
_PROPOSED_FILE = _APP_DIR / "recommendations.proposed.json"
_refresh_lock = asyncio.Lock()


async def _core_research(progress_cb=None) -> dict:
    """Run the research-refresh job (blocking) and return its result dict."""
    import research_refresh
    return await asyncio.to_thread(research_refresh.research, progress_cb)


@app.get("/api/recommendations/proposed")
async def get_proposed_recommendations():
    """Return the last proposals (recommendations.proposed.json), if any."""
    try:
        data = json.loads(_PROPOSED_FILE.read_text())
    except Exception:
        return {"proposed": [], "summary": "", "exists": False}
    return {**data, "exists": True}


@app.post("/api/recommendations/refresh", dependencies=[Depends(verify_auth)])
async def refresh_recommendations():
    """Run the research-refresh job and return the proposed updates for review."""
    if _refresh_lock.locked():
        raise HTTPException(409, "A refresh is already running")
    async with _refresh_lock:
        import research_refresh
        _logger.info("Research-refresh requested (engine=%s)", research_refresh.ENGINE)
        try:
            result = await _core_research()
        except Exception as e:
            _logger.error("Research-refresh failed: %s", e)
            raise HTTPException(500, f"Refresh failed: {e}")
        props = result.get("proposed", [])
        _logger.info("Research-refresh produced %d proposal(s)", len(props))
        return {"ok": True, "engine": research_refresh.ENGINE,
                "summary": result.get("summary", ""), "proposed": props}


def _apply_rec_edit(spec: dict, text: str) -> tuple[str, bool, str]:
    """Apply a recommendation's `apply` spec to a profile script's text.

    Returns (new_text, changed, note). Edits anchor on the `--model` line
    (present in every vLLM start script and always continued with a trailing
    backslash), so inserts stay inside the docker-run argument block.
    """
    typ = spec.get("type")
    trailing_nl = "\n" if text.endswith("\n") else ""
    if typ == "add_flag":
        flag = str(spec.get("flag", "")).strip()
        if not flag:
            raise HTTPException(400, "apply.add_flag requires 'flag'")
        token = flag.split("=", 1)[0]
        if token in text:
            return text, False, f"{token} already present"
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if _re.match(r"\s*--model\b", ln):
                indent = ln[:len(ln) - len(ln.lstrip())]
                lines.insert(i + 1, f"{indent}{flag} \\")
                return "\n".join(lines) + trailing_nl, True, f"added {flag}"
        raise HTTPException(422, "No --model line to anchor the flag")
    if typ == "remove_flag":
        flag = str(spec.get("flag", "")).strip()
        if not flag or flag not in text:
            return text, False, f"{flag or 'flag'} not present"
        out = []
        for ln in text.splitlines():
            if ln.strip() in (flag, flag + " \\"):
                continue  # flag owned the whole line — drop it
            if flag in ln:
                ln = _re.sub(r"\s*" + _re.escape(flag) + r"\b", "", ln)
            out.append(ln)
        return "\n".join(out) + trailing_nl, True, f"removed {flag}"
    if typ == "set_flag":
        flag = str(spec.get("flag", "")).strip()
        value = str(spec.get("value", "")).strip()
        if not flag or not value:
            raise HTTPException(400, "apply.set_flag requires 'flag' and 'value'")
        pat = _re.compile(_re.escape(flag) + r"\s+(\S+)")
        m = pat.search(text)
        if not m:
            raise HTTPException(422, f"{flag} not found in profile")
        if m.group(1) == value:
            return text, False, f"{flag} already {value}"
        return pat.sub(f"{flag} {value}", text, count=1), True, f"{flag} -> {value}"
    raise HTTPException(400, f"Unknown apply.type '{typ}'")


@app.post("/api/recommendations/apply", dependencies=[Depends(verify_auth)])
async def apply_recommendation(req: ApplyRecRequest):
    """Apply a config/tuning rec's edit to a flagged profile script.

    Two-phase: without `confirm` it returns a unified diff for preview; with
    `confirm` it writes the script atomically (tmp + os.replace, mode 0755)."""
    kb = _load_recommendations()
    rec = next((r for r in kb.get("recommendations", []) if r.get("id") == req.id), None)
    if not rec:
        raise HTTPException(404, f"No recommendation '{req.id}'")
    spec = rec.get("apply")
    if not spec:
        raise HTTPException(400, f"Recommendation '{req.id}' has no apply action")
    prof = next((p for p in _scan_profiles("vllm") if p["id"] == req.profile), None)
    if not prof:
        raise HTTPException(404, f"No vLLM profile '{req.profile}'")
    path = Path(prof["script"])
    old = path.read_text()
    new, changed, note = _apply_rec_edit(spec, old)
    if not changed:
        return {"changed": False, "note": note, "profile": req.profile}
    diff = "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=path.name, tofile=path.name + " (proposed)"))
    if not req.confirm:
        return {"changed": True, "confirm_required": True,
                "note": note, "diff": diff, "profile": req.profile}
    tmp = path.with_suffix(path.suffix + ".apply.tmp")
    tmp.write_text(new)
    os.chmod(tmp, 0o755)
    os.replace(tmp, path)
    _logger.info("Applied rec %s to %s (%s)", req.id, path.name, note)
    return {"changed": True, "applied": True, "note": note,
            "diff": diff, "profile": req.profile}


# ── Alerting ──────────────────────────────────────────────────────────────────
# Threshold alerts, salvaged from Hermes SysEng. State comes from this app's
# own health/memory helpers — no external processes. GPU thresholds are
# deliberately skipped (too noisy on the GB10 unified pool).
#
# Configured via the optional "alerts" section of config.json (documented in
# config.example.json). Every key is optional — a missing/empty section keeps
# the previous hardcoded/env-driven behavior exactly.

_alerts_cfg: dict = _app_config.get("alerts") or {}

_ALERT_ENABLED = bool(_alerts_cfg.get("enabled", True))
_ALERT_THRESHOLDS = {
    "memory_percent": 90,    # unified-pool usage — the only trustworthy VRAM signal here
    "endpoint_failures": 2,  # core serving endpoints unhealthy at once
}
_ALERT_THRESHOLDS.update(_alerts_cfg.get("thresholds") or {})
# Only the core serving path — other registered engines are usually off by design.
_ALERT_ENDPOINTS = tuple(_alerts_cfg.get("endpoints") or ("vllm", "litellm"))
# Config wins; env var is the migration-era fallback (systemd EnvironmentFile).
_ALERT_INTERVAL_S = int(_alerts_cfg.get("interval_s")
                        or os.environ.get("ALERT_CHECK_INTERVAL", "300"))
_ALERT_COOLDOWN_S = int(_alerts_cfg.get("cooldown_s") or 1800)

# Cooldown state — wall-clock epoch timestamps persisted across restarts so a
# restart mid-incident doesn't re-fire every alert. Gitignored, best-effort I/O:
# a corrupt or missing state file must never break alerting.
_ALERT_STATE_FILE = _APP_DIR / "alert_state.json"


def _load_alert_state() -> dict[str, float]:
    try:
        data = json.loads(_ALERT_STATE_FILE.read_text())
        return {str(k): float(v) for k, v in data.items()}
    except Exception:
        return {}


def _save_alert_state() -> None:
    try:
        _ALERT_STATE_FILE.write_text(json.dumps(_last_alert_sent))
    except Exception as e:
        _logger.warning("Failed to persist alert state: %s", e)


_last_alert_sent: dict[str, float] = _load_alert_state()

# Channel configs — discord is on by default (previous behavior); extra
# channels are opt-in via config.json alerts.channels.
_ALERT_CHANNELS: dict[str, dict] = {"discord": {"enabled": True}}
for _ch_name, _ch_cfg in (_alerts_cfg.get("channels") or {}).items():
    _ALERT_CHANNELS[_ch_name] = {**_ALERT_CHANNELS.get(_ch_name, {}), **(_ch_cfg or {})}


def _resolve_discord_webhook(cfg: dict) -> str:
    """Webhook resolution order: config.json → DISCORD_WEBHOOK_URL env fallback."""
    return cfg.get("webhook_url") or os.environ.get("DISCORD_WEBHOOK_URL", "")


def _notify_discord(alert: dict, cfg: dict) -> bool:
    color = 0xFF0000 if alert.get("severity") == "critical" else 0xFFA500
    title = f"{alert['type'].upper()} - {alert.get('severity', 'warning').upper()}"
    return send_discord_alert(_resolve_discord_webhook(cfg), title, alert["message"], color)


def _notify_log(alert: dict, cfg: dict) -> bool:
    """Log-only channel — always available, useful when no webhook is set."""
    _logger.warning("ALERT [%s] %s: %s", alert.get("severity", "warning"),
                    alert["type"], alert["message"])
    return True


# Notifier registry — adding a channel (email, ntfy, …) is one entry here plus
# an optional readiness predicate below. Signature: (alert, channel_cfg) -> bool.
_ALERT_NOTIFIERS: dict = {
    "discord": _notify_discord,
    "log": _notify_log,
}

# Channels that need external config before they can deliver. Missing entry
# means "always ready" (e.g. the log channel).
_ALERT_CHANNEL_READY: dict = {
    "discord": lambda cfg: bool(_resolve_discord_webhook(cfg)),
}


def _configured_alert_channels() -> dict[str, dict]:
    """Enabled channels whose notifier is registered and ready to deliver."""
    out: dict[str, dict] = {}
    for name, cfg in _ALERT_CHANNELS.items():
        if name not in _ALERT_NOTIFIERS or not cfg.get("enabled", True):
            continue
        if not _ALERT_CHANNEL_READY.get(name, lambda c: True)(cfg):
            continue
        out[name] = cfg
    return out


async def _alert_endpoint_health() -> dict[str, bool]:
    """Health of the endpoints that matter for alerting, keyed by service name."""
    keys, coros = [], []
    for key in _ALERT_ENDPOINTS:
        if key in _ENGINES:
            keys.append(key)
            coros.append(service_ok(_engine_bases[key], _ENGINES[key].get("health_path", "/health")))
        elif key == "litellm":
            keys.append(key)
            coros.append(service_ok(LITELLM_BASE, "/v1/models"))
        elif key == "ollama":
            keys.append(key)
            coros.append(service_ok(OLLAMA_BASE, "/api/tags"))
    results = await asyncio.gather(*coros)
    return dict(zip(keys, results))


async def _collect_alerts() -> list[dict]:
    """Run threshold checks against in-process state and return active alerts."""
    alerts = []

    mem = _meminfo_snapshot()
    used_pct = mem.get("used_pct", 0)
    if used_pct > _ALERT_THRESHOLDS["memory_percent"]:
        alerts.append({
            "type": "memory_high_usage",
            "severity": "critical",
            "message": (f"Memory usage is {used_pct}% "
                        f"({mem.get('used_gb', 0)} / {mem.get('total_gb', 0)} GB)"),
        })

    health = await _alert_endpoint_health()
    failed = [k for k, ok in health.items() if not ok]
    if len(failed) >= _ALERT_THRESHOLDS["endpoint_failures"]:
        alerts.append({
            "type": "endpoint_failures",
            "severity": "critical",
            "message": f"{len(failed)} serving endpoint(s) unhealthy: {', '.join(failed)}",
        })

    return alerts


def _send_alerts(alerts: list[dict], force: bool = False) -> list[str]:
    """Route alerts to every configured notifier channel, honoring the cooldown.

    Blocking (urllib in the discord notifier) — call via asyncio.to_thread
    from async contexts.
    """
    channels = _configured_alert_channels()
    sent: list[str] = []
    if not channels:
        if alerts:
            _logger.warning("Alerts active but no alert channel is configured: %s",
                            [a["type"] for a in alerts])
        return sent
    now = _time.time()  # wall-clock so persisted cooldowns survive restarts
    for alert in alerts:
        last = _last_alert_sent.get(alert["type"], 0.0)
        if not force and last and now - last < _ALERT_COOLDOWN_S:
            continue
        delivered = False
        for name, cfg in channels.items():
            if _ALERT_NOTIFIERS[name](alert, cfg):
                delivered = True
            else:
                _logger.warning("Failed to send %s alert: %s", name, alert["type"])
        if delivered:
            _last_alert_sent[alert["type"]] = now
            sent.append(alert["type"])
            _save_alert_state()
    return sent


async def _alert_loop():
    """Periodic in-process alert check, started from _lifespan."""
    if not _ALERT_ENABLED:
        _logger.info("Alerting disabled via config (alerts.enabled=false)")
        return
    _logger.info("Alerting loop started (interval %ss, endpoints %s, channels %s)",
                 _ALERT_INTERVAL_S, ",".join(_ALERT_ENDPOINTS),
                 ",".join(_configured_alert_channels()) or "none")
    while True:
        await asyncio.sleep(_ALERT_INTERVAL_S)
        try:
            alerts = await _collect_alerts()
            if alerts:
                _logger.warning("%d alert(s) active: %s",
                                len(alerts), [a["type"] for a in alerts])
                await asyncio.to_thread(_send_alerts, alerts)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            _logger.error("Alert check failed: %s", e)


async def _core_alert_check(progress_cb=None) -> dict:
    """Run the alert threshold checks and route them to channels (force send)."""
    if progress_cb:
        progress_cb(0.15, "Collecting health signals")
    alerts = await _collect_alerts()
    if progress_cb:
        progress_cb(0.7, "Notifying channels")
    sent = await asyncio.to_thread(_send_alerts, alerts, True)
    channels = _configured_alert_channels()
    if progress_cb:
        progress_cb(1.0, "Done")
    return {
        "alerts": alerts,
        "sent": sent,
        "channels": sorted(channels),
        "webhook_configured": "discord" in channels,
    }


@app.post("/api/alerts/check", dependencies=[Depends(verify_auth)])
async def run_alert_check():
    """Manual alert check — returns active alerts; sends to Discord if configured."""
    return await _core_alert_check()


# ── Image drift ───────────────────────────────────────────────────────────────
#
# Detection only. The checker cannot mutate the cluster (tests assert it holds
# no kubectl write verbs); applying an upgrade is the manual procedure in
# ai-infra/k8s/inference/UPGRADING.md. The gap this closes is purely knowing --
# litellm ran 47 minor versions behind for months with nothing reporting it.

_image_check_lock = asyncio.Lock()


async def _core_image_check(progress_cb=None) -> dict:
    """Re-run the drift check (blocking) and route findings to alerts."""
    import image_updates
    report = await asyncio.to_thread(
        lambda: image_updates.check(progress_cb=progress_cb))
    alerts = image_updates.to_alerts(report)
    sent = await asyncio.to_thread(_send_alerts, alerts, False)
    return {**report, "alerts": alerts, "sent": sent}


@app.get("/api/images/drift")
async def get_image_drift():
    """Last drift report from disk. No network, safe to poll from the UI."""
    import image_updates
    return await asyncio.to_thread(image_updates.load_report)


@app.post("/api/images/check", dependencies=[Depends(verify_auth)])
async def run_image_check():
    """Re-run the drift check against upstream, then route findings to alerts.

    Alerts are keyed on `image_update:<deployment>:<version>`, which is also the
    cooldown key in _send_alerts, so each new release notifies once and then
    stays quiet across restarts.
    """
    if _image_check_lock.locked():
        raise HTTPException(409, "An image check is already running")
    async with _image_check_lock:
        try:
            result = await _core_image_check()
        except Exception as e:
            _logger.error("Image drift check failed: %s", e)
            raise HTTPException(500, f"Image check failed: {e}")
        outdated = [r for r in result.get("rows", []) if r.get("status") == "outdated"]
        _logger.info("Image drift check: %d outdated, %d alert(s) sent",
                     len(outdated), len(result.get("sent", [])))
        return result


# ── Agents ────────────────────────────────────────────────────────────────────
# Unified front-end for the app's on-demand background jobs. Each agent runs as a
# fire-and-forget asyncio task so a slow job (research ~1-2 min) never blocks the
# HTTP request; the UI polls GET /api/agents to read percentage completion and the
# recent-run history. History persists to agent_runs.json (runtime data, gitignored).
# Adding an agent = one entry in _AGENTS + a branch in _agent_core.

_AGENT_RUNS_FILE = _APP_DIR / "agent_runs.json"
_AGENT_HISTORY_CAP = 50


def _agent_history_file_load() -> list:
    try:
        data = json.loads(_AGENT_RUNS_FILE.read_text())
        runs = data.get("runs") if isinstance(data, dict) else data
        return [r for r in (runs or []) if isinstance(r, dict)]
    except Exception:
        return []


_agent_history: list = _agent_history_file_load()


def _agent_history_save() -> None:
    try:
        tmp = _AGENT_RUNS_FILE.with_name(_AGENT_RUNS_FILE.name + ".tmp")
        tmp.write_text(json.dumps({"runs": _agent_history}, indent=2))
        os.replace(tmp, _AGENT_RUNS_FILE)
    except Exception as e:
        _logger.warning("Failed to persist agent run history: %s", e)


def _new_agent_state() -> dict:
    return {"status": "idle", "run_id": None, "started_at": None,
            "finished_at": None, "duration_s": None, "progress": 0,
            "label": "", "summary": ""}


_AGENTS: dict = {
    "alert-check": {
        "name": "Alert check",
        "desc": "Memory + serving-endpoint health; notify channels on active alerts.",
        "lock": asyncio.Lock(), "state": _new_agent_state(),
    },
    "image-drift": {
        "name": "Image drift",
        "desc": "Compare running container images against their upstream releases.",
        "lock": _image_check_lock, "state": _new_agent_state(),
    },
    "research-refresh": {
        "name": "KB research refresh",
        "desc": "Fetch curated sources and synthesize proposed recommendation updates.",
        "lock": _refresh_lock, "state": _new_agent_state(),
    },
}

_agent_tasks: set = set()


async def _agent_core(agent_id: str, progress_cb) -> dict:
    if agent_id == "alert-check":
        return await _core_alert_check(progress_cb)
    if agent_id == "image-drift":
        return await _core_image_check(progress_cb)
    if agent_id == "research-refresh":
        return await _core_research(progress_cb)
    raise ValueError(f"Unknown agent '{agent_id}'")


def _agent_summary(agent_id: str, result: dict) -> str:
    if agent_id == "alert-check":
        alerts = result.get("alerts") or []
        if not alerts:
            return "No alerts — all checks passed."
        return (f"{len(alerts)} alert(s): "
                + "; ".join(a.get("type", "?") for a in alerts))
    if agent_id == "image-drift":
        if not result.get("ok", True):
            errs = result.get("errors") or ["unknown error"]
            return "Check failed: " + "; ".join(str(e) for e in errs)
        rows = result.get("rows") or []
        if not rows:
            return "No container images found to check."
        outdated = [r for r in rows if r.get("status") == "outdated"]
        return f"{len(outdated)} outdated of {len(rows)} image(s) checked."
    if agent_id == "research-refresh":
        props = result.get("proposed") or []
        base = (result.get("summary") or "").strip()
        return f"{len(props)} proposal(s). {base}".strip()
    return ""


def _agent_record(agent_id: str, st: dict) -> None:
    rec = {
        "agent": agent_id,
        "run_id": st.get("run_id"),
        "started_at": st.get("started_at"),
        "finished_at": st.get("finished_at"),
        "duration_s": st.get("duration_s"),
        "status": st.get("status"),
        "summary": st.get("summary", ""),
    }
    _agent_history.insert(0, rec)
    del _agent_history[_AGENT_HISTORY_CAP:]
    _agent_history_save()


async def _run_agent(agent_id: str) -> None:
    agent = _AGENTS[agent_id]
    st = agent["state"]
    iso = lambda: datetime.now(timezone.utc).isoformat()
    if st["status"] != "running":          # direct call (tests) — begin the run
        st.update(status="running", run_id=uuid.uuid4().hex[:12], started_at=iso(),
                  finished_at=None, duration_s=None, progress=0,
                  label="Starting", summary="")
    t0 = _time.monotonic()

    def cb(frac, label):
        try:
            st.update(progress=max(0, min(100, int(float(frac) * 100))),
                      label=str(label))
        except Exception:
            pass

    try:
        async with agent["lock"]:
            result = await _agent_core(agent_id, cb)
        st.update(status="ok", progress=100, label="Done",
                  summary=_agent_summary(agent_id, result))
    except asyncio.CancelledError:
        st.update(status="error", label="Cancelled", summary="run cancelled")
        raise
    except Exception as e:
        _logger.error("Agent '%s' failed: %s", agent_id, e)
        st.update(status="error", label="Failed", summary=str(e))
    st["finished_at"] = iso()
    st["duration_s"] = round(_time.monotonic() - t0, 1)
    _agent_record(agent_id, st)


@app.get("/api/agents")
async def list_agents():
    out = []
    for aid, agent in _AGENTS.items():
        st = agent["state"]
        hist = [h for h in _agent_history if h.get("agent") == aid]
        out.append({
            "id": aid,
            "name": agent["name"],
            "desc": agent["desc"],
            "running": st["status"] == "running",
            "status": st["status"],
            "progress": st["progress"],
            "label": st["label"],
            "run_id": st.get("run_id"),
            "last": hist[0] if hist else None,
            "history": hist[:10],
        })
    return {"agents": out,
            "server_time": datetime.now(timezone.utc).isoformat()}


@app.post("/api/agents/{agent_id}/run", dependencies=[Depends(verify_auth)])
async def run_agent_endpoint(agent_id: str):
    if agent_id not in _AGENTS:
        raise HTTPException(404, f"Unknown agent '{agent_id}'")
    agent = _AGENTS[agent_id]
    if agent["state"]["status"] == "running":
        raise HTTPException(409, f"{agent['name']} is already running")
    # Mark running synchronously so a fast poll sees the run before the task starts;
    # _run_agent keeps the existing run_id/started_at in that case.
    run_id = uuid.uuid4().hex[:12]
    agent["state"].update(status="running", run_id=run_id,
                          started_at=datetime.now(timezone.utc).isoformat(),
                          finished_at=None, duration_s=None, progress=0,
                          label="Starting", summary="")
    task = asyncio.create_task(_run_agent(agent_id))
    _agent_tasks.add(task)
    task.add_done_callback(_agent_tasks.discard)
    return {"ok": True, "agent": agent_id, "run_id": run_id,
            "message": f"{agent['name']} started"}


# ── Ollama ────────────────────────────────────────────────────────────────────

@app.get("/api/scriptdirs")
async def get_scriptdirs():
    return {key: str(_engine_dirs[key]) for key in _ENGINES}


@app.get("/api/ollama/models")
async def list_ollama_models():
    try:
        r = await _http.get(OLLAMA_BASE + "/api/tags")
        return r.json()
    except Exception as e:
        raise HTTPException(502, f"Ollama unreachable: {e}")


@app.post("/api/ollama/pull", dependencies=[Depends(verify_auth)])
async def pull_ollama_model(req: PullRequest):
    async def stream() -> AsyncGenerator[str, None]:
        try:
            async with httpx.AsyncClient(timeout=None) as c:
                async with c.stream(
                    "POST", OLLAMA_BASE + "/api/pull",
                    json={"name": req.name, "stream": True}
                ) as resp:
                    async for line in resp.aiter_lines():
                        if line:
                            yield f"data: {line}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield 'data: {"done":true}\n\n'

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/api/ollama/models/{name:path}", dependencies=[Depends(verify_auth)])
async def delete_ollama_model(name: str):
    try:
        r = await _http.request("DELETE", OLLAMA_BASE + "/api/delete", json={"name": name}, timeout=60.0)
        if r.status_code == 404:
            raise HTTPException(404, f"Model '{name}' not found in Ollama")
        if r.status_code not in (200, 204):
            try:
                detail = r.json()
            except Exception:
                detail = r.text
            raise HTTPException(r.status_code, detail)
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, str(e))


@app.post("/api/ollama/stop", dependencies=[Depends(verify_auth)])
async def stop_ollama_model(req: OllamaStopRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "Model name is required")
    result = await _run("ollama", "stop", name, timeout=30)
    if result.returncode != 0:
        raise HTTPException(500, (result.stderr or result.stdout or "ollama stop failed").strip())
    _logger.info("Ollama warm model stopped: %s", name)
    return {"ok": True, "output": (result.stdout + result.stderr).strip()}

# ── LiteLLM ───────────────────────────────────────────────────────────────────

@app.get("/api/litellm/models")
async def list_litellm_models():
    try:
        r = await _http.get(LITELLM_BASE + "/v1/models", timeout=5.0)
        return r.json()
    except Exception as e:
        raise HTTPException(502, str(e))


@app.get("/api/litellm/config", dependencies=[Depends(verify_auth)])
async def get_litellm_config():
    if not LITELLM_CONFIG.exists():
        return {"model_list": [], "_raw": "# config file not found"}
    raw = LITELLM_CONFIG.read_text()
    cfg = yaml.safe_load(raw) or {}
    cfg["_raw"] = raw
    return cfg


def _require_litellm_owner() -> None:
    """409 before any write when this node does not own LiteLLM (litellm.mode=off)."""
    if _litellm_mode() == "off":
        raise HTTPException(
            409, "LiteLLM is managed by another node on this install (litellm.mode=off); "
                 "change routes on the owning node.")


@app.post("/api/litellm/apply-wildcard", dependencies=[Depends(verify_auth)])
async def apply_litellm_wildcard():
    _require_litellm_owner()
    cfg = load_litellm_config()
    model_list = cfg.get("model_list", [])

    if any(m.get("model_name") == "ollama/*" for m in model_list):
        return {"ok": True, "message": "Wildcard already present"}

    # Drop any explicit ollama/ entries to avoid duplicates
    model_list = [
        m for m in model_list
        if not str(m.get("litellm_params", {}).get("model", "")).startswith("ollama/")
    ]
    model_list.append({
        "model_name": "ollama/*",
        "litellm_params": {
            "model": "ollama/*",
            "api_base": OLLAMA_BASE,
        },
    })
    cfg["model_list"] = model_list
    try:
        save_litellm_config(cfg)
    except OSError as e:
        _logger.error("Failed to write LiteLLM config: %s", e)
        raise HTTPException(500, f"Failed to save LiteLLM config: {e}")
    _logger.info("LiteLLM wildcard applied, restarting service")

    ok, detail = await _restart_litellm_backend()
    if not ok:
        _logger.error("LiteLLM restart failed after wildcard: %s", detail)
        raise HTTPException(500, f"Config saved but restart failed: {detail}")
    _logger.info("LiteLLM restarted successfully (%s)", detail)
    return {"ok": True, "message": f"Wildcard applied — LiteLLM restarted ({detail})"}


@app.post("/api/litellm/restart", dependencies=[Depends(verify_auth)])
async def restart_litellm():
    _require_litellm_owner()
    _logger.info("LiteLLM restart requested")
    ok, detail = await _restart_litellm_backend()
    if not ok:
        _logger.error("LiteLLM restart failed: %s", detail)
        raise HTTPException(500, f"Restart failed: {detail}")
    _logger.info("LiteLLM restarted successfully (%s)", detail)
    return {"ok": True, "message": detail}

# ── Shared engine helpers ─────────────────────────────────────────────────────

async def _find_container_by_port(port: int, docker_filter: str | None = None) -> Optional[str]:
    """Return the container ID listening on the given host port, or None.

    `--filter publish=` only matches *published* port mappings, so a container
    run with `--network host` (which is how vLLM runs on the GB10) is invisible
    to it despite genuinely owning the port. Fall back to a name filter.
    """
    result = await _run("docker", "ps", "--filter", f"publish={port}", "--format", "{{.ID}}", timeout=5)
    lines = result.stdout.strip().splitlines() if result.stdout.strip() else []
    if lines:
        return lines[0].strip()
    if docker_filter:
        result = await _run("docker", "ps", "--filter", f"name={docker_filter}",
                            "--format", "{{.ID}}", timeout=5)
        lines = result.stdout.strip().splitlines() if result.stdout.strip() else []
        if lines:
            return lines[0].strip()
    return None


async def _docker_stop(container_id: str) -> tuple[bool, str]:
    """Stop a container by ID, falling back to sudo if needed."""
    if not _CONTAINER_ID_RE.match(container_id):
        return False, "Invalid container ID"
    r = await _run("docker", "stop", container_id, timeout=60)
    if r.returncode == 0:
        _logger.info("Docker container %s stopped", container_id[:12])
        return True, (r.stdout + r.stderr).strip()
    r2 = await _run("sudo", "docker", "stop", container_id, timeout=60)
    if r2.returncode == 0:
        _logger.info("Docker container %s stopped (sudo)", container_id[:12])
    else:
        _logger.error("Docker stop failed for %s: %s", container_id[:12], (r2.stdout + r2.stderr).strip())
    return r2.returncode == 0, (r2.stdout + r2.stderr).strip()


async def _engine_status(base_url: str, docker_name: str,
                         health_path: str = "/health",
                         models_path: str | None = "/v1/models") -> dict:
    """Get running status, loaded model, and container info for an engine.

    Discovers all Docker containers matching docker_name and health-checks
    each on its actual published port — handles multi-instance setups
    (e.g., dual vLLM on ports 8000 + 8001).
    """
    import re as _re

    # Discover all matching containers with their published ports
    result = await _run(
        "docker", "ps", "--filter", f"name={docker_name}",
        "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}", timeout=5)

    instances = []
    for line in (result.stdout.strip().split("\n") if result.stdout.strip() else []):
        parts = line.split("\t")
        name = parts[0]
        status = parts[1] if len(parts) > 1 else ""
        ports_str = parts[2] if len(parts) > 2 else ""

        # Extract first host port from "0.0.0.0:8001->8001/tcp, ..."
        port_match = _re.search(r"0\.0\.0\.0:(\d+)->", ports_str)
        host_port = int(port_match.group(1)) if port_match else None

        inst_url = f"http://127.0.0.1:{host_port}" if host_port else base_url
        inst_running = await service_ok(inst_url, health_path)
        inst_model = None
        if inst_running and models_path:
            try:
                r = await _http.get(inst_url + models_path, timeout=3.0)
                d = r.json().get("data", [])
                if d:
                    inst_model = d[0]["id"]
            except Exception:
                pass

        instances.append({
            "name": name, "status": status, "port": host_port,
            "running": inst_running, "model": inst_model,
        })

    # No containers found — fall back to direct health check (non-Docker engine)
    if not instances:
        running = await service_ok(base_url, health_path)
        model = None
        if running and models_path:
            try:
                r = await _http.get(base_url + models_path, timeout=3.0)
                d = r.json().get("data", [])
                if d:
                    model = d[0]["id"]
            except Exception:
                pass
        if not running:
            state = "stopped"
        elif models_path is None or model:
            state = "serving"
        else:
            state = "loading"
        return {"running": running, "model": model, "state": state,
                "container_info": "", "instances": []}

    # Aggregate: running if ANY instance is healthy
    any_running = any(i["running"] for i in instances)
    primary_model = next((i["model"] for i in instances if i["running"] and i["model"]), None)
    legacy_info = "\n".join(f"{i['name']}\t{i['status']}" for i in instances)

    # Readiness: a container being up ("running") is not the same as the model
    # being loaded — vLLM weight-load takes minutes, during which /v1/models is
    # empty. Surface a tri-state so the UI can show "Loading…" vs "Serving".
    if models_path is None:      # engines w/o a models endpoint: health == ready
        state = "serving" if any_running else "loading"
    elif primary_model:
        state = "serving"
    else:
        state = "loading"

    return {
        "running": any_running,
        "model": primary_model,
        "state": state,
        "container_info": legacy_info,
        "instances": instances,
    }


def _extract_port(url: str) -> int:
    """Extract port number from a URL like http://host:port or http://host:port/path."""
    try:

        parsed = urlparse(url)
        if parsed.port:
            return parsed.port
    except Exception:
        pass
    raise ValueError(f"Cannot extract port from URL: {url}")


async def _engine_stop(base_url: str, engine_name: str, docker_filter: str | None = None) -> dict:
    """Stop the Docker container for an engine by its configured port."""
    try:
        port = _extract_port(base_url)
    except ValueError:
        raise HTTPException(400, f"Invalid {engine_name} URL — cannot determine port from '{base_url}'")
    cid = await _find_container_by_port(port, docker_filter)
    if not cid:
        raise HTTPException(404, f"No container found listening on {engine_name} port — already stopped?")
    ok, output = await _docker_stop(cid)
    return {"ok": ok, "output": output}


# ── Executor-budget footprint (Phase 05-01) ──────────────────────────────────
# vLLM reserves `--gpu-memory-utilization × MemTotal` up front, whatever the weights
# or the context. So a vLLM profile's footprint is THAT number, read from the script
# it will actually run — never a weights estimate. Measured 2026-10-18: generated
# headers declared 20 GiB for scripts that launch at util 0.75 (≈91 GiB), and admission
# admitted them on the header.

_HEADER_DRIFT_WARN_GIB = 5.0


def _script_util(text: str) -> Optional[float]:
    """The `--gpu-memory-utilization` a script launches with by default, or None.

    A literal flag wins; otherwise the default baked into a
    `${VLLM_GPU_MEMORY_UTILIZATION:-N}` placeholder (generated scripts, and hand
    scripts like flash-next's `GPU_MEM="${VLLM_GPU_MEMORY_UTILIZATION:-0.76}"`).
    Anything outside (0, 1] is treated as unparseable rather than trusted.
    """
    util = _parse_script_flags(text).get("util")
    if isinstance(util, bool) or not isinstance(util, (int, float)):
        util = _parse_templated_defaults(text).get("gpu_memory_utilization")
    if isinstance(util, bool) or not isinstance(util, (int, float)):
        return None
    return float(util) if 0 < util <= 1 else None


def _profile_footprint_gib(profile: dict, override_env: Optional[dict] = None,
                           mem_total_gib: Optional[float] = None
                           ) -> tuple[Optional[float], str]:
    """(GiB this launch will reserve, source) — or (None, "unknown").

    Precedence, most authoritative first:
      override-util  a VLLM_GPU_MEMORY_UTILIZATION override the script actually reads
      script-util    the script's own default util (literal flag or placeholder)
      recipe-util    a recipe-backed script's run-recipe YAML util
      header         the `# VRAM:` comment (GiB) — llama.cpp, or no util anywhere
    A context-only override never changes the footprint: vLLM reserves util × total
    regardless of --max-model-len (a context that does not fit fails engine init; it
    does not overcommit the pool).
    """
    total = mem_total_gib if mem_total_gib is not None else _mem_total_gib()
    try:
        text = Path(os.path.expanduser(profile.get("script", ""))).read_text(errors="ignore")
    except Exception:
        text = ""
    code = _script_code(text)
    override = (override_env or {}).get("VLLM_GPU_MEMORY_UTILIZATION")
    # Only an override the script actually reads moves the reservation; a legacy
    # script that ignores the env var still launches at its own util.
    if override is not None and "VLLM_GPU_MEMORY_UTILIZATION" in code:
        try:
            util = float(override)
        except (TypeError, ValueError):
            util = None
        if util and 0 < util <= 1:
            return round(util * total, 1), "override-util"
    util = _script_util(text)
    if util:
        return round(util * total, 1), "script-util"
    recipe = _parse_launch_script(text).get("recipe") if code.strip() else ""
    if recipe:
        try:
            r_util = _recipe_util(recipe)
        except Exception:
            r_util = None
        if isinstance(r_util, (int, float)) and not isinstance(r_util, bool) \
                and 0 < r_util <= 1:
            return round(float(r_util) * total, 1), "recipe-util"
    header = profile.get("vram_gb")
    if isinstance(header, (int, float)) and not isinstance(header, bool):
        return float(header), "header"
    return None, "unknown"


async def _running_profile_vram_credit(engine_key: str, profiles: list) -> tuple[float, str]:
    """VRAM (GiB) to credit back for the profile currently running on an engine.

    A new profile's start script does `docker rm -f <container>`, so whatever is
    running now will be torn down and its unified memory freed before the new one
    loads. A running engine's real footprint is unmeasurable on the GB10 (see
    _get_available_memory_gib), so the credit is the footprint of the profile the
    running container NAMES in its own `dgx.profile` label (set at launch).

    Fail closed (05-02): an unlabeled container, or a label naming no known profile,
    earns NO credit. Matching the served model name was a guess — every profile
    aliases `vllm-active`, so the "match" was whichever profile came first — and a
    guessed credit can admit a launch the pool cannot hold. A label hit is final: if
    that profile's footprint is unknown the credit is 0, never another profile's.
    Returns (credit, profile_id) — profile_id is "" when nothing was identified.
    """
    eng = _ENGINES.get(engine_key)
    if not eng:
        return 0.0, ""
    try:
        status = await _engine_status(
            _engine_bases[engine_key], eng.get("docker_filter", engine_key),
            eng.get("health_path", "/health"), eng.get("models_path"))
    except Exception:
        return 0.0, ""
    if not status.get("running"):
        return 0.0, ""
    container_name = next(
        (i.get("name") for i in status.get("instances", []) if i.get("running")), None)
    if not container_name:
        return 0.0, ""
    label = await _docker_label(container_name, "dgx.profile")
    if not label:
        _logger.warning("Reclaim credit: %s is running WITHOUT a dgx.profile label — "
                        "no credit (fail closed)", container_name)
        return 0.0, ""
    match = next((p for p in profiles if p["id"].removeprefix("start_") == label), None)
    if match is None:
        _logger.warning("Reclaim credit: %s carries dgx.profile=%s, which names no "
                        "known profile — no credit", container_name, label)
        return 0.0, ""
    gib = _profile_footprint_gib(match)[0]
    return (gib or 0.0), match["id"]


# Safety margin (GiB) reserved for the OS and other services on the unified pool.
_VRAM_SAFETY_MARGIN_GIB = 8

# Minimum projected headroom (GiB, on top of the safety margin) required to admit a
# profile whose VRAM need is unknown (no `# VRAM:` header). We cannot math an
# unmetered launch, so instead of skipping the check we refuse to launch onto a
# nearly-full pool — the case that actually hangs the box.
_VRAM_UNKNOWN_MIN_HEADROOM_GIB = 24


async def _other_running_engines(exclude_key: str) -> list[str]:
    """Names of OTHER engines currently holding the unified pool.

    Their footprint is already reflected in MemAvailable (so the admission math
    stays correct without crediting them), but naming them tells the user which
    engine to stop — the admission failure often means a *different* engine is
    occupying memory, not that this engine's model is too big. Checked only on
    the rejection path; probes run concurrently.
    """
    async def _running(key: str) -> Optional[str]:
        eng = _ENGINES.get(key, {})
        try:
            status = await _engine_status(
                _engine_bases[key], eng.get("docker_filter", key),
                eng.get("health_path", "/health"), eng.get("models_path"))
        except Exception:
            return None
        return eng.get("name", key) if status.get("running") else None

    others = [k for k in _ENGINES if k != exclude_key]
    names = await asyncio.gather(*(_running(k) for k in others))
    return [n for n in names if n]


async def _other_engines_note(engine_key: str) -> str:
    """A trailing sentence naming other running engines, or '' if none."""
    try:
        running = await _other_running_engines(engine_key)
    except Exception:
        return ""
    if not running:
        return ""
    return (f" Note: {', '.join(running)} {'is' if len(running) == 1 else 'are'} "
            f"also running and holding the shared pool — stopping it frees memory.")


# ── Launch lock + in-flight reservations (05-02) ─────────────────────────────
# `_engine_start` returns as soon as the launch script is spawned, but the engine's
# memory appears over the next 1–5 minutes. A mutex around admission → Popen alone
# would let a second start, a second later, pass admission against a MemAvailable the
# first launch has not consumed yet. So each launch also leaves a RESERVATION that
# other engines' admissions subtract until the launch settles (healthy, dead, or TTL).
# DMM runs one uvicorn worker (`uvicorn.run(app, ...)`, no `workers=`), so an
# in-process asyncio lock is the whole story; more workers would need a file lock.

_LAUNCH_LOCK = asyncio.Lock()
_INFLIGHT_TTL_S = 15 * 60
_INFLIGHT: dict[str, dict] = {}       # engine_key -> pending launch
_LAST_LAUNCH: dict[str, dict] = {}    # engine_key -> last settled verdict


def _launch_container(engine_key: str) -> str:
    """The container every profile of this engine runs as (`docker rm -f` target)."""
    return f"{engine_key}_node"


def _reserved_gib(exclude_key: str) -> float:
    """GiB promised to OTHER engines' launches that have not settled yet.

    Deliberately conservative: a half-loaded launch has already taken some of its
    memory out of MemAvailable, so subtracting the full reservation double-counts
    that part. Over-refusing for a few minutes is the safe direction.
    """
    return sum(float(e.get("gib") or 0.0) for k, e in _INFLIGHT.items() if k != exclude_key)


def _exit_cause(exit_code: Optional[int], oom_killed: Optional[bool]) -> str:
    """Plain-language reading of a dead container's State."""
    if oom_killed:
        return "killed by the kernel OOM killer (State.OOMKilled=true)"
    if exit_code == 137:
        return ("SIGKILL (exit 137) without OOMKilled: `docker kill`/`rm -f`, or a "
                "host-level kill — check `journalctl -k` for oom-kill lines")
    if exit_code == 139:
        return "segmentation fault (exit 139)"
    if exit_code == 143:
        return "SIGTERM (exit 143): stopped by docker stop or a replacement launch"
    if exit_code not in (None, 0):
        return f"engine exited with code {exit_code} — see the load log for the error"
    if exit_code == 0:
        return "engine exited cleanly (code 0) before becoming healthy"
    return "engine stopped before becoming healthy"


def _finish_launch(engine_key: str, verdict: dict) -> None:
    """Release a reservation and record why. Idempotent."""
    entry = _INFLIGHT.pop(engine_key, None)
    record = {**verdict,
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if entry:
        record.setdefault("profile", entry.get("profile"))
        record.setdefault("gib", entry.get("gib"))
    _LAST_LAUNCH[engine_key] = record
    _logger.info("Launch on %s settled: %s", engine_key, record)


async def _settle_launch(engine_key: str, entry: dict) -> Optional[dict]:
    """A verdict for a pending launch, or None while it is still loading."""
    if _time.monotonic() - entry["started"] > _INFLIGHT_TTL_S:
        return {"result": "timeout",
                "detail": f"not healthy after {_INFLIGHT_TTL_S // 60} min — reservation "
                          f"released; check the load log"}
    proc = entry.get("proc")
    try:
        state = await _container_state(entry["container"])
    except Exception:
        state = {"exists": False}
    fresh = state.get("exists") and state.get("id") != entry.get("prior_id")
    if fresh and state.get("status") in ("exited", "dead"):
        code, oom = state.get("exit_code"), state.get("oom_killed")
        return {"result": "failed", "exit_code": code, "oom_killed": oom,
                "cause": _exit_cause(code, oom)}
    if fresh and state.get("status") == "running":
        eng = _ENGINES.get(engine_key, {})
        if await service_ok(_engine_bases.get(engine_key, ""),
                            eng.get("health_path", "/health")):
            return {"result": "ready"}
    rc = proc.poll() if proc is not None and hasattr(proc, "poll") else None
    if rc not in (None, 0) and not fresh:
        return {"result": "failed", "exit_code": None, "oom_killed": None,
                "cause": f"launch script exited {rc} before starting a container — "
                         f"see {entry.get('log_path')}"}
    return None


async def _prune_inflight() -> None:
    """Settle every pending launch that has finished one way or the other."""
    for key, entry in list(_INFLIGHT.items()):
        verdict = await _settle_launch(key, entry)
        if verdict is not None and _INFLIGHT.get(key) is entry:
            _finish_launch(key, verdict)


def _launch_status(engine_key: str) -> dict:
    """The JSON-safe launch state /status exposes."""
    entry = _INFLIGHT.get(engine_key)
    pending = None
    if entry:
        pending = {"profile": entry["profile"], "gib": entry["gib"],
                   "since": entry["since"],
                   "elapsed_s": round(_time.monotonic() - entry["started"], 1)}
    return {"in_flight": pending, "last": _LAST_LAUNCH.get(engine_key)}


async def _vram_admission_check(engine_key: str, profile: dict, force: bool,
                                scan_fn=None) -> None:
    """Reject a profile launch that would overcommit the GB10 unified-memory pool.

    GB10 reasoning: GPU and system RAM share one ~121.6 GiB pool and nvidia-smi
    can't report memory here, so we admit based on /proc/meminfo MemAvailable
    plus a "reclaim credit" for the profile about to be torn down and replaced
    by this one (its start script runs `docker rm -f` first). Engine-generic:
    works for any engine in _ENGINES.

    `profile["vram_gb"]` is the launch's footprint in GiB, already resolved by
    `_profile_footprint_gib` (`_engine_start` does that); every quantity compared
    here — MemAvailable, the reclaim credit, the margin — is GiB too.
    `profile["footprint_source"]`, when present, says where the number came from.
    """
    if force:
        _logger.warning("VRAM admission check SKIPPED (force=true) for profile '%s'",
                        profile.get("id"))
        return
    vram = profile.get("vram_gb")
    source = profile.get("footprint_source")
    profiles = scan_fn() if scan_fn else _scan_profiles(engine_key)
    available = _get_available_memory_gib()
    credit, credit_id = await _running_profile_vram_credit(engine_key, profiles)
    reserved = _reserved_gib(engine_key)
    projected = available + credit - reserved
    margin = _VRAM_SAFETY_MARGIN_GIB
    reserved_note = (f", minus {reserved:.0f} GiB reserved for launches still loading on "
                     f"{', '.join(k for k in _INFLIGHT if k != engine_key)}"
                     if reserved else "")
    if vram is None:
        # Unknown need: can't math it, but still refuse to launch onto a
        # nearly-full pool. Require a healthy headroom floor above the margin.
        headroom = projected - margin
        if headroom < _VRAM_UNKNOWN_MIN_HEADROOM_GIB:
            credit_note = (f"{credit:.0f} GiB reclaimed from running profile '{credit_id}'"
                           if credit else "no reclaimable running profile identified")
            raise HTTPException(
                409,
                f"Refusing to start '{profile.get('id')}': it declares no VRAM "
                f"footprint (no parseable --gpu-memory-utilization and no '# VRAM: NN' "
                f"header), and only "
                f"{headroom:.0f} GiB of unified memory headroom is projected available "
                f"({available:.0f} GiB free + {credit_note}{reserved_note}, minus a "
                f"{margin} GiB safety margin) — below the {_VRAM_UNKNOWN_MIN_HEADROOM_GIB} GiB floor "
                f"required for an unmetered launch."
                f"{await _other_engines_note(engine_key)} Pass force=true to override.")
        _logger.warning(
            "Profile '%s' has no VRAM metadata — admitted on %.0f GiB headroom floor; "
            "add a '# VRAM: NN' header for a precise check",
            profile.get("id"), headroom)
        return
    if vram > projected - margin:
        credit_note = (f"{credit:.0f} GiB reclaimed from running profile '{credit_id}'"
                       if credit else
                       "no running profile could be identified, so a conservative "
                       "0 GiB reclaim credit was used")
        source_note = f" [{source}]" if source else ""
        raise HTTPException(
            409,
            f"Insufficient unified memory to start '{profile.get('id')}': needs "
            f"{vram:g} GiB{source_note} but only {projected:.0f} GiB is projected "
            f"available ({available:.0f} GiB free + {credit_note}{reserved_note}), "
            f"and {margin} GiB "
            f"is held back as an OS/services safety margin."
            f"{await _other_engines_note(engine_key)} Pass force=true to override.")


def _launch_argv(script: str, safe_id: str) -> list[str]:
    """Wrap a profile launch so it OUTLIVES this service.

    DMM runs as a systemd --user unit, and a profile script spawned with plain Popen
    lands in dgx-model-manager.service's cgroup. systemd's default
    KillMode=control-group then takes every one of those children down on `systemctl
    --user restart dgx-model-manager` — including a `docker run` client in the
    foreground, which stops the container it is attached to. Observed 2026-08-18: a
    routine restart to pick up new code stopped a vllm_node that had been serving for
    25 hours (clean exit 0, ~4 min outage). start_new_session=True does NOT help; it
    detaches the session, not the cgroup.

    `systemd-run --user --scope` puts the launch in its own transient scope, a sibling
    of this service rather than a child, so a restart or crash-loop of DMM cannot reach
    it. Verified: the scope's cgroup is .../app.slice/<unit>.scope.

    Falls back to a bare `bash` when systemd-run is unavailable (non-systemd host, no
    session bus). That restores the old fragile behavior rather than failing the launch
    — a manager that cannot start a model is worse than one whose restarts are unsafe.
    """
    if not shutil.which("systemd-run"):
        _logger.warning("systemd-run not found — launching in DMM's own cgroup; a DMM "
                        "restart will kill this engine")
        return ["bash", script]
    # Unit names must be unique per launch: a lingering scope from a previous start of
    # the same profile would otherwise collide and fail the launch.
    unit = f"dmm-{safe_id}-{int(_time.time())}"[:200]
    return [
        "systemd-run", "--user", "--scope", "--quiet",
        # --collect reaps the scope if the script exits non-zero; without it a failed
        # launch leaves a dead unit that blocks nothing but clutters `systemctl --user`.
        "--collect", f"--unit={unit}",
        "bash", script,
    ]


def _llamacpp_recipes() -> dict:
    """The llama.cpp quant ladder from config.json, or {} if unconfigured.

    Read live rather than cached at import: editing config.json is how the ladder is
    tuned, and a restart-to-see-it loop is how stale recipes get launched by mistake.
    """
    try:
        cfg = json.loads(_CONFIG_FILE.read_text())
    except Exception:
        return {}
    return cfg.get("llamacpp", {}).get("recipes", {}) or {}


def _override_int(lo: int, hi: int | None = None):
    def _check(value):
        if isinstance(value, bool) or not isinstance(value, (int, str, float)):
            raise HTTPException(400, f"expected an integer in {lo}..{hi or '∞'}")
        try:
            ival = int(str(value).strip())
        except (TypeError, ValueError):
            raise HTTPException(400, f"expected an integer in {lo}..{hi or '∞'}, "
                                     f"got {value!r}")
        if ival < lo or (hi is not None and ival > hi):
            raise HTTPException(400, f"expected an integer in {lo}..{hi or '∞'}, got {ival}")
        return str(ival)
    return _check


def _override_float(lo: float, hi: float):
    def _check(value):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise HTTPException(400, f"expected a number in {lo}..{hi}")
        try:
            fval = float(str(value).strip())
        except (TypeError, ValueError):
            raise HTTPException(400, f"expected a number in {lo}..{hi}, got {value!r}")
        if not (lo <= fval <= hi):
            raise HTTPException(400, f"expected a number in {lo}..{hi}, got {fval}")
        return repr(fval)
    return _check


# Allow-list of NAMES, never a prefix match and never pass-through: these values arrive in
# an HTTP body and land in a bash script's environment, then in docker argv. The bounds
# reuse `_derive_launch_spec`'s own util_floor/util_cap rather than inventing new numbers —
# two sources of truth for the same clamp is how they drift apart.
_UTIL_FLOOR = 0.10
_UTIL_CAP = 0.95
_OVERRIDE_ENV: dict[str, tuple[str, object]] = {
    "max_model_len": ("VLLM_MAX_MODEL_LEN", _override_int(1)),
    "gpu_memory_utilization": ("VLLM_GPU_MEMORY_UTILIZATION",
                               _override_float(_UTIL_FLOOR, _UTIL_CAP)),
    "max_num_seqs": ("VLLM_MAX_NUM_SEQS", _override_int(1, 256)),
}


def _collect_overrides(raw: dict | None) -> dict:
    """Drop the fields the user left blank. The pure request-body builder.

    The profile card sends one input per override; an empty or whitespace-only box means
    "use the derived default", which must be expressed as the key being ABSENT, not as an
    empty string (an empty string is a validation error, and the derived default lives in
    the script's own `${VAR:-N}` placeholder). The browser applies the same rule before
    sending; this is the server-side half of the pair, so a hand-rolled client cannot make
    a blank field mean something different.
    """
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in raw.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        out[key] = value.strip() if isinstance(value, str) else value
    return out


def _resolve_overrides(overrides: dict | None) -> dict[str, str]:
    """Validate an untrusted override map into env-ready strings, or raise 400."""
    if isinstance(overrides, dict):
        overrides = _collect_overrides(overrides)
    if not overrides:
        return {}
    if not isinstance(overrides, dict):
        raise HTTPException(400, "overrides must be an object")
    accepted = ", ".join(sorted(_OVERRIDE_ENV))
    resolved: dict[str, str] = {}
    for key, value in overrides.items():
        if key not in _OVERRIDE_ENV:
            raise HTTPException(400, f"Unknown override '{key}'; accepted: {accepted}")
        if value is None:
            continue
        env_name, validator = _OVERRIDE_ENV[key]
        try:
            resolved[env_name] = validator(value)
        except HTTPException as exc:
            raise HTTPException(400, f"Invalid override '{key}': {exc.detail}")
    return resolved


_GENERATED_FROM_MARKER = "# Auto-generated by DGX Model Manager from:"

# ─── Legacy-script flag parsing (04-03) ───────────────────────────────────────
# Deliberately NOT a bash parser (04-RESEARCH §"Don't Hand-Roll"): a regex that
# only recognises a literal numeric token, and reports `unparseable` for
# everything else. Guessing at `--max-model-len "$CTX"` would render a number the
# script does not actually use, which is worse than admitting we cannot tell.
UNPARSEABLE = "unparseable"

_FLAG_KEYS = {
    "--max-model-len": "max_model_len",
    "--gpu-memory-utilization": "util",
    "--max-num-seqs": "max_num_seqs",
}

# `--flag N`, `--flag=N` or `--flag "N"`. The value group is captured loosely and
# validated afterwards so a non-numeric token is *seen* (and marked unparseable)
# rather than silently skipped, which would look identical to "flag absent".
_FLAG_RE = _re.compile(
    r"(?<![\w-])(--max-model-len|--gpu-memory-utilization|--max-num-seqs)"
    r"(?:\s*=\s*|\s+)(\S+)"
)
_NUM_RE = _re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


def _parse_script_flags(text: str) -> dict:
    """Extract the three launch flags from arbitrary script text.

    Returns `{max_model_len, util, max_num_seqs}` where each value is an int, a
    float, or the string `UNPARSEABLE`. A flag is unparseable when it is absent,
    when its token is not a bare literal number (`$VAR`, `$(...)`, an array
    element, a quoted expansion), or when it appears twice with different values.
    """
    seen: dict[str, list] = {key: [] for key in _FLAG_KEYS.values()}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            continue
        for flag, token in _FLAG_RE.findall(line):
            key = _FLAG_KEYS[flag]
            token = token.strip().strip("\"'")
            if not _NUM_RE.match(token):
                seen[key].append(UNPARSEABLE)
                continue
            seen[key].append(float(token) if "." in token else int(token))

    out = {}
    for key, values in seen.items():
        if not values or UNPARSEABLE in values or len(set(values)) > 1:
            out[key] = UNPARSEABLE
        else:
            out[key] = values[0]
    return out


# The default baked into a `${VLLM_X:-N}` placeholder. Kept SEPARATE from
# `_parse_script_flags`: there, `${VAR:-N}` is correctly `unparseable`, because that
# verdict drives classification and the read-only branch, and the flag genuinely is not a
# literal. But the number is right there in the text, and a parameterized card was showing
# the word "script default" — truncated to "script defau" by a 110px input — where every
# other card shows a grey number. Placeholders only; nothing here feeds classification.
_TEMPLATED_DEFAULT_RE = _re.compile(r"\$\{(VLLM_[A-Z0-9_]+):-([0-9]+(?:\.[0-9]+)?)\}")

# env var → the `data-override` name the card uses, so the two cannot drift apart.
_ENV_TO_OVERRIDE_KEY = {env: key for key, (env, _v) in _OVERRIDE_ENV.items()}


def _parse_templated_defaults(text: str) -> dict:
    """`{override_key: number}` for each `${VLLM_X:-N}` with a literal default.

    Only the three keys the card can override are reported, and a var whose default is
    absent or non-numeric (`${VLLM_MAX_MODEL_LEN:-$CTX}`) is simply omitted — an absent
    placeholder is honest, a guessed one is not.
    """
    out: dict = {}
    for raw_line in (text or "").splitlines():
        if raw_line.strip().startswith("#"):
            continue
        for env_name, token in _TEMPLATED_DEFAULT_RE.findall(raw_line):
            key = _ENV_TO_OVERRIDE_KEY.get(env_name)
            if key is None:
                continue
            value = float(token) if "." in token else int(token)
            # A var templated twice with different defaults is ambiguous; show neither.
            if key in out and out[key] != value:
                out[key] = None
            else:
                out.setdefault(key, value)
    return {k: v for k, v in out.items() if v is not None}


_PLACEHOLDER_MARKER = "${VLLM_MAX_MODEL_LEN"


def _classify_script(text: str) -> str:
    """One of `parameterized`, `generated`, `recipe`, `legacy`.

    Order matters: a parameterized script is also a generated one, and a
    recipe-backed generated script carries the marker too — so the placeholder
    test runs first and the recipe test is only reached by non-placeholder text.
    """
    text = text or ""
    has_marker = _GENERATED_FROM_MARKER in text
    # The placeholder alone is the evidence — requiring the generated-by marker too made
    # `parameterize/apply` on a HAND-WRITTEN script (the exact case the feature exists
    # for) leave it classified `legacy` with three now-`unparseable` flags: no values, no
    # Parameterize button, a note claiming parameterizing is refused. A dead end reachable
    # by using the feature as designed. Seen live on start_hf_qwen_qwen3-8b.sh 2026-08-21.
    if _PLACEHOLDER_MARKER in text:
        return "parameterized"
    if _PF_RECIPE_RE.search(text):
        return "recipe"
    if has_marker:
        return "generated"
    return "legacy"


def _require_node_aware_script(script: str) -> None:
    """Refuse a vLLM profile that would ignore this node's identity.

    A script that hardcodes `vllm-active` or `-p 8000:8000` silently drops a configured
    alias or Tailscale-only binding: it serves the other node's alias or publishes on
    every interface. force=true does not bypass this, because the result is a routing or
    exposure change rather than a capacity risk. Unconfigured nodes skip it.
    """
    if not NODE_LAUNCH_ENV:
        return
    try:
        text = Path(script).read_text(errors="ignore")
    except OSError as e:
        raise HTTPException(400, f"Cannot read profile script: {e}")
    missing = [var for var in NODE_LAUNCH_ENV if var not in text]
    if missing:
        raise HTTPException(
            409, f"Profile does not honour {', '.join(missing)}, which this node sets "
                 f"(config.json \"node\"). Launching it would serve the wrong alias or "
                 f"publish on every interface; update the script first.")


async def _engine_start(req_profile: str, scan_fn, engine_name: str,
                        engine_key: str | None = None, force: bool = False,
                        recipe: str | None = None,
                        overrides: dict | None = None) -> dict:
    """Start a Docker engine by launching the selected profile script."""
    profiles = scan_fn()
    profile = next((p for p in profiles if p["id"] == req_profile), None)
    if not profile:
        raise HTTPException(404, f"Profile '{req_profile}' not found")
    # Resolve the recipe BEFORE admission: the script header declares one nominal
    # footprint, but the ladder spans 17 GB (tiny) to 60 GB (longctx). Admitting on the
    # header would wave through a launch three times its declared size.
    known_recipes = _llamacpp_recipes() if recipe else {}
    if recipe:
        if recipe not in known_recipes:
            raise HTTPException(400, f"Unknown recipe '{recipe}'; "
                                     f"have: {', '.join(known_recipes) or 'none'}")
        r_vram = known_recipes[recipe].get("vram_gb")
        if r_vram is not None:
            profile = {**profile, "vram_gb": r_vram}

    # Same ordering rule as the recipe block: the footprint admitted is the one THIS
    # launch reserves — util × MemTotal from the override or the script itself — not
    # the header comment (05-01). A llama.cpp recipe already set an explicit need.
    override_env = _resolve_overrides(overrides)
    if recipe and profile.get("vram_gb") is not None:
        profile = {**profile, "footprint_source": "llamacpp-recipe"}
    else:
        _gib, _source = _profile_footprint_gib(profile, override_env)
        profile = {**profile, "vram_gb": _gib, "footprint_source": _source}

    key = engine_key or engine_name
    script = os.path.expanduser(profile.get("script", ""))
    if not Path(script).exists():
        raise HTTPException(400, f"Script not found: {script}")
    if key == "vllm":
        _require_node_aware_script(script)
    safe_id = _re.sub(r"[^a-zA-Z0-9._-]", "_", req_profile)
    log_path = f"/tmp/{engine_name.lower()}_{safe_id}.log"

    # Everything from "is anything else launching?" to "the reservation is recorded"
    # happens under one lock, so two starts (two tabs, UI + pinned autostart, vLLM +
    # llama.cpp) are serialized and the second sees the first's reservation.
    async with _LAUNCH_LOCK:
        await _prune_inflight()
        pending = _INFLIGHT.get(key)
        if pending is not None:
            if not force:
                raise HTTPException(
                    409,
                    f"A launch is already in progress on {engine_name}: "
                    f"'{pending['profile']}' started {pending['since']} and is not healthy "
                    f"or dead yet. Two launch scripts racing on `docker rm -f "
                    f"{pending['container']}` would kill each other's container. Wait for "
                    f"it to settle, or pass force=true to launch anyway.")
            _logger.warning("force=true: launching over in-flight '%s' on %s",
                            pending["profile"], key)
            _finish_launch(key, {"result": "superseded",
                                 "detail": f"replaced by forced launch of '{req_profile}'"})
        if key == "vllm" and not force:
            await _require_launch_preflight(profile)
        await _vram_admission_check(key, profile, force, scan_fn)
        return await _spawn_launch(key, engine_name, req_profile, profile, script,
                                   safe_id, log_path, recipe, known_recipes, override_env)


async def _prior_container_id(container: str) -> str:
    """Id of the container a launch is about to replace, so settling can tell the old
    one (removed by the script's `docker rm -f`) from the new one. "" if none."""
    try:
        return (await _container_state(container)).get("id", "") or ""
    except Exception:
        return ""


async def _spawn_launch(key: str, engine_name: str, req_profile: str, profile: dict,
                        script: str, safe_id: str, log_path: str, recipe: str | None,
                        known_recipes: dict, override_env: dict) -> dict:
    """Popen the launch and record its reservation. Caller holds _LAUNCH_LOCK."""
    container = _launch_container(key)
    prior_id = await _prior_container_id(container)

    # Recipe reaches the script as an env var. Already allow-listed against the configured
    # map above — it arrives in an HTTP body and lands in a bash script's environment, so
    # a known-names check is the only acceptable filter.
    env = os.environ.copy()
    # Node identity first, so an explicit launch override (the overnight runner's
    # loopback binding) still wins.
    env.update(NODE_LAUNCH_ENV)
    if recipe:
        env["RECIPE"] = recipe
        _logger.info("%s recipe '%s' -> %s", engine_name, recipe, known_recipes[recipe])
    if override_env:
        # `systemd-run --user --scope` inherits Popen(env=), so there is one transport
        # here, not two; no --setenv= enumeration in _launch_argv.
        env.update(override_env)
        _logger.info("%s launch overrides: %s", engine_name, override_env)

    _logger.info("%s starting profile '%s' — script: %s", engine_name, profile["name"], script)
    try:
        _fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        os.unlink(log_path)
        _fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(_fd, "w") as logf:
        proc = subprocess.Popen(
            _launch_argv(script, safe_id),
            stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    gib = profile.get("vram_gb")
    _INFLIGHT[key] = {
        "profile": req_profile, "container": container, "prior_id": prior_id,
        # An unmetered launch still holds memory: reserve the floor it was admitted on.
        "gib": float(gib) if gib is not None else float(_VRAM_UNKNOWN_MIN_HEADROOM_GIB),
        "started": _time.monotonic(),
        "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "proc": proc, "log_path": log_path,
    }
    _logger.info("%s launched — logs at %s", engine_name, log_path)
    label = f"{profile['name']} [{recipe}]" if recipe else profile["name"]
    return {"ok": True, "message": f"Launched {label} — logs at {log_path}"}


# ── Unified-memory visibility ─────────────────────────────────────────────────
# On GB10 the GPU and system RAM are one pool, and CUDA's mem_get_info reports
# *free* memory — NOT MemAvailable. Page cache is reclaimable by the kernel but
# CUDA counts it as unavailable, so vLLM's budget is
#
#     usable = MemTotal * gpu_memory_utilization - (MemTotal - MemFree)
#
# Reading a 37 GB safetensors set fills the page cache, and that cache is then
# charged against the very budget that has to hold those weights. Observed
# 2026-08-04 on Qwen3.6-35B-A3B-FP8 at an unchanged util of 0.55:
#
#     buff/cache ~25 GB  ->  Available KV cache memory  0.19 GiB  (refused to start)
#     buff/cache  ~2 GB  ->  Available KV cache memory 25.97 GiB  (ready in 165s)
#
# This is why admission based on MemAvailable (see _get_available_memory_gib) can
# pass while the launch still dies in engine init: MemAvailable counts the page
# cache as free, and CUDA does not.

_MEM_RECLAIM_WARN_GIB = 8      # page cache above this measurably shrinks the budget
_MEM_RECLAIM_FAIL_GIB = 20     # at this point a full-context launch will very likely fail
_DROP_CACHES_CMD = "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"


def _cuda_visible_memory() -> dict:
    """MemTotal/MemFree/reclaimable in GiB, from CUDA's point of view.

    Deliberately reports MemFree rather than MemAvailable: the gap between them
    is exactly the page cache that vLLM cannot use but is still billed for.
    """
    vals = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                vals[k] = int(v.split()[0])
    except Exception as e:
        return {"error": str(e)}
    gib = lambda kb: kb / 1024 / 1024
    total = gib(vals.get("MemTotal", 0))
    free = gib(vals.get("MemFree", 0))
    reclaimable = gib(vals.get("Cached", 0) + vals.get("Buffers", 0)
                      - vals.get("Shmem", 0))
    return {
        "total_gib": round(total, 1),
        "free_gib": round(free, 1),
        "available_gib": round(gib(vals.get("MemAvailable", 0)), 1),
        "reclaimable_gib": round(max(reclaimable, 0.0), 1),
        "cuda_unavailable_gib": round(max(total - free, 0.0), 1),
    }


def _vllm_budget_gib(util: float, mem: dict) -> dict:
    """Current-state budget balance; includes resident engines, not measured KV capacity."""
    total = mem.get("total_gib", 0.0)
    unavailable = mem.get("cuda_unavailable_gib", 0.0)
    reclaimable = mem.get("reclaimable_gib", 0.0)
    budget = total * util
    return {
        "util": util,
        "budget_gib": round(budget, 1),
        "charged_gib": round(unavailable, 1),
        "usable_gib": round(budget - unavailable, 1),
        "usable_after_reclaim_gib": round(budget - max(unavailable - reclaimable, 0.0), 1),
    }


async def _preflight_budget(util: float, mem: dict) -> dict:
    """Advisory current/replacement balances; never used to grant launch admission."""
    budget = _vllm_budget_gib(util, mem)
    budget["replacement"] = None
    try:
        credit, profile_id = await _running_profile_vram_credit("vllm", _scan_profiles("vllm"))
    except Exception:
        return budget
    # Reservation credit is an estimate, not measured released memory. Reuse the
    # admission policy's label-only identification, never match a served alias.
    if not profile_id or credit <= 0:
        return budget
    credit = min(credit, mem.get("cuda_unavailable_gib", 0.0))
    projected = {**mem, "cuda_unavailable_gib": max(
        mem.get("cuda_unavailable_gib", 0.0) - credit, 0.0)}
    budget["replacement"] = {
        "profile": profile_id,
        "reservation_credit_gib": round(credit, 1),
        **_vllm_budget_gib(util, projected),
    }
    return budget


# ── vLLM load-progress parsing ────────────────────────────────────────────────
# Phase weights are wall-clock share of a measured cold start, not equal slices:
# on this box weight load is ~30s of a ~165s start while torch.compile plus graph
# capture is ~65s, so an evenly-weighted bar would sit at "loading weights" and
# then jump. Percentages are the value at which the phase BEGINS.

_LOAD_PHASES = [
    ("starting",         3,  "Container starting"),
    ("engine_init",     10,  "Initializing engine"),
    ("loading_weights", 30,  "Loading weights"),
    ("compiling",       45,  "Compiling model (torch.compile)"),
    ("profiling",       62,  "Profiling memory"),
    ("kv_cache",        78,  "Sizing KV cache"),
    ("capturing",       88,  "Capturing CUDA graphs"),
    ("ready",          100,  "Ready"),
]
_PHASE_PCT = {p: pct for p, pct, _ in _LOAD_PHASES}
_PHASE_LABEL = {p: label for p, _, label in _LOAD_PHASES}

# Ordered longest-lived first: a single line can match several, and the LAST
# matching rule wins so progress only ever moves forward.
_LOAD_PATTERNS = [
    ("engine_init",     _re.compile(r"Initializing a V1 LLM engine|api_utils.*non-default args")),
    # "Model loading took" belongs here, not to profiling: it is emitted when the
    # weights finish, and treating it as the start of profiling skipped the whole
    # compile phase and parked the bar at 65% for a minute.
    ("loading_weights", _re.compile(r"Loading weights|default_loader|Loading safetensors"
                                    r"|Model loading took")),
    ("compiling",       _re.compile(r"torch\.compile|Compiling a graph|Dynamo bytecode"
                                    r"|Directly load the compiled graph|torch_compile_cache"
                                    r"|backend='inductor'")),
    ("profiling",       _re.compile(r"Memory profiling|Profiling CUDA graph memory")),
    # Measured order on this box: estimated graph memory and the KV verdict are
    # both logged ~10s BEFORE capture actually starts, so they precede capturing.
    ("kv_cache",        _re.compile(r"Estimated CUDA graph memory|Available KV cache memory"
                                    r"|GPU KV cache size|maximum concurrency")),
    ("capturing",       _re.compile(r"Capturing CUDA graph|Graph capturing finished"
                                    r"|CuTeDSL warmup")),
    ("ready",           _re.compile(r"Application startup complete|Starting vLLM API server")),
]

# A container that is `Up` proves nothing: the recipe path keeps the container
# alive and runs vLLM as an exec inside it, so engine death leaves a healthy-
# looking container with a dead server. Death must be read from the log.
_LOAD_FAILED_RE = _re.compile(
    r"Engine core initialization failed"
    r"|EngineDeadError"
    r"|raise (ValueError|RuntimeError)\("
    r"|torch\.OutOfMemoryError"
    r"|CUDA out of memory"
    r"|Error response from daemon"
    r"|invalid option"
)

# The line worth putting in front of a human, extracted from a traceback storm.
# Searched, not anchored: vLLM prefixes every line with "(EngineCore pid=217) ERROR
# 08-04 03:51:46 [core.py:1231] " and the prefix shape varies by subsystem, so the
# exception has to be found mid-line. Requiring the colon excludes the `raise
# ValueError(` frames that appear in the traceback body above the real message.
_LOAD_CAUSE_RE = _re.compile(
    r"((?:torch\.)?(?:ValueError|RuntimeError|OutOfMemoryError|AssertionError|OSError|"
    r"ImportError|MemoryError)\s*:\s*\S.*)$")


def _classify_vllm_log_line(line: str) -> Optional[str]:
    """Map one container log line to a load phase, or None if it says nothing new."""
    for phase, pat in _LOAD_PATTERNS:
        if pat.search(line):
            return phase
    return None


def _load_failure_reason(lines: list) -> str:
    """Pull the one explanatory line out of a failed startup's log tail.

    vLLM reports the same error three times (EngineCore, its re-raise, then the
    APIServer's RuntimeError wrapper) wrapped in ~90 lines of traceback. The
    useful one is the first concrete exception message; the RuntimeError wrapper
    ("See root cause above") is the least useful and is only a fallback.
    """
    fallback = ""
    for line in lines:
        m = _LOAD_CAUSE_RE.search(line.strip())
        if not m:
            continue
        msg = " ".join(m.group(1).split())
        if "See root cause above" in msg or "Engine core initialization failed" in msg:
            fallback = fallback or msg
            continue
        return msg
    if fallback:
        return fallback
    for line in reversed(lines):
        if line.strip():
            # Label it honestly. Presenting an arbitrary trailing line as "the
            # error" is how a routine access-log entry got reported as the cause
            # of a failure that had not actually happened.
            return ("No exception was logged. Last output: "
                    + " ".join(line.split())[:300])
    return "Container exited without logging a cause."


# ── Launch preflight ("dry load") ─────────────────────────────────────────────
# Every real launch failure on this box so far was knowable before committing
# ~100 GB of unified memory and 3 minutes of weight load:
#
#   2026-07-30  mount scope   — snapshots/<sha> mounted without blobs/, every
#                               weight file a dangling symlink inside the container
#   2026-08-04  entrypoint    — `docker run <image> --model ...` against an image
#                               whose entrypoint execs its arguments; dead in 2s
#   2026-08-04  memory budget — page cache charged against gpu-memory-utilization
#
# So preflight is static-first: parse the script, check the things that are true
# before anything runs, and only then spend a couple of seconds in a container.

_PF_IMAGE_RE   = _re.compile(r"^\s*(?:--\S+\s+)*([a-z0-9][\w./-]*(?::[\w.-]+)?)\s*\\\s*$", _re.M)
_PF_MOUNT_RE   = _re.compile(r"-v\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
_PF_MODEL_RE   = _re.compile(r"--model[= ]\s*(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
_PF_UTIL_RE    = _re.compile(r"--gpu-memory-utilization[= ]\s*([0-9.]+)")
_PF_RESTART_RE = _re.compile(r"--restart[= ]\s*(\S+)")
_PF_RECIPE_RE  = _re.compile(r"run-recipe\.sh\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))")


def _pf(level: str, check: str, title: str, detail: str, fix: str = "") -> dict:
    return {"level": level, "check": check, "title": title, "detail": detail, "fix": fix}


def _first_group(m) -> str:
    return next((g for g in m.groups() if g), "") if m else ""


_PF_ASSIGN_RE = _re.compile(r"^\s*([A-Za-z_]\w*)=(?:\"([^\"]*)\"|'([^']*)'|(\S+))\s*$", _re.M)
_PF_VAR_RE = _re.compile(r"\$\{(\w+)\}|\$(\w+)")


# Only these come from the process environment. Scripts legitimately use $HOME in
# mount paths, but the preflight result is returned over HTTP, so expansion is an
# allowlist rather than a blanket os.environ lookup — nothing else gets echoed back.
_PF_ENV_ALLOWED = ("HOME", "USER")


def _expand_script_vars(value: str, text: str) -> str:
    """Resolve `$VAR` against literal assignments in the same script.

    Launch scripts name things once at the top (`RECIPE="qwen3.6-…-solo"`,
    `-v "$HOME/.cache/huggingface:…"`) and use the variable below, so a parser
    that reads the use site literally comes away with "$RECIPE" or a mount docker
    rejects as "invalid characters for a local volume name" — and every check
    downstream of it degrades into a false failure.
    """
    if "$" not in value:
        return value
    env = {k: os.environ[k] for k in _PF_ENV_ALLOWED if k in os.environ}
    for m in _PF_ASSIGN_RE.finditer(text):
        env[m.group(1)] = next((g for g in m.groups()[1:] if g is not None), "")
    # Only numeric defaults for the three documented launch overrides are safe to
    # resolve without executing shell code or reading arbitrary environment values.
    value = _TEMPLATED_DEFAULT_RE.sub(
        lambda m: m.group(2) if m.group(1) in _ENV_TO_OVERRIDE_KEY else m.group(0), value)
    return _PF_VAR_RE.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), value)


def _script_code(text: str) -> str:
    """The script with whole-line comments removed.

    Load scripts carry long rationale headers that quote the very commands being
    looked for — the Qwen3.6 profile's own comments mention `run-recipe.sh` and
    `docker rm -f vllm_node`. Parsing the raw text makes preflight read the
    documentation instead of the code, so every fact is taken from here.
    """
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))


def _parse_launch_script(text: str) -> dict:
    """Extract the launch facts preflight reasons about, for either script shape."""
    code = _script_code(text)
    recipe = _expand_script_vars(_first_group(_PF_RECIPE_RE.search(code)), code)
    image = ""
    for m in _PF_IMAGE_RE.finditer(code):
        cand = m.group(1)
        if "/" in cand or ":" in cand:
            image = cand
            break
    mounts = [_expand_script_vars(_first_group(m), code)
              for m in _PF_MOUNT_RE.finditer(code)]
    return {
        "code": code,
        "recipe": recipe,
        "recipe_backed": bool(recipe),
        "image": image,
        "mounts": mounts,
        "model": _expand_script_vars(_first_group(_PF_MODEL_RE.search(code)), code),
        "util": (float(_first_group(_PF_UTIL_RE.search(code)) or 0)
                 or _parse_templated_defaults(code).get("gpu_memory_utilization")),
        "restart": _first_group(_PF_RESTART_RE.search(code)),
        "has_serve": bool(_re.search(r"^\s*vllm serve\b", code, _re.M)),
        "clears_container": "docker rm -f vllm_node" in code,
    }



def _preflight_hub_id(model: str) -> bool:
    """vLLM accepts Hub IDs as well as absolute local model paths."""
    return bool(_re.fullmatch(r"[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)?", model))


def _preflight_mount_parts(mount: str) -> tuple[str, str]:
    parts = mount.split(":", 2)
    return (parts[0], parts[1]) if len(parts) >= 2 else ("", "")


def _preflight_probe_mounts(mounts: list) -> tuple[list[str], str]:
    """Use read-only binds that fail if a source vanishes, rather than creating it."""
    args = []
    for mount in mounts:
        source, target = _preflight_mount_parts(mount)
        if "$" in mount or not source.startswith("/") or not target.startswith("/"):
            return [], "Mount paths are dynamic or are not absolute bind paths"
        if not Path(source).exists():
            return [], f"Mount source does not exist: {source}"
        # Docker --mount uses commas as separators; do not reinterpret such paths.
        if "," in source or "," in target:
            return [], "Mount path contains an unsupported comma"
        args += ["--mount", f"type=bind,src={source},dst={target},readonly"]
    return args, ""


def _preflight_server_flags(facts: dict, script: str) -> list[str]:
    """Read only the command following the parsed image, never execute a script."""
    code = facts.get("code") or _script_code(script)
    image = facts.get("image")
    match = next((m for m in _PF_IMAGE_RE.finditer(code) if m.group(1) == image), None)
    if not match:
        return []
    command = code[match.end():].lstrip("\r\n").replace("\\\n", " ").split("\n", 1)[0]
    try:
        flags = [_expand_script_vars(a, code) for a in shlex.split(command, comments=True)]
    except ValueError:
        return []
    if flags[:2] == ["vllm", "serve"]:
        flags = flags[2:]
    # Unknown shell expressions cannot be expanded safely. In particular do not
    # pass unresolved ${VAR:-value} to argparse and report a false invalid-number error.
    if any("$" in a or a in (";", "&&", "||", "|", ">", "<") for a in flags):
        return []
    return flags


def _preflight_static(text: str, cfg: dict) -> list:
    """Checks that need nothing but the script text. Pure — unit-testable."""
    facts = _parse_launch_script(text)
    out = []

    if facts["recipe_backed"]:
        out.append(_pf("ok", "shape", "Recipe-backed profile",
                       f"Delegates to run-recipe.sh recipe '{facts['recipe']}'. "
                       "Launch flags are owned by the recipe YAML, not by this script."))
    elif not facts["image"]:
        # A wrapper script (e.g. one that delegates to another repo's serve.sh) names no
        # image of its own, so the entrypoint contract can't be judged. Reporting `fail`
        # here would block the launch gate on a profile that works — degrade to skip.
        out.append(_pf("skip", "entrypoint", "No image parsed from the script",
                       "The script does not run `docker run <image>` itself, so the "
                       "`vllm serve` entrypoint contract cannot be checked."))
    else:
        expected = _vllm_serve_command(facts["image"], cfg)
        if expected and not facts["has_serve"]:
            out.append(_pf(
                "fail", "entrypoint", "Missing `vllm serve` subcommand",
                f"Image '{facts['image'] or '(unparsed)'}' execs its arguments, so the "
                f"container will try to exec `--model` and exit 2 within seconds.",
                f"Insert `{expected} \\` immediately after the image line."))
        elif not expected and facts["has_serve"]:
            out.append(_pf(
                "fail", "entrypoint", "Unexpected `vllm serve` subcommand",
                f"Image '{facts['image']}' already starts the API server, so `vllm serve` "
                f"is passed to it as a positional model argument.",
                "Remove the `vllm serve` line."))
        else:
            out.append(_pf("ok", "entrypoint", "Entrypoint contract matches image",
                           f"'{facts['image'] or 'image'}' "
                           f"{'needs' if expected else 'does not need'} an explicit "
                           f"`vllm serve`, and the script "
                           f"{'has' if facts['has_serve'] else 'omits'} one."))

    if facts["restart"]:
        out.append(_pf(
            "warn", "restart_policy", f"Script sets --restart {facts['restart']}",
            "A failed launch will be resurrected across reboot under the name "
            "vllm_node. run-recipe.sh treats any existing vllm_node as 'already "
            "running' and skips its own launch, so a broken profile can keep the "
            "box's default model down indefinitely.",
            "Remove --restart; vllm-default-model.service owns boot recovery."))

    if not facts["clears_container"]:
        out.append(_pf(
            "warn", "collision", "Script does not clear the existing container",
            "Without `docker rm -f vllm_node` a previous container keeps the name and "
            "the port, and the launch either fails or is silently skipped.",
            "Add `docker rm -f vllm_node 2>/dev/null || true` before launching."))

    if (facts["model"] and not facts["recipe_backed"]
            and not _preflight_hub_id(facts["model"])):
        model = facts["model"]
        targets = [_preflight_mount_parts(m)[1] for m in facts["mounts"]]
        under_mount = any(model == t.rstrip("/") or model.startswith(t.rstrip("/") + "/")
                          for t in targets if t.startswith("/"))
        if not under_mount:
            out.append(_pf(
                "warn", "mount_scope", "Model path is not under any bind mount",
                f"--model points at {facts['model']} but no -v maps a container path "
                f"containing it. HF snapshot dirs are symlinks into ../../blobs/, so a "
                f"mount scoped to snapshots/<sha> leaves every weight file dangling.",
                "Mount the models--*/ root, not the snapshot subdirectory."))
    return out


def _preflight_footprint(profile: dict, mem_total_gib: Optional[float] = None) -> list:
    """Does the `# VRAM:` header tell the truth about what this launch reserves?

    Admission no longer trusts the header when a util is parseable (05-01), but the
    header is still what the profile card shows and what a recipe/llama.cpp launch
    falls back to — a stale one misleads the operator even when admission is right.
    """
    gib, source = _profile_footprint_gib(profile, mem_total_gib=mem_total_gib)
    header = profile.get("vram_gb")
    if gib is None:
        return [_pf("warn", "footprint", "No VRAM footprint known",
                    "No parseable --gpu-memory-utilization and no '# VRAM:' header, so "
                    "admission can only apply its unmetered headroom floor.",
                    "Add a '# VRAM: NN' header (GiB) to the start script.")]
    if source == "header":
        return [_pf("ok", "footprint", f"Footprint {gib:g} GiB from the '# VRAM:' header",
                    "No util is parseable from the script, so the header is the "
                    "declared need. Keep it in GiB and in step with the real launch.")]
    expected = round(gib)
    if header is None:
        return [_pf("warn", "footprint", "Start script has no '# VRAM:' header",
                    f"It reserves {gib:g} GiB ({source}); admission uses that, but the "
                    f"profile card shows no footprint.",
                    f"Add '# VRAM: {expected}' to the script header.")]
    if abs(float(header) - gib) > _HEADER_DRIFT_WARN_GIB:
        return [_pf("warn", "footprint",
                    f"'# VRAM: {header:g}' disagrees with the real reservation",
                    f"The launch reserves {gib:g} GiB ({source}: util × MemTotal). "
                    f"Admission uses {gib:g}; the header only misleads the card.",
                    f"Set the header to '# VRAM: {expected}'.")]
    return [_pf("ok", "footprint", f"Footprint {gib:g} GiB ({source})",
                f"'# VRAM: {header:g}' matches util × MemTotal within "
                f"{_HEADER_DRIFT_WARN_GIB:g} GiB.")]


async def _preflight_reclaim_label() -> list:
    """Will the container this launch replaces earn a reclaim credit?

    Admission credits ONLY a `dgx.profile`-labelled container (05-02, fail closed). An
    unlabeled vllm_node — a launch from outside DMM, or a script that predates the
    label — is treated as unknown, so the swap is admitted with no credit and may be
    refused for want of memory that the swap itself would free.
    """
    container = _launch_container("vllm")
    try:
        state = await _container_state(container)
    except Exception:
        return []
    if not state.get("exists") or state.get("status") != "running":
        return []
    label = await _docker_label(container, "dgx.profile")
    if label:
        return [_pf("ok", "reclaim_label", f"{container} is labelled dgx.profile={label}",
                    "Its footprint is credited back when this launch replaces it.")]
    return [_pf("warn", "reclaim_label", f"Running {container} has no dgx.profile label",
                "Admission cannot tell which profile it is, so it credits NOTHING for "
                "the memory the swap frees (fail closed). The launch may be refused even "
                "though it would fit once the old container is gone.",
                f"Stop {container} first, or relaunch it from a labelled profile.")]


def _preflight_memory(util: Optional[float], mem: Optional[dict] = None,
                      budget: Optional[dict] = None) -> list:
    """Page-cache policy plus explicitly advisory budget context."""
    mem = _cuda_visible_memory() if mem is None else mem
    if "error" in mem:
        return [_pf("warn", "memory", "Could not read /proc/meminfo", mem["error"])]
    reclaim = mem["reclaimable_gib"]
    budget = budget if budget is not None else (_vllm_budget_gib(util, mem) if util else None)
    arith = ""
    if budget:
        arith = (f" Current-state budget balance at util {util}: {budget['usable_gib']} GiB"
                 f" of a {budget['budget_gib']} GiB reservation, including resident engines."
                 f" After cache reclaim only: {budget['usable_after_reclaim_gib']} GiB.")
        replacement = budget.get("replacement")
        if replacement:
            arith += (f" Estimated balance after replacing {replacement['profile']}: "
                      f"{replacement['usable_gib']} GiB; after replacement plus cache reclaim: "
                      f"{replacement['usable_after_reclaim_gib']} GiB. This assumes "
                      f"{replacement['reservation_credit_gib']} GiB of label-based reservation"
                      " credit, not measured released memory.")
        arith += " These balances do not measure KV capacity or establish startup readiness."
    detail = (f"{reclaim} GiB of page cache is held. CUDA reports free memory, not "
              f"MemAvailable, so cached pages are billed against "
              f"--gpu-memory-utilization even though the kernel would happily drop "
              f"them.{arith}")
    if reclaim >= _MEM_RECLAIM_FAIL_GIB:
        level = "fail"
    elif reclaim >= _MEM_RECLAIM_WARN_GIB:
        level = "warn"
    else:
        return [_pf("ok", "memory", "Page cache is not eating the budget",
                    f"{reclaim} GiB cached; {mem['free_gib']} GiB genuinely free.{arith}")]
    return [_pf(level, "memory", f"{reclaim} GiB of page cache will be charged to vLLM",
                detail, _DROP_CACHES_CMD)]


# Long enough for `import vllm` (~15s cold) plus argparse, short enough that the
# button never feels hung. A timeout is reported as `skip`, never as `fail`: a
# slow probe is not evidence of a bad script.
_PF_SMOKE_TIMEOUT_S = 90

# Validates flags without allocating a single byte of KV cache. Kept tolerant of
# vLLM's module reshuffles — an ImportError here means "cannot check", not "bad".
_PF_ARGPARSE_PROBE = """
import dataclasses
import sys
from vllm.config import DeviceConfig, VllmConfig
field = next((f for f in dataclasses.fields(VllmConfig) if f.name == "device_config"), None)
default = getattr(field, "default", None)
factory = getattr(default, "default_factory", None)
if factory is not DeviceConfig:
    print("ARGS_PROBE_UNSUPPORTED_DEVICE_DEFAULT")
    sys.exit(0)
# The image's CLI builder materializes this default during introspection. Use an
# explicit CPU device only for that default: no platform spoofing or GPU access.
default.default_factory = lambda: DeviceConfig(device="cpu")
try:
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    parser = make_arg_parser(FlexibleArgumentParser())
finally:
    default.default_factory = factory
parser.parse_args(sys.argv[1:])
print("ARGS_OK_SYNTAX_ONLY")
"""


_PF_MODEL_CONFIG_PROBE = """
import sys
from pathlib import Path
try:
    model, revision = sys.argv[1:]
    if model.startswith("/"):
        path = str(Path(model) / "config.json")
    else:
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            print("CONFIG_PROBE_UNAVAILABLE")
            sys.exit(0)
        path = try_to_load_from_cache(model, "config.json", revision=revision)
        if not isinstance(path, str):
            print("CONFIG_MISSING")
            sys.exit(0)
    with open(path, "rb") as stream:
        stream.read(1)
    print("CONFIG_READABLE")
except OSError:
    print("CONFIG_MISSING")
except Exception:
    print("CONFIG_PROBE_UNAVAILABLE")
"""


async def _preflight_runtime(facts: dict, script: str) -> list:
    """Checks that need docker. Each degrades to `skip` rather than a false failure."""
    out = []

    name = await _run("docker", "ps", "-a", "--filter", "name=^vllm_node$",
                      "--format", "{{.Status}}", timeout=15)
    existing = (name.stdout or "").strip()
    if existing:
        out.append(_pf(
            "warn", "container_exists", f"A container named vllm_node exists ({existing})",
            "It holds the name and port 8000. The script's `docker rm -f` clears it, but "
            "run-recipe.sh would instead report 'already running' and skip launching.",
            "docker rm -f vllm_node"))

    image = facts.get("image")
    image_present = False
    if image:
        insp = await _run("docker", "image", "inspect", image, "--format", "{{.Id}}",
                          timeout=20)
        if insp.returncode != 0:
            out.append(_pf(
                "warn", "image", f"Image '{image}' is not present locally",
                "The launch will pull it first, which can take several minutes and will "
                "look like a hung load.", f"docker pull {image}"))
        else:
            image_present = True
            out.append(_pf("ok", "image", f"Image '{image}' present", insp.stdout.strip()[:19]))

    # Docker's short `-v host:container` syntax CREATES a missing host directory.
    # Check first, so a read-only validation never mutates the host and then reports the
    # resulting empty directory as if it were a corrupt model download (b6d1f00).
    missing_mounts = []
    for mount in facts.get("mounts", []):
        source = mount.split(":", 1)[0]
        if source.startswith("/") and "$" not in source and not Path(source).exists():
            missing_mounts.append(source)
            out.append(_pf(
                "fail", "mount_source", "Model mount source does not exist",
                f"{source} is absent on this host. Docker would create an empty "
                "directory there, hiding the stale profile path until vLLM starts.",
                "Regenerate the profile from the model's current Inventory path."))

    model = facts.get("model") or ""
    if model and not facts["recipe_backed"] and not missing_mounts:
        mount_args, issue = _preflight_probe_mounts(facts.get("mounts", []))
        if "$" in model or issue or not image_present:
            out.append(_pf("skip", "mount_readable", "Model configuration probe unavailable",
                           issue or ("Model path is computed at runtime" if "$" in model
                                     else "No local image available for an offline probe")))
            return out
        if not model.startswith("/") and not _preflight_hub_id(model):
            out.append(_pf("skip", "mount_readable", "Model path is unresolved", model))
            return out
        flags = _preflight_server_flags(facts, script)
        if _preflight_hub_id(model) and (
                _re.search(r"\b(?:HF_HOME|HF_HUB_CACHE|HUGGINGFACE_HUB_CACHE|TRANSFORMERS_CACHE)\b"
                           r"|--download-dir\b", facts.get("code") or _script_code(script))
                or ("--revision" in (facts.get("code") or _script_code(script)) and not flags)):
            out.append(_pf("skip", "mount_readable", "Hub cache layout or revision is unresolved",
                           "Custom cache paths and dynamic revision arguments need a launch-specific"
                           " check; the default cache lookup would be inconclusive."))
            return out
        revision = "main"
        for index, flag in enumerate(flags):
            if flag == "--revision" and index + 1 < len(flags):
                revision = flags[index + 1]
            elif flag.startswith("--revision="):
                revision = flag.split("=", 1)[1]
        args = ["docker", "run", "--rm", "--pull", "never", "--network", "none",
                "--entrypoint", "python3", "-e", "HF_HUB_OFFLINE=1"]
        args += mount_args + [image, "-c", _PF_MODEL_CONFIG_PROBE, model, revision]
        probe = await _run(*args, timeout=60)
        result = (probe.stdout or "").strip().splitlines()
        if probe.returncode == 0 and "CONFIG_READABLE" in result:
            out.append(_pf("ok", "mount_readable", "Model configuration readable in container",
                           f"Read config.json for {model} through the configured mounts"
                           " using offline cache lookup for Hub IDs. Weight files are not checked."))
        elif probe.returncode == 0 and "CONFIG_MISSING" in result:
            hub = _preflight_hub_id(model)
            offline = bool(_re.search(r"\bHF_HUB_OFFLINE=(?:1|true|yes|on)\b",
                                      facts.get("code") or _script_code(script), _re.I))
            level = "fail" if not hub or offline else "warn"
            out.append(_pf(level, "mount_readable", "Model configuration is not locally readable",
                           f"Could not read config.json for {model} through these mounts"
                           f" at revision {revision}. " +
                           ("An online launch may download it." if hub and not offline else
                            "Check the model location, cache revision, and snapshot symlinks.")))
        else:
            out.append(_pf("skip", "mount_readable", "Model configuration probe could not run",
                           "The offline image probe was unavailable; this does not establish"
                           " whether the model configuration exists."))
    return out


async def _preflight_smoke(facts: dict, script: str) -> list:
    """Spend a couple of seconds proving the arguments actually parse."""
    if facts["recipe_backed"]:
        _, recipe_root = _recipe_dirs()   # runner dir = parent of the recipe yaml dir
        runner = recipe_root / "run-recipe.sh"
        if not runner.exists():
            return [_pf("skip", "smoke", "Recipe runner not found",
                        f"{runner} does not exist, so the recipe could not be dry-run.")]
        proc = await asyncio.create_subprocess_exec(
            str(runner), facts["recipe"], "--dry-run",
            cwd=str(recipe_root),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(),
                                               timeout=_PF_SMOKE_TIMEOUT_S)
        except asyncio.TimeoutError:
            proc.kill(); await proc.wait()
            return [_pf("skip", "smoke", "Recipe dry-run timed out", "")]
        text = (stdout or b"").decode(errors="replace")
        if proc.returncode == 0:
            return [_pf("ok", "smoke", "Recipe dry-run succeeded",
                        text.strip()[-600:] or "run-recipe.sh --dry-run exited 0")]
        return [_pf("fail", "smoke", "Recipe dry-run failed", text.strip()[-600:])]

    if not facts.get("image"):
        return [_pf("skip", "smoke", "No image parsed from the script", "")]
    flags = _preflight_server_flags(facts, script)
    if not flags:
        return [_pf("skip", "smoke", "Server arguments could not be resolved statically", "")]
    mount_args, issue = _preflight_probe_mounts(facts.get("mounts", []))
    if issue:
        return [_pf("skip", "smoke", "Argument probe mounts unavailable", issue)]
    image = await _run("docker", "image", "inspect", facts["image"], "--format", "{{.Id}}",
                       timeout=20)
    if image.returncode != 0:
        return [_pf("skip", "smoke", "No local image available for an offline argument probe", "")]
    args = ["docker", "run", "--rm", "--pull", "never", "--network", "none",
            "--entrypoint", "python3", "-e", "HF_HUB_OFFLINE=1"] + mount_args
    args += [facts["image"], "-c", _PF_ARGPARSE_PROBE] + flags
    probe = await _run(*args, timeout=_PF_SMOKE_TIMEOUT_S)
    combined = ((probe.stdout or "") + (probe.stderr or "")).strip()
    if probe.returncode == 0 and "ARGS_OK_SYNTAX_ONLY" in combined.splitlines():
        return [_pf("ok", "smoke", "CLI flags accepted (syntax only)",
                    f"{len(flags)} arguments parsed by vLLM's own CLI parser in "
                    f"{facts['image']}. Parser construction uses an explicit CPU device default. "
                    "No weights loaded; GPU compatibility and engine readiness are unverified.")]
    # Only argparse's own vocabulary counts as the script being wrong. Everything
    # else — an import that needs CUDA, a moved module, a slow pull — means the
    # probe could not run, and saying "rejected" there would be a false alarm.
    # vLLM builds pydantic config objects during parsing, and some of them touch
    # the device, which this deliberately GPU-less probe cannot provide.
    if _re.search(r"error: (unrecognized arguments|argument |invalid choice|"
                  r"the following arguments are required|expected)", combined):
        return [_pf("fail", "smoke", "vLLM rejected the launch arguments",
                    combined[-600:])]
    return [_pf("skip", "smoke", "Could not run the argument probe",
                (combined[-400:] or "no output") +
                "\n\nThis offline probe requests no GPU. Unsupported parser layouts or "
                "device-dependent initialization leave CLI syntax unqualified.")]


@app.post("/api/vllm/preflight", dependencies=[Depends(verify_auth)])
async def vllm_preflight(req: EngineStartRequest):
    """Dry-load a profile: everything a real launch would hit, minus the weights."""
    profiles = _scan_profiles("vllm")
    profile = next((p for p in profiles if p["id"] == req.profile), None)
    if not profile:
        raise HTTPException(404, f"Profile '{req.profile}' not found")
    return await _preflight_profile(profile)


async def _require_launch_preflight(profile: dict) -> None:
    """The authoritative preflight before every unforced vLLM launch (absorbs b6d1f00).

    Dry Run in the UI is advisory — a refresh forgets its verdict and an API client
    never runs it — so the server checks the exact profile it is about to launch.
    Any `fail` check blocks with 409; `force=true` is the operator's explicit bypass,
    shared with admission. Runs under _LAUNCH_LOCK, so what it checked is still true
    when the launch is spawned.
    """
    result = await _preflight_profile(profile)
    if result.get("verdict") != "fail":
        return
    failures = [c for c in result.get("checks", []) if c.get("level") == "fail"]
    detail = "; ".join(
        f"{c.get('title', 'Preflight failure')}: {c.get('detail', '')}".rstrip(": ")
        + (f" (fix: {c['fix']})" if c.get("fix") else "")
        for c in failures) or "profile validation failed"
    raise HTTPException(
        409, f"vLLM preflight blocked '{profile.get('id')}': {detail}. "
             "Run Dry Run for the full report, or retry with force=true.")


async def _preflight_profile(profile: dict) -> dict:
    """Every preflight check for one already-resolved profile."""
    script_path = Path(os.path.expanduser(profile.get("script", "")))
    if not script_path.exists():
        raise HTTPException(400, f"Script not found: {script_path}")
    text = script_path.read_text(errors="ignore")
    facts = _parse_launch_script(text)

    checks = _preflight_static(text, _app_config.get("vllm", {}) or {})
    util = facts["util"]
    if util is None and facts["recipe_backed"]:
        util = _recipe_util(facts["recipe"])
    mem = _cuda_visible_memory()
    budget = await _preflight_budget(util, mem) if util and "error" not in mem else None
    checks += _preflight_footprint(profile)
    checks += await _preflight_reclaim_label()
    checks += _preflight_memory(util, mem, budget)
    checks += await _preflight_runtime(facts, text)
    checks += await _preflight_smoke(facts, text)

    verdict = ("fail" if any(c["level"] == "fail" for c in checks)
               else "warn" if any(c["level"] == "warn" for c in checks) else "ok")
    return {
        "profile": profile["id"],
        "verdict": verdict,
        "checks": checks,
        "facts": facts,
        "memory": mem,
        "budget": budget,
    }


# The one owner of "where the recipe YAMLs and run-recipe.sh live." Generator, Dry-Run
# smoke, and preflight memory math must all agree on this, or a configured recipe_dir
# would launch from one place while validating another. Config -> default (no env
# override: no other vllm block key has one either).
def _live_vllm_cfg() -> dict:
    """The `vllm` config block with env overrides applied — config -> env -> default,
    the same precedence the `alerts` block uses.

    The env layer lands HERE rather than inside the generator because
    `_build_vllm_profile_script` is deliberately a pure function of the `vllm_cfg`
    it is handed. Resolving the override at the single point where the live block
    is read keeps the generator and the preflight helpers (`_recipe_dirs`,
    `_recipe_util`) from disagreeing about which recipe directory is in force.
    """
    cfg = dict(_app_config.get("vllm", {}) or {})
    if env_dir := os.environ.get("MODEL_MANAGER_VLLM_RECIPE_DIR"):
        cfg["recipe_dir"] = cfg.get("recipe_dir") or env_dir
    return cfg


def _vllm_recipe_dir() -> str:
    return _live_vllm_cfg().get("recipe_dir") or "~/spark-vllm-docker/recipes"


def _recipe_dirs() -> tuple[Path, Path]:
    """(recipe_yaml_dir, runner_dir) from the live config. Pre-flight-only use
    (_recipe_util, _preflight_smoke): the generator stays a pure function of its
    vllm_cfg argument. run-recipe.sh sits in the checkout root, sibling of the
    recipes/ subdir, so the runner dir is the yaml dir's parent — the same
    assumption the generated wrapper's `cd "$RECIPE_DIR/.."` makes."""
    ydir = Path(os.path.expanduser(_vllm_recipe_dir()))
    return ydir, ydir.parent


def _read_recipe(recipe_dir, name: str) -> tuple[Optional[dict], list[str]]:
    """Render and normalize one run-recipe YAML; malformed input is no opinion."""
    if not isinstance(name, str) or not _re.fullmatch(r"[\w.-]+", name):
        return None, [f"invalid recipe name {name!r}"]

    try:
        path = Path(os.path.expanduser(os.fspath(recipe_dir))) / f"{name}.yaml"
        recipe = yaml.safe_load(path.read_text())
        if not isinstance(recipe, dict):
            return None, [f"recipe {name!r} is not a YAML mapping"]
        if "command" not in recipe:
            return None, [f"recipe {name!r} has no command"]
        defaults = recipe.get("defaults", {})
        params = {**defaults, **{}}
        try:
            rendered = recipe["command"].format(**params)
        except (KeyError, IndexError, ValueError) as exc:
            return None, [f"recipe {name!r} command placeholder error: {exc}"]
        tokens = shlex.split(rendered)

        flags = {}
        wanted = {
            "--gpu-memory-utilization", "--gpu-memory-utilization-gb",
            "--max-model-len", "--kv-cache-dtype", "--tool-call-parser",
            "--reasoning-parser", "--port",
        }
        for index, token in enumerate(tokens):
            flag, separator, inline = token.partition("=")
            if flag not in wanted:
                continue
            if separator:
                flags[flag] = inline
            elif index + 1 < len(tokens):
                flags[flag] = tokens[index + 1]

        def _number(flag: str, cast):
            value = flags.get(flag)
            return cast(value) if value is not None else None

        return {
            "name": recipe.get("name") or None,
            "description": recipe.get("description") or None,
            "model": recipe.get("model") or None,
            "gpu_memory_utilization": _number("--gpu-memory-utilization", float),
            "gpu_memory_utilization_gb": _number("--gpu-memory-utilization-gb", float),
            "max_model_len": _number("--max-model-len", int),
            "kv_cache_dtype": flags.get("--kv-cache-dtype") or None,
            "tool_call_parser": flags.get("--tool-call-parser") or None,
            "reasoning_parser": flags.get("--reasoning-parser") or None,
            "port": _number("--port", int),
            "solo_only": recipe.get("solo_only") if "solo_only" in recipe else None,
            "cluster_only": recipe.get("cluster_only") if "cluster_only" in recipe else None,
            "mods": recipe.get("mods") if "mods" in recipe else None,
        }, []
    except Exception as exc:
        location = str(path) if "path" in locals() else repr(recipe_dir)
        return None, [f"could not read recipe {name!r} from {location}: {exc}"]


def _recipe_util(recipe: str) -> Optional[float]:
    """Return only a fractional recipe utilization for preflight memory math."""
    record, _ = _read_recipe(_recipe_dirs()[0], recipe)
    return record.get("gpu_memory_utilization") if record is not None else None


async def _drop_page_cache() -> tuple[bool, str]:
    """`echo 3 | sudo -n tee /proc/sys/vm/drop_caches`: (ok, stderr text).

    Deliberately the same command the vLLM profile scripts run, not `sh -c '...'` and not a
    `sudo -n true` probe first: a node can allow exactly that one command through
    sudoers (spark2 does), and a broader probe or shell form would fail there even though the
    drop itself is permitted. Without the right to run it, sudo -n fails with a
    password message instead of prompting, which the caller turns into a clear 501.
    """
    proc = await asyncio.create_subprocess_exec(
        "sudo", "-n", "tee", "/proc/sys/vm/drop_caches",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, err = await asyncio.wait_for(proc.communicate(b"3\n"), timeout=60)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return False, "timed out"
    return proc.returncode == 0, (err.decode() if err else "").strip()


@app.post("/api/vllm/reclaim-cache", dependencies=[Depends(verify_auth)])
async def vllm_reclaim_cache():
    """Drop the page cache so it stops being charged against the launch budget.

    Non-destructive: the kernel re-reads from disk on demand. Requires passwordless
    sudo; a box without it gets a clear 501 rather than a silent no-op. This grants
    no privilege the profile scripts did not already have — they run as the same
    user — but it is behind verify_auth because it is a system-wide side effect.
    """
    before = _cuda_visible_memory()
    os.sync()
    ok, err = await _drop_page_cache()
    if not ok:
        if "password" in err.lower() or "not allowed" in err.lower() or "not in the sudoers" in err.lower():
            raise HTTPException(501, "Passwordless sudo for `tee /proc/sys/vm/drop_caches` is "
                                     f"unavailable, so the page cache cannot be dropped from here. "
                                     f"Run manually: {_DROP_CACHES_CMD}")
        raise HTTPException(500, f"drop_caches failed: {err[:300]}")
    after = _cuda_visible_memory()
    freed = round(after.get("free_gib", 0) - before.get("free_gib", 0), 1)
    return {"ok": True, "freed_gib": freed, "before": before, "after": after,
            "message": f"Reclaimed {freed} GiB — now visible to CUDA."}


# ── Load progress stream ──────────────────────────────────────────────────────
# Sourced from `docker logs -f`, NOT from the /tmp launch log, because the /tmp
# log only ever captures the *first* foreground attempt: a detached or recipe-
# backed launch writes almost nothing there, and after a reboot /tmp is gone
# entirely. `docker logs` is the one source that works for every profile shape
# and survives a manager restart.

_PROGRESS_TAIL = 400          # enough to catch a load already in flight
_PROGRESS_CAUSE_WINDOW = 120  # log lines kept for root-cause extraction


async def _container_state(name: str) -> dict:
    """Id, status, exit code and OOMKilled of one container (05-02 adds OOMKilled).

    On cgroup v2 (gb10: docker 29, cgroup2fs) the kernel counts every OOM kill of a
    process in the container's cgroup — cgroup-limit or host-global — in its
    memory.events, which is what docker reports as OOMKilled. NOTE that GB10's usual
    memory failure is NOT that: CUDA allocations fail inside the driver
    (NVRM NV_ERR_NO_MEMORY in `journalctl -k`) and vLLM exits non-zero by itself.
    """
    res = await _run("docker", "inspect", name,
                     "--format",
                     "{{.Id}}|{{.State.Status}}|{{.State.ExitCode}}|{{.State.OOMKilled}}",
                     timeout=15)
    if res.returncode != 0:
        return {"exists": False, "status": "absent", "exit_code": None, "id": "",
                "oom_killed": None}
    parts = (res.stdout or "").strip().split("|")
    parts += [""] * (4 - len(parts))
    cid, status, code, oom = parts[:4]
    return {"exists": True, "id": cid, "status": status,
            "exit_code": int(code) if code.strip().lstrip("-").isdigit() else None,
            "oom_killed": {"true": True, "false": False}.get(oom.strip().lower())}


_PROGRESS_APPEAR_TIMEOUT_S = 45   # docker rm -f + docker run, plus an image pull check


async def _vllm_health_ok() -> bool:
    try:
        r = await _http.get(_engine_bases["vllm"] + "/health", timeout=5.0)
        return r.status_code == 200
    except Exception:
        return False


async def _load_progress_events(container: str, fresh: bool = False) -> AsyncGenerator[str, None]:
    """Stream load phases until the model is ready or the load provably failed.

    Contract, mirroring _hf_download_events: exactly one terminal event (`ready`
    or `failed`). The pre-existing UI polled /status every 20s for ten minutes and
    called that "Model loading…", which is indistinguishable from a container that
    died in two seconds — the exact reason a broken profile looked like nothing
    happening at all.
    """
    started = _time.monotonic()
    phase, pct = "starting", _PHASE_PCT["starting"]
    recent: list = []
    facts: dict = {}
    sent_terminal = False

    def frame(**kw) -> str:
        kw.setdefault("elapsed_s", round(_time.monotonic() - started, 1))
        return f"data: {json.dumps(kw)}\n\n"

    # An already-serving model must report ready, not "starting": the log tail of a
    # long-running container is full of request lines and the startup milestones
    # have long since scrolled out of it. Skipped for a fresh launch, where the
    # *previous* model may still be answering /health for another second or two.
    if not fresh and await _vllm_health_ok():
        yield frame(status="ready", phase="ready", percent=100,
                    label=_PHASE_LABEL["ready"], line="Already serving")
        return

    # The launch script runs `docker rm -f` before `docker run`, so right after
    # POST /start the name still resolves to the OUTGOING container. Attaching to
    # that one and watching it get removed looks exactly like a crash — the first
    # end-to-end test of this stream reported "failed" 3.6s in, quoting a stray
    # access-log line from the model being replaced. So a fresh launch waits for a
    # container with a different ID, and identity is the container ID, not the name.
    state = await _container_state(container)
    prior_id = state.get("id", "") if fresh else ""
    if not state["exists"] or (fresh and state.get("id") == prior_id and prior_id):
        deadline = _time.monotonic() + _PROGRESS_APPEAR_TIMEOUT_S
        while _time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            state = await _container_state(container)
            if state["exists"] and state.get("id") != prior_id:
                break
            yield frame(status="loading", phase="starting", percent=2,
                        label="Waiting for container", line="")
    if not state["exists"] or (prior_id and state.get("id") == prior_id):
        yield frame(status="failed", phase="absent", percent=0,
                    error=f"No new container named {container} appeared within "
                          f"{_PROGRESS_APPEAR_TIMEOUT_S}s. The launch script exited "
                          f"without starting it — check the script's own log.")
        return
    container_id = state["id"]

    proc = await asyncio.create_subprocess_exec(
        "docker", "logs", "-f", "--tail", str(_PROGRESS_TAIL), container_id,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    yield frame(status="loading", phase=phase, percent=pct,
                label=_PHASE_LABEL[phase], line="Attached to container log")
    try:
        while True:
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
            except asyncio.TimeoutError:
                # Silence is normal during torch.compile. Use it to re-check that
                # the container is still alive, then emit a heartbeat so the bar
                # keeps showing elapsed time.
                state = await _container_state(container_id)
                if state["status"] in ("exited", "dead"):
                    break
                yield frame(status="loading", phase=phase, percent=pct,
                            label=_PHASE_LABEL[phase], line="")
                continue
            if not raw:
                break
            line = raw.decode(errors="replace").rstrip()
            recent.append(line)
            del recent[:-_PROGRESS_CAUSE_WINDOW]

            # Opportunistic telemetry — the two numbers worth seeing mid-load.
            m = _re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", line)
            if m:
                facts["kv_cache_gib"] = float(m.group(1))
            m = _re.search(r"Model loading took\s*([\d.]+)\s*GiB", line)
            if m:
                facts["weights_gib"] = float(m.group(1))

            if _LOAD_FAILED_RE.search(line):
                reason = _load_failure_reason(recent)
                hint = ""
                if "KV cache" in reason or "out of memory" in reason.lower():
                    hint = (f"On GB10 the page cache is charged against "
                            f"--gpu-memory-utilization. Reclaim it and retry: "
                            f"{_DROP_CACHES_CMD}")
                yield frame(status="failed", phase="failed", percent=pct,
                            error=reason, hint=hint, line=line, **facts)
                sent_terminal = True
                break

            new = _classify_vllm_log_line(line)
            if new and _PHASE_PCT[new] > pct:
                phase, pct = new, _PHASE_PCT[new]
            if new == "ready":
                yield frame(status="ready", phase="ready", percent=100,
                            label=_PHASE_LABEL["ready"], line=line, **facts)
                sent_terminal = True
                break
            yield frame(status="loading", phase=phase, percent=pct,
                        label=_PHASE_LABEL[phase], line=line[-300:], **facts)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()

    if not sent_terminal:
        # The stream ended without a verdict: the container died, or the log closed.
        state = await _container_state(container_id)
        if state["status"] in ("exited", "dead"):
            code, oom = state.get("exit_code"), state.get("oom_killed")
            cause = _exit_cause(code, oom)
            if container == _launch_container("vllm") and "vllm" in _INFLIGHT:
                _finish_launch("vllm", {"result": "failed", "exit_code": code,
                                        "oom_killed": oom, "cause": cause})
            yield frame(status="failed", phase="failed", percent=pct,
                        error=_load_failure_reason(recent),
                        exit_code=code, oom_killed=oom, cause=cause, **facts)
        else:
            # Container is Up but the log ended — on the recipe path the container
            # outlives a dead engine, so `Up` is not proof of health. Ask the API.
            if await _vllm_health_ok():
                yield frame(status="ready", phase="ready", percent=100,
                            label=_PHASE_LABEL["ready"], **facts)
            else:
                yield frame(status="failed", phase="failed", percent=pct,
                            error=_load_failure_reason(recent),
                            hint="The container is running but the API is not "
                                 "answering /health — on the recipe path vLLM runs as "
                                 "an exec inside a container that survives its death.",
                            **facts)


@app.get("/api/vllm/progress")
async def vllm_progress(container: str = "vllm_node", fresh: bool = False):
    if not _re.fullmatch(r"[A-Za-z0-9][\w.-]{0,63}", container):
        raise HTTPException(400, "Invalid container name")
    return StreamingResponse(
        _load_progress_events(container, fresh=fresh), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Load log tail ─────────────────────────────────────────────────────────────
# A plain "last N lines" view, complementing the phase stream above. The engine's
# output lives in different places depending on how it was launched:
#   1. DMM-generated scripts run vLLM as the container's PID 1 → `docker logs`.
#   2. Recipe-backed launches (launch-cluster.sh) start the container as
#      `sleep infinity` and `docker exec` vLLM into it, so `docker logs` is EMPTY
#      and the output goes wherever the host-side `docker exec` process's stdout
#      points (e.g. ~/vllm-active.log for the vllm-active boot unit).
#   3. Last resort: the newest /tmp launch log DMM wrote.
# Observed 2026-10-13 after a reboot: case 2, with `docker logs` silent for 15 min
# while vLLM was actually downloading 37 GB of missing weights.

_LOG_TAIL_MAX_LINES = 500
_LOG_TAIL_READ_BYTES = 256 * 1024   # the vllm-active log reached 240 MB; never read it whole
_ANSI_RE = _re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _clean_log_lines(text: str, n: int) -> list:
    """Last n display lines: ANSI stripped, tqdm `\\r` redraws collapsed to their final state."""
    out = []
    for raw in text.split("\n"):   # not splitlines(): it also splits on bare \r
        line = _ANSI_RE.sub("", raw.rstrip("\r").rsplit("\r", 1)[-1])
        if line.strip():
            out.append(line)
    return out[-n:]


def _tail_file(path: str, n: int) -> list:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - _LOG_TAIL_READ_BYTES))
        data = f.read()
    text = data.decode("utf-8", errors="replace")
    if size > _LOG_TAIL_READ_BYTES:
        text = text.split("\n", 1)[-1]   # drop the partial first line
    return _clean_log_lines(text, n)


def _docker_exec_log_file(container: str, proc_root: str = "/proc") -> Optional[str]:
    """Host file receiving stdout of a `docker exec ... <container> ...` process, if any.

    The newest such process wins: a recipe launch may leave a short-lived exec
    (e.g. a mod applier) beside the long-running `vllm serve` one.
    """
    best = None   # (mtime, path)
    for pid in os.listdir(proc_root):
        if not pid.isdigit():
            continue
        try:
            argv = Path(f"{proc_root}/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in argv if a]
        if (len(args) < 3 or os.path.basename(args[0]) != "docker"
                or "exec" not in args[1:3] or container not in args):
            continue
        try:
            target = os.readlink(f"{proc_root}/{pid}/fd/1")
        except OSError:
            continue
        if target.startswith("/") and os.path.isfile(target):
            mtime = os.path.getmtime(target)
            if best is None or mtime > best[0]:
                best = (mtime, target)
    return best[1] if best else None


async def _docker_logs_tail(container: str, n: int) -> Optional[list]:
    """`docker logs --tail n`, stdout+stderr interleaved; None if the container is absent."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "logs", "--tail", str(n), container,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
    except (asyncio.TimeoutError, OSError):
        return None
    if proc.returncode != 0:
        return None
    return _clean_log_lines(out.decode("utf-8", errors="replace"), n)


async def _vllm_log_tail(container: str, n: int) -> dict:
    state = await _container_state(container)
    if state["exists"]:
        lines = await _docker_logs_tail(container, n)
        if lines:
            return {"source": f"docker logs {container}", "lines": lines,
                    "container_status": state["status"]}
        path = await asyncio.to_thread(_docker_exec_log_file, container)
        if path:
            return {"source": path, "lines": await asyncio.to_thread(_tail_file, path, n),
                    "container_status": state["status"]}
    import glob
    logs = sorted(glob.glob("/tmp/vllm_*.log"), key=os.path.getmtime, reverse=True)
    if logs:
        return {"source": logs[0], "lines": await asyncio.to_thread(_tail_file, logs[0], n),
                "container_status": state["status"]}
    return {"source": None, "lines": [], "container_status": state["status"]}


@app.get("/api/vllm/log-tail")
async def vllm_log_tail(container: str = "vllm_node", lines: int = 50):
    if not _re.fullmatch(r"[A-Za-z0-9][\w.-]{0,63}", container):
        raise HTTPException(400, "Invalid container name")
    n = max(1, min(int(lines), _LOG_TAIL_MAX_LINES))
    return await _vllm_log_tail(container, n)


# ── Pinned model (load on boot) ───────────────────────────────────────────────
# One vLLM profile can be pinned; the first time the manager starts in a new boot
# (keyed on the kernel's boot_id, so a manager restart mid-boot never relaunches)
# it launches that profile through the normal _engine_start path — same script,
# same admission check, same container as clicking Start.
#
# Deliberately conservative:
#   * Only profiles whose weights are fully on disk can be pinned or auto-started.
#     A boot must never turn into a silent 37 GB download (2026-10-13).
#   * If vLLM is already serving, or vllm_node is already running (another boot
#     unit got there first), it does nothing — it never stops a container.
#   * The boot is marked handled BEFORE launching, so a launch that takes the
#     manager down with it cannot loop.

_PIN_FILE = _APP_DIR / "pinned_model.json"
_BOOT_ID_FILE = Path("/proc/sys/kernel/random/boot_id")
_PIN_DOCKER_WAIT_S = 120


def _boot_id() -> str:
    try:
        return _BOOT_ID_FILE.read_text().strip()
    except OSError:
        return ""


def _read_pin_state() -> dict:
    try:
        data = json.loads(_PIN_FILE.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_pin_state(state: dict) -> None:
    tmp = _PIN_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, _PIN_FILE)


def _snapshot_complete(snap: Path) -> bool:
    """Every shard the safetensors index names resolves to a real file.

    Judged from the index, NOT from stray `.incomplete` blobs: those outlive an
    abandoned download (Qwen3.8-Flash-Next carries a 3 GB one from 2026-09-17
    beside a complete snapshot), while a download in flight is exactly a snapshot
    whose index names a shard that is not there yet.
    """
    index = snap / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        return bool(shards) and all((snap / s).is_file() for s in shards)
    return any(p.is_file() for p in snap.glob("*.safetensors"))


def _weights_incomplete(model_dir: Optional[str]) -> bool:
    """True if a safetensors model dir has no complete snapshot. Non-safetensors dirs pass."""
    if not model_dir:
        return False
    root = Path(model_dir)
    snaps = [d for d in (root / "snapshots").iterdir() if d.is_dir()] \
        if (root / "snapshots").is_dir() else [root]
    looks_safetensors = any(
        (s / "model.safetensors.index.json").exists() or any(s.glob("*.safetensors"))
        for s in snaps)
    if not looks_safetensors:
        return False   # GGUF etc. — model_missing is the only signal we have
    return not any(_snapshot_complete(s) for s in snaps)


# Pinned when nothing has been chosen yet; an explicit Unpin stores null and sticks.
# Override per box with config.json "vllm": {"default_pinned_profile": "<id>"}.
_DEFAULT_PIN_PROFILE = "start_hf_nvidia_qwen3.8-flash-next-nvfp4-hybrid"


def _effective_pin(state: dict) -> tuple:
    """(profile_id or None, is_default)."""
    if "profile" in state:
        return state["profile"], False
    default = _app_config.get("vllm", {}).get("default_pinned_profile", _DEFAULT_PIN_PROFILE)
    return default or None, bool(default)


def _pinnable_profile(profile_id: str) -> tuple:
    """(profile, problem) — problem is None when the profile can be launched from disk."""
    profile = next((p for p in _profiles_with_models("vllm") if p["id"] == profile_id), None)
    if not profile:
        return None, f"Profile '{profile_id}' not found"
    if profile.get("model_missing"):
        return profile, "its model weights are not on disk"
    if _weights_incomplete(profile.get("model_dir")):
        return profile, "its model download is incomplete"
    return profile, None


async def _pinned_autostart_once(profile_id: str) -> dict:
    """Launch the pinned profile if nothing else holds vLLM. Returns the outcome record."""
    def outcome(action: str, detail: str) -> dict:
        _logger.info("Pinned autostart: %s — %s", action, detail)
        return {"profile": profile_id, "action": action, "detail": detail,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    deadline = _time.monotonic() + _PIN_DOCKER_WAIT_S
    while (await _run("docker", "info", timeout=10)).returncode != 0:
        if _time.monotonic() > deadline:
            return outcome("failed", f"Docker not ready after {_PIN_DOCKER_WAIT_S}s")
        await asyncio.sleep(3)

    if await _vllm_health_ok():
        return outcome("skipped", "vLLM was already serving")
    state = await _container_state("vllm_node")
    if state["exists"] and state["status"] in ("running", "restarting", "created"):
        label = await _docker_label("vllm_node", "dgx.profile")
        who = f"profile {label}" if label else "an unlabeled launch (another boot unit?)"
        return outcome("skipped", f"vllm_node already {state['status']} with {who}")

    profile, problem = await asyncio.to_thread(_pinnable_profile, profile_id)
    if problem:
        return outcome("failed", f"Not launched: {problem}")
    try:
        res = await _engine_start(profile_id, lambda: _scan_profiles("vllm"), "vllm",
                                  engine_key="vllm")
    except HTTPException as e:
        return outcome("failed", str(e.detail))
    except Exception as e:
        return outcome("failed", f"{type(e).__name__}: {e}")
    return outcome("launched", res.get("message", "launched"))


async def _pinned_autostart() -> None:
    boot = _boot_id()
    if not boot:
        return
    if not _PIN_FILE.exists():
        # First run of this feature on the box: the default pin applies from the
        # NEXT boot. Deploying the manager must not itself launch a model.
        _write_pin_state({"handled_boot_id": boot})
        return
    state = _read_pin_state()
    profile_id, _ = _effective_pin(state)
    if not profile_id or state.get("handled_boot_id") == boot:
        return
    state["handled_boot_id"] = boot
    _write_pin_state(state)
    result = await _pinned_autostart_once(profile_id)
    state = _read_pin_state()
    state["last_autostart"] = result
    _write_pin_state(state)


class PinRequest(BaseModel):
    profile: str


@app.get("/api/vllm/pin")
async def get_vllm_pin():
    state = _read_pin_state()
    profile_id, is_default = _effective_pin(state)
    out = {"profile": profile_id, "is_default": is_default, "name": None, "problem": None,
           "pinned_at": state.get("pinned_at"),
           "last_autostart": state.get("last_autostart")}
    if profile_id:
        profile, problem = await asyncio.to_thread(_pinnable_profile, profile_id)
        out["name"] = profile["name"] if profile else None
        out["problem"] = problem
    return out


@app.put("/api/vllm/pin", dependencies=[Depends(verify_auth)])
async def set_vllm_pin(req: PinRequest):
    profile, problem = await asyncio.to_thread(_pinnable_profile, req.profile)
    if problem:
        raise HTTPException(404 if profile is None else 400, f"Cannot pin: {problem}")
    state = _read_pin_state()
    state.update(profile=req.profile,
                 pinned_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 # Pinning applies from the NEXT boot; it must not fire on the next
                 # manager restart within this one.
                 handled_boot_id=_boot_id())
    _write_pin_state(state)
    _logger.info("Pinned vLLM profile '%s' for boot", req.profile)
    return {"ok": True, "profile": req.profile, "name": profile["name"]}


@app.delete("/api/vllm/pin", dependencies=[Depends(verify_auth)])
async def clear_vllm_pin():
    state = _read_pin_state()
    old, _ = _effective_pin(state)
    state["profile"] = None   # explicit null, so the default does not come back
    state.pop("pinned_at", None)
    _write_pin_state(state)
    _logger.info("Unpinned vLLM profile '%s'", old)
    return {"ok": True, "unpinned": old}


# ── Dynamic engine routes ─────────────────────────────────────────────────────
# Auto-generate /api/{key}/profiles, status, stop, start for every engine.

for _ek, _ev in _ENGINES.items():
    def _make_engine_routes(key: str, eng: dict):
        @app.get(f"/api/{key}/profiles", name=f"{key}_profiles")
        async def profiles(k=key):
            return _profiles_with_models(k)

        @app.delete(f"/api/{key}/profiles/{{profile_id}}", name=f"{key}_profile_delete",
                    dependencies=[Depends(verify_auth)])
        async def delete_profile(profile_id: str, k=key):
            """Delete a profile's start script. Leaves model weights untouched."""
            return _delete_profile_script(k, profile_id)

        @app.get(f"/api/{key}/status", name=f"{key}_status")
        async def status(k=key, e=eng):
            out = await _engine_status(
                _engine_bases[k], e.get("docker_filter", k),
                e.get("health_path", "/health"), e.get("models_path"))
            # Settling here too means a launch that died with nobody watching the
            # progress stream still reports its verdict on the next status poll.
            if k in _INFLIGHT:
                await _prune_inflight()
            return {**out, "launch": _launch_status(k)}

        @app.post(f"/api/{key}/stop", name=f"{key}_stop",
                  dependencies=[Depends(verify_auth)])
        async def stop(k=key, e=eng):
            return await _engine_stop(_engine_bases[k], e["name"],
                                      e.get("docker_filter", k))

        @app.post(f"/api/{key}/start", name=f"{key}_start",
                  dependencies=[Depends(verify_auth)])
        async def start(req: EngineStartRequest, k=key):
            return await _engine_start(req.profile, lambda kk=k: _scan_profiles(kk), k,
                                       engine_key=k, force=req.force,
                                       recipe=req.recipe if k == "llamacpp" else None,
                                       overrides=req.overrides if k == "vllm" else None)

    _make_engine_routes(_ek, _ev)


@app.get("/api/llamacpp/recipes")
async def llamacpp_recipes():
    """The quant ladder the llama.cpp profile scripts read.

    llama.cpp differs from vLLM here: one GGUF repo ships ten quants of the same weights,
    so a script-per-quant would be ten near-identical files that drift. The ladder is data.
    """
    try:
        cfg = json.loads(_CONFIG_FILE.read_text())
    except Exception as e:
        return {"recipes": {}, "default": None, "error": str(e)}
    lc = cfg.get("llamacpp", {})
    return {"recipes": lc.get("recipes", {}) or {},
            "default": lc.get("default_recipe")}

# ── HuggingFace Download ───────────────────────────────────────────────────────

_HF_DOWNLOAD_SCRIPT = """
import sys, json, os, time, fnmatch, importlib.util
sys.stdout.reconfigure(line_buffering=True)
# Define the event reporter FIRST. Anything that raises before J exists dies as a bare
# traceback on stderr, which the parent turns into `log` events the UI discards — that is
# exactly how an orphaned hf_transfer NameError here stayed invisible while every download
# failed. Keep initialization inside the guarded block below so it can never regress.
J = lambda **kw: print(json.dumps(kw), flush=True)

try:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    # huggingface_hub 1.x downloads Xet-backed repos through hf_xet automatically; the
    # perf knob is HF_XET_HIGH_PERFORMANCE (raises hf_xet concurrency/throughput on big
    # shards). The old HF_HUB_ENABLE_HF_TRANSFER/hf_transfer path is superseded by Xet.
    # Must be set before importing huggingface_hub; guarded so downloads still work if
    # hf_xet is absent (falls back to the default HTTP path).
    _has_xet = importlib.util.find_spec("hf_xet") is not None
    if _has_xet:
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import list_repo_tree, hf_hub_download
    from pathlib import Path

    repo = os.environ.get("HF_REPO_ID")
    if not repo:
        raise RuntimeError("HF_REPO_ID is not set")
    local_dir = os.environ.get("HF_LOCAL_DIR") or None
    ignore = json.loads(os.environ.get("HF_IGNORE_PATTERNS") or "[]")
    allow = json.loads(os.environ.get("HF_ALLOW_PATTERNS") or "[]")
    J(status="starting", repo=repo)
    if _has_xet:
        J(status="Xet acceleration enabled")
except Exception as e:
    J(status="error", error=f"startup failed: {e}")
    raise SystemExit(0)

def _keep(p):
    if allow and not any(fnmatch.fnmatch(p, g) for g in allow):
        return False
    if ignore and any(fnmatch.fnmatch(p, g) for g in ignore):
        return False
    return True

try:
    entries = [e for e in list_repo_tree(repo, recursive=True)
               if hasattr(e, 'size') and not e.path.startswith('.')]
    if ignore or allow:
        kept = [e for e in entries if _keep(e.path)]
        skipped = len(entries) - len(kept)
        skipped_gb = sum(e.size or 0 for e in entries if not _keep(e.path)) / 1024**3
        if skipped:
            J(status=f"Skipping {skipped} file(s) ({skipped_gb:.1f} GB) by pattern")
        entries = kept
    total_files = len(entries)
    total_bytes = sum(e.size or 0 for e in entries)
    J(status=f"Found {total_files} files ({total_bytes/1024**3:.1f} GB)")
    done_bytes = 0
    dl_start = time.time()
    errors = []
    result_path = None
    for i, entry in enumerate(entries, 1):
        fname = entry.path
        fsize = entry.size or 0
        sz_str = f"{fsize/1024**2:.0f} MB" if fsize > 1024**2 else f"{fsize/1024:.0f} KB" if fsize > 1024 else f"{fsize} B"
        J(file_start=dict(idx=i, total=total_files, name=fname, size_str=sz_str))
        t0 = time.time()
        try:
            dl_kw = dict(repo_id=repo, filename=fname)
            if local_dir:
                dl_kw["local_dir"] = local_dir
            fpath = hf_hub_download(**dl_kw)
            if result_path is None:
                result_path = str(Path(fpath).parent)
        except Exception as exc:
            errors.append(fname)
            J(file_error=dict(idx=i, name=fname, error=str(exc)))
            continue
        done_bytes += fsize
        elapsed = max(time.time() - t0, 0.001)
        total_elapsed = max(time.time() - dl_start, 0.001)
        speed = fsize / elapsed
        pct = done_bytes / total_bytes * 100 if total_bytes else 100
        if speed >= 1024**2:    spd = f"{speed/1024**2:.0f} MiB/s"
        elif speed >= 1024:     spd = f"{speed/1024:.0f} KiB/s"
        else:                   spd = f"{speed:.0f} B/s"
        J(progress=dict(pct=round(pct,1), done_mb=round(done_bytes/1024**2,1),
                        total_mb=round(total_bytes/1024**2,1), speed=spd,
                        idx=i, total_files=total_files, file=fname))
    total_elapsed = time.time() - dl_start
    avg = done_bytes / max(total_elapsed, 0.001)
    avg_str = f"{avg/1024**2:.0f} MiB/s" if avg >= 1024**2 else f"{avg/1024:.0f} KiB/s"
    out_path = local_dir or result_path or "HF cache"
    J(status="complete", path=out_path, avg_speed=avg_str,
      elapsed=f"{total_elapsed/60:.1f} min" if total_elapsed > 60 else f"{total_elapsed:.0f}s",
      errors=len(errors))
except Exception as e:
    J(status="error", error=str(e))
"""

_HF_REPO_RE = _re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
_VALID_URL_RE = _re.compile(r"^https?://[a-zA-Z0-9._-]+(:\d{1,5})?(/.*)?$")


def _validate_service_url(url: str, label: str = "URL"):
    """Validate a service URL has valid format and port range."""
    if not _VALID_URL_RE.match(url):
        raise HTTPException(400, f"Invalid {label} — must be http://host:port or https://host:port")
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        raise HTTPException(400, f"Invalid {label} — port must be between 1 and 65535")
_CONTAINER_ID_RE = _re.compile(r"^[a-f0-9]{12,64}$")


def _safe_profile_slug(name: str) -> str:
    slug = _re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip().lower())
    slug = _re.sub(r"_+", "_", slug).strip("._-")
    return slug[:96] or "hf_model"


def _path_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def _allowed_model_roots() -> list[Path]:
    roots = [HF_CACHE_DIR]
    for d in _load_custom_dirs():
        try:
            roots.append(Path(os.path.expanduser(d)))
        except Exception:
            pass
    return roots


def _looks_like_model_dir(d: Path) -> bool:
    """True only for a directory that is itself one model.

    Deliberately strict. `/opt/models/hub` is a 282 GB *cache root* full of
    models--* entries; it is a directory under an allowed root, and the token
    'hub' appears in every HF path, so a laxer test made it a delete candidate
    for a profile whose real model directory had been removed.
    """
    if d.name.startswith(".") or d.name in ("hub", "blobs", "snapshots", "refs"):
        return False
    if (d / "config.json").exists():
        return True
    if (d / "snapshots").is_dir() and not any(
            c.name.startswith("models--") for c in d.iterdir() if c.is_dir()):
        return True
    return False


def _candidate_model_dirs() -> list[Path]:
    """Every top-level model directory under the allowed roots."""
    dirs = []
    for root in _allowed_model_roots():
        try:
            dirs += [d for d in root.iterdir() if d.is_dir() and _looks_like_model_dir(d)]
        except Exception:
            continue
    return dirs


def _profiles_with_models(engine_key: str) -> list:
    """Profiles for an engine, annotated with the model dir each one launches.

    The UI needs `model_dir` to offer a weights delete next to a profile delete;
    `model_size_gb` so the confirm can state what is actually being freed.
    """
    model_dirs = _candidate_model_dirs()
    out = []
    for p in _scan_profiles(engine_key):
        d = _script_model_dir(p["script"], model_dirs)
        p["model_dir"] = str(d) if d else None
        p["model_missing"] = bool(d is None)
        if d:
            blobs = d / "blobs"
            src = blobs if blobs.exists() else d
            try:
                p["model_size_gb"] = round(
                    sum(f.stat().st_size for f in src.rglob("*") if f.is_file()) / 1e9, 1)
            except Exception:
                p["model_size_gb"] = None
        else:
            p["model_size_gb"] = None
        out.append(p)
    return out


def _delete_profile_script(engine_key: str, profile_id: str) -> dict:
    """Remove a start_*.sh for an engine, by profile id (the script stem)."""
    d = _engine_dirs.get(engine_key)
    if not d:
        raise HTTPException(404, "Unknown engine")
    # Reject traversal: the id is a stem, never a path.
    if "/" in profile_id or "\\" in profile_id or profile_id.startswith("."):
        raise HTTPException(400, "Invalid profile id")
    script = (d / f"{profile_id}.sh").resolve()
    try:
        script.relative_to(d.resolve())
    except ValueError:
        raise HTTPException(400, "Profile is outside the engine directory")
    if not script.exists():
        raise HTTPException(404, "Profile not found")
    script.unlink()
    _script_content_cache.pop(str(script), None)
    _logger.info("Deleted %s profile script %s", engine_key, script.name)
    return {"ok": True, "deleted": str(script)}


def _find_launch_dir(path: Path) -> Path:
    """Accept an HF model dir, snapshot dir, or flat model dir and return the launch dir."""
    if (path / "config.json").exists():
        return path
    snaps = path / "snapshots"
    if snaps.exists():
        candidates = [s for s in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                      if s.is_dir() and (s / "config.json").exists()]
        if candidates:
            return candidates[0]
    raise HTTPException(400, "Could not find a launchable snapshot with config.json")


def _profile_model_info(launch_dir: Path, requested_name: str | None = None) -> dict:
    config = {}
    try:
        config = json.loads((launch_dir / "config.json").read_text())
    except Exception:
        pass
    model_name = requested_name or launch_dir.name
    hf_root = launch_dir
    for parent in launch_dir.parents:
        if parent.name.startswith("models--"):
            hf_root = parent
            tail = parent.name[8:]
            parts = tail.split("--", 1)
            if len(parts) == 2:
                model_name = f"{parts[0]}/{parts[1]}"
            break
    fmt = _detect_format(hf_root, is_hf_cache=hf_root.name.startswith("models--"))
    hints = _infer_from_name(model_name.split("/")[-1])
    inferred = _infer_from_config(config, hints)
    task_label = _task_from_modalities(inferred.get("modalities", ["Text"]))
    if hf_root.name.startswith("models--") and (hf_root / "blobs").exists():
        try:
            size_gb = round(sum(f.stat().st_size for f in (hf_root / "blobs").iterdir() if f.is_file()) / 1e9, 1)
        except Exception:
            size_gb = _dir_size_gb(hf_root)
    else:
        size_gb = _dir_size_gb(launch_dir)
    # VRAM estimate = weights (≈ on-disk size, scaled by how much the format
    # expands when loaded) + a fixed overhead for CUDA context, activations and
    # the fp8 KV cache. Already-quantized weights load ~1:1, so the old flat
    # 1.35× over-inflated every 4-/8-bit model by ~35% and tripped admission on
    # a model that actually fits (e.g. gpt-oss-120b FP4: 100→81 GB).
    _dtype = (inferred.get("dtype") or "").upper()
    _weight_mult = (
        1.05 if _dtype in ("FP4", "INT4") else
        1.15 if _dtype in ("FP8", "INT8") else
        1.35  # BF16/FP16/Unknown: fp16 weights + workspace headroom
    )
    vram_gb = int(min(112, max(16, round((size_gb * _weight_mult) + 12))))
    return {
        "name": model_name,
        "served": model_name.replace("/", "--"),
        "fmt": fmt,
        "dtype": inferred.get("dtype") or "Unknown",
        "is_moe": inferred.get("is_moe"),
        "modalities": inferred.get("modalities", ["Text"]),
        "task_label": task_label,
        "size_gb": size_gb,
        "vram_gb": vram_gb,
        "architectures": (config.get("architectures", [])
                          if isinstance(config.get("architectures", []), list) else []),
    }


def _container_model_mount(launch_dir: Path, slug: str) -> tuple[list[str], str]:
    hf_cache_parent = HF_CACHE_DIR.parent.resolve()  # ~/.cache/huggingface
    if _path_under(launch_dir, hf_cache_parent):
        rel = launch_dir.resolve().relative_to(hf_cache_parent)
        # Deliberately NOT shlex.quote'd: this line is a constant, and it relies on the
        # shell expanding $HOME at launch time. Quoting would make $HOME a literal and
        # break every cache-backed profile. No untrusted value is interpolated here.
        return [
            '  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \\',
        ], "/root/.cache/huggingface/" + str(rel).replace(os.sep, "/")
    # HF-layout repo outside HF_CACHE_DIR (i.e. under a custom dir such as
    # /opt/models or /mnt/models). Entries in snapshots/<rev>/ are relative
    # symlinks to ../../blobs/<hash>, so mounting the snapshot dir alone leaves
    # every file dangling inside the container and vLLM aborts with
    # "Invalid repository ID or local directory specified". Mount the whole
    # models--* repo (blobs/ + snapshots/) and point --model at the subpath.
    resolved = launch_dir.resolve()
    for repo_root in (resolved, *resolved.parents):
        if (repo_root.name.startswith("models--")
                and (repo_root / "blobs").is_dir()
                and (repo_root / "snapshots").is_dir()):
            rel = resolved.relative_to(repo_root)
            container_root = f"/models/{slug}"
            container_model = container_root
            if rel.parts:
                container_model += "/" + rel.as_posix()
            return [
                f'  -v {shlex.quote(f"{repo_root}:{container_root}:ro")} \\',
            ], container_model
    # Flat model dir: files live directly inside, safe to mount on its own.
    return [
        f'  -v {shlex.quote(f"{launch_dir}:/models/{slug}:ro")} \\',
    ], f"/models/{slug}"


# A served model name ends up as a shell word in a generated start script AND in the
# `# Name:` comment header that _parse_script_meta reads back. Anything outside this set is
# rejected outright: grammar first, shlex.quote second, because defence-in-depth here is
# cheap and the blast radius is arbitrary code execution as the service user.
_SERVED_NAME_RE = _re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_MOE_BACKEND_RE = _re.compile(r"^[a-z0-9_]{1,64}$")


def _validate_served_name(name: str) -> str:
    """Reject any model name that could break out of a shell word or a comment line."""
    if not isinstance(name, str) or not _SERVED_NAME_RE.match(name):
        raise HTTPException(
            400,
            "Invalid model name. Allowed characters: letters, digits, dot, underscore, "
            "hyphen and forward slash (max 128 chars).")
    return name


def _one_line(value: str) -> str:
    """Flatten a value destined for a single-line `# Header:` comment."""
    return _re.sub(r"[\r\n]+", " ", str(value)).strip()


def _vllm_serve_command(image: str, cfg: dict) -> str:
    """Return the serve subcommand this image needs, or "" if its entrypoint serves already.

    Entrypoint semantics belong to the image, not to the model. Two shapes verified on this
    box:

      eugr/spark-vllm:latest → Entrypoint ["/opt/nvidia/nvidia_entrypoint.sh"], Cmd null.
                               That script execs its arguments, so without an explicit
                               `vllm serve` the container tries to exec `--model` and dies.
      vllm/vllm-openai:*     → its entrypoint already starts the OpenAI API server, so
                               arguments are server flags and `vllm serve` must NOT be added.

    The known-good hand-written profiles/vLLM/start_hf_qwen_qwen3-8b.sh uses exactly this
    form on the eugr image. Deliberately NOT using `docker run --entrypoint vllm`: that
    bypasses nvidia_entrypoint.sh, which does CUDA environment setup inside the image.

    Unknown images default to the explicit form, which is the safe direction — `vllm serve`
    also works when passed as the container command to an image that execs its arguments.
    """
    if "serve_command" in (cfg or {}):
        # Explicit wins, including an empty string meaning "add nothing" (same idiom as
        # vllm.moe_backend).
        val = (cfg or {}).get("serve_command")
        return "" if val is None else str(val).strip()
    ref = (image or "").split("@")[0]  # drop any @sha256: digest before matching
    return "" if "vllm-openai" in ref else "vllm serve"


def _resolve_recipe_model(model_name: str, vllm_cfg: dict) -> tuple[Optional[str], list[str]]:
    """Choose the deterministic most-specific configured recipe glob."""
    recipes = vllm_cfg.get("recipes") if isinstance(vllm_cfg, dict) else None
    if not isinstance(recipes, dict) or not recipes:
        return None, []
    folded_name = str(model_name).casefold()
    matches = []
    for pattern, recipe_name in recipes.items():
        if not isinstance(pattern, str):
            continue
        if fnmatch.fnmatchcase(folded_name, pattern.casefold()):
            matches.append((pattern, recipe_name))
    if not matches:
        return None, []

    def _specificity(item):
        pattern = item[0]
        wildcard_count = sum(pattern.count(char) for char in "*?[")
        literal_length = sum(char not in "*?[]" for char in pattern)
        return wildcard_count, -literal_length, pattern.casefold(), pattern

    pattern, recipe_name = min(matches, key=_specificity)
    warnings = []
    if len(matches) > 1:
        warnings.append(
            f"multiple recipe patterns match {model_name!r}; chose {pattern!r}")
    if not isinstance(recipe_name, str) or not _re.fullmatch(r"[\w.-]+", recipe_name):
        warnings.append(f"invalid recipe name {recipe_name!r} for pattern {pattern!r}")
        return None, warnings
    return recipe_name, warnings


def _kv_dtype_from_config(config: dict) -> Optional[str]:
    """Return fp8 only for an explicit model-owned floating 8-bit KV declaration."""
    if not isinstance(config, dict):
        return None
    candidates = [config]
    if isinstance(config.get("text_config"), dict):
        candidates.append(config["text_config"])
    for candidate in candidates:
        quant = candidate.get("quantization_config")
        if not isinstance(quant, dict):
            continue
        if str(quant.get("kv_cache_dtype", "")).casefold() == "fp8":
            return "fp8"
        scheme = quant.get("kv_cache_scheme")
        if not isinstance(scheme, dict):
            continue
        try:
            eight_bit = int(scheme.get("num_bits")) == 8
        except (TypeError, ValueError):
            eight_bit = False
        kind = " ".join(str(scheme.get(key, "")).casefold()
                        for key in ("type", "dtype"))
        if eight_bit and ("float" in kind or "fp8" in kind):
            return "fp8"
    return None


def _resolve_launch(config: dict, info: dict, vllm_cfg: dict) -> dict:
    """Resolve recipe delegation or derived Docker flags for one model."""
    name = str(info.get("name", ""))
    is_gpt_oss = "gpt-oss" in name.lower() or "gpt_oss" in name.lower()
    if is_gpt_oss:
        return {"shape": "docker", "gpt_oss": True}

    recipe_name, warnings = _resolve_recipe_model(name, vllm_cfg)
    if recipe_name is not None:
        res_dir = vllm_cfg.get("recipe_dir") or "~/spark-vllm-docker/recipes"
        record, reader_warnings = _read_recipe(res_dir, recipe_name)
        warnings.extend(reader_warnings)
        if record is not None:
            if record.get("cluster_only") is True:
                warnings.append(f"recipe {recipe_name!r} is cluster_only")
            if record.get("port") is not None and record["port"] != 8000:
                warnings.append(
                    f"recipe {recipe_name!r} uses port {record['port']}, not 8000")
            return {
                "shape": "recipe", "recipe": recipe_name,
                "record": record, "warnings": warnings,
            }

    kv_dtype = _kv_dtype_from_config(config)
    spec = _derive_launch_spec(
        config, weights_gb=info.get("size_gb", 0.0), pool_gb=121.0,
        kv_dtype_bytes=1 if kv_dtype == "fp8" else 2)
    warnings.extend(spec.get("warnings") or [])
    max_model_len = spec.get("max_model_len")
    if not isinstance(max_model_len, (int, float)) or max_model_len <= 0:
        max_model_len = None
    else:
        max_model_len = int(max_model_len)
    util = spec.get("recommended_util")
    if not isinstance(util, (int, float)) or util <= 0.10:
        util = None
    else:
        util = float(util)
    return {
        "shape": "docker", "kv_dtype": kv_dtype, "util": util,
        "max_model_len": max_model_len, "warnings": warnings,
        # The full spec is threaded through so `_vllm_script_preamble` can emit the
        # `# Derived:` header without re-deriving. Historically this function dropped
        # fourteen of the spec's keys on the floor and the card had nothing to show.
        "spec": spec,
    }


# The `# Derived:` header is a versioned data format read back by `_parse_script_meta`.
# Bump when the shape changes; readers must tolerate an unknown version.
_SCRIPT_META_VERSION = 1

# Placeholder fallbacks used when the spec could not derive a number. These are the same
# constants the `${VAR:-N}` emission used inline before they were hoisted here — hoisting
# is what makes "one source of truth, two renderings" literally true.
_GPT_OSS_MAX_MODEL_LEN = 65536
_FALLBACK_MAX_MODEL_LEN = 32768
_FALLBACK_UTIL = 0.75
_DEFAULT_MAX_NUM_SEQS = 2


def _launch_defaults(resolved: dict) -> dict:
    """The three numbers that become the `${VAR:-N}` placeholder defaults.

    Single source of truth: the script argv and the `# Derived:` header both read this,
    so the header can never advertise a context the script would not actually use.
    """
    if resolved.get("gpt_oss"):
        # gpt-oss takes the full-precision KV path with a fixed context; `_resolve_launch`
        # short-circuits before deriving a spec for it.
        return {"max_model_len": _GPT_OSS_MAX_MODEL_LEN, "util": _FALLBACK_UTIL,
                "max_num_seqs": _DEFAULT_MAX_NUM_SEQS}
    ml = resolved.get("max_model_len")
    util = resolved.get("util")
    return {
        "max_model_len": int(ml) if ml is not None else _FALLBACK_MAX_MODEL_LEN,
        "util": float(util) if util is not None else _FALLBACK_UTIL,
        "max_num_seqs": _DEFAULT_MAX_NUM_SEQS,
    }


def _json_num(value):
    """Coerce to a JSON-representable number, or None. NaN/Inf are not valid JSON."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if value != value or value in (float("inf"), float("-inf")):
            return None
    except Exception:
        return None
    return int(value) if isinstance(value, int) else float(value)


def _script_meta_headers(info: dict, resolved: Optional[dict]) -> str:
    """Emit the four machine-readable header comments `_parse_script_meta` reads back.

    Each is a single line of compact JSON after the colon so the parser has exactly one
    shape to handle. Warning strings embed `{value!r}` of vendor-supplied config fields,
    so they are flattened AND json-escaped — a raw newline would break the contract.
    """
    if not resolved:
        return ""
    if resolved.get("shape") == "recipe":
        derived = {
            "v": _SCRIPT_META_VERSION,
            "editable": False,
            "reason": "the recipe YAML owns these flags",
        }
        recommended = {}
    else:
        defaults = _launch_defaults(resolved)
        spec = resolved.get("spec") or {}
        derived = {
            "v": _SCRIPT_META_VERSION,
            "editable": True,
            "max_model_len": defaults["max_model_len"],
            "max_fitting_context": _json_num(spec.get("max_fitting_context")),
            "declared_max_context": _json_num(spec.get("declared_max_context")),
            "max_num_seqs": defaults["max_num_seqs"],
            "util": defaults["util"],
        }
        recommended = {
            "gpu_memory_utilization": _json_num(spec.get("recommended_util")),
            "max_model_len": _json_num(spec.get("max_model_len")),
        }
    warnings = [_one_line(w) for w in (info.get("warnings") or [])]
    dump = lambda obj: json.dumps(obj, separators=(",", ":"))
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    return (
        f"# Derived: {dump(derived)}\n"
        f"# Recommended: {dump(recommended)}\n"
        f"# Warnings: {dump(warnings)}\n"
        f"# Generated: {stamp}\n"
    )


def _generated_vram_header(info: dict, resolved: Optional[dict]) -> float | int:
    """The `# VRAM:` value a generated script declares: what vLLM will reserve.

    `round(util × MemTotal GiB)` whenever the launch util is known — the docker shape's
    placeholder default, or a recipe's `--gpu-memory-utilization`. Only when no util
    is knowable does it fall back to the weights estimate, which admission then treats
    as the `header` source of last resort (05-01).
    """
    util = None
    if resolved and resolved.get("shape") == "recipe":
        util = (resolved.get("record") or {}).get("gpu_memory_utilization")
    elif resolved:
        util = _launch_defaults(resolved)["util"]
    if isinstance(util, (int, float)) and not isinstance(util, bool) and 0 < util <= 1:
        return round(float(util) * _mem_total_gib())
    return info["vram_gb"]


def _vllm_script_preamble(info: dict, launch_dir: Path, *, recipe_backed: bool,
                          resolved: Optional[dict] = None) -> str:
    """The single shared owner of generated profile metadata and collision cleanup."""
    if recipe_backed:
        rationale = (
            "# Recipe-backed: the YAML remains the source of truth for measured flags and\n"
            "# in-container mods that a generated docker command cannot reproduce.\n")
    else:
        rationale = ""
    return f"""#!/bin/bash
# Name: HF {_one_line(info['name'])}
# Description: Local HF snapshot via vLLM ({_one_line(info['dtype'])}, {info['size_gb']:.1f} GB on disk)
# VRAM: {_generated_vram_header(info, resolved)}
#
# Auto-generated by DGX Model Manager from:
# {_one_line(launch_dir)}
{_script_meta_headers(info, resolved)}{rationale}set -euo pipefail

docker rm -f vllm_node 2>/dev/null || true

"""


# Defence in depth behind `_OVERRIDE_ENV`'s allow-list: the placeholders expand host-side
# straight into docker argv, so a value that reached the environment by any other route
# (a stray `export`, a hand-edited unit) must abort before `docker run`, not after.
_VLLM_OVERRIDE_GUARD = r"""# Override guard — these expand into docker argv.
for _dmm_var in VLLM_MAX_MODEL_LEN VLLM_MAX_NUM_SEQS; do
  _dmm_val="${!_dmm_var:-}"
  if [[ -n "$_dmm_val" && ! "$_dmm_val" =~ ^[0-9]+$ ]]; then
    echo "Invalid $_dmm_var: expected a positive integer, got '$_dmm_val'" >&2
    exit 2
  fi
done
if [[ -n "${VLLM_GPU_MEMORY_UTILIZATION:-}" \
   && ! "${VLLM_GPU_MEMORY_UTILIZATION}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "Invalid VLLM_GPU_MEMORY_UTILIZATION: expected a decimal, got" \
       "'${VLLM_GPU_MEMORY_UTILIZATION}'" >&2
  exit 2
fi
unset _dmm_var _dmm_val

"""


# Node identity guard, shared verbatim by generated scripts and the hand-written
# profiles that support a second node (tests check that the copies match). Unset
# variables reproduce single-node behaviour: alias `vllm-active`, published on every
# interface. 127.0.0.1:18000 is the overnight runner's isolation binding.
_NODE_ENV_GUARD = r"""# Node identity (DGX Model Manager config.json "node"); unset keeps single-node defaults.
case "${VLLM_PUBLISH_BINDING:-8000}" in
  8000|127.0.0.1:18000) ;;
  *) [[ "${VLLM_PUBLISH_BINDING}" =~ ^100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}:8000$ ]] \
       || { echo "Invalid VLLM_PUBLISH_BINDING" >&2; exit 2; } ;;
esac
# A node bound to its Tailscale address also publishes loopback, so local tools and ssh
# tunnels find the engine on 127.0.0.1:8000 as they do on a single-node box. Loopback is
# reachable only from the host itself. DMM_PUBLISH_LOOPBACK=0 turns it off.
PUBLISH_LOOPBACK=()
if [[ "${VLLM_PUBLISH_BINDING:-8000}" == 100.* && "${DMM_PUBLISH_LOOPBACK:-1}" == 1 ]]; then
  PUBLISH_LOOPBACK=(-p 127.0.0.1:8000:8000)
fi
[[ "${DMM_SERVED_ALIAS:-vllm-active}" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$ ]] \
  || { echo "Invalid DMM_SERVED_ALIAS" >&2; exit 2; }

"""


def _profile_label_args(profile_label: str, engine: str = "vllm") -> str:
    """`--label` flags that let admission identify this launch's container (05-02).

    Reclaim credit is granted ONLY to a container whose `dgx.profile` label names a
    known profile; an unlabeled container is "unknown" and earns nothing. Every
    generated launch therefore labels itself. The value is the script stem minus
    `start_`, which is what `_running_profile_vram_credit` matches.
    """
    return (f"--label {shlex.quote('dgx.profile=' + profile_label)} "
            f"--label {shlex.quote('dgx.engine=' + engine)}")


def _recipe_profile_body(recipe_dir, recipe_name: str, profile_label: str = "") -> str:
    recipe_path = Path(os.path.expanduser(os.fspath(recipe_dir)))
    label_block = ""
    if profile_label:
        # launch-cluster.sh appends $VLLM_SPARK_EXTRA_DOCKER_ARGS (word-split) to its
        # `docker run`; that is the only seam for labelling a recipe-backed container.
        labels = _profile_label_args(profile_label)
        # Assigned outright, not appended: these scripts run under `set -u`, and the
        # recipe shape must stay free of `${VLLM_*}` placeholders (it is not
        # parameterizable — the recipe YAML owns its flags).
        label_block = (
            "# Label the container so admission can credit it on the next swap.\n"
            f"export VLLM_SPARK_EXTRA_DOCKER_ARGS=\"{labels}\"\n")
    return f"""RECIPE_DIR={shlex.quote(str(recipe_path))}
RECIPE={shlex.quote(recipe_name)}
{label_block}
# recipe_dir owns the YAMLs; run-recipe.sh is its sibling in the checkout root.
cd "$RECIPE_DIR/.."
# Detached mode lets DMM read progress uniformly from docker logs.
exec ./run-recipe.sh "$RECIPE" -d
"""


def _build_vllm_profile_script(launch_dir: Path, model_name: str | None = None) -> tuple[str, str, dict]:
    info = _profile_model_info(launch_dir, model_name)
    if info["fmt"] not in ("safetensors", "pytorch"):
        raise HTTPException(400, f"Only safetensors/PyTorch snapshots can be used with vLLM; found {info['fmt']}")
    if info.get("task_label") not in ("Text Gen", "Vision LLM"):
        raise HTTPException(400, f"Only text/vision LLM snapshots can be added to vLLM; detected {info.get('task_label')}")
    # Validate the name that actually reaches the script — including one recovered from a
    # models--* ancestor, not just the caller-supplied one.
    _validate_served_name(info["name"])
    _validate_served_name(info["served"])
    slug = _safe_profile_slug(info["name"])
    script_name = f"start_hf_{slug}.sh"
    _vllm_cfg = _live_vllm_cfg()
    try:
        config = json.loads((launch_dir / "config.json").read_text())
        if not isinstance(config, dict):
            config = {}
    except Exception:
        config = {}
    resolved = _resolve_launch(config, info, _vllm_cfg)
    info["warnings"] = list(resolved.get("warnings") or [])
    if resolved["shape"] == "recipe":
        preamble = _vllm_script_preamble(
            info, launch_dir, recipe_backed=True, resolved=resolved)
        res_dir = _vllm_cfg.get("recipe_dir") or "~/spark-vllm-docker/recipes"
        return (script_name, preamble + _recipe_profile_body(
            res_dir, resolved["recipe"],
            profile_label=script_name.removesuffix(".sh").removeprefix("start_")), info)
    # The docker preamble is deliberately built LAST (just before script assembly):
    # capability warnings are appended to info["warnings"] further down, and the
    # `# Warnings:` header must carry the complete list, not a prefix of it.

    mounts, container_model = _container_model_mount(launch_dir, slug)
    dtype = info["dtype"]
    is_fp4 = dtype in ("FP4", "INT4") or "fp4" in info["name"].lower() or "nvfp4" in info["name"].lower()
    is_moe = bool(info["is_moe"]) or "moe" in info["name"].lower() or "a3b" in info["name"].lower()
    # gpt-oss family uses the OpenAI harmony chat format + MXFP4 weights. On GB10
    # (sm_121) the stock vllm-openai Marlin MXFP4 kernel miscomputes the first decode
    # token (vLLM #37030) → harmony parser desync → OpenWebUI token-soup. The
    # SM121-patched eugr/spark-vllm image (vLLM 0.23.1) fixes it. See
    # profiles/vLLM/start_hf_openai_gpt-oss-120b.sh for the full root-cause writeup.
    is_gpt_oss = "gpt-oss" in info["name"].lower() or "gpt_oss" in info["name"].lower()

    env_lines = [
        "  -e HF_HUB_OFFLINE=1 \\",
        "  -e CUDA_DEVICE_MAX_CONNECTIONS=8 \\",
    ]
    if is_gpt_oss:
        # Harmony/MXFP4 on sm_121: seed the o200k vocab for offline openai_harmony,
        # force Marlin MoE with the SM121 split-K atomic-add race fix. NOT
        # VLLM_NVFP4_GEMM_BACKEND (that's for NVFP4 models and is a no-op here).
        env_lines += [
            "  -e TIKTOKEN_ENCODINGS_BASE=/root/.cache/huggingface/harmony-encodings \\",
            "  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \\",
            "  -e VLLM_USE_FLASHINFER_MOE_FP4=0 \\",
            "  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \\",
        ]
    elif is_fp4:
        env_lines += [
            "  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \\",
            "  -e VLLM_USE_FLASHINFER_MOE_FP4=0 \\",
            "  -e VLLM_NVFP4_GEMM_BACKEND=marlin \\",
        ]

    # shlex.quote every dynamic atom (defence-in-depth behind _validate_served_name). It
    # supplies its own quoting, so these must NOT also be wrapped in double quotes —
    # double-quoting its output would reintroduce $(...) evaluation. The node alias is a
    # parameter expansion, validated by _NODE_ENV_GUARD, so it IS double-quoted.
    # One source of truth for the three placeholder defaults; the `# Derived:` header
    # renders the same dict.
    _defaults = _launch_defaults(resolved)
    arg_lines = [
        f'  --model {shlex.quote(container_model)} \\',
        f'  --served-model-name {shlex.quote(info["name"])} {shlex.quote(info["served"])} "${{DMM_SERVED_ALIAS:-vllm-active}}" \\',
        "  --host 0.0.0.0 --port 8000 \\",
        "  --trust-remote-code --dtype auto \\",
        # Placeholders are deliberately NOT shlex.quote'd: the comment above concerns
        # dynamic atoms, and these must stay bash-expandable. The derived value is the
        # default, so an unset environment reproduces today's script exactly.
        f"  --gpu-memory-utilization ${{VLLM_GPU_MEMORY_UTILIZATION:-"
        f"{_defaults['util']}}} \\",
    ]
    if is_gpt_oss:
        # Full-precision KV (fp8 KV is unneeded on the 128 GB unified pool and adds
        # sampling-tail noise on the harmony path); 65536 = ~324K token KV capacity.
        arg_lines += [
            f"  --max-model-len ${{VLLM_MAX_MODEL_LEN:-{_defaults['max_model_len']}}} \\",
            f"  --max-num-seqs ${{VLLM_MAX_NUM_SEQS:-{_defaults['max_num_seqs']}}} \\",
            "  --enable-chunked-prefill \\",
        ]
    else:
        arg_lines += [
            f"  --max-model-len ${{VLLM_MAX_MODEL_LEN:-{_defaults['max_model_len']}}} \\",
            f"  --max-num-seqs ${{VLLM_MAX_NUM_SEQS:-{_defaults['max_num_seqs']}}} \\",
        ]
        if resolved.get("kv_dtype") == "fp8":
            arg_lines.append("  --kv-cache-dtype fp8 --enable-chunked-prefill \\")
        else:
            arg_lines.append("  --enable-chunked-prefill \\")
    # On GB10 (sm_121) Marlin MoE miscomputes for some architectures; setting
    # vllm.moe_backend to "" in config.json omits the flag and lets vLLM autoselect.
    _moe_backend = _vllm_cfg.get("moe_backend", "marlin")
    _moe_backend = "" if _moe_backend is None else str(_moe_backend).strip()
    if (is_moe or is_gpt_oss) and _moe_backend:
        if not _MOE_BACKEND_RE.match(_moe_backend):
            raise HTTPException(400, "Invalid vllm.moe_backend: expected lowercase letters, "
                                     "digits and underscores only.")
        arg_lines.append(f"  --moe-backend {_moe_backend} \\")
    if not is_gpt_oss:
        tool_parser, reasoning_parser, capability_warnings = (
            _capability_emission_details(_capability_entry(info)))
        info["warnings"].extend(capability_warnings)
        if tool_parser is not None:
            arg_lines += [
                "  --enable-auto-tool-choice \\",
                f"  --tool-call-parser {shlex.quote(tool_parser)} \\",
            ]
        if reasoning_parser is not None:
            arg_lines.append(
                f"  --reasoning-parser {shlex.quote(reasoning_parser)} \\")
    arg_lines.append("  --generation-config vllm")

    # Whether an explicit `vllm serve` is needed is a property of the IMAGE, not of the
    # model family. Treating it as model-specific meant every generated non-gpt-oss script
    # was unlaunchable whenever config.json pointed `vllm.image` at an exec-args image.
    if is_gpt_oss:
        image = _vllm_cfg.get("image_gpt_oss") or "eugr/spark-vllm:latest"
    else:
        image = _vllm_cfg.get("image") or "vllm/vllm-openai:v0.20.0"
    _serve_cmd = _vllm_serve_command(image, _vllm_cfg)
    if _serve_cmd:
        arg_lines.insert(0, f"  {_serve_cmd} \\")
    image = shlex.quote(str(image))

    preamble = _vllm_script_preamble(
        info, launch_dir, recipe_backed=False, resolved=resolved)
    script = preamble + _VLLM_OVERRIDE_GUARD + _NODE_ENV_GUARD + f"""docker run -d --name vllm_node --gpus all -p "${{VLLM_PUBLISH_BINDING:-8000}}:8000" "${{PUBLISH_LOOPBACK[@]}}" \\
{chr(10).join(mounts)}
{chr(10).join(env_lines)}
  {_profile_label_args(script_name.removesuffix(".sh").removeprefix("start_"))} \\
  {image} \\
{chr(10).join(arg_lines)}
"""
    return script_name, script, info


def _create_vllm_profile_from_path(path: str, model_name: str | None = None) -> dict:
    raw = Path(os.path.expanduser(path.strip())).resolve()
    if not raw.exists() or not raw.is_dir():
        raise HTTPException(404, "Model directory not found")
    if not any(_path_under(raw, root) for root in _allowed_model_roots()):
        raise HTTPException(403, "Model path must be under the HF cache or a registered inventory directory")
    launch_dir = _find_launch_dir(raw)
    script_name, script, info = _build_vllm_profile_script(launch_dir, model_name)
    target_dir = _engine_dirs["vllm"]
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / script_name
    if target.exists():
        existing = target.read_text(errors="ignore")
        if str(launch_dir) not in existing:
            raise HTTPException(409, f"Profile script already exists with different contents: {target.name}")
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(script)
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)
    _logger.info("Created vLLM HF profile %s for %s", target, launch_dir)
    return {"ok": True, "profile": _parse_script_meta(target), "path": str(target), "model": info}


@app.post("/api/vllm/profiles/from-hf", dependencies=[Depends(verify_auth)])
async def create_vllm_profile_from_hf(req: CreateVLLMProfileRequest):
    return _create_vllm_profile_from_path(req.path, req.model_name)


# ─── Parameterize a legacy script (04-03) ─────────────────────────────────────
# Single source of truth for flag → placeholder variable: the same allow-list the
# override API validates against, so a script can never grow a placeholder the
# override path would reject as unknown.
_FLAG_TO_ENV = {
    "--max-model-len": _OVERRIDE_ENV["max_model_len"][0],
    "--gpu-memory-utilization": _OVERRIDE_ENV["gpu_memory_utilization"][0],
    "--max-num-seqs": _OVERRIDE_ENV["max_num_seqs"][0],
}


def _placeholder_re(env_name: str):
    return _re.compile(r"^\$\{" + _re.escape(env_name) + r":-[0-9]+(?:\.[0-9]+)?\}$")


class ParameterizeRefused(Exception):
    """A rewrite that would be partial. Refusing whole is the only safe answer:
    the hand-tuned scripts carry root-cause writeups and are not reconstructible."""


def _parameterize_script_text(text: str) -> tuple[str, list[str]]:
    """Rewrite literal flag values into `${VLLM_*:-<literal>}` placeholders.

    Pure and total: the original literal becomes the default, so an unset
    environment reproduces the current script's behaviour byte-for-byte in argv.
    Idempotent — a token that is already the exact placeholder is left alone.
    Raises `ParameterizeRefused` if any target flag is present-but-not-literal or
    absent entirely; a half-rewritten hand-tuned script is worse than none.
    """
    notes: list[str] = []
    rewrote: dict[str, str] = {}
    already: set = set()

    lines = (text or "").splitlines(keepends=True)
    out_lines = []
    for raw in lines:
        if raw.strip().startswith("#"):
            out_lines.append(raw)
            continue

        def _sub(match):
            flag, token = match.group(1), match.group(2)
            env = _FLAG_TO_ENV[flag]
            if _placeholder_re(env).match(token):
                already.add(flag)
                return match.group(0)
            if not _NUM_RE.match(token):
                raise ParameterizeRefused(
                    f"{flag} value {token!r} is not a literal number — refusing to "
                    f"rewrite this script (it would be a partial rewrite)")
            if flag in rewrote and rewrote[flag] != token:
                raise ParameterizeRefused(
                    f"{flag} appears twice with different values "
                    f"({rewrote[flag]!r} and {token!r}) — refusing")
            rewrote[flag] = token
            return f"{flag} ${{{env}:-{token}}}"

        out_lines.append(_FLAG_RE.sub(_sub, raw))

    missing = [f for f in _FLAG_TO_ENV if f not in rewrote and f not in already]
    if missing:
        raise ParameterizeRefused(
            "script does not set " + ", ".join(sorted(missing)) +
            " as a literal value — refusing rather than guessing a default")

    for flag in sorted(rewrote):
        notes.append(f"{flag} {rewrote[flag]} → ${{{_FLAG_TO_ENV[flag]}:-{rewrote[flag]}}}"
                     " (same value; only the default changes source)")
    for flag in sorted(already):
        notes.append(f"{flag} is already parameterized — left unchanged")
    return "".join(out_lines), notes


_PROFILE_ID_RE = _re.compile(r"^start_[A-Za-z0-9._-]+$")


def _resolve_profile_script(profile_id: str) -> Path:
    """profile_id → the script Path, with no way out of the profile directory."""
    if not _PROFILE_ID_RE.match(profile_id or ""):
        raise HTTPException(400, "Invalid profile id")
    target = (_engine_dirs["vllm"] / f"{profile_id}.sh")
    if not _path_under(target, _engine_dirs["vllm"]) or not target.is_file():
        raise HTTPException(404, "Profile script not found")
    return target


def _parameterize_preview(profile_id: str) -> dict:
    target = _resolve_profile_script(profile_id)
    current = target.read_text()
    try:
        proposed, notes = _parameterize_script_text(current)
    except ParameterizeRefused as exc:
        raise HTTPException(422, str(exc))
    # Built server-side on purpose: the client never holds or resends script text,
    # so the apply path cannot be fed attacker-authored content (T-04-13).
    diff = "".join(difflib.unified_diff(
        current.splitlines(keepends=True), proposed.splitlines(keepends=True),
        fromfile=f"a/{target.name}", tofile=f"b/{target.name}"))
    return {
        "profile_id": profile_id,
        "current": current,
        "proposed": proposed,
        "diff": diff,
        "changed": proposed != current,
        "notes": notes,
        "sha256": hashlib.sha256(current.encode()).hexdigest(),
    }


class ParameterizeApplyRequest(BaseModel):
    sha256: str


def _parameterize_apply(profile_id: str, expect_sha: str) -> dict:
    target = _resolve_profile_script(profile_id)
    current = target.read_text()
    actual = hashlib.sha256(current.encode()).hexdigest()
    if not expect_sha or not hmac.compare_digest(actual, expect_sha.strip()):
        # TOCTOU guard (T-04-12): ~3 concurrent sessions share this directory, so
        # "the preview I showed you" and "the file on disk" are not the same claim.
        raise HTTPException(409, (
            "Profile script changed since the preview was generated "
            f"(expected sha256 {expect_sha[:12]}…, on disk {actual[:12]}…). "
            "Nothing was written — re-run the preview."))
    try:
        proposed, notes = _parameterize_script_text(current)
    except ParameterizeRefused as exc:
        raise HTTPException(422, str(exc))

    backup = target.with_suffix(target.suffix + ".bak")
    backup.write_text(current)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(proposed)
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)
    _logger.info("Parameterized profile %s (backup %s)", target, backup.name)
    return {"ok": True, "profile_id": profile_id, "backup": str(backup),
            "notes": notes, "sha256": hashlib.sha256(proposed.encode()).hexdigest(),
            "profile": _parse_script_meta(target)}


@app.post("/api/vllm/profiles/{profile_id}/parameterize/preview",
          dependencies=[Depends(verify_auth)])
async def vllm_parameterize_preview(profile_id: str):
    return _parameterize_preview(profile_id)


@app.post("/api/vllm/profiles/{profile_id}/parameterize/apply",
          dependencies=[Depends(verify_auth)])
async def vllm_parameterize_apply(profile_id: str, req: ParameterizeApplyRequest):
    return _parameterize_apply(profile_id, req.sha256)


_active_downloads: set = set()  # (repo_id, local_dir) of in-progress HF downloads


def _is_terminal_hf_event(ev: dict) -> bool:
    """A download stream is finished once the worker reports complete or error."""
    return isinstance(ev, dict) and ev.get("status") in ("complete", "error")


# Cap on the stderr tail echoed back to the client. A traceback storm must not blow up the
# SSE frame, and only the worker's own stderr is ever echoed — never sub_env, which carries
# HF tokens and the rest of the process environment.
_HF_STDERR_TAIL_CHARS = 2000


async def _hf_download_events(sub_env: dict, repo_id: str,
                              dl_key: tuple) -> AsyncGenerator[str, None]:
    """Run the HF download worker and yield SSE frames, exactly one of them terminal.

    Module-level (rather than nested in the route) so the terminal-event contract is
    directly testable without a live HTTP request. The contract: every stream ends with
    exactly one `complete` or `error` event. A worker that dies before emitting one — the
    failure mode that hid the orphaned hf_transfer NameError — gets one synthesized here
    from its return code and stderr tail, so a dead download can never look in-progress.
    """
    proc = None
    saw_terminal = False
    stderr_tail = ""
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _HF_DOWNLOAD_SCRIPT,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=sub_env,
        )
        assert proc.stdout
        async for raw in proc.stdout:
            line = raw.decode().strip()
            if not line:
                continue
            # Parse first, so a malformed line can't masquerade as an auto-profile failure.
            try:
                ev = json.loads(line)
            except Exception:
                yield f"data: {line}\n\n"
                continue
            if _is_terminal_hf_event(ev):
                if saw_terminal:
                    # Never emit a second terminal event; demote it to a log line.
                    yield f"data: {json.dumps({'log': line})}\n\n"
                    continue
                saw_terminal = True
            yield f"data: {line}\n\n"
            if (ev.get("status") == "complete"
                    and int(ev.get("errors", 0) or 0) == 0 and ev.get("path")):
                try:
                    profile_result = _create_vllm_profile_from_path(str(ev["path"]), repo_id)
                    yield f"data: {json.dumps({'auto_profile': profile_result})}\n\n"
                except Exception as profile_exc:
                    yield f"data: {json.dumps({'auto_profile_error': str(profile_exc)})}\n\n"
        stderr_data = await proc.stderr.read()  # type: ignore[union-attr]
        decoded = stderr_data.decode(errors="replace")
        stderr_tail = "\n".join(
            ln.strip() for ln in decoded.split("\n") if ln.strip()
        )[-_HF_STDERR_TAIL_CHARS:]
        for line in decoded.split("\n"):
            stripped = line.strip()
            if stripped and "%" not in stripped and "it/s" not in stripped:
                yield f"data: {json.dumps({'log': stripped})}\n\n"
        rc = await proc.wait()
        if not saw_terminal:
            # A silent worker is a failed worker, whatever its return code says.
            msg = f"Download worker exited with code {rc} without reporting a result"
            if stderr_tail:
                msg += f": {stderr_tail}"
            saw_terminal = True
            yield f"data: {json.dumps({'status': 'error', 'error': msg, 'returncode': rc})}\n\n"
    except Exception as e:
        if not saw_terminal:
            saw_terminal = True
            yield f"data: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"
    finally:
        # Client disconnect (GeneratorExit) also lands here: terminate the
        # child so it can't orphan and block on a full stdout pipe, and free
        # the repo so a later download can start. A terminal event cannot be
        # yielded from here after GeneratorExit, which is why the synthesized
        # one belongs in the normal path above.
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        _active_downloads.discard(dl_key)


@app.post("/api/hf/download", dependencies=[Depends(verify_auth)])
async def hf_download(req: HFDownloadRequest):
    repo_id = req.repo_id.strip()
    _logger.info("HF download requested: %s", repo_id)
    if not _HF_REPO_RE.match(repo_id):
        raise HTTPException(400, "Invalid repo ID format. Expected: owner/model-name")

    local_dir = (req.local_dir or "").strip()
    if local_dir and ("\0" in local_dir or "\n" in local_dir):
        raise HTTPException(400, "Invalid characters in local directory path")
    if local_dir:
        _target = Path(os.path.expanduser(local_dir)).resolve()
        _allowed = [HF_CACHE_DIR.resolve()] + [
            Path(os.path.expanduser(d)).resolve() for d in _load_custom_dirs()
        ]
        if not any(_target == r or _target.is_relative_to(r) for r in _allowed):
            raise HTTPException(403, "Download directory must be the HF cache or a registered custom directory")

    # Track custom dir so inventory can scan it later
    if local_dir:
        custom_dirs = _load_custom_dirs()
        expanded = os.path.expanduser(local_dir)
        parent = str(Path(expanded).parent)
        if parent not in custom_dirs and parent != str(HF_CACHE_DIR):
            custom_dirs.append(parent)
            _save_custom_dirs(custom_dirs)

    # Pass user input via environment variables — never interpolate into script
    sub_env = {**os.environ, "HF_REPO_ID": repo_id}
    if local_dir:
        sub_env["HF_LOCAL_DIR"] = local_dir
    if req.ignore_patterns:
        sub_env["HF_IGNORE_PATTERNS"] = json.dumps(req.ignore_patterns)
    if req.allow_patterns:
        sub_env["HF_ALLOW_PATTERNS"] = json.dumps(req.allow_patterns)

    # Reject a duplicate download of the same target while one is in progress.
    # Two writers to the same HF cache blob corrupt/stall each other — this is
    # easy to trigger by clicking Approve twice or reloading the stream.
    dl_key = (repo_id, local_dir)
    if dl_key in _active_downloads:
        raise HTTPException(409, f"A download of {repo_id} is already in progress")
    _active_downloads.add(dl_key)

    return StreamingResponse(
        _hf_download_events(sub_env, repo_id, dl_key), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _all_profiles() -> list:
    """(profile, engine_name) pairs across every engine, for script cross-refs."""
    _script_content_cache.clear()
    pairs = []
    for ek, ev in _ENGINES.items():
        pairs += [(p, ev["name"]) for p in _scan_profiles(ek)]
    return pairs


@app.get("/api/hf/inventory")
async def hf_inventory():
    """Scan HF cache + custom dirs and return model inventory."""
    # Build profile list once for all models (avoids re-scanning per model)
    all_profiles = _all_profiles()

    custom_dirs = _load_custom_dirs()
    directories = []

    # Always include the default HF cache
    directories.append(_scan_directory(HF_CACHE_DIR, all_profiles))

    # Custom dirs (skip if same as default)
    default_str = str(HF_CACHE_DIR)
    for d in custom_dirs:
        d_expanded = os.path.expanduser(d)
        if d_expanded != default_str:
            directories.append(_scan_directory(Path(d_expanded), all_profiles))

    return {"directories": directories}


@app.get("/api/inventory")
async def unified_inventory(include_ollama: bool = True):
    """Unified inventory: HF cache + custom dirs + optionally Ollama models."""
    all_profiles = _all_profiles()

    custom_dirs = _load_custom_dirs()
    directories = []
    directories.append(_scan_directory(HF_CACHE_DIR, all_profiles))
    default_str = str(HF_CACHE_DIR)
    for d in custom_dirs:
        d_expanded = os.path.expanduser(d)
        if d_expanded != default_str:
            directories.append(_scan_directory(Path(d_expanded), all_profiles))

    # Include Ollama models as a virtual directory
    ollama_models = []
    if include_ollama:
        try:
            r = await _http.get(f"{OLLAMA_BASE}/api/tags", timeout=5.0)
            if r.status_code == 200:
                for m in r.json().get("models", []):
                    name = m.get("name", "")
                    size_bytes = m.get("size", 0)
                    details = m.get("details", {})
                    param_str = details.get("parameter_size", "")
                    params_b = None
                    if param_str:
                        try:
                            params_b = float(param_str.replace("B", "").strip())
                        except ValueError:
                            pass
                    quant = details.get("quantization_level", "")
                    ollama_models.append({
                        "name": name.split(":")[0] if ":" in name else name,
                        "owner": "",
                        "full_name": name,
                        "dir_path": "",
                        "dtype": quant.upper() if quant else "Unknown",
                        "params_b": params_b,
                        "model_arch": "Dense",
                        "size_gb": round(size_bytes / 1e9, 1) if size_bytes else 0,
                        "is_reasoning": False,
                        "has_script": False,
                        "script_engine": None,
                        "modalities": ["Text"],
                        "source": "ollama",
                        "format": "ollama",
                        "pipeline_tag": None,
                        "task_label": "Text Gen",
                        "hf_downloads": None,
                        "hf_likes": None,
                    })
        except Exception:
            pass  # Ollama offline — skip silently

    if ollama_models:
        directories.append({
            "path": "Ollama",
            "is_hf_cache": False,
            "models": ollama_models,
        })

    return {"directories": directories}


@app.get("/api/hf/inventory/dirs")
async def list_inventory_dirs():
    """Return the list of custom directories (lightweight, no scan)."""
    custom = _load_custom_dirs()
    dirs = [{"path": str(HF_CACHE_DIR), "default": True}]
    default_str = str(HF_CACHE_DIR)
    for d in custom:
        expanded = os.path.expanduser(d)
        if expanded != default_str:
            dirs.append({"path": expanded, "default": False})
    return {"dirs": dirs}


class AddDirRequest(BaseModel):
    path: str

_BLOCKED_ROOTS = frozenset({"/", "/etc", "/usr", "/bin", "/sbin", "/var", "/boot", "/dev", "/proc", "/sys", "/root"})

@app.post("/api/hf/inventory/dirs", dependencies=[Depends(verify_auth)])
async def add_inventory_dir(req: AddDirRequest):
    """Add a custom directory to the inventory scan list."""
    expanded = os.path.expanduser(req.path.strip())
    resolved = str(Path(expanded).resolve())
    if resolved in _BLOCKED_ROOTS or resolved == "/":
        raise HTTPException(400, "Cannot add a system root directory")
    if not Path(expanded).is_dir():
        raise HTTPException(400, "Directory does not exist")
    dirs = _load_custom_dirs()
    if expanded not in dirs:
        dirs.append(expanded)
        _save_custom_dirs(dirs)
    return {"ok": True, "dirs": dirs}

@app.delete("/api/hf/inventory/dirs", dependencies=[Depends(verify_auth)])
async def remove_inventory_dir(path: str):
    """Remove a custom directory from the inventory scan list."""
    expanded = os.path.expanduser(path.strip())
    dirs = [d for d in _load_custom_dirs() if os.path.expanduser(d) != expanded]
    _save_custom_dirs(dirs)
    return {"ok": True, "dirs": dirs}


class DeleteModelRequest(BaseModel):
    path: str
    force: bool = False


async def _model_dir_in_use(target: Path) -> Optional[str]:
    """Return the name of a running container serving files under `target`, or None.

    A delete can pull weights out from under a live engine: it keeps serving from
    page cache and then fails at the next load with an error pointing nowhere near
    this endpoint.

    Docker metadata alone is not a reliable signal. The GB10 vLLM container runs
    `sleep infinity` with the whole HF cache bind-mounted and the model launched
    inside it, so neither Cmd nor Mounts names the model. Ask each engine what it
    is actually serving.
    """
    # models--owner--name → "owner/name"
    stem = target.name
    if stem.startswith("models--"):
        parts = stem[8:].split("--", 1)
        served_candidates = {"/".join(parts).lower(), parts[-1].lower()}
    else:
        served_candidates = {stem.lower()}

    for key, eng in _ENGINES.items():
        models_path = eng.get("models_path")
        if not models_path:
            continue
        try:
            r = await _http.get(_engine_bases[key] + models_path, timeout=3.0)
            ids = [d.get("id", "") for d in r.json().get("data", [])]
        except Exception:
            continue
        for mid in ids:
            if mid.lower() in served_candidates or mid.lower().endswith("/" + stem.lower()):
                return f"{eng['name']} (serving {mid})"

    # Secondary: an explicit path in a container's argv (non-`sleep` launches).
    result = await _run("docker", "ps", "--format", "{{.Names}}", timeout=5)
    for name in [n.strip() for n in result.stdout.strip().splitlines() if n.strip()]:
        insp = await _run("docker", "inspect", name,
                          "--format", "{{json .Config.Cmd}}", timeout=5)
        if insp.returncode == 0 and target.name in insp.stdout:
            return name
    return None


@app.post("/api/hf/inventory/delete", dependencies=[Depends(verify_auth)])
async def delete_inventory_model(req: DeleteModelRequest):
    """Delete a downloaded model directory from disk."""
    target = Path(os.path.expanduser(req.path.strip())).resolve()

    # Safety: only allow deletion under HF cache or known custom dirs
    allowed_roots = [HF_CACHE_DIR.resolve()]
    for d in _load_custom_dirs():
        allowed_roots.append(Path(os.path.expanduser(d)).resolve())
    # A root is not a model. `relative_to(root)` succeeds for root itself, so
    # without this an allowed root passes every check below and rmtree takes the
    # entire cache — 282 GB in the case of /opt/models/hub.
    if target in allowed_roots:
        raise HTTPException(400, "Refusing to delete a model root directory")

    allowed = False
    for root in allowed_roots:
        try:
            target.relative_to(root)
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        raise HTTPException(400, "Path is not under a known model directory")
    if not _looks_like_model_dir(target):
        raise HTTPException(400, f"'{target.name}' is not a single model directory")
    if not target.exists():
        raise HTTPException(404, "Directory not found")
    if not target.is_dir():
        raise HTTPException(400, "Path is not a directory")

    # Never delete weights a running engine is serving, even with force.
    in_use = await _model_dir_in_use(target)
    if in_use:
        raise HTTPException(
            409, f"Model is in use by running container '{in_use}' — stop it first")

    # A profile script pointing at deleted weights fails only at next launch, so
    # surface the cross-reference here and require an explicit override.
    if not req.force:
        stem = target.name
        if stem.startswith("models--"):
            stem = stem[8:].split("--", 1)[-1]
        has_script, engine = _check_script_xref(stem, _all_profiles())
        if has_script:
            raise HTTPException(
                409, f"A {engine} profile script references this model — "
                     f"delete the profile first, or re-send with force")

    try:
        shutil.rmtree(target)
        return {"ok": True, "deleted": str(target)}
    except PermissionError:
        pass
    except Exception as e:
        raise HTTPException(500, f"Failed to delete: {e}")

    # Models pulled by a root-run downloader land root-owned (everything under
    # /opt/models is), and the service runs as the login user. Every safety check
    # above has already passed by this point; `_run` takes argv, so no shell.
    r = await _run("sudo", "-n", "rm", "-rf", "--", str(target), timeout=300)
    if r.returncode != 0:
        raise HTTPException(
            500, f"'{target.name}' is owned by another user and passwordless sudo "
                 f"is unavailable: {(r.stdout + r.stderr).strip()[:200]}")
    if target.exists():
        raise HTTPException(500, f"Delete reported success but {target} still exists")
    _logger.info("Deleted model dir %s (via sudo)", target)
    return {"ok": True, "deleted": str(target), "sudo": True}

# ── HF Metadata & Search ────────────────────────────────────────────────────

@app.get("/api/hf/meta/{owner}/{name}")
async def hf_model_meta(owner: str, name: str):
    """Fetch/return cached HF metadata for a single model."""
    meta = await _fetch_hf_model_meta(owner, name)
    if not meta:
        raise HTTPException(404, "Could not fetch metadata")
    return {
        "pipeline_tag": meta.get("pipeline_tag"),
        "task_label": _PIPELINE_TO_TASK.get(meta.get("pipeline_tag", ""), "Unknown"),
        "downloads": meta.get("downloads", 0),
        "likes": meta.get("likes", 0),
        "tags": meta.get("tags", []),
        "library_name": meta.get("library_name"),
    }

class EnrichRequest(BaseModel):
    models: list[dict]  # [{owner, name}, ...]

@app.post("/api/hf/meta/enrich", dependencies=[Depends(verify_auth)])
async def hf_meta_enrich(req: EnrichRequest):
    """Bulk enrich models with HF metadata. Max 50 per call."""
    results = {}
    for entry in req.models[:50]:
        owner = entry.get("owner", "")
        name = entry.get("name", "")
        if not owner or not name:
            continue
        meta = await _fetch_hf_model_meta(owner, name)
        if meta:
            key = f"{owner}/{name}"
            results[key] = {
                "pipeline_tag": meta.get("pipeline_tag"),
                "task_label": _PIPELINE_TO_TASK.get(meta.get("pipeline_tag", ""), "Unknown"),
                "downloads": meta.get("downloads", 0),
                "likes": meta.get("likes", 0),
            }
        await asyncio.sleep(0.2)  # rate-limit HF API calls
    return {"results": results}

@app.get("/api/hf/search")
async def hf_search(q: str, sort: str = "downloads", limit: int = 20, pipeline_tag: str = None):
    """Proxy search to HuggingFace Hub API."""
    params = {"search": q, "sort": sort, "limit": min(limit, 50), "full": "true"}
    if pipeline_tag:
        params["filter"] = pipeline_tag
    try:
        r = await _http.get("https://huggingface.co/api/models", params=params, timeout=15.0)
        r.raise_for_status()
        raw = r.json()
    except Exception as e:
        raise HTTPException(502, f"HuggingFace API error: {e}")
    models = []
    for m in raw:
        tags = m.get("tags", [])
        ptag = m.get("pipeline_tag", "")
        models.append({
            "id": m.get("modelId") or m.get("id", ""),
            "pipeline_tag": ptag,
            "task_label": _PIPELINE_TO_TASK.get(ptag, ptag or "Unknown"),
            "downloads": m.get("downloads", 0),
            "likes": m.get("likes", 0),
            "tags": tags[:15],
            "library_name": m.get("library_name", ""),
            "last_modified": m.get("lastModified", ""),
            "has_gguf": "gguf" in tags,
            "has_safetensors": "safetensors" in tags,
        })
    return {"models": models}

@app.get("/api/hf/search/variants")
async def hf_search_variants(model_id: str):
    """Find quantized variants (GGUF, GPTQ, AWQ) of a model."""
    parts = model_id.split("/", 1)
    base_name = parts[1] if len(parts) > 1 else parts[0]
    # strip common suffixes to get base model name
    for suffix in ("-Instruct", "-Chat", "-it", "-hf"):
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]
            break
    variants = []
    for tag in ("gguf", "gptq", "awq"):
        try:
            r = await _http.get("https://huggingface.co/api/models",
                                params={"search": base_name, "filter": tag, "sort": "downloads", "limit": "5"},
                                timeout=15.0)
            if r.status_code == 200:
                for m in r.json():
                    mid = m.get("modelId") or m.get("id", "")
                    if mid != model_id:
                        variants.append({
                            "id": mid,
                            "format": tag.upper(),
                            "downloads": m.get("downloads", 0),
                        })
        except Exception:
            pass
    # deduplicate by id
    seen = set()
    deduped = []
    for v in variants:
        if v["id"] not in seen:
            seen.add(v["id"])
            deduped.append(v)
    return {"variants": deduped}

@app.get("/api/hf/model/{owner}/{name}/files")
async def hf_model_files(owner: str, name: str):
    """List files in a HuggingFace repo with sizes."""
    try:
        r = await _http.get(f"https://huggingface.co/api/models/{owner}/{name}",
                            params={"full": "true"}, timeout=15.0)
        r.raise_for_status()
        d = r.json()
    except Exception as e:
        raise HTTPException(502, f"HuggingFace API error: {e}")
    siblings = d.get("siblings", [])
    files = []
    for s in siblings:
        fname = s.get("rfilename", "")
        if fname.startswith("."):
            continue
        files.append({"name": fname, "size": s.get("size")})
    return {"files": files, "total": len(files)}

# ── Config Management ─────────────────────────────────────────────────────────

@app.get("/api/config")
async def get_config():
    """Return current running configuration. API key is masked."""
    services = {"ollama_base": OLLAMA_BASE, "litellm_base": LITELLM_BASE}
    for key, eng in _ENGINES.items():
        services[eng["config_key"]] = _engine_bases[key]
    return {
        "app": {"host": "0.0.0.0", "port": APP_PORT, "api_key_set": bool(_API_KEY_HASH)},
        "services": services,
        "paths": {
            "litellm_config": str(LITELLM_CONFIG),
            "hf_cache":       str(HF_CACHE_DIR),
        },
        "litellm": {"mode": _litellm_mode()},
        "node": {"served_alias": NODE_LAUNCH_ENV.get("DMM_SERVED_ALIAS", "vllm-active"),
                 "publish_binding": NODE_LAUNCH_ENV.get("VLLM_PUBLISH_BINDING", "8000")},
    }


@app.post("/api/auth/check")
async def auth_check(request: Request):
    """Verify an API key is correct. Returns ok:true if valid or if no key is set."""
    if not _API_KEY_HASH:
        return {"ok": True, "auth_required": False}
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        incoming_hash = _hash_key(auth[7:])
        if hmac.compare_digest(incoming_hash, _API_KEY_HASH):
            return {"ok": True, "auth_required": True}
    return {"ok": False, "auth_required": True}


@app.get("/api/sudo/check")
async def sudo_check():
    """Check if passwordless sudo works for the commands the app needs."""
    checks = {}
    # LiteLLM restart — use `sudo -ln` to check permission without executing.
    # Matches the exact command setup.sh grants in /etc/sudoers.d/model-manager-litellm.
    try:
        r = await _run("sudo", "-ln", "/bin/systemctl", "restart", "litellm", timeout=5)
        if r.returncode != 0:
            # Fall back to blanket passwordless check
            r = await _run("sudo", "-n", "true", timeout=5)
        checks["systemctl"] = r.returncode == 0
    except Exception:
        checks["systemctl"] = False
    # Docker (without sudo — user may be in docker group)
    try:
        r = await _run("docker", "ps", "--format", "{{.ID}}", timeout=5)
        checks["docker"] = r.returncode == 0
    except Exception:
        checks["docker"] = False
    return checks


class ConfigUpdate(BaseModel):
    services: Optional[dict] = None
    api_key: Optional[str] = None


@app.put("/api/config", dependencies=[Depends(verify_auth)])
async def update_config(req: ConfigUpdate):
    """Update service URLs and/or API key, save to config.json, and apply in-memory."""
    global OLLAMA_BASE, LITELLM_BASE, _API_KEY_HASH

    svc = req.services or {}
    # Validate all URL values
    all_url_keys = {"ollama_base", "litellm_base"} | {eng["config_key"] for eng in _ENGINES.values()}
    for key in svc:
        if key in all_url_keys:
            _validate_service_url(svc[key], key)
    # Apply special service URLs
    if "ollama_base" in svc:
        OLLAMA_BASE = svc["ollama_base"].rstrip("/")
    if "litellm_base" in svc:
        LITELLM_BASE = svc["litellm_base"].rstrip("/")
    # Apply engine URLs from registry
    for key, eng in _ENGINES.items():
        ck = eng["config_key"]
        if ck in svc:
            _engine_bases[key] = svc[ck].rstrip("/")

    # Persist to config.json
    cfg = {}
    if _CONFIG_FILE.exists():
        try:
            cfg = json.loads(_CONFIG_FILE.read_text())
        except Exception:
            pass
    cfg.setdefault("services", {})
    cfg["services"]["ollama_base"] = OLLAMA_BASE
    cfg["services"]["litellm_base"] = LITELLM_BASE
    for key, eng in _ENGINES.items():
        cfg["services"][eng["config_key"]] = _engine_bases[key]

    # Update API key if provided (empty string clears it)
    if req.api_key is not None:
        if req.api_key:
            _API_KEY_HASH = _hash_key(req.api_key)
        else:
            _API_KEY_HASH = ""
        cfg.setdefault("app", {})
        cfg["app"]["api_key"] = _API_KEY_HASH  # store hash, never plaintext

    try:
        _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        _tmp = _CONFIG_FILE.with_suffix(".json.tmp")
        _tmp.write_text(json.dumps(cfg, indent=2))
        os.replace(_tmp, _CONFIG_FILE)
    except OSError as e:
        _logger.error("Failed to write config: %s", e)
        raise HTTPException(500, f"Config applied in memory but failed to save to disk: {e}")
    _logger.info("Config updated: %s", ", ".join(list(svc.keys()) + (["api_key"] if req.api_key is not None else [])))

    return {"ok": True, "services": cfg["services"], "api_key_set": bool(_API_KEY_HASH)}


class TestServiceRequest(BaseModel):
    url: str
    type: str  # ollama, litellm, sglang, vllm


@app.post("/api/test-service", dependencies=[Depends(verify_auth)])
async def test_service(req: TestServiceRequest):
    """Test connectivity to a service endpoint."""
    health_paths = {"ollama": "/api/tags", "litellm": "/v1/models"}
    for key, eng in _ENGINES.items():
        health_paths[key] = eng.get("health_path", "/health")
    _validate_service_url(req.url, req.type)
    path = health_paths.get(req.type, "/health")
    url = req.url.rstrip("/") + path
    try:
        t0 = _time.monotonic()
        r = await _http.get(url, timeout=5.0)
        latency_ms = round((_time.monotonic() - t0) * 1000)
        if r.status_code < 400 or r.status_code in (401, 403):
            return {"ok": True, "latency_ms": latency_ms, "auth_required": r.status_code in (401, 403)}
        return {"ok": False, "latency_ms": latency_ms, "error": f"HTTP {r.status_code}"}
    except httpx.ConnectError:
        return {"ok": False, "error": "Connection refused"}
    except httpx.ConnectTimeout:
        return {"ok": False, "error": "Connection timed out"}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ── Debug & Logs ─────────────────────────────────────────────────────────────

@app.get("/api/debug/system", dependencies=[Depends(verify_auth)])
async def debug_system():
    """Comprehensive system overview for diagnostics."""
    # Service health checks with response time (parallel)
    async def _check(name, base, path):
        try:
            t0 = _time.monotonic()
            r = await _http.get(base + path, timeout=3.0)
            ms = round((_time.monotonic() - t0) * 1000)
            return name, {"url": base, "healthy": r.status_code < 400 or r.status_code in (401, 403),
                          "response_ms": ms, "auth_required": r.status_code in (401, 403)}
        except Exception:
            return name, {"url": base, "healthy": False, "response_ms": None}

    check_coros = [
        _check("ollama", OLLAMA_BASE, "/api/tags"),
        _check("litellm", LITELLM_BASE, "/v1/models"),
    ]
    for key, eng in _ENGINES.items():
        check_coros.append(_check(key, _engine_bases[key], eng.get("health_path", "/health")))
    checks = await asyncio.gather(*check_coros)
    services = {name: info for name, info in checks}

    # Disk usage for HF cache
    disk = {}
    for label, path in [("hf_cache", HF_CACHE_DIR)]:
        try:
            usage = shutil.disk_usage(str(path))
            disk[label] = {
                "path": str(path),
                "total_gb": round(usage.total / 1e9, 1),
                "free_gb": round(usage.free / 1e9, 1),
                "used_pct": round((usage.used / usage.total) * 100, 1),
            }
        except Exception:
            disk[label] = {"path": str(path), "error": "unavailable"}

    # Sudo/docker permissions
    perms = {"systemctl": False, "docker": False}
    try:
        r = await _run("sudo", "-n", "systemctl", "restart", "--dry-run", "litellm", timeout=5)
        perms["systemctl"] = r.returncode == 0
    except Exception:
        pass
    try:
        r = await _run("docker", "ps", "--format", "{{.ID}}", timeout=5)
        perms["docker"] = r.returncode == 0
    except Exception:
        pass

    return {
        "hostname": socket.gethostname(),
        "ip": _get_local_ip(),
        "arch": platform.machine(),
        "memory_gb": _get_total_memory_gb(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "app_port": APP_PORT,
        "app_start_utc": _APP_START_UTC,
        "uptime_seconds": int(_time.monotonic() - _APP_START),
        "api_key_set": bool(_API_KEY_HASH),
        "disk": disk,
        "services": services,
        "permissions": perms,
    }


@app.get("/api/debug/config", dependencies=[Depends(verify_auth)])
async def debug_config():
    """Return organized running configuration."""
    litellm_cfg = None
    litellm_raw = ""
    try:
        litellm_cfg = load_litellm_config()
        litellm_raw = Path(os.path.expanduser(str(LITELLM_CONFIG))).read_text()
    except Exception:
        pass
    services = {"ollama_base": OLLAMA_BASE, "litellm_base": LITELLM_BASE}
    paths = {"litellm_config": str(LITELLM_CONFIG), "hf_cache": str(HF_CACHE_DIR)}
    engine_profiles = {}
    for key, eng in _ENGINES.items():
        services[eng["config_key"]] = _engine_bases[key]
        paths[key + "_scripts"] = str(_engine_dirs[key])
        engine_profiles[key] = _scan_profiles(key)
    return {
        "app": {
            "port": APP_PORT,
            "api_key_set": bool(_API_KEY_HASH),
            "config_file": str(_CONFIG_FILE),
            "start_utc": _APP_START_UTC,
        },
        "services": services,
        "paths": paths,
        "litellm": {"parsed": litellm_cfg, "raw": litellm_raw},
        "engine_profiles": engine_profiles,
    }


@app.get("/api/logs/app", dependencies=[Depends(verify_auth)])
async def get_app_logs(level: str = None, search: str = None, limit: int = 200):
    """Return recent application log entries from the in-memory ring buffer."""
    entries = _log_handler.get_entries(level=level, search=search, limit=limit)
    return {"entries": entries, "total": len(_log_handler.buffer), "buffer_size": _log_handler.maxlen}


@app.delete("/api/logs/app", dependencies=[Depends(verify_auth)])
async def clear_app_logs():
    """Clear the in-memory log buffer."""
    _log_handler.clear()
    _logger.info("Log buffer cleared")
    return {"ok": True}


@app.get("/api/logs/engine/{engine}", dependencies=[Depends(verify_auth)])
async def get_engine_logs(engine: str, lines: int = 150, search: str = None):
    """Read log files for SGLang or vLLM engine."""
    if engine not in _ENGINES:
        raise HTTPException(400, f"Unknown engine '{engine}'")
    import glob
    log_files = sorted(glob.glob(f"/tmp/{engine}_*.log"), key=lambda f: os.path.getmtime(f), reverse=True)
    if not log_files:
        return {"file": None, "lines": [], "total_lines": 0, "available_files": []}
    target = log_files[0]
    try:
        with open(target, "r", errors="replace") as f:
            all_lines = f.readlines()
    except Exception as e:
        return {"file": target, "lines": [str(e)], "total_lines": 0, "available_files": log_files}
    if search:
        s = search.lower()
        all_lines = [l for l in all_lines if s in l.lower()]
    result = [l.rstrip("\n") for l in all_lines[-lines:]]
    return {"file": target, "lines": result, "total_lines": len(all_lines), "available_files": log_files}


@app.get("/api/logs/litellm", dependencies=[Depends(verify_auth)])
async def get_litellm_logs(lines: int = 100, search: str = None):
    """Read LiteLLM service logs from journalctl."""
    for cmd in (
        ["journalctl", "-u", "litellm", "--no-pager", "-n", str(lines), "--output=short-iso"],
        ["sudo", "-n", "journalctl", "-u", "litellm", "--no-pager", "-n", str(lines), "--output=short-iso"],
    ):
        r = await _run(*cmd, timeout=10)
        if r.returncode == 0:
            result = r.stdout.strip().split("\n") if r.stdout.strip() else []
            if search:
                s = search.lower()
                result = [l for l in result if s in l.lower()]
            return {"lines": result, "available": True, "error": None}
    return {"lines": [], "available": False, "error": "journalctl access denied — add user to systemd-journal group or configure sudo"}


@app.get("/api/debug/docker", dependencies=[Depends(verify_auth)])
async def debug_docker():
    """Return running Docker container state."""
    r = await _run("docker", "ps", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}\t{{.CreatedAt}}", timeout=10)
    if r.returncode != 0:
        return {"containers": [], "available": False, "error": (r.stdout + r.stderr).strip()}
    containers = []
    for line in r.stdout.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 6:
            containers.append({
                "id": parts[0][:12],
                "name": parts[1],
                "image": parts[2],
                "status": parts[3],
                "ports": parts[4],
                "created": parts[5],
            })
    return {"containers": containers, "available": True}

# ─── Frontend ─────────────────────────────────────────────────────────────────

_DASHBOARD_TEMPLATE = (_APP_DIR / "dashboard.html").read_text()

_engine_pills = "".join(f'    <div class="pill" id="pill-{k}"><div class="dot"></div><span>{e["name"]}</span></div>\n' for k, e in _ENGINES.items())
_engine_nav_items = "".join(f'    <div class="nav-item" id="nav-{k}" onclick="switchTab(\'{k}\')">\n      <span class="nav-icon">{e["icon"]}</span>{e["name"]}\n    </div>\n' for k, e in _ENGINES.items())
_log_tab_buttons = "".join(f'            <button class="btn btn-sm log-tab-btn{" active" if i == 0 else ""}" id="eng-tab-{k}" onclick="switchEngineLog(\'{k}\')">{e["name"]}</button>\n' for i, (k, e) in enumerate(_ENGINES.items()))
_mem_alert_pct = str(_ALERT_THRESHOLDS["memory_percent"])
# vLLM-only panels, spliced into the generic engine tab below.
_VLLM_PIN_CARD = '''      <div class="pin-card" id="vllm-pin-card">
        <div class="pin-head">
          <span class="pin-title">&#128204; Pinned model</span>
          <span class="pin-sub">loads automatically on reboot</span>
        </div>
        <div class="pin-body">
          <div class="pin-name" id="vllm-pin-name">&mdash;</div>
          <div class="pin-actions">
            <button class="btn btn-sm" id="vllm-pin-btn" onclick="pinSelectedVllm()">Pin selected</button>
            <button class="btn btn-sm btn-danger" id="vllm-unpin-btn" onclick="unpinVllm()" style="display:none">Unpin</button>
          </div>
        </div>
        <div class="pin-status" id="vllm-pin-status"></div>
      </div>
'''
_VLLM_LOG_TAIL_CARD = '''      <div class="logtail-card" id="vllm-logtail-card">
        <div class="logtail-head">
          <span class="logtail-title">Load log &middot; last 50 lines</span>
          <span class="logtail-src" id="vllm-logtail-src"></span>
          <label class="logtail-auto"><input type="checkbox" id="vllm-logtail-auto" checked onchange="vllmLogTailToggle()"> Auto-refresh</label>
          <button class="btn btn-sm" onclick="loadVllmLogTail()">Refresh</button>
        </div>
        <pre class="logtail-box" id="vllm-logtail-box">Loading&hellip;</pre>
      </div>
'''
_engine_tabs = "".join(f'''    <div class="tab" id="tab-{k}">
      <div class="page-hdr">
        <div class="page-title">{e["name"]} Engine</div>
        <div class="page-sub">{e["description"]}. Profiles auto-detected from
          <code style="font-family:var(--mono);color:var(--amber);font-size:12px">~/{e["script_dir_default"]}/</code> &mdash;
          add a <code style="font-family:var(--mono);color:var(--amber);font-size:12px">start_*.sh</code> script to create profiles.</div>
      </div>
      <div id="sudo-banner-{k}" style="display:none;margin-bottom:12px;padding:12px 16px;border-radius:8px;font-size:12px;line-height:1.8"></div>
      <div class="engine-card" id="{k}-engine-card">
        <div class="engine-status-row">
          <div class="engine-led" id="{k}-engine-led"></div>
          <div>
            <div class="engine-title" id="{k}-engine-title">Checking\u2026</div>
            <div class="engine-model" id="{k}-engine-model"></div>
          </div>
          <div class="engine-actions">
            {"<a class=&quot;btn btn-sm&quot; id=&quot;" + k + "-webui-btn&quot; target=&quot;_blank&quot; style=&quot;display:none&quot;>Open UI \u2197</a>" if e.get("webui") else ""}
            <button class="btn btn-danger" id="{k}-stop-btn" onclick="stopEngine(engines.{k})" disabled>\u25a0 Stop</button>
          </div>
        </div>
        <div class="engine-footer" id="{k}-engine-footer">loading\u2026</div>
      </div>
      <div style="margin-bottom:12px;padding:12px 16px;background:rgba(251,191,36,0.07);border:1px solid rgba(251,191,36,0.22);border-radius:8px;font-size:12px;color:var(--muted);line-height:1.8">
        <div style="color:var(--amber);font-weight:700;font-size:13px;margin-bottom:4px">\U0001f4c1 Script directory: <span id="{k}-script-dir-banner">~/{e["script_dir_default"]}/</span></div>
        Place scripts named <code style="font-family:var(--mono);color:var(--amber);font-size:11px">start_*.sh</code> in this folder &mdash; each one becomes a profile card below.
        Name, description, and VRAM are read from optional header comments in the script:<br>
        <code style="font-family:var(--mono);font-size:11px;color:var(--dim)"># Name: My Model &nbsp;\u00b7&nbsp; # Description: ... &nbsp;\u00b7&nbsp; # VRAM: 119</code>
      </div>
{_VLLM_PIN_CARD if k == "vllm" else ""}      <div class="subtabs" id="{k}-subtabs">
        <button class="subtab active" id="{k}-subtab-models" onclick="setProfileView('{k}','models')">Models</button>
        <button class="subtab" id="{k}-subtab-profiles" onclick="setProfileView('{k}','profiles')">Profiles</button>
        <span class="subtab-note" id="{k}-subtab-note"></span>
      </div>
      <div class="recipe-bar" id="{k}-recipe-bar" style="display:none">
        <label class="recipe-label" for="{k}-recipe">Recipe</label>
        <select class="recipe-select" id="{k}-recipe" onchange="selectRecipe('{k}', this.value)"></select>
        <span class="recipe-desc" id="{k}-recipe-desc"></span>
      </div>
      <div class="profile-list" id="{k}-profile-list">
        <div class="empty"><div class="spin-icon" style="margin:0 auto"></div></div>
      </div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:14px">
        <button class="btn btn-primary" id="{k}-start-btn" onclick="startEngine(engines.{k})">\u25b6 Start Selected</button>
        <button class="btn" id="{k}-dryrun-btn" onclick="dryRunProfile(engines.{k})">\u2697 Dry Run</button>
        <span style="font-size:12px;color:var(--muted)">Dry Run checks the launch without loading weights</span>
      </div>
      <div class="progress-wrap" id="{k}-progress" style="margin-top:14px">
        <div class="prog-head" id="{k}-prog-head">
          <span class="prog-phase" id="{k}-prog-phase">Starting\u2026</span>
          <span class="prog-meta" id="{k}-prog-meta"></span>
        </div>
        <div class="prog-bar-outer"><div class="prog-bar spin" id="{k}-prog-bar"></div></div>
        <div class="prog-log" id="{k}-log"></div>
      </div>
      <div id="{k}-preflight" class="preflight-wrap"></div>
{_VLLM_LOG_TAIL_CARD if k == "vllm" else ""}    </div>
''' for k, e in _ENGINES.items())
_settings_engine_cards = "".join(f'''      <div class="card" id="svc-{k}-card" style="margin-bottom:8px">
        <div class="card-row" style="align-items:center">
          <div class="card-icon">{e["icon"]}</div>
          <div class="card-info" style="flex:1">
            <div class="card-name">{e["name"]}</div>
            <div class="card-meta">{e["description"]}</div>
          </div>
          <div class="svc-status" id="svc-{k}-status"></div>
        </div>
        <div style="display:flex;gap:8px;margin-top:10px;align-items:center">
          <input class="input" id="svc-{k}-url" placeholder="{e["default_base"]}" style="flex:1;font-size:12px">
          <button class="btn btn-sm" onclick="testService('{k}')">Test</button>
        </div>
      </div>
''' for k, e in _ENGINES.items())
_debug_engine_cards = "".join(f'''      <div class="card" style="margin-bottom:8px;padding:12px 14px">
        <details><summary class="debug-section-hdr">{e["name"]} Profiles</summary>
        <div id="debug-cfg-{k}" class="config-block" style="margin-top:10px">Loading...</div>
        </details>
      </div>
''' for k, e in _ENGINES.items())
_engines_js = ",\n".join(f'''  {k}: {{
    name: '{e["name"]}', api: '/api/{k}', selectedProfile: null, selectedRecipe: null, recipes: null,{" webui: true," if e.get("webui") else ""}
    key: '{k}',
    ids: {{ led: '{k}-engine-led', title: '{k}-engine-title', model: '{k}-engine-model',
           card: '{k}-engine-card', stop: '{k}-stop-btn', start: '{k}-start-btn',
           profiles: '{k}-profile-list', prog: '{k}-progress', log: '{k}-log',
           bar: '{k}-prog-bar', phase: '{k}-prog-phase', meta: '{k}-prog-meta',
           dryrun: '{k}-dryrun-btn', preflight: '{k}-preflight',
           footer: '{k}-engine-footer'{(", webui: '" + k + "-webui-btn'") if e.get("webui") else ""} }}
  }}''' for k, e in _ENGINES.items())

HTML = (_DASHBOARD_TEMPLATE
    .replace("<!--DGX:ENGINE_PILLS-->", _engine_pills)
    .replace("<!--DGX:NAV_ITEMS-->", _engine_nav_items)
    .replace("<!--DGX:ENGINE_TABS-->", _engine_tabs)
    .replace("<!--DGX:SETTINGS_ENGINE_CARDS-->", _settings_engine_cards)
    .replace("<!--DGX:DEBUG_ENGINE_CARDS-->", _debug_engine_cards)
    .replace("<!--DGX:LOG_TAB_BUTTONS-->", _log_tab_buttons)
    .replace("__MEM_ALERT_PCT__", _mem_alert_pct)
    .replace("<!--DGX:ENGINES_JS-->", _engines_js)
)

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(HTML)


@app.get("/favicon.png")
async def favicon():
    path = _APP_DIR / "favicon.png"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")

@app.get("/help", response_class=HTMLResponse)
async def help_page():
    docs_path = _APP_DIR / "docs.html"
    if not docs_path.exists():
        raise HTTPException(404, "docs.html not found")
    return HTMLResponse(docs_path.read_text())


if __name__ == "__main__":
    uvicorn.run(app, host=APP_HOST, port=APP_PORT, log_level="info")
