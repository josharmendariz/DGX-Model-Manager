"""Tests for the /api/sites dashboards endpoint.

Two halves: the config-overlay path (URL resolution, malformed entries, entries
discovery can't see) and discovery itself — parsing, candidate filtering, probe
classification and naming. Discovery is disabled by default here so tests never
shell out to `ss`/`kubectl` or probe the machine they run on; the tests that
exercise it feed the parsers fixed text instead.
"""

import pytest
from fastapi.testclient import TestClient

import app as appmod


@pytest.fixture(autouse=True)
def _isolated_sites(monkeypatch):
    """No discovery, no cache bleed between tests — /api/sites memoises."""
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": False})
    appmod._SITES_CACHE.update({"at": 0.0, "payload": None})
    monkeypatch.setattr(appmod, "_K8S_LINK_HOST_LAST", "")

    async def no_tailnet():
        return None
    monkeypatch.setattr(appmod, "_tailnet_status", no_tailnet)
    yield
    appmod._SITES_CACHE.update({"at": 0.0, "payload": None})


def _client():
    return TestClient(appmod.app)  # no lifespan needed — reachability is stubbed


def _stub_reachable(monkeypatch, value=True):
    async def stub(url):
        return value
    monkeypatch.setattr(appmod, "_site_reachable", stub)


def _stub_probes(monkeypatch, by_port):
    """Stand in for the HTTP sweep: {port: (kind, title)}, default down."""
    async def stub(url, timeout):
        port = int(url.rstrip("/").rsplit(":", 1)[1])
        kind, title = by_port.get(port, ("down", ""))
        return {"kind": kind, "status": 200 if kind != "down" else 0,
                "title": title, "url": url}
    monkeypatch.setattr(appmod, "_probe_site", stub)


# ── Config overlay ───────────────────────────────────────────────────────────

def test_sites_empty_config(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES", [])
    r = _client().get("/api/sites")
    assert r.status_code == 200
    assert r.json()["sites"] == []
    assert r.json()["discovery"]["enabled"] is False


def test_sites_port_resolved_against_app_host(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES",
                        [{"name": "Grafana", "port": 30000, "group": "Metrics", "desc": "d"}])
    monkeypatch.setattr(appmod, "_SITES_BASE", "")
    monkeypatch.setattr(appmod, "APP_HOST", "192.0.2.10")
    _stub_reachable(monkeypatch, True)
    site = _client().get("/api/sites").json()["sites"][0]
    assert site["name"] == "Grafana"
    assert site["url"] == "http://192.0.2.10:30000"
    assert site["reachable"] is True
    assert site["source"] == "config"


def test_sites_verbatim_url_and_wildcard_host_fallback(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES", [
        {"name": "Ext", "url": "https://example.com/x"},
        {"name": "Local", "port": 3000},
    ])
    monkeypatch.setattr(appmod, "_SITES_BASE", "")
    monkeypatch.setattr(appmod, "APP_HOST", "0.0.0.0")
    _stub_reachable(monkeypatch, False)
    sites = {s["name"]: s for s in _client().get("/api/sites").json()["sites"]}
    assert sites["Ext"]["url"] == "https://example.com/x"
    # 0.0.0.0 bind falls back to the request host (TestClient's "testserver")
    assert sites["Local"]["url"] == "http://testserver:3000"
    assert sites["Local"]["reachable"] is False


def test_sites_base_override_and_scheme(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES", [{"name": "A", "port": 8443, "scheme": "https"}])
    monkeypatch.setattr(appmod, "_SITES_BASE", "myhost.example")
    _stub_reachable(monkeypatch, True)
    assert _client().get("/api/sites").json()["sites"][0]["url"] == "https://myhost.example:8443"


def test_sites_named_host_resolves_through_hosts_map(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES",
                        [{"name": "Console", "host": "controlplane", "port": 8787}])
    monkeypatch.setattr(appmod, "_SITES_HOSTS", {"controlplane": "192.0.2.50"})
    monkeypatch.setattr(appmod, "_SITES_BASE", "gb10")
    _stub_reachable(monkeypatch, True)
    site = _client().get("/api/sites").json()["sites"][0]
    # the entry's host beats sites_base, and the alias resolves to its IP
    assert site["url"] == "http://192.0.2.50:8787"


def test_sites_unmapped_host_used_literally_but_warns(monkeypatch, caplog):
    monkeypatch.setattr(appmod, "_SITES",
                        [{"name": "Console", "host": "otherbox.lan", "port": 8787}])
    monkeypatch.setattr(appmod, "_SITES_HOSTS", {"controlplane": "192.0.2.50"})
    _stub_reachable(monkeypatch, True)
    with caplog.at_level("WARNING"):
        site = _client().get("/api/sites").json()["sites"][0]
    assert site["url"] == "http://otherbox.lan:8787"
    assert "otherbox.lan" in caplog.text


def test_sites_skips_malformed_entries(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES", [
        {"_comment": "doc entry from config.example.json"},
        {"name": "no port or url"},
        {"name": "OK", "port": 81},
    ])
    monkeypatch.setattr(appmod, "_SITES_BASE", "h")
    _stub_reachable(monkeypatch, True)
    d = _client().get("/api/sites").json()
    assert [s["name"] for s in d["sites"]] == ["OK"]


def test_sites_response_is_cached_until_refresh(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": False, "ttl_s": 900})
    monkeypatch.setattr(appmod, "_SITES", [{"name": "A", "port": 81}])
    monkeypatch.setattr(appmod, "_SITES_BASE", "h")
    _stub_reachable(monkeypatch, True)
    c = _client()
    assert [s["name"] for s in c.get("/api/sites").json()["sites"]] == ["A"]
    monkeypatch.setattr(appmod, "_SITES", [{"name": "B", "port": 82}])
    assert [s["name"] for s in c.get("/api/sites").json()["sites"]] == ["A"]  # served from cache
    assert [s["name"] for s in c.get("/api/sites?refresh=1").json()["sites"]] == ["B"]


# ── Discovery: parsing ───────────────────────────────────────────────────────

SS_SAMPLE = """\
LISTEN 0      4096                     127.0.0.1:631   0.0.0.0:*
LISTEN 0      511                        0.0.0.0:3000  0.0.0.0:* users:(("python3",pid=2200,fd=3))
LISTEN 0      4096               100.115.54.83:8090  0.0.0.0:* users:(("python3",pid=113036,fd=13))
LISTEN 0      4096                          *:9090  *:*
LISTEN 0      4096                       [::]:8123  [::]:*
LISTEN 0      128                127.0.0.53%lo:53    0.0.0.0:*
garbage line
"""


def test_parse_ss_listeners_normalises_addresses():
    rows = {r["port"]: r for r in appmod._parse_ss_listeners(SS_SAMPLE)}
    assert rows[631]["addr"] == "127.0.0.1"
    assert rows[3000]["addr"] == "0.0.0.0" and rows[3000]["proc"] == "python3"
    assert rows[8090]["addr"] == "100.115.54.83"
    assert rows[9090]["addr"] == "0.0.0.0"     # *:9090 is a wildcard bind
    assert rows[8123]["addr"] == "0.0.0.0"     # [::]:8123 too
    assert rows[53]["addr"] == "127.0.0.53%lo"
    assert len(rows) == 6                      # the garbage line is dropped


def test_parse_nodeport_services_keeps_only_nodeports():
    payload = {"items": [
        {"metadata": {"name": "grafana", "namespace": "grafana"},
         "spec": {"ports": [{"nodePort": 30000, "port": 80}]}},
        {"metadata": {"name": "clusterip-only", "namespace": "x"},
         "spec": {"ports": [{"port": 8000}]}},
    ]}
    assert appmod._parse_nodeport_services(payload) == [
        {"port": 30000, "svc": "grafana", "namespace": "grafana"}]


# ── Discovery: candidate filtering ───────────────────────────────────────────

def test_build_candidates_drops_loopback_and_infra_ports(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {})
    cands = appmod._build_candidates(appmod._parse_ss_listeners(SS_SAMPLE), [])
    assert set(cands) == {3000, 8090, 9090, 8123}   # 631 loopback, 53 loopback+infra
    assert cands[8090]["bind_addr"] == "100.115.54.83"
    assert cands[3000]["bind_addr"] == ""            # wildcard: reachable anywhere
    assert cands[8090]["probe_host"] == "100.115.54.83"
    assert cands[3000]["probe_host"] == "127.0.0.1"


def test_build_candidates_honours_exclude_and_include(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY",
                        {"exclude_ports": [3000], "include_ports": [631]})
    cands = appmod._build_candidates(appmod._parse_ss_listeners(SS_SAMPLE), [])
    assert 3000 not in cands
    assert 631 in cands


def test_build_candidates_prefers_wildcard_bind(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {})
    rows = [{"addr": "192.0.2.5", "port": 8080, "proc": "a"},
            {"addr": "0.0.0.0", "port": 8080, "proc": ""}]
    assert appmod._build_candidates(rows, [])[8080]["bind_addr"] == ""


def test_build_candidates_exclude_services_drops_the_listener_too(monkeypatch):
    """A NodePort on a k3s node is also a real listener, so excluding the
    service has to remove the candidate, not just the k8s-sourced half of it."""
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY",
                        {"exclude_services": ["llm-inference/openwebui"]})
    cands = appmod._build_candidates(
        [{"addr": "0.0.0.0", "port": 30080, "proc": "k3s-server"}],
        [{"port": 30080, "svc": "openwebui", "namespace": "llm-inference"}])
    assert 30080 not in cands
    # a bare service name matches in any namespace
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"exclude_services": ["openwebui"]})
    assert appmod._build_candidates(
        [{"addr": "0.0.0.0", "port": 30080, "proc": "k3s-server"}],
        [{"port": 30080, "svc": "openwebui", "namespace": "llm-inference"}]) == {}


def test_build_candidates_merges_k8s_metadata(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {})
    cands = appmod._build_candidates(
        [], [{"port": 30080, "svc": "openwebui", "namespace": "llm-inference"}])
    assert cands[30080]["source"] == "k8s"
    assert cands[30080]["svc"] == "openwebui"


# ── Discovery: naming ────────────────────────────────────────────────────────

@pytest.mark.parametrize("title,cand,expected", [
    ("Open WebUI", {"port": 30080, "svc": "openwebui", "proc": ""}, "Open WebUI"),
    # A framework's default title names nothing — fall through to the service.
    ("Streamlit", {"port": 30002, "svc": "spark-3d-dashboard-service", "proc": ""},
     "spark-3d-dashboard"),
    ("Directory listing for /", {"port": 8088, "svc": "", "proc": "python3"}, "python3"),
    ("", {"port": 8501, "svc": "", "proc": ""}, "Port 8501"),
])
def test_discovered_name_falls_back_through_evidence(title, cand, expected):
    assert appmod._discovered_name(cand, title) == expected


# ── Discovery: probe classification ──────────────────────────────────────────

class _Resp:
    def __init__(self, status=200, ctype="text/html", text=""):
        self.status_code, self.headers, self.text = status, {"content-type": ctype}, text


def _stub_http(monkeypatch, handler):
    class _Client:
        async def get(self, url, timeout=None, follow_redirects=False):
            return handler(url)
    monkeypatch.setattr(appmod, "_http", _Client())


@pytest.mark.asyncio
async def test_probe_classifies_html_as_ui_and_extracts_title(monkeypatch):
    _stub_http(monkeypatch, lambda url: _Resp(text="<html><title> Home\n Assistant </title>"))
    r = await appmod._probe_site("http://127.0.0.1:8123/", 1.0)
    assert r["kind"] == "ui" and r["title"] == "Home Assistant"


@pytest.mark.asyncio
async def test_probe_classifies_json_as_api(monkeypatch):
    _stub_http(monkeypatch, lambda url: _Resp(404, "application/json"))
    # 404 with no page is nothing to link to
    assert (await appmod._probe_site("http://127.0.0.1:8000/", 1.0))["kind"] == "down"
    _stub_http(monkeypatch, lambda url: _Resp(200, "application/json"))
    assert (await appmod._probe_site("http://127.0.0.1:8000/", 1.0))["kind"] == "api"


@pytest.mark.asyncio
async def test_probe_treats_auth_wall_as_ui(monkeypatch):
    _stub_http(monkeypatch, lambda url: _Resp(403, "text/html", "<title>Sign in</title>"))
    assert (await appmod._probe_site("http://127.0.0.1:30007/", 1.0))["kind"] == "ui"


@pytest.mark.asyncio
async def test_probe_retries_https_when_plain_http_fails(monkeypatch):
    def handler(url):
        if url.startswith("http://"):
            raise RuntimeError("plain HTTP sent to an HTTPS port")
        return _Resp(text="<title>Secure</title>")
    _stub_http(monkeypatch, handler)
    r = await appmod._probe_site("http://127.0.0.1:8443/", 1.0)
    assert r["kind"] == "ui" and r["url"] == "https://127.0.0.1:8443/"


@pytest.mark.asyncio
async def test_probe_down_when_nothing_answers(monkeypatch):
    def handler(url):
        raise ConnectionError("refused")
    _stub_http(monkeypatch, handler)
    assert (await appmod._probe_site("http://127.0.0.1:9999/", 1.0))["kind"] == "down"


# ── Discovery: end-to-end merge ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_discover_sites_merges_overlay_and_drops_dead_ports(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": True, "kubernetes": True})
    monkeypatch.setattr(appmod, "_SITES_BASE", "gb10")
    monkeypatch.setattr(appmod, "_SITES", [
        {"name": "Grafana", "port": 30000, "group": "Metrics", "desc": "curated"},
        {"name": "Remote", "url": "https://example.com/x", "group": "Ops"},
        {"name": "Gone", "port": 4444, "group": "Ops"},
    ])

    async def listeners():
        return {"ok": True, "error": "", "rows": [
            {"addr": "0.0.0.0", "port": 8123, "proc": "hass"},
            {"addr": "100.115.54.83", "port": 8090, "proc": "python3"},
            {"addr": "0.0.0.0", "port": 11434, "proc": "ollama"},
            {"addr": "0.0.0.0", "port": 7777, "proc": "dead"},
        ]}

    async def nodeports():
        return {"ok": True, "error": "", "rows": [
            {"port": 30000, "svc": "grafana", "namespace": "grafana"}]}

    monkeypatch.setattr(appmod, "_discover_listeners", listeners)
    monkeypatch.setattr(appmod, "_discover_nodeports", nodeports)
    _stub_probes(monkeypatch, {8123: ("ui", "Home Assistant"), 8090: ("ui", "DGX"),
                               30000: ("ui", "Grafana"), 11434: ("api", "")})
    _stub_reachable(monkeypatch, False)

    d = await appmod._discover_sites("req-host")
    sites = {s["name"]: s for s in d["sites"]}

    # curated name/desc/group beat the discovered <title>
    assert sites["Grafana"]["group"] == "Metrics" and sites["Grafana"]["desc"] == "curated"
    assert sites["Grafana"]["url"] == "http://gb10:30000"
    # discovered-only entries get auto groups and a link on their own bind address
    assert sites["Home Assistant"]["group"] == "Host"
    assert sites["DGX"]["url"] == "http://100.115.54.83:8090"
    # non-HTML stays, tagged api; a dead port produces no card at all
    assert sites["ollama"]["kind"] == "api"
    assert "dead" not in sites
    # configured entries discovery can't confirm are still listed, honestly dotted
    assert sites["Remote"]["url"] == "https://example.com/x"
    assert sites["Gone"]["reachable"] is False
    assert d["discovery"] == {"enabled": True, "host": {"ok": True, "error": ""},
                              "kubernetes": {"ok": True, "error": "", "link_host": ""},
                              "candidates": 5, "ui": 3, "api": 1}


@pytest.mark.asyncio
async def test_discover_sites_host_entry_never_overlays_a_local_port(monkeypatch):
    """A remote card and a local listener can share a port number without the
    remote one hijacking the local one's name and link."""
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": True, "kubernetes": False})
    monkeypatch.setattr(appmod, "_SITES_BASE", "gb10")
    monkeypatch.setattr(appmod, "_SITES_HOSTS", {"controlplane": "192.0.2.50"})
    monkeypatch.setattr(appmod, "_SITES", [
        {"name": "Cluster Console", "host": "controlplane", "port": 8787, "group": "Ops"}])

    async def listeners():
        return {"ok": True, "error": "", "rows": [
            {"addr": "0.0.0.0", "port": 8787, "proc": "someapp"}]}

    monkeypatch.setattr(appmod, "_discover_listeners", listeners)
    _stub_probes(monkeypatch, {8787: ("ui", "Local Thing")})
    _stub_reachable(monkeypatch, True)

    sites = {s["name"]: s for s in (await appmod._discover_sites("req-host"))["sites"]}
    assert set(sites) == {"Local Thing", "Cluster Console"}
    assert sites["Local Thing"]["url"] == "http://gb10:8787"
    assert sites["Cluster Console"]["url"] == "http://192.0.2.50:8787"


@pytest.mark.asyncio
async def test_discover_sites_survives_missing_kubectl(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": True})
    monkeypatch.setattr(appmod, "_SITES", [])

    async def listeners():
        return {"ok": True, "error": "", "rows": [{"addr": "0.0.0.0", "port": 3000, "proc": "n"}]}

    async def nodeports():
        return {"ok": False, "error": "kubectl: not found", "rows": []}

    monkeypatch.setattr(appmod, "_discover_listeners", listeners)
    monkeypatch.setattr(appmod, "_discover_nodeports", nodeports)
    _stub_probes(monkeypatch, {3000: ("ui", "Spark Dashboard")})
    d = await appmod._discover_sites("h")
    assert [s["name"] for s in d["sites"]] == ["Spark Dashboard"]
    assert d["discovery"]["kubernetes"] == {"ok": False, "error": "kubectl: not found",
                                            "link_host": ""}


# ── Discovery: NodePorts link to the control-plane node ──────────────────────

def _node(name, ip, control_plane=False):
    labels = {"node-role.kubernetes.io/control-plane": "true"} if control_plane else {}
    return {"kind": "Node", "metadata": {"name": name, "labels": labels},
            "status": {"addresses": [{"type": "InternalIP", "address": ip},
                                     {"type": "Hostname", "address": name}]}}


def test_parse_k8s_link_host_picks_control_plane_internal_ip():
    payload = {"items": [_node("gb10", "100.115.54.83"),
                         _node("controlplane", "100.92.70.98", control_plane=True),
                         {"kind": "Service", "metadata": {"name": "x"}, "spec": {}}]}
    assert appmod._parse_k8s_link_host(payload) == "100.92.70.98"
    assert appmod._parse_k8s_link_host({"items": [_node("w", "192.0.2.1")]}) == ""


def test_parse_nodeport_services_ignores_nodes():
    payload = {"items": [_node("controlplane", "100.92.70.98", True),
                         {"kind": "Service", "metadata": {"name": "g", "namespace": "n"},
                          "spec": {"ports": [{"nodePort": 30000}]}}]}
    assert appmod._parse_nodeport_services(payload) == [
        {"port": 30000, "svc": "g", "namespace": "n"}]


def test_build_candidates_probes_and_links_nodeports_on_k8s_host(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {})
    cands = appmod._build_candidates(
        [{"addr": "0.0.0.0", "port": 3000, "proc": "node"}],
        [{"port": 30080, "svc": "openwebui", "namespace": "llm-inference"}],
        k8s_host="100.92.70.98")
    assert cands[30080]["probe_host"] == "100.92.70.98"
    assert cands[30080]["bind_addr"] == "100.92.70.98"
    assert cands[3000]["probe_host"] == "127.0.0.1"     # host listeners untouched


@pytest.mark.asyncio
async def test_discover_sites_links_k8s_overlays_to_control_plane(monkeypatch):
    """The regression: config overlays for NodePort UIs were resolved against
    this box (GB10), where NodePorts time out. Up or down, they must point at
    the control-plane node the cluster reports."""
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY", {"enabled": True, "kubernetes": True})
    monkeypatch.setattr(appmod, "_SITES_BASE", "")
    monkeypatch.setattr(appmod, "APP_HOST", "100.115.54.83")
    monkeypatch.setattr(appmod, "_SITES", [
        {"name": "OpenWebUI", "port": 30080},
        {"name": "Grafana", "port": 30000},
        {"name": "Spark Dashboard", "port": 3000},
    ])

    async def listeners():
        return {"ok": True, "error": "", "rows": [{"addr": "0.0.0.0", "port": 3000, "proc": "n"}]}

    async def nodeports():
        return {"ok": True, "error": "", "host": "100.92.70.98", "rows": [
            {"port": 30080, "svc": "openwebui", "namespace": "llm-inference"},
            {"port": 30000, "svc": "grafana", "namespace": "grafana"}]}

    monkeypatch.setattr(appmod, "_discover_listeners", listeners)
    monkeypatch.setattr(appmod, "_discover_nodeports", nodeports)
    # Grafana is down this sweep: it must still link to the control plane.
    _stub_probes(monkeypatch, {3000: ("ui", "Spark"), 30080: ("ui", "Open WebUI")})
    _stub_reachable(monkeypatch, False)

    d = await appmod._discover_sites("req-host")
    sites = {s["name"]: s for s in d["sites"]}
    assert sites["OpenWebUI"]["url"] == "http://100.92.70.98:30080"
    assert sites["Grafana"]["url"] == "http://100.92.70.98:30000"
    assert sites["Grafana"]["reachable"] is False
    assert sites["Spark Dashboard"]["url"] == "http://100.115.54.83:3000"
    assert d["discovery"]["kubernetes"]["link_host"] == "100.92.70.98"


@pytest.mark.asyncio
async def test_discover_sites_kubernetes_host_override_wins(monkeypatch):
    monkeypatch.setattr(appmod, "_SITES_DISCOVERY",
                        {"enabled": True, "kubernetes_host": "cp"})
    monkeypatch.setattr(appmod, "_SITES_HOSTS", {"cp": "192.0.2.7"})
    monkeypatch.setattr(appmod, "_SITES", [])

    async def listeners():
        return {"ok": True, "error": "", "rows": []}

    async def nodeports():
        return {"ok": True, "error": "", "host": "100.92.70.98",
                "rows": [{"port": 30080, "svc": "openwebui", "namespace": "x"}]}

    monkeypatch.setattr(appmod, "_discover_listeners", listeners)
    monkeypatch.setattr(appmod, "_discover_nodeports", nodeports)
    _stub_probes(monkeypatch, {30080: ("ui", "Open WebUI")})
    sites = (await appmod._discover_sites("h"))["sites"]
    assert sites[0]["url"] == "http://192.0.2.7:30080"


def test_sites_named_host_resolves_through_live_tailnet(monkeypatch):
    async def tailnet():
        return TAILNET
    monkeypatch.setattr(appmod, "_tailnet_status", tailnet)
    monkeypatch.setattr(appmod, "_SITES_HOSTS", {})
    monkeypatch.setattr(appmod, "_SITES",
                        [{"name": "Hermes", "host": "controlplane", "port": 8787}])
    _stub_reachable(monkeypatch, True)
    assert _client().get("/api/sites").json()["sites"][0]["url"] == "http://100.92.70.98:8787"


# ── Homelab tab ──────────────────────────────────────────────────────────────

TAILNET = {
    "Self": {"HostName": "gb10", "DNSName": "gb10.tailnet.ts.net.", "OS": "linux",
             "TailscaleIPs": ["100.115.54.83", "fd7a::1"], "Online": True,
             "CurAddr": "", "LastSeen": "0001-01-01T00:00:00Z"},
    "Peer": {
        "a": {"HostName": "controlplane", "DNSName": "controlplane.tailnet.ts.net.",
              "OS": "linux", "TailscaleIPs": ["100.92.70.98"], "Online": True,
              "CurAddr": "192.168.68.78:41641", "LastSeen": "0001-01-01T00:00:00Z"},
        "b": {"HostName": "dailydriver", "DNSName": "dailydriver-1.tailnet.ts.net.",
              "OS": "windows", "TailscaleIPs": ["100.127.206.11"], "Online": True,
              "CurAddr": "", "LastSeen": "2026-11-27T12:30:00Z"},
        "c": {"HostName": "localhost", "DNSName": "iphone172-1.tailnet.ts.net.",
              "OS": "iOS", "TailscaleIPs": ["100.91.254.94"], "Online": True,
              "CurAddr": "203.0.113.9:41641", "LastSeen": "2026-11-27T16:00:00Z"},
        "d": {"HostName": "raspberrypi", "DNSName": "raspberrypi.tailnet.ts.net.",
              "OS": "linux", "TailscaleIPs": ["100.126.244.108"], "Online": False,
              "CurAddr": "", "LastSeen": "2026-11-20T15:36:00Z"},
        "e": {"HostName": "OldBox", "DNSName": "oldbox.tailnet.ts.net.",
              "OS": "windows", "TailscaleIPs": ["100.75.157.27"], "Online": False,
              "CurAddr": "", "LastSeen": "2026-08-15T04:47:43Z"},
    },
}
NOW = appmod.datetime(2026, 11, 28, 4, 0, tzinfo=appmod.timezone.utc)
LAN = appmod.ipaddress.ip_network("192.168.68.0/22")


def _homelab(monkeypatch, seen=None, cfg=None):
    monkeypatch.setattr(appmod, "_HOMELAB_CFG", cfg or {})
    seen = {} if seen is None else seen
    rows, hidden, dirty = appmod._build_homelab(TAILNET, "192.168.68.76", LAN, seen, NOW)
    return {r["name"]: r for r in rows}, hidden, dirty, seen


def test_homelab_addresses_come_from_the_tailnet(monkeypatch):
    rows, hidden, dirty, seen = _homelab(monkeypatch)
    assert rows["gb10"]["self"] and rows["gb10"]["local_ip"] == "192.168.68.76"
    assert rows["controlplane"]["local_ip"] == "192.168.68.78"
    assert rows["controlplane"]["local_ip_live"] is True
    assert rows["controlplane"]["tailscale_ip"] == "100.92.70.98"
    assert rows["controlplane"]["role"] == "k3s control plane"
    # roles match the OS hostname too: dailydriver-1 is "dailydriver"
    assert rows["dailydriver-1"]["role"] == "Daily-driver PC"
    # a direct path that is not on this LAN is not a LAN address
    assert rows["iphone172-1"]["local_ip"] == ""
    # first sight of a LAN address is remembered
    assert dirty and seen["controlplane"]["local_ip"] == "192.168.68.78"


def test_homelab_idle_peer_shows_last_seen_lan_address_dated(monkeypatch):
    rows, *_ = _homelab(monkeypatch, seen={
        "dailydriver-1": {"local_ip": "192.168.68.60", "at": "2026-11-27T12:00:00+00:00"}})
    dd = rows["dailydriver-1"]
    assert dd["local_ip"] == "192.168.68.60"
    assert dd["local_ip_live"] is False
    assert dd["local_ip_at"] == "2026-11-27T12:00:00+00:00"


def test_homelab_changed_lan_address_replaces_the_remembered_one(monkeypatch):
    rows, _, dirty, seen = _homelab(monkeypatch, seen={
        "controlplane": {"local_ip": "192.168.68.73", "at": "2026-11-27T23:59:00+00:00"}})
    assert rows["controlplane"]["local_ip"] == "192.168.68.78"
    assert dirty and seen["controlplane"]["local_ip"] == "192.168.68.78"


def test_homelab_unchanged_address_is_not_rewritten_every_request(monkeypatch):
    _, _, dirty, _ = _homelab(monkeypatch, seen={
        "gb10": {"local_ip": "192.168.68.76", "at": "2026-11-28T03:50:00+00:00"},
        "controlplane": {"local_ip": "192.168.68.78", "at": "2026-11-28T03:50:00+00:00"}})
    assert dirty is False


def test_homelab_hides_long_offline_unroled_machines(monkeypatch):
    rows, hidden, *_ = _homelab(monkeypatch)
    assert "oldbox" not in rows and hidden == 1
    assert rows["raspberrypi"]["online"] is False          # 8 days: still shown
    assert rows["raspberrypi"]["last_seen"] == "2026-11-20T15:36:00Z"
    # a role keeps a machine visible however long it has been away
    rows, hidden, *_ = _homelab(monkeypatch, cfg={"roles": {"OldBox": "Archive"}})
    assert rows["oldbox"]["role"] == "Archive" and hidden == 0


def test_homelab_legacy_nodes_give_roles_and_static_rows(monkeypatch):
    rows, *_ = _homelab(monkeypatch, cfg={"nodes": [
        {"name": "raspberrypi", "role": "Helix", "local_ip": "192.168.68.72"},
        {"name": "nas", "role": "Storage", "local_ip": "192.0.2.9"},
        {"role": "nameless, dropped"}]})
    # on the tailnet: role used, typed-in address ignored in favour of live data
    assert rows["raspberrypi"]["role"] == "Helix"
    assert rows["raspberrypi"]["source"] == "tailscale"
    assert rows["raspberrypi"]["local_ip"] == ""
    # not on the tailnet: shown as a static row, marked as such
    assert rows["nas"]["source"] == "config" and rows["nas"]["local_ip"] == "192.0.2.9"
    assert len(rows) == 6


def test_peer_lan_ip_rules():
    assert appmod._peer_lan_ip({"CurAddr": "192.168.68.60:41641"}, LAN) == "192.168.68.60"
    assert appmod._peer_lan_ip({"CurAddr": "10.0.0.5:41641"}, LAN) == ""
    assert appmod._peer_lan_ip({"CurAddr": "[fd00::1]:41641"}, LAN) == ""
    assert appmod._peer_lan_ip({"CurAddr": ""}, LAN) == ""
    # LAN unknown: any private, non-CGNAT address
    assert appmod._peer_lan_ip({"CurAddr": "10.0.0.5:41641"}, None) == "10.0.0.5"
    assert appmod._peer_lan_ip({"CurAddr": "100.70.0.1:41641"}, None) == ""


def test_homelab_endpoint_without_tailscale_reports_it(monkeypatch, tmp_path):
    monkeypatch.setattr(appmod, "_HOMELAB_CFG", {"nodes": [{"name": "nas", "local_ip": "192.0.2.9"}]})
    monkeypatch.setattr(appmod, "_HOMELAB_SEEN_FILE", tmp_path / "seen.json")

    async def no_lan():
        return "", None
    monkeypatch.setattr(appmod, "_local_lan", no_lan)
    d = _client().get("/api/homelab").json()
    assert d["source"] == "config" and d["error"]
    assert [n["name"] for n in d["nodes"]] == ["nas"]


def test_homelab_endpoint_persists_seen_addresses(monkeypatch, tmp_path):
    async def tailnet():
        return TAILNET

    async def lan():
        return "192.168.68.76", LAN
    monkeypatch.setattr(appmod, "_tailnet_status", tailnet)
    monkeypatch.setattr(appmod, "_local_lan", lan)
    monkeypatch.setattr(appmod, "_HOMELAB_CFG", {})
    seen_file = tmp_path / "seen.json"
    monkeypatch.setattr(appmod, "_HOMELAB_SEEN_FILE", seen_file)
    d = _client().get("/api/homelab").json()
    assert d["source"] == "tailscale"
    assert appmod.json.loads(seen_file.read_text())["controlplane"]["local_ip"] == "192.168.68.78"
