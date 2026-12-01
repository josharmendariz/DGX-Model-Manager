"""reclaim-cache must work on a node whose sudoers allows ONLY `tee /proc/sys/vm/drop_caches`.

spark2 (a second Spark, 2026-12-01) deliberately has that single rule. DMM used to probe with
`sudo -n true` and then run `sudo -n sh -c 'echo 3 > ...'`; both fail there even though the
drop itself is permitted, which made a relaunch refuse to start because the model's page cache
was still billed against the launch budget. These tests pin the exact command: the same one
the vLLM profile scripts run.
"""
import asyncio

import pytest
from fastapi import HTTPException

import app as appmod


def fake_sudo(tmp_path, monkeypatch, *, exit_code=0, stderr=""):
    """Put a fake `sudo` first on PATH. It records its argv and stdin."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "sudo.log"
    script = bindir / "sudo"
    script.write_text(
        '#!/bin/bash\n'
        f'printf "%s\\n" "$@" > "{log}"\n'
        f'cat > "{tmp_path}/stdin"\n'
        f'[ -n "{stderr}" ] && echo "{stderr}" >&2\n'
        f'exit {exit_code}\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")
    return log, tmp_path / "stdin"


def test_runs_exactly_the_command_the_profile_scripts_use(tmp_path, monkeypatch):
    log, stdin = fake_sudo(tmp_path, monkeypatch)
    ok, err = asyncio.run(appmod._drop_page_cache())
    assert (ok, err) == (True, "")
    assert log.read_text().split() == ["-n", "tee", "/proc/sys/vm/drop_caches"]
    assert stdin.read_text().strip() == "3"


def test_failure_reports_sudos_message(tmp_path, monkeypatch):
    fake_sudo(tmp_path, monkeypatch, exit_code=1, stderr="sudo: a password is required")
    ok, err = asyncio.run(appmod._drop_page_cache())
    assert ok is False and "password" in err


def patch_memory(monkeypatch):
    seq = iter([{"free_gib": 90.0}, {"free_gib": 113.0}])
    monkeypatch.setattr(appmod, "_cuda_visible_memory", lambda: next(seq))
    monkeypatch.setattr(appmod.os, "sync", lambda: None)


def test_endpoint_succeeds_and_reports_what_was_freed(monkeypatch):
    patch_memory(monkeypatch)

    async def ok():
        return True, ""
    monkeypatch.setattr(appmod, "_drop_page_cache", ok)
    res = asyncio.run(appmod.vllm_reclaim_cache())
    assert res["ok"] is True and res["freed_gib"] == 23.0


@pytest.mark.parametrize("message", [
    "sudo: a password is required",
    "Sorry, user josh is not allowed to execute '/usr/bin/tee' as root",
    "josh is not in the sudoers file.",
])
def test_no_sudo_right_is_a_clear_501_with_the_manual_command(monkeypatch, message):
    patch_memory(monkeypatch)

    async def denied():
        return False, message
    monkeypatch.setattr(appmod, "_drop_page_cache", denied)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(appmod.vllm_reclaim_cache())
    assert exc.value.status_code == 501
    assert "echo 3 | sudo tee /proc/sys/vm/drop_caches" in exc.value.detail


def test_any_other_failure_is_a_500(monkeypatch):
    patch_memory(monkeypatch)

    async def broken():
        return False, "tee: /proc/sys/vm/drop_caches: Read-only file system"
    monkeypatch.setattr(appmod, "_drop_page_cache", broken)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(appmod.vllm_reclaim_cache())
    assert exc.value.status_code == 500 and "Read-only" in exc.value.detail


def test_the_manual_hint_matches_the_command_that_is_run():
    assert appmod._DROP_CACHES_CMD == "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"
