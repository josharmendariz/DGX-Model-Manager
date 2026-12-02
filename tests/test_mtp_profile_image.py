"""The NVFP4+MTP profile runs the pinned vLLM nightly with plain FlashInfer attention.

History: on the eugr/spark-vllm image (vLLM 0.23.1rc1.dev841) MTP with FlashInfer attention
crashed under concurrent load with a CUDA illegal memory access (vllm#40756, the FlashInfer
plan() pinned-buffer race), so the profile forced Triton attention for the target and the
drafter (about 30% slower at 50k+ tokens). The pinned nightly below contains the upstream fix
(vllm#64165) and passed the stress ladder and soaks of 10, 10 and 30 minutes on spark2
(2026-12-01), so the workaround is gone.

These tests run the real profile script against a fake `docker` and check the argv it would
launch, so the Triton flags cannot come back, the image cannot float, and the image's
entrypoint contract (its ENTRYPOINT is `vllm serve`, so no `vllm serve` of our own) holds.
"""
import json
import subprocess
from pathlib import Path

import pytest

import app as appmod

PROFILE = (Path(__file__).resolve().parent.parent
           / "profiles" / "vLLM" / "start_hf_unsloth_qwen3.8-27b-nvfp4-mtp.sh")
IMAGE = "vllm/vllm-openai:nightly-94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1"


def launched_args(tmp_path, **env):
    """Run the profile with a fake docker; return the argv of `docker run`."""
    home = tmp_path / "home"
    (home / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/abc123").mkdir(parents=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    out = tmp_path / "docker-args.txt"
    fake = bindir / "docker"
    fake.write_text('#!/bin/bash\n[ "$1" = run ] && printf "%s\\n" "$@" > "' + str(out) + '"\nexit 0\n')
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", str(PROFILE)],
        env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(home), "SKIP_DROP_CACHES": "1", **env},
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return out.read_text().splitlines()


def test_launch_uses_the_pinned_nightly_image(tmp_path):
    args = launched_args(tmp_path)
    assert IMAGE in args
    assert "eugr/spark-vllm:latest" not in args
    assert ":latest" not in IMAGE and IMAGE.rsplit("-", 1)[-1].isalnum() and len(IMAGE.rsplit("-", 1)[-1]) == 40


def test_server_arguments_follow_the_image_with_no_vllm_serve(tmp_path):
    args = launched_args(tmp_path)
    after = args[args.index(IMAGE) + 1:]
    assert after[0] == "--model"            # the image's ENTRYPOINT is already `vllm serve`
    assert after[:2] != ["vllm", "serve"] and "serve" not in after   # ("--generation-config vllm" is a flag value)
    assert "--entrypoint" not in args


def test_mtp_runs_on_the_default_attention_backend(tmp_path):
    args = launched_args(tmp_path)
    joined = " ".join(args)
    assert "TRITON" not in joined and "--attention-backend" not in args
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec == {"method": "qwen3_5_mtp", "num_speculative_tokens": 4}


def test_depth_override_reaches_the_speculative_config(tmp_path):
    args = launched_args(tmp_path, SPEC_DEPTH="2")
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["num_speculative_tokens"] == 2 and "attention_backend" not in spec


def test_without_mtp_there_is_no_speculative_config(tmp_path):
    args = launched_args(tmp_path, SPEC_DEPTH="0")
    assert "--speculative-config" not in args and "--attention-backend" not in args


@pytest.mark.parametrize("var", ["DMM_SERVED_ALIAS", "VLLM_PUBLISH_BINDING"])
def test_node_settings_still_reach_the_launch(tmp_path, var):
    value = {"DMM_SERVED_ALIAS": "qwen3.8-27b", "VLLM_PUBLISH_BINDING": "100.88.4.126:8000"}[var]
    args = launched_args(tmp_path, **{var: value})
    assert any(value in a for a in args)


def test_dmm_preflight_accepts_the_entrypoint_contract():
    checks = appmod._preflight_static(PROFILE.read_text(), {})
    entry = [c for c in checks if c["check"] == "entrypoint"]
    assert entry and all(c["level"] == "ok" for c in entry), entry


def test_node_launch_also_publishes_loopback(tmp_path):
    args = launched_args(tmp_path, VLLM_PUBLISH_BINDING="100.88.4.126:8000")
    pubs = [args[i + 1] for i, a in enumerate(args) if a == "-p"]
    assert pubs == ["100.88.4.126:8000:8000", "127.0.0.1:8000:8000"]


def test_single_node_launch_publishes_once(tmp_path):
    args = launched_args(tmp_path)
    assert [args[i + 1] for i, a in enumerate(args) if a == "-p"] == ["8000:8000"]


def test_loopback_publish_can_be_turned_off(tmp_path):
    args = launched_args(tmp_path, VLLM_PUBLISH_BINDING="100.88.4.126:8000", DMM_PUBLISH_LOOPBACK="0")
    assert [args[i + 1] for i, a in enumerate(args) if a == "-p"] == ["100.88.4.126:8000:8000"]
