"""The NVFP4+MTP profile must not launch MTP on FlashInfer attention.

On vLLM 0.23.1rc1.dev841 (the eugr/spark-vllm image) MTP with FlashInfer attention
crashes under concurrent load with a CUDA illegal memory access (vllm#40756, the
FlashInfer plan() pinned-buffer race). Triton attention for BOTH the target and the
drafter passed the stress ladder and two 10-minute randomized soaks on spark2
(2026-12-01). The drafter does not inherit --attention-backend, so it must also be set
inside --speculative-config.

These tests run the real profile script against a fake `docker` and check the argv it
would launch, so the workaround cannot be dropped, or leak into the no-MTP mode,
unnoticed. Remove them together with the workaround once the image contains the
upstream fix and has passed the same stress and soak runs.
"""
import json
import subprocess
from pathlib import Path

import pytest

PROFILE = (Path(__file__).resolve().parent.parent
           / "profiles" / "vLLM" / "start_hf_unsloth_qwen3.8-27b-nvfp4-mtp.sh")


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


def test_mtp_launch_uses_triton_for_target_and_drafter(tmp_path):
    args = launched_args(tmp_path)
    i = args.index("--attention-backend")
    assert args[i + 1] == "TRITON_ATTN"
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["method"] == "qwen3_5_mtp"
    assert spec["num_speculative_tokens"] == 4
    assert spec["attention_backend"] == "TRITON_ATTN"


def test_depth_override_keeps_both_settings(tmp_path):
    args = launched_args(tmp_path, SPEC_DEPTH="2")
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["num_speculative_tokens"] == 2 and spec["attention_backend"] == "TRITON_ATTN"
    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"


def test_without_mtp_the_default_attention_backend_is_untouched(tmp_path):
    args = launched_args(tmp_path, SPEC_DEPTH="0")
    assert "--attention-backend" not in args
    assert "--speculative-config" not in args


@pytest.mark.parametrize("name,var", [("alias", "DMM_SERVED_ALIAS"), ("binding", "VLLM_PUBLISH_BINDING")])
def test_node_settings_still_reach_the_launch(tmp_path, name, var):
    value = {"DMM_SERVED_ALIAS": "qwen3.8-27b", "VLLM_PUBLISH_BINDING": "100.88.4.126:8000"}[var]
    args = launched_args(tmp_path, **{var: value})
    assert any(value in a for a in args)
