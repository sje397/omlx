# SPDX-License-Identifier: Apache-2.0
"""Two real ranks over the loopback ring: the vendored bailing_hybrid split."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Two real ranks on one GPU: a rank can hit the Metal timeout on a busy runner.
@pytest.mark.slow
def test_split_bailing_hybrid_forward_matches_single_process(tmp_path):
    hostfile = tmp_path / "ring.json"
    hostfile.write_text(
        json.dumps([[f"127.0.0.1:{_free_port()}"], [f"127.0.0.1:{_free_port()}"]])
    )
    worker = Path(__file__).with_name("bailing_pipeline_worker.py")
    procs = []
    for rank in (0, 1):
        env = dict(os.environ, MLX_RANK=str(rank), MLX_HOSTFILE=str(hostfile))
        procs.append(
            subprocess.Popen(
                [sys.executable, str(worker)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    outputs = []
    for proc in procs:
        try:
            out, _ = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            raise
        outputs.append((proc.returncode, out))
    for rank, (code, out) in enumerate(outputs):
        assert code == 0, f"rank {rank} failed:\n{out[-2000:]}"
        assert '"ok": true' in out
