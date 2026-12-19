# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Run against an installed wheel with python -I -m pytest --noconftest.

Only parse options and construct argv: no app, worker, or GPU is started.
The source checkout has no vendored launcher and skips this wheel-only check.
"""

from pathlib import Path
from unittest.mock import Mock

import pytest
from muse_inference import cli, glimmer, runtime

batching = pytest.importorskip("muse_inference._vendor.glimmer.serve_batching")


@pytest.mark.parametrize("budget", [0, 16 << 30, (1 << 63) - 1])
def test_cli_budget_reaches_installed_batching_worker(tmp_path, monkeypatch, budget):
    model = tmp_path / "model.pte"
    model.touch()
    model.with_name("aoti_cuda_blob.ptd").touch()
    captured = []

    def inspect(resolved_model, settings):
        assert resolved_model == model
        options = glimmer.server_options(resolved_model, settings)
        parsed = batching._parse_args(options)
        captured.append(batching._worker_command(parsed))

    forbidden = Mock(side_effect=AssertionError("launch inspection must not start serving"))
    monkeypatch.setattr(runtime, "serve", inspect)
    monkeypatch.setattr(batching, "build_app_from_args", forbidden)
    monkeypatch.setattr(batching, "spawn_multiplexed_worker", forbidden)
    assert cli.main([
        "serve", "--model", str(model), "--context", "65536", "--concurrency", "1",
        "--prefix-cache-entries", "1", "--prefix-cache-max-bytes", str(budget),
        "--prefix-checkpoint-prompt-end", "every", "--dflash", "--dflash-n-draft", "15",
    ]) == 0
    assert len(captured) == 1
    command = captured[0]
    assert command.count(f"--prefix_cache_max_bytes={budget}") == 1
    for flag in (
        "--max_session_tokens=65536", "--max_sessions=1", "--max_decode_sequences=1",
        "--max_inflight_requests=1", "--prefix_cache_entries=1",
        "--prefix_checkpoint_prompt_end=every", "--dflash=true", "--dflash_n_draft=15",
    ):
        assert flag in command
    assert Path(command[0]).is_file()
    forbidden.assert_not_called()
