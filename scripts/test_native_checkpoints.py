#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Compile and run CPU checkpoint/Runner tests; never load a model or CUDA."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--compiler", default="c++")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    et = root / "third-party/executorch"
    gtest_repo = et / "third-party/googletest"
    pin = subprocess.check_output(
        ["git", "-C", str(gtest_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if pin != "e2239ee6043f73722e7aa812a459f54a28552929":
        parser.error("initialize the pinned ExecuTorch GoogleTest submodule first")
    build, evidence = args.build_dir.resolve(), args.evidence_dir.resolve()
    if build == evidence or build in evidence.parents:
        parser.error("evidence must be outside the build directory")
    build.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    (build / "tmp").mkdir(exist_ok=True)
    gtest = gtest_repo / "googletest"
    sources = [
        "extension/llm/batching/runner.cpp",
        "extension/llm/batching/metrics.cpp",
        "extension/llm/batching/test/prefix_cache_test.cpp",
        "extension/llm/batching/test/checkpoint_index_test.cpp",
        "extension/llm/batching/test/scheduler_test.cpp",
        "extension/llm/batching/test/opaque_input_test.cpp",
        "extension/llm/batching/test/runner_test.cpp",
        "extension/llm/cache/test/sequence_clone_attention_test.cpp",
        "extension/llm/cache/test/cache_test.cpp",
        "extension/llm/cache/cell_cache.cpp",
        "extension/llm/cache/cache_registry.cpp",
        "runtime/platform/runtime.cpp",
        "runtime/platform/platform.cpp",
        "runtime/platform/default/posix.cpp",
        "runtime/platform/log.cpp",
        "runtime/platform/abort.cpp",
    ]
    executable = build / "checkpoint_tests"
    compile_command = [
        args.compiler, "-std=c++17", "-O0", "-g", "-pthread",
        "-DC10_USING_CUSTOM_GENERATED_MACROS", "-Wno-deprecated-declarations",
        "-I" + str(et.parent), "-I" + str(et / "runtime/core/portable_type/c10"),
        "-I" + str(gtest / "include"), "-I" + str(gtest),
        *(str(et / name) for name in sources),
        str(gtest / "src/gtest-all.cc"), str(gtest / "src/gtest_main.cc"),
        "-o", str(executable),
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "none",
           "TMPDIR": str(build / "tmp"), "PYTHONDONTWRITEBYTECODE": "1"}
    receipts = []
    commands = [
        ("build", compile_command),
        ("tests", [str(executable), "--gtest_output=xml:" + str(evidence / "tests.xml")]),
    ]
    for name, command in commands:
        started = time.monotonic()
        with (evidence / f"{name}.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipts.append({"name": name, "argv": command, "returncode": result.returncode,
                         "elapsed_seconds": time.monotonic() - started})
        (evidence / "commands.json").write_text(json.dumps(receipts, indent=2) + "\n")
        print(f"{name}: {result.returncode}; log: {evidence / (name + '.log')}")
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
