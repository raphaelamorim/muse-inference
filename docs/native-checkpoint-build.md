# Building and testing native checkpoints

Native checkpoint reuse is experimental. Cold-prefill versus cached-suffix
numerical qualification and repeatable performance remain unresolved. Read the
[state and ownership contract](native-checkpoints.md) before enabling it.

## Source and build

This branch pins the native implementation through the ExecuTorch submodule.
Initialize the recorded commit rather than substituting another ExecuTorch wheel:

```sh
git submodule update --init --depth 1 third-party/executorch
```

The submodule points to the accompanying implementation branch in
`raphaelamorim/executorch`. The complete ExecuTorch diff is also retained under
[`patches/`](../patches/README.md) for review from this repository.

For an ARM64/SM121 wheel, follow the [GB10 build guide](gb10.md). Use a separate
build environment and the same PyTorch/CUDA versions for export and runtime.
The observed prototype used Python 3.12, PyTorch 2.15.0+cu132 and CUDA 13.2.
Use a fresh writable build cache when switching native source revisions.

## CPU checkpoint tests

The test driver compiles the Runner, radix index, prefix cache and CPU attention
reference tests. It requires a C++17 compiler and the pinned GoogleTest source:

```sh
git -C third-party/executorch submodule update --init --depth 1 third-party/googletest
python scripts/test_native_checkpoints.py \
  --build-dir /tmp/muse-checkpoint-build \
  --evidence-dir /tmp/muse-checkpoint-results
```

The driver hides CUDA devices and records compiler/test commands, exit codes,
logs and GoogleTest XML. Its build and result directories must be separate.
This checks CPU ownership, cache admission, leases, isolation, cancellation,
epoch invalidation and rollback. It does not establish GPU numerical equivalence.

## Cache-enabled serving

Use an ARM64/SM121 export containing the matching target and DFlash2 assistant.
The observed model revisions were:

- `meta-models/Muse-Glimmer-1.5-30B-NVFP4`:
  `10be8b0abc62ea899ac715f7d9ad29517b203604`.
- `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`:
  `29586efd3008f8df8f0c6fd573ec283e3cd85e43`.

Keep `aoti_cuda_blob.ptd` and `pos_embed.bin` beside `model.pte`. The expanded
export used four target KV slots, two draft execution owners, forward sizes
1/4/16 and NVFP4 sequence-layout global KV. Check export capacity before running:
active requests, retained checkpoints and in-flight captures need independent
storage. Runtime context must fit the exported limit including a draft block.

```sh
muse-inference serve \
  --model /path/to/export/model.pte \
  --context 65536 --concurrency 1 \
  --prefix-cache-entries 1 \
  --prefix-cache-max-bytes 17179869184 \
  --prefix-checkpoint-prompt-end every \
  --port 8000 --dflash --dflash-n-draft 15
```

The 16 GiB limit caps admitted persistent checkpoint payload, not total GPU
memory. It excludes active branches, transient copies, allocator reserve and
CUDA graph workspaces. It is an observed test configuration, not a tuned minimum.
Verify real cache hits and successful snapshot admission. Preserve the cache
between requests and between paired workloads.

## Recorded observations and remaining qualification

An earlier implementation revision completed full AA-AgentPerf 0.3.2 replays in
565.680218521 s and 926.378781186 s. Both retained all 168 turns, 172 recorded
tool records and 30,883 exact server output tokens, with zero failed turns.
Caching and DFlash2 stayed enabled at context 65536 and concurrency one.
The 15-minute target was met once; repeatable improvement was not established.

AIPerf 0.12.0 SPEED-Bench qualitative coding measured
`active_decode_throughput.avg = 69.99302257598315` tokens/s with 10 measured
requests, three excluded warmups and 256 output tokens per request. These are
exploratory observations, not 8192-token recipe results or measurements of the
latest diagnostic source revision. The original coding attempt failed before
requests because its Unix socket path exceeded 107 characters; use a short IPC
path when reproducing that workload.

Bounded compiled checks verified independent cloned state and identical
same-path continuations. Cold versus cached execution still produced 160/174
sequences with first divergence at generated index 33; no acceptable full-model
cross-shape tolerance or faulty operator has been established. One AA turn
accounted for most of the repeat's additional time, and its execution slowdown
remains unexplained. Buffered tool responses explain late visible output but do
not identify the cause of the native slowdown.

Further qualification needs fresh GPU correctness tests and native token,
DFlash acceptance and CUDA timing evidence. Keep the optional
[resume observation fixture](native-resume-observation.md) separate from serving
and performance builds. Do not weaken output budgets or assertions to meet a
performance target.
