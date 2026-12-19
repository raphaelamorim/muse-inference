# Full-model native resume observation fixture

The ExecuTorch fixture
`examples/models/muse-glimmer/tests/cuda_resume_observation.cpp` exercises the
production CUDA factory with an NVFP4 target and matching compiled DFlash2
assistant. It is qualification infrastructure, separate from serving and
performance builds.

## Build boundary

Build a dedicated executable using the same native dependencies and toolchain as
the CUDA worker. Compile `backends/cuda/runtime/cuda_kv_cache.cpp`,
`backends/cuda/batching/cuda_executor.cpp` and the fixture with
`ET_CUDA_RESUME_OBSERVATION` defined. Ordinary builds leave that definition unset;
the observation symbols are excluded from their objects. The hooks preserve
class layout and model arithmetic but synchronize CUDA work and copy raw state
to independent host buffers, so these runs cannot supply performance numbers.

This source is a case-specific diagnostic, not an automatically registered
unit-test target. Its command-line interface is:

```sh
/path/to/cuda-resume-observation \
  /path/to/export \
  /path/to/tokenizer.json \
  /path/to/case.json \
  /path/to/new-output-directory
```

`case.json` supplies a model-formatted `prompt`, a `request` containing the stop
IDs, and `history` containing the historical 33 common generated IDs. The
fixture requires the original 277-token prompt so that capture at 277, restore
at 276 and the fixed-history comparison address the recorded boundaries.
`capacity_two_variant: true` selects the separate two-checkpoint lifecycle case.
Use a new output directory for every run and retain all failed observations.

The primary configuration is context 65536, concurrency one, one retained
checkpoint, a positive 16 GiB payload budget, DFlash2 block16/K15 and greedy
seed-7 generation with the recorded stop IDs. The capacity-two case uses four
native session owners and two retained entries. It exercises actual source
retirement while an independent branch remains alive.

## State checks

Snapshots own target/draft KV bytes, packed scales, hidden rows, owner IDs,
physical mappings, frontiers, written high-water marks, retained ranges,
cursors, pending feedback and sampling state. Clones copy flat retained history
and complete allocated sliding rings. Immediate copies are compared byte for
byte. Rewind updates target/draft frontiers and trims hidden backlog; adopted
branches have independent storage and no inherited pending token, sampler or
seed.

Across pool resizing, the comparison uses retained history rather than unwritten
allocation tails. Source eviction can change cache-wide owner metadata while
an adopted branch's own state and payload remain valid. The fixture checks
namespace separation, source leases, rejected and recovered publication,
cancellation recovery and branch survival after source retirement.

Two clones replaying identical inputs at the same boundary produced 38 identical
generated IDs and 49 byte-identical full-vocabulary logit rows in the retained
prototype observations. Cold long-prefill versus cached suffix replay still
reproduced 160/174-token sequences and divergence at generated index 33.
The fixed-token diagnostic compares the two execution shapes using their
historical common prefix; it does not change production sampling.

No full-model cross-shape floating-point acceptance threshold is established.
The CPU double-reference tolerance and a small-fixture near-tie rule do not
qualify NVFP4 full-model behavior. The near-tie environment override is rejected.
Wrapped-ring long-context, multimodal and exhaustive allocation-failure
correctness remain open. The latest diagnostic source is not a new performance
measurement or a numerical qualification result.
