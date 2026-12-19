# Native checkpoint contract (experimental)

This implementation adds a compressed radix index, transactional publication,
source leases, byte admission and namespace isolation to the native prefix
cache. It integrates with `ServingRuntime`, `Runner`, the CUDA target executor
and the Muse CUDA DFlash executor. Its supported continuation mode is **valid
boundary replay**. It does not implement prediction-ready continuation, establish
GPU numerical correctness, or claim a speedup.

## Design choice

The compiled CUDA export addresses sequence columns through fixed-address owner
and position descriptors. Global layers and sliding layers have different
physical histories; speculative writes can advance written high-water beyond
the committed frontier. A token match alone cannot establish restorability.

| Alternative | Native consequence | Decision |
| --- | --- | --- |
| Token trie plus shared live session | Branch writes would alias mutable global/ring KV and draft state | Reject |
| Paged copy-on-write KV | Requires a new exported mapping/attention contract and representative kernel evidence | Defer |
| Serialized host checkpoint | Adds transfers, synchronization and graph rebinding; no profile supports it here | Defer |
| Independent native columns plus a radix identity index | Uses existing sequence clone, rewind validation, stream ordering and graph invalidation | Implement |

The index stores immutable token/opaque identities and checkpoint IDs. Internal
edge splits are not execution checkpoints. Lookup enumerates matching payloads,
orders them by matched length and recency, and asks the owning executor to clone
each candidate. A refused clone is a cache miss for that candidate. The first
successful candidate is the longest valid match among the retained payloads.
The index is rebuilt off to the side for publication; this favors a small,
auditable cache over a new asymptotic-performance claim. It does not turn the
whole-column native allocator into a paged allocator.

This is original code and tests, not a port of SGLang. The reference survey pins
SGLang `fc969a676cf88e76881a5c946bf4f62471d730d4` (Apache-2.0); no source or tests
from that project are incorporated. ExecuTorch files retain their BSD notices;
Muse files retain their Apache-2.0 notices.

## State and ownership

| State | Capture/restore rule |
| --- | --- |
| Identity | Runtime-local immutable model/export/configuration plus `PrefixIdentity::namespace_id`; token and opaque-content spans must match. A trusted preparer may set another namespace. This is not an HTTP tenant-authentication feature. |
| Target frontier P | Clone only a committed prefix, with actual target position equal to the DFlash state frontier. Runner and executor session IDs remain lifetime-unique. |
| Global KV | Native clone copies the retained rows to an independently writable column. |
| Sliding KV / written high-water | Copy the complete physical ring and the `SequenceCache` planner. `rewind` must accept the boundary against retained physical history; resetting a logical position cannot resurrect overwritten rows. |
| Draft frontier D | Require `0 <= D <= P`; clone to `min(D, requested boundary)`. Native draft ownership is independent of target ownership. |
| Hidden backlog | Copy exactly the retained hidden rows needed between the draft and target frontiers. `kept_hidden_rows` must succeed before either owner is allocated. The copy owns its device allocation. |
| Auxiliary data | Immutable identity metadata does not own an image execution buffer. Native KV/hidden state holds the consumed prefix; the request preparer supplies fresh suffix input. Unsupported capture/rewind boundaries are refused. Multimodal GPU validation remains pending. |
| Pending versus emitted tokens | A prefix clone clears the producer's sampled pending-feedback token. A coincidentally equal new suffix must not enter the producer's pending-decode path. Runner emission/finish accounting remains request-local. |
| Sampling / RNG | No producer sampling state is copied into a new prefix branch. The new request calls `set_sampling` through Runner's normal start path. |
| Prediction logits | No raw prediction-logit owner is saved. Therefore an exact hit still replays at least the final prompt token. A zero-input, prediction-ready continuation is unsupported. |
| CUDA graph addresses | Checkpoints retain native sequence IDs, not graph handles or raw pool addresses. Existing `CudaKVPool::invalidate_bindings` drops bindings and recaptures after relocation; normal step preparation uploads current owner mappings. Clone copies follow the previous step and are fenced before a failed column can be reused. Bounded compiled observations exercise these mappings; broader numerical and lifecycle qualification remains open. |

`PrefixCache` belongs to one Runner and immutable model configuration. Calls
must be serialized; lookup/collection can block and must not run on a Runner
callback thread. Separate runtimes provide separate default namespaces.

## Transitions

1. **Prepare and select.** Compare prepared identity within its namespace. Cap
   reuse at `request length - 1`. An extended or divergent request replays its
   suffix; an exact request replays at least one token. Refusal preserves a
   functioning request and permits another candidate or cold prefill.
2. **Restore.** Runner queues an executor clone. DFlash validates both frontiers
   and hidden coverage, then acquires target and draft owners under separate
   `SequenceGuard`s. Hidden allocation and session-table publication occur
   before either guard releases ownership. Failure releases acquired owners;
   the source is unchanged. Runner similarly releases a clone if public-session
   publication fails.
3. **Adopt.** `PrefixMatch::lease` pins the source against ordinary eviction
   until adoption ends. The returned Session already has independent mutable
   storage. Releasing the lease or evicting its source does not invalidate that
   branch. Recency changes only on successful adoption/touch.
4. **Capture.** Existing prompt-end or admitted prefill capture queues an idle
   clone at the requested boundary. DFlash may already have advanced a burst;
   native rewind/retention rules, not token equality, decide whether that
   boundary is recoverable. No new physical-slot or speculative-kernel policy
   is introduced.
5. **Publish.** The captured cache epoch must still match. Check position,
   payload charge and budget, choose only unpinned victims, and construct a new
   index before modifying live ownership. Allocation/policy failures preserve
   the old cache. Duplicate identity refreshes recency but retains the existing
   numerical payload and its original metadata together.
6. **Cancel/invalidate.** Cancellation visible before capture admission suppresses
   the optional clone without suppressing delivery callbacks. A previously
   admitted independent prompt checkpoint survives cancellation of its producer,
   preserving Runner FIFO semantics. Explicit `collect(may_publish)` may reject
   publication. `clear()` advances the cache epoch and rejects late collection;
   Runner's existing session generations reject stale callbacks. Explicit clear
   can retire pinned sources, but independent adopted branches remain valid.
7. **Retire.** Session destruction queues closes; Runner shutdown is the final
   close/completion boundary. No request boundary flushes the cache.

## Capacity and byte accounting

`--prefix-cache-max-bytes N` flows from Muse settings through the Python launcher
to the native bootstrap and `PrefixCache`. A positive limit bounds the admitted
persistent checkpoint payload. Zero retains the prior entry-count-only policy.
The readiness recipe must use a positive limit and keep prefix caching enabled.

CUDA charges the full runtime-capacity K+V column for every layer, including
packed NVFP4 scales and sliding-ring allocation, rather than just written rows.
DFlash adds its draft column and owned hidden-buffer capacity. Retained token
vector capacity is also charged (conservatively again for repeated backing).
Unknown backend costs and oversized entries are refused under a finite budget.
Arithmetic overflow is refused. Idle checkpoint charges are immutable; active
branches have separate ownership and may grow.

This is not a cap on total process/GPU memory: allocator reserve, active branches,
transient capture/clone overlap, graph workspace, and small index/metadata
objects are outside this payload budget. Existing physical-slot admission and
GPU memory admission are still required. Eviction skips active source leases;
if no victim can satisfy admission the new snapshot is released. Pool storage
need not immediately shrink when an entry is evicted.

## Evidence and limits

The initial CPU validation ran 321 native Runner/cache/radix/attention tests;
the actual native ServingRuntime suite on Linux ARM64 passed 298 tests with 14
libstdc++-dependent inline-callback tests skipped. The radix tests compare 300
insertions and 900 queries with an independent linear oracle, including splits,
ancestor alternatives, exact/extended/divergent prefixes and namespaces.
Lifecycle tests exercise capacity/byte refusal, leases, surviving branches,
epoch invalidation, cancellation and two-stage allocation rollback.

Existing CPU attention-reference tests retain a `1e-12` tolerance for their
double-precision reference logits and exact checks for owner/frontier/stale-read
invariants. That tolerance is not an NVFP4 GPU tolerance. There is no arithmetic
or kernel change to force token equality. The adverse historical A160/B174
sequence observation (first difference at index 33, tokens 43/26) remains
unresolved. CPU tests do not establish GPU numerical equivalence or settle it.

The unchanged finish-reason regression suite passed 28 tests; the HTTP/launcher
suites passed 189; Muse CLI tests passed 98. Six native/CUDA translation units
passed CPU `-fsyntax-only`. Subsequent prototype builds exercised bounded compiled clone and continuation
checks and full AA replays. Actual OOM rollback, exhaustive graph relocation,
wrapped-ring histories and full-model numerical acceptance remain incomplete.
The latest revision adds optional observation instrumentation; its presence
does not qualify the unresolved cold/cached differences.

See [building and testing native checkpoints](native-checkpoint-build.md) for
build commands, recorded observations and remaining qualification.
