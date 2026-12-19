# Native ExecuTorch changes

The Muse branch pins [ExecuTorch `35c9932e0db2`](https://github.com/raphaelamorim/executorch/commit/35c9932e0db25f0fa4bc2266f5cb7d06fbf24ffa)
in `third-party/executorch`. Normal builds initialize and use that submodule
commit directly.

[`executorch-native-radix-cache.patch`](executorch-native-radix-cache.patch)
is a zero-context diff of its complete native cache, launcher, finish-reason, regression-test and
resume-observation changes for review from this repository. It is generated
against upstream commit `a1430ab3ca05a27b02f90735cb89bc97acd82e18`. The patch is already represented by the
pinned submodule; it is not an additional build step.

Regenerate the review patch from the repository root:

```sh
git -C third-party/executorch diff --binary --unified=0 \
  a1430ab3ca05a27b02f90735cb89bc97acd82e18 \
  35c9932e0db25f0fa4bc2266f5cb7d06fbf24ffa > patches/executorch-native-radix-cache.patch
```

Patch SHA-256: `7ed3f6f0b69ab17f460380e8f6c0c63c53209d563486a21a8770655a28e0a26f`.

See the [native checkpoint contract](../docs/native-checkpoints.md),
[build and validation guide](../docs/native-checkpoint-build.md), and
[optional CUDA observation fixture](../docs/native-resume-observation.md).
Cold/cached numerical acceptance and repeatable performance remain unresolved.
