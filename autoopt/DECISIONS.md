# Experimental decisions

## Keep the measurement boundary explicit

The objective belongs to the caller. Sorting sparse rows can reduce kernel time while increasing preparation and output restoration. A routing queue can reduce query latency while rebuilding more state on startup. Each record therefore names its input, timer, unit and acceptance scope. Use full-request or full-process measurements to promote changes intended for those boundaries. [Boundary comparisons](../docs/figures/f8.svg)

## Preserve controls and failures

A decision slot counts even when a proposal times out, repeats an edit or fails a guard. Record the proposal and execution separately so deterministic reuse does not count as independent evidence. Keep the reference if no tested candidate qualifies. A session with no evaluable change has an unavailable improvement estimate. The matrix reports the observed denominator. [Policy results](../docs/figures/f3.svg)

A change in a predicted counter supports a mechanism only at the measured parent and input. Keep failed predictions available to later sessions. Reopen a rejected direction when the parent, shape, platform or hypothesis changes. The common-parent interaction control tests whether two changes save the same work. [Composition controls](../docs/figures/f7.svg)

## Match resources and provenance

CycleSim comparisons at fixed resources use 16 simulated multiprocessors and 64 KiB of on-chip SRAM per multiprocessor. Repartitioning changes shared capacity and cache capacity together. Keep experiments that add resources in a separate group.

For CUDA, distinguish discovery, compilation, device execution and measured improvement. Preserve toolkit flags and the device identity for every block. The public interface labels recorded targets by architecture tier. Historical keys remain in machine-readable records to preserve joins and digests. Slice timings apply to the visible allocation. Reversing process order and inspecting individual samples expose sensitivity to long requests. [Transfer results](../docs/figures/f5.svg)

## Scope routing and layout claims

A snapshot fixes the graph and request order. A live worker can reject a path when costs or geometry change. Count adoption and fallback, check writeback and compare the full marker multiset for equivalent implementations. Whole-stage and whole-design claims require their own elapsed times and quality reports. A skipped signoff test remains unmeasured. [Layout checks](openroad/README.md)

## Reproduce a decision

Start with the study protocol and decision ledger. Match the parent, edit, input and selection seal to the measured records. For older compressed studies, use the indexed reader or unpack into a disposable copy. The registered evaluator normalization reverses documented export changes before hashing. Keep new runs outside the released evidence. The offline verifier reconstructs GPU selections, compares matched targets and checks both process orders. [Verification commands](../README.md#offline-verification)
