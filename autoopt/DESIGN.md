# How AutoOpt chooses an experiment

A task defines a reference implementation, an input distribution, editable code or settings, a resource budget, an objective and independent checks. A proposal identifies its parent and the observation that would justify spending more of the budget. The execution record ties that prediction to the patch, build, inputs and measurement boundary.

![Architecture](../docs/figures/f1.svg)

## Ingest a task

Use `python3 autoopt/intake.py` from the repository root to inspect the built-in contracts. The short public names resolve to stable IDs used by archived records. Each task has a distinct stopping rule.

| Task | Permitted intervention | Acceptance |
| --- | --- | --- |
| `cuda-cnn` | CUDA mapping, staging and overlap | Match checkpoint identity, predictions and accuracy under the full request timer |
| `cyclesim-cnn` | Code and legal simulator settings | Preserve the pipeline and resource budget, check logits and minimize simulated cycles |
| `openroad-flow` | Reproduce the specified design | Record stage artifacts, timing, layout and independent signoff status |
| `openroad-drt` | Search, data layout and host integration | Match reference paths on replay, then check native adoption and geometry for broader claims |

A custom task declares editable regions, frozen inputs, finite knobs, commands, metric direction and an oracle. The executing process resolves paths under a trusted workspace. The example includes its own C++ reference and a separate checker. [External project guide](../examples/flash_tile_demo/README.md)

## Select a layer

Start with a reference profile on the target. Estimate the fraction of elapsed time that the edit can affect. If a serial component occupies fraction *f* and speeds up by *s*, the largest saving under fixed surrounding work is *f*(1 − 1/*s*). Charge preparation, transfer and fallback to the boundary that actually pays for them. A sum of overlapping CUDA events can exceed elapsed request time.

The planner retrieves earlier successes and failures at comparable inputs, parents and resource settings. It names a counter and a direction before the coder emits a change. For example, a reduction in dynamic division instructions can support a coordinate rewrite. A drop in cycles alongside an increase in scoreboard waits contradicts a prediction about shorter stalls. The implementation may still qualify on time.

A single-layer policy restricts the edit space. Reactive search uses measured outcomes. Full search can inspect component evidence and test a second layer. In the simulator a common parent allows a four-way comparison of the reference, program edit, hardware edit and their combination. With costs C₀, Cₚ, Cₕ and Cₚₕ, the interaction saving is Cₚ + Cₕ − C₀ − Cₚₕ. The controller charges a synthesized combination to the decision budget. Separate post-selection diagnostics carry their own provenance.

## Schedule and verify

![Search and transfer protocol](../docs/figures/f2.svg)

1. **L0 checks the contract.** Reject changes outside the allowed regions, unsupported settings, invalid builds and incorrect outputs. Preserve the rejection reason.
2. **L1 screens candidates.** Run a smaller workload, record component costs and compare the observed counters to the prediction. Label the scope of every proxy.
3. **L2 confirms candidates.** Spend a limited number of measurements on the strongest hypotheses and any registered audit. Compare with a matched reference. The CUDA protocol requires both neighboring ratios to reach 1.02 for promotion.
4. **L3 opens the holdout.** Seal the choice first. Preserve regressions, retained references and missing observations. Additional searches use fresh study IDs.

The simulator charges host time to the search budget and reports simulated cycles. Deterministic reuse requires a matching execution identity. The GPU scheduler releases its lease during proposal generation. A timing block binds one visible device and checks admission again under the lock. The scheduler discards interrupted blocks. The native routing worker additionally records which proposed paths survive checks against mutable state.

## Transfer a hypothesis

Direct replay times the sealed source choice on the target. Cold search spends the target budget from scratch. Conditioned search receives source screening evidence, tests it again on the target and seals independently. The source holdout stays outside planning. All three arms share the target device for a comparison. When contention requires an equivalent replacement, the ledger preserves the previous device and remeasures the cold choice where necessary.

Each CUDA process reports the median of five synchronized holdout requests. The primary ABBA score averages the two adjacent reference-to-candidate ratios. BAAB repeats the comparison in reverse order. Compare policies on matched tasks within each target. Directions that reuse a cold search share observations.

[Implementation decisions](DECISIONS.md) · [Runtime and reproduction](../README.md) · [Routing protocols](v2/EDA_CPU.md)
