# Earlier experiments

These studies predate the A100 three-seed comparison in the [main README](../README.md). They used one search seed or mixed search conditions and are kept for completeness. The paper reports the later, matched experiments.

## Earlier single-seed CUDA and three-seed routing evaluation

AutoOpt-Evolve V11 tests whether a transfer policy carries over to a larger request. V12 adds cooperative kernel proposals to the CUDA search. All model searches used the same Codex Luna route and a budget of 12 decisions over three generations. The earlier fixed-axis and profile-gated searches, Naive AI, Kernel-Only, OpenTuner and library controls were replayed from their exact selected sources. Each row measures a separately chosen implementation. This earlier CUDA comparison uses one search seed (101).

V11 tests direct registration of stable caller buffers and charges a slot for that edit. V12 is a separate model-assisted search. Its five automatic slots use a kernel and host factorial and two additional block sizes from the same code generator available to OpenTuner. It uses no tuner scores. The other seven slots allow direct CUDA C++ edits. Both versions were frozen before the first replay. All slots count, including rejected code and automatic proposals.

The reference and candidate run in ABBA order on a single device. Each arm reports the median of seven synchronized steady-state requests. The score averages the two adjacent reference-to-candidate ratios. Each request transfers all inputs and outputs. The first call, including any registration, is separate. The additional shapes use a different input seed. Reverse order (BAAB) and changed-input checks are available in the archive.

| Method | GEMM + SiLU | CSR SpMV | SDPA | Geometric mean | BAAB GM | New shapes (ABBA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive AI | 1.200× | 1.048× * | 1.140× * | 1.128× | 1.061× | 1.088× |
| Kernel-Only | 0.990× * | 1.158× | 1.346× | 1.155× | 1.042× | 1.239× |
| Fixed axes | 0.996× * | 1.189× | 0.931× * | 1.033× | 1.116× | 1.054× |
| Prior gated | 0.894× | 1.202× | 6.589× | 1.920× | 1.762× | 1.803× |
| V11 transfer | 1.092× | 1.043× | 11.585× | 2.363× | 2.247× | 2.475× |
| V12 cooperative | 1.242× | 1.333× | 11.514× | 2.672× | 2.797× | 2.541× |
| OpenTuner 0.8.8 | 1.212× | 1.096× | 6.314× | 2.032× | 2.172× | 2.240× |
| Library | 1.742× | 0.985× | 11.902× | 2.734× | 2.628× | 2.847× |

A star marks the original reference program retained by validation. Its measured ratio can differ from one due to timing noise. GEMM uses cuBLAS with an activation epilogue, SpMV uses cuSPARSE and SDPA uses two batched cuBLAS products with explicit softmax. These controls use the original transfer path. With identical registered transfers on the new shapes, the geometric mean of OpenTuner latency divided by V11 latency is 1.146×. The same comparison with the library is 0.803×.

In a post hoc extension, we repeated the shared-host experiment with the V12 kernel. Relative to that kernel, the ratios of OpenTuner and library latency to V12 latency were 1.188× and 0.791× (geometric means). The earlier SDPA experiment covers head dimension 64. The third suite above also tests dimension 96 for the listed methods.

Routing uses a common packed capacity domain of 16, 32 and 64. V11 merges equivalent execution settings on the development data. V12 changes only the CUDA search and shares these routing measurements. Each entry gives speedup over CPU Dijkstra in the canonical tile order. Every arm checks status, length and the exact arc sequence for 59 queries over 12 files. Ten files reuse unweighted adjacency seen in development. The edge-weighted graphs differ. Permuting the same files tests sensitivity to order.

| Method | 101 | 202 | 303 | Median | Geometric mean | Permuted GM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive AI | 4.215× | 6.511× | 5.294× | 5.294× | 5.257× | 6.296× |
| Kernel-Only | 3.875× | 3.764× | 3.776× | 3.776× | 3.805× | 3.813× |
| Fixed axes | 8.093× | 5.522× | 4.856× | 5.522× | 6.009× | 5.638× |
| Prior gated | 7.755× | 7.896× | 6.770× | 7.755× | 7.456× | 5.317× |
| V11 transfer | 6.529× | 6.561× | 7.136× | 6.561× | 6.736× | 6.920× |

The operational criterion requires a CUDA geometric mean at least 10% above Naive AI and at least equal to Kernel-Only and OpenTuner. Both routing summaries must exceed Naive AI and Kernel-Only by at least 10%. These are effect sizes. Three routing seeds do not establish statistical significance.

Both V11 and V12 met the earlier joint criterion. On the original shapes V12 achieved 1.315× the geometric mean speedup of OpenTuner. On the additional shapes SDPA accounted for the advantage over OpenTuner. GEMM and SpMV were both slower. With the same registered transfers, the library remained faster overall.

On routing, V11 reduced the geometric mean GPU wall time relative to Naive AI by a factor of 1.241. Seed 202 was effectively tied (34.015 vs 33.978 ms). The prior gated controller led on the canonical order, while V11 led after permutation. V11 and V12 share these routing results.

The [summary](../autoopt/runs/paper-v10-self-evolving/v10_summary.json) and [source and timing archive](../autoopt/runs/paper-v10-self-evolving/v10_sessions.json.xz) store these runs under `matched_a100`. The verifier recomputes both orders, the held-out comparisons and the timing diagnostics from the archived observations. Submillisecond fields ending in `_ms` may use engineering notation and always denote milliseconds.

![Matched A100 results with order and shape sensitivity](figures/f10.svg)

## Earlier experiments under mixed search conditions

On an NVIDIA A100 (Ampere `sm_80`), each model search received 12 decisions over three generations on seed 101. The frozen driver measured synchronized L3 request latency against the original program. A separate paired CUPTI replay measured GPU kernel activity for each sealed model choice. The table reports request speedup in ABBA order.

| L3 workload | Naive AI | Kernel-Only | AutoOpt-Evolve | OpenTuner | Vendor library |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM + bias + SiLU | 1.000× (baseline) | 1.484× | 1.075× | 1.274× | 1.627× (cuBLAS) |
| CSR SpMV | 0.993× | 1.001× | 1.000× (baseline) | 1.108× | 0.998× (cuSPARSE) |
| SDPA | 4.531× | 9.847× | 6.440× | 6.492× | 11.686× (cuBLAS + softmax) |

OpenTuner 0.8.8 searched a finite configuration space on the same workloads with the same 12-decision budget. The vendor controls ran inside the same evaluator. The SDPA control uses two cuBLAS batched GEMMs and a stable softmax. These controls report CUDA event times. A baseline label denotes a sealed reference program after the L2 gate. The six-workload OpenTuner-style series above uses a separate typed evaluator.

For detailed routing, each method was checked against CPU Dijkstra on all 12 held-out tiles. Each cell gives speedup over CPU / serial GPU. The model and legal packed batch sizes changed after seed 101, so the seeds represent two search conditions.

| Seed | Model | Packed batch sizes | Naive AI | Kernel-Only | AutoOpt-Evolve |
| ---: | --- | --- | ---: | ---: | ---: |
| 101 | GLM Flash | 4, 8, 16, 32, 64 | 6.566× / 2.714× | 3.473× / 1.455× | 2.370× / 1.001× |
| 202 | Codex Luna | 16, 32, 64 | 7.638× / 3.220× | 3.497× / 1.370× | 3.357× / 1.359× |
| 303 | Codex Luna | 16, 32, 64 | 3.716× / 1.569× | 2.556× / 0.992× | 5.652× / 2.301× |

On seed 101, the L1 log records maze API error `-1` for a packed candidate with capacity four on a five-query tile. The L1 champion reserved eight slots per tile, while the first L2 tile required nine. The L2 gate selected the serial configuration. The packed API returns `-1` when a tile exceeds that capacity, before workspace allocation. Later runs used packed capacities of 16, 32 or 64 for datasets with up to ten queries per tile. On the earlier `sm_86` routing run, AutoOpt-Evolve reached 12.685× over CPU and 2.361× over serial GPU. [Aggregated measurements](../autoopt/runs/paper-v10-self-evolving/v10_summary.json) · [Compressed session records](../autoopt/runs/paper-v10-self-evolving/v10_sessions.json.xz)
