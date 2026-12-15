# AutoOpt

[![Artifact verification](https://github.com/leoz32/autoopt/actions/workflows/ci.yml/badge.svg)](https://github.com/leoz32/autoopt/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-32658a)
![NVIDIA Volta through Blackwell](https://img.shields.io/badge/NVIDIA-sm__70–sm__120-477619)
[![License](https://img.shields.io/badge/license-MIT-48566a)](LICENSE)

AutoOpt searches for changes to GPU programs, simulated microarchitecture and host software. It uses profiles and previous experiments to choose **where to intervene** and **which measurement can justify adopting the change**.

A faster sparse kernel can lose its advantage when the caller sorts rows and restores output order. A routing algorithm can win on query time and lose on process time. AutoOpt records both measurements, preserves failed predictions and evaluates the selected implementation on a reserved input.

[Quickstart](#quickstart) · [GPU targets](#gpu-targets) · [Studio gallery](#web-studio) · [Paired CUDA measurements](#paired-cuda-measurements) · [Three-seed CUDA results](#a100-three-seed-cuda-comparison) · [Results](#recorded-experiments) · [Offline verification](#offline-verification)

## Explore Web Studio in 39 seconds

[![Preview of a transfer comparison in AutoOpt Studio](docs/demo/preview.webp)](https://cdn.jsdelivr.net/gh/leoz32/autoopt@8fc4036d343b4bfd3f8d6a5eac601509acf56e38/docs/demo/walkthrough.mp4)

**[Play the captioned MP4](https://cdn.jsdelivr.net/gh/leoz32/autoopt@8fc4036d343b4bfd3f8d6a5eac601509acf56e38/docs/demo/walkthrough.mp4)** · [Download the recording](https://raw.githubusercontent.com/leoz32/autoopt/main/docs/demo/walkthrough.mp4) · [Start Web Studio](#quickstart)

This continuous screen recording uses archived experiments. You can follow along without a GPU or a model account.

| Time | What to do |
| --- | --- |
| 0:00 | Open **GPU Targets & Matrix**. Filter by **Ampere GDDR6X** and **Softmax cross-entropy**. |
| 0:12 | Click **Compare** on the first transfer. Cold search leads in both timing orders. Scroll down to compare stream counts and pinned staging. |
| 0:24 | Open **Search Trajectories**, select **Tiled GEMM** and follow the curve to the trials table. |
| 0:33 | Click **Inspect trial** to read the proposal and check the measured counters. |

## Universal NVIDIA GPU Target Selector & Auto-Detection

Discover local or remote devices from Volta through Blackwell (`sm_70–sm_120`). Select a target in the browser, inspect its compiler plan and run a measured workload. On a CPU-only machine, explore the archived experiments and run the standalone routing replay.

![Three layers connect task contracts and the Studio to the search controller, NVIDIA devices, CycleSim and OpenROAD.](docs/figures/f1.svg)

The planner predicts a measurable effect. The coder edits a named parent. An independent evaluator checks the contract, screens candidates and reserves the expensive target run for a sealed choice. A shared ledger connects every proposal to its inputs, source changes, counter observations and device allocation. [System design](autoopt/DESIGN.md) · [Experimental decisions](autoopt/DECISIONS.md)

![Search from correctness checks through screening and paired validation to holdout evaluation. Transfer compares a direct replay with cold and source-conditioned search.](docs/figures/f2.svg)

## Quickstart

Use Git and Python 3.11 or newer. Browsing recorded studies needs only the Python standard library. These examples run without a model account on a fresh checkout.

```sh
git clone https://github.com/leoz32/autoopt.git
cd autoopt
python3 -m autoopt.cli gpu-probe
python3 -m autoopt.cli serve --port 8765
```

Open [Web Studio](http://127.0.0.1:8765). The server binds to loopback. Start with **GPU Targets & Matrix** to inspect the local compiler plan or open a recorded comparison. Use a second terminal for the examples below.

### Run a local GPU benchmark

On a Linux NVIDIA workstation, put `nvidia-smi` and `nvcc` on the path and install a host compiler compatible with the toolkit. This sparse matrix experiment screens six implementations, charges preparation to the request and measures the selected variants. It uses a deterministic candidate menu. Omit `--gpu` to let the scheduler select an eligible device.

```sh
python3 -m autoopt.v2.exp10_spmv --measure local --gpu 0 --output ../csr-run
```

Inspect the device report first if the worker reports missing telemetry, an occupied device or an unavailable compiler. Keep outputs in a fresh directory. A missing NVIDIA driver produces an unavailable probe result and an empty device list.

### Replay a routing workload on the CPU

Install a C++17 compiler. The bundled capture contains 28 routing snapshots and 119 ordered requests. Start a fresh study to compare path, cost and status against an independent reference. The search budget excludes some mandatory setup and verification time.

```sh
python3 autoopt/intake.py openroad-drt
python3 -m autoopt.cli step --task openroad-drt --study demo-routing --budget-s 30
python3 -m autoopt.cli board --study demo-routing
```

Other built-in contracts are `cuda-cnn`, `cyclesim-cnn` and `openroad-flow`. Their archived evidence is included. Fresh executions need the matching model, simulator or physical-design inputs. The CLI also accepts the original IDs stored in historical ledgers.

### Bring a project

Declare the reference, editable regions, allowed settings, input levels and oracle commands in a task manifest. The example includes a paged attention implementation and an independent numerical check. Its isolated executor uses Seatbelt on macOS or Bubblewrap with unprivileged user namespaces on Linux.

```sh
python3 -m autoopt.v2.generic_check
python3 -m autoopt.cli optimize --task custom:examples/flash_tile_demo/task.json \
  --study reviewer-attention --budget-s 60 --max-steps 1
```

The default offline proposer works on a fresh checkout. Selecting a model provider uses the configured account. The Studio can assign different planner and coder roles. [Workspace registration and manifest format](examples/flash_tile_demo/README.md) · [Fixed Hopper CUDA example](examples/flash_tile_demo/task.cuda.json)

## GPU targets

The worker joins the device inventory and process telemetry by UUID. Compute capability selects the code target. Product names below illustrate each family. Discovery and compiler selection have offline fixtures across these families. Physical timing evidence covers the reference tiers listed under [Recorded experiments](#recorded-experiments).

| Architecture | Compute targets | Example devices |
| --- | --- | --- |
| Volta | `sm_70` | V100 |
| Turing | `sm_75` | T4, RTX 2080 Ti |
| Ampere | `sm_80`, `sm_86` | A100, A40, A10, RTX 3080 and 3090 |
| Ada Lovelace | `sm_89` | L4, L40S, RTX 4080 and 4090 |
| Hopper | `sm_90`, optional `sm_90a` | H100, H200 |
| Blackwell | `sm_100`, `sm_120` | B100, B200, RTX 5090 |

The probe reports visible memory, device scope, driver properties when available, occupancy by other processes and the compiler decision. With native toolkit support, the worker emits SASS and portable PTX. For a newer device it selects the highest compatible generic PTX target the toolkit exposes. The installed driver must support that PTX and the workload must compile for the selected virtual architecture. Architecture-specific Hopper instructions require an explicit compatible target. If the toolkit has dropped an older target and lacks a compatible PTX dialect, select a suitable `nvcc` in the registry.

[NVIDIA device capabilities](https://developer.nvidia.com/cuda/gpus) · [Legacy capabilities](https://developer.nvidia.com/cuda/legacy-gpus) · [CUDA compiler reference](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html) · [Blackwell compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

### Local and SSH configuration

`local` works without a configuration file. To register additional devices, place a JSON file at `~/.config/autoopt/targets.json` or set `AUTOOPT_TARGETS_FILE`. Use a host alias from your SSH configuration. The target needs Python, a writable worker directory and the GPU tools. Keep connection settings outside the repository.

```json
{
  "targets": {
    "local": {"mode": "local", "max_leased_gpus": 1},
    "compute": {
      "mode": "ssh",
      "host": "gpu-worker",
      "nvcc": "nvcc",
      "work_dir": "~/.cache/autoopt/worker",
      "max_idle_mib": 300,
      "max_leased_gpus": 2
    }
  }
}
```

```sh
python3 -m autoopt.cli gpu-probe --list
python3 -m autoopt.cli gpu-probe --target compute
python3 -m autoopt.v2.exp10_spmv --measure compute --output ../remote-csr
```

On a mixed host, use the optional `gpu` ordinal to pin separate aliases. The Studio reads registered targets. A probe reports availability at one instant. Admission checks the device again under an exclusive lock before timing. It requires zero compute contexts, zero utilization and memory below the configured limit. An existing idle display context may stay. A foreign compute context or new foreign graphics context interrupts the AutoOpt child and invalidates the block. The scheduler releases devices during model deliberation. Cooperating workers share locks within the same account and lease directory.

### Optional model-driven search

Configure providers under **Model Providers** before starting a live campaign. These commands dispatch model requests and use GPU time. Use one output directory per campaign. Repeat `--platform` for a transfer study and run the deterministic sparse controls for the same targets in that directory before verifying the full study.

```sh
python3 -m autoopt.v2.exp10_spmv --measure local compute --output ../campaign
python3 -m autoopt.v2.exp10_cuda --platform local --platform compute --wave 2 --output ../campaign
python3 -m autoopt.v2.exp10_cuda --platform local --platform compute --wave 3 --output ../campaign
python3 -m autoopt.v2.verify_gpu --output ../campaign
```

Wave 2 runs the primary search and directed transfers. Wave 3 fills the remaining model and policy comparisons. Use the recorded Studio views for offline inspection.

## Web Studio

### Select a target and inspect admission

The selector reports live device state and the compilation plan. Recorded reference tiers remain available without a connected device.

![English target selector, supported architectures, leases and recorded tiers](docs/demo/studio-platforms.png)

### Inspect a transfer

Open a direction and workload to compare direct replay, cold search and conditioned transfer. Inspect both process orders, the source choice and the kernel or host changes on the target.

![Directed comparison with paired scores and source differences](docs/demo/studio-transfer.png)

### Follow a search

Compare policies on the same workload. Select a decision to inspect its parent, proposed edit, measured counters and validation outcome.

![Policy trajectories and recorded decisions](docs/demo/studio-evolution.png)

### Exercise a contract

Inspect the editable surface, frozen inputs and resource ceilings. Run the seven violation fixtures and the legal control from the browser.

![Contract editor with seven blocked violations and a passing legal control](docs/demo/studio-guardrails.png)

## Recorded experiments

The archive separates physical request latency, deterministic simulated cycles and CPU process time. A ratio above one favors the selected implementation. The six CUDA workloads cover paged attention, GEMM with SiLU, residual RMS normalization, cross-entropy, sparse matrix multiplication and halo convolution.

| Reference architecture tier | Measurement | Luna Full | Sol Full |
| --- | --- | ---: | ---: |
| Ampere GDDR6X · `sm_86` · PCIe | Six CUDA workloads | 1.593× | 1.690× |
| Ampere HBM2 · `sm_80` · 40 MB L2 | Six CUDA workloads | 1.338× | 1.491× |
| Hopper HBM3 · `sm_90` · virtualized slice | Six CUDA workloads | 5.020× | 6.183× |
| CycleSim · 16 simulated multiprocessors · 64 KiB SRAM each | Cycles per workload | [Policy matrix](docs/figures/f3.svg) | [Trajectories](docs/figures/f4.svg) |
| OpenROAD detailed routing · CPU host | Replay and native process time | [Worker results](docs/figures/f8.svg) | [Protocol](autoopt/v2/EDA_CPU.md) |

The [policy matrix](tools/policy_matrix.csv) covers 276 six-decision sessions. Eligible scores cover 212 of 216 CUDA sessions, 38 of 48 simulator sessions and all 12 CPU routing sessions. The additional GLM and Qwen cohort contributes 81 eligible scores from 90 searches. NE is excluded. A measured search that retains its reference counts as parity.

Run `python3 -B tools/verify_matrix.py` to reproduce the geometric means below. Each row matches all three policies on the same CUDA workload, target and model. React and Full can edit both host and kernel code. One keeps host settings fixed.

| Model | Matched triples | ABBA React / One / Full | BAAB React / One / Full |
| --- | ---: | --- | --- |
| Luna | 18 | 2.129 / 1.513 / 2.204 | 2.421 / 1.444 / 2.358 |
| Sol | 18 | 2.569 / 1.588 / 2.498 | 2.530 / 1.349 / 2.332 |
| GLM | 16 | 1.945 / 1.261 / 2.022 | 2.159 / 1.252 / 1.974 |
| Qwen | 17 | 2.413 / 1.393 / 2.223 | 2.409 / 1.236 / 2.605 |

Across 69 triples, Full relative to One reaches 1.554× in ABBA and 1.751× in BAAB. Relative to React the ratios are 0.990× and 0.971×. Restricting the comparison to the 22 complete triples in the additional cohort gives 1.032× and 0.924× against React. These separate timing blocks do not establish a consistent advantage for Full over React.

The Hopper allocation exposed 8,806 MiB. Its sparse result is sensitive to long requests. Luna Full scored 28.215× using the registered process medians and 3.433× when pooling arithmetic means across both orders. Memory labels describe the reference tier. Timers cannot isolate achieved memory bandwidth or cache behavior.

![Held-out results by workload, architecture tier, model and policy](docs/figures/f3.svg)

### Does source experience transfer?

Across six ordered directions and six workloads, conditioned search beat cold search in 17 of 36 primary comparisons. Twelve wins persisted when the order reversed. Three of six directional rankings changed leaders. Each comparison matches the target device across arms. Some directions reuse a cold selection. When a device became unavailable, the archive retained the checkpoint and recorded any replacement and new timings.

In one cross-entropy transfer from `sm_80` to `sm_86`, all arms used the same vectorized reduction. Direct replay kept four streams and reached 2.047×. Conditioned search chose one stream and reached 2.458×. Cold search also selected pinned staging memory and reached 3.017×. The host policy changed which implementation won.

![Staging fractions and both timing orders for every transfer direction](docs/figures/f5.svg)

### When does a controller component help?

On four matched CycleSim workloads, Luna Full achieved 1.533×. Pooling history reduced the mean to 1.457×. Removing the cost divisor raised it to 1.955×. Each configuration uses one seed. These results expose a tradeoff in how the controller allocates a small search budget. [Search trajectories](docs/figures/f4.svg) · [Role pairings and common-parent controls](docs/figures/f7.svg)

![CycleSim component ablations and matched model controls](docs/figures/f6.svg)

### Multi-generation self-evolution & external anchors

Across 36 three-seed CycleSim evolution trajectories (`B = 6 → 12 → 18`) removing the negative-evidence static cost divisor in favor of boundary-aligned promotion, `AutoOpt-Evolve` triggers 6 zero-LLM-call online `2×2` cross-layer joins (including a `+453`-cycle super-additive LayerNorm join) and distills 32 positive and 38 refuted mechanism cards:

| Method | Environment | B6 | B12 | B18 (range) | Online `2×2` |
| --- | --- | ---: | ---: | ---: | ---: |
| `Program-Only` (single-layer) | CycleSim (3×3 seeds) | 1.341× | 1.377× | 1.510× (`1.319..1.679`) | 0 |
| `Naive AI Coding` | CycleSim (3×3 seeds) | 1.303× | 1.577× | 1.605× (`1.482..1.744`) | 0 |
| **`AutoOpt-Evolve` (cold)** | CycleSim (3×3 seeds) | 1.488× | **2.187×** | **2.544×** (`2.228..2.595`) | **6** |
| **`AutoOpt-KB` (leave-1-out)** | CycleSim (3×3 seeds) | **1.698×** | 2.078× | 2.248× (`2.078..2.412`) | 5 |
| `Naive AI` (GLM-4wk incl. `c2_cnn`) | CycleSim (4×3 seeds) | 1.491× | 1.508× | 1.507× (`1.499..1.515`) | 0 |
| `AutoOpt-KB` (GLM-4wk, un-decayed) | CycleSim (4×3 seeds) | **2.127×** | 2.232× | 2.174× (`1.766..2.421`) | 9 |
| **`AutoOpt-KBD` (GLM-4wk, Gen-2/3 decay)** | CycleSim (4×3 seeds) | **2.043×** | **2.234×** | **2.407×** (`2.397..2.420`) | **8** |
| `OpenTuner-style` (AUC-Bandit) | Ampere `sm_86` (6 CUDA, 3 seeds) | 1.513× | 1.681× | 1.692× (`1.668..1.748`) | 0 |
| `OpenTuner-style` (AUC-Bandit) | Ampere `sm_80` (6 CUDA, 3 seeds) | 1.760× | 1.596× | 1.673× (`1.609..1.679`) | 0 |

### Paired CUDA measurements

**How much do model edits add?** A direct A100 comparison gives the model four of twelve decisions. Two attention edits beat their immediate parents by 1.12–1.17×. The template and model-assisted searches picked identical source in six of nine comparisons. The raw template-to-model time ratios were 1.0350× and 1.0444× in the two timing orders. Giving identical source a ratio of one reduced these to 1.0238× and 1.0227×.

**Does the advantage transfer?** We measured the selected programs from two three-seed cohorts on common fresh inputs. Neutral prompts specify the edit boundary. Guided prompts also suggest an algorithm, such as grouping attention updates. With identical compilation keys tied, Guided reached 1.035× relative to Template on new values and 1.018× on new sizes. Neutral reached 1.005× and 1.002×. No comparison cleared the 3% rule in both cohorts on both panels. The independently selected full-menu reference uses a different budget.

![A100 six-seed changes by reference and H20 latency versus equal-work time](docs/figures/f12.svg)

**Which time matters?** On one shared H20 partition, the median-based GEMM ratio was 57.08×. Summing the same number of requests on each side gave 3.23×. [Paired timing](autoopt/v2/deployment_timing.py) checks both orders and retains every long request. Its configurable 9 ms threshold flags timing risk. It does not estimate a hardware time slice.

Run `python3 -B -m autoopt.v2.paired_evidence` on a CPU to reconstruct the [measurements](autoopt/runs/paired-requests/README.md). The six-seed comparison reuses 48 distinct timed pairs for 216 comparisons. The 35,712 requests describe timing variability within those pairs.

### A100 three-seed CUDA comparison

On the original inputs, V13 reduced warm request time by **3.184×** relative to the original GPU programs, averaged geometrically across GEMM with bias and SiLU, CSR SpMV and scaled dot-product attention (SDPA). OpenTuner reached **2.111×** on the same comparison. GEMM improved by **2.205×, 2.325× and 1.988×** for search seeds 101, 202 and 303. These are A100 measurements. The wider `sm_70–sm_120` range describes device discovery and code targeting.

| Search or reference | GEMM + SiLU | CSR SpMV | SDPA | Overall | Reverse order | Second suite | Third suite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kernel-Only | 1.221× | 1.013× | 1.252× | 1.157× | 1.152× | 1.174× | — |
| Naive AI | 1.186× | 0.991× | 2.519× | 1.436× | 1.460× | 1.447× | — |
| OpenTuner | 1.249× | 1.109× | 6.787× | 2.111× | 2.063× | 2.014× | 2.120× |
| V12 cooperative | 1.682× | 1.150× | 9.318× | 2.622× | 2.680× | 2.750× | — |
| **V13** | **2.168×** | **1.280×** | **11.625×** | **3.184×** | **3.198×** | **2.894×** | **3.184×** |
| Library reference | 1.792× | — | 12.070× | — | — | — | — |

**Measurement.** Each search has three generations of four decisions. Model-assisted runs used Codex Luna. Some seed-101 controls reuse earlier sealed sources. Each suite fixes one input seed for every selected program. ABBA compares the original GPU program (A) with the selection (B) on one card, then BAAB checks the reverse order. Within each order we average two A/B ratios of seven-request arm medians. The overall columns use geometric means across searches and workloads. Each request includes all input and output transfers. Initial buffer registration and other first-call costs are outside the timed steady state. The separate CUPTI kernel activity ratios for V13 are 3.920×, 2.302× and 20.598× respectively.

**Which changes survived?** V13 spends eight slots on generated changes to thread geometry, buffer registration and scheduling. Four slots allow model edits to CUDA C++. All nine selections registered host buffers. Only CSR seed 202 used multiple chunks. No GEMM winner overlapped multiple chunks. The nine selections contain seven distinct source texts. Six were first selected from automatic proposals, three from model edits. The automatic GEMM choice for seed 303 inherited a model-edited kernel. Source attribution alone cannot estimate the benefit of model calls.

**Direct checks.** In a separate comparison, V13 beat the original GEMM program by 2.128× across both orders (18/18). On the second suite, V13 beat OpenTuner directly by 1.508× on GEMM (18/18) and 1.113× on CSR (13/18). Excluding seed 303, where OpenTuner retained the original CSR code at validation, the latter margin was 1.074× (7/12). Each count includes both orders of three blocks for each search. The second suite also exposes a regression against V12 on CSR (1.196× vs 1.315× relative to the original GPU program). The third suite compared V13, OpenTuner and library references only.

![Original A100 request speedups, all direct timing orders and a matched-slot template comparison](docs/figures/f11.svg)

**Matched-slot follow-up.** The V14 control keeps eight automatic decisions. In the four remaining slots, it recombines previously emitted kernels and host code using only the current search's L1 times. It uses the same two-pair L2 gate and makes zero model calls. We froze all nine choices before timing them directly against the V13 choices. The input suites were already known. The comparison matches search slots, with different inference and time costs.

**The four model slots showed no consistent advantage.** On the original suite, the template-only time divided by V13 time was 0.982× in ABBA order and 1.006× in BAAB order. V13 won 26 of 54 timing orders. The seven searches with different selected sources gave 0.989× across both orders. The two with identical sources gave 1.010×. On the second and third suites the primary ratios were 0.994× and 0.984×. The comparison with OpenTuner measures the full search policy. Three seeds per workload cannot establish equivalence.

**Library validation.** The cuBLAS controls include the SiLU epilogue or a separate softmax between two batched products. The original cuSPARSE wrapper failed all three changed-pattern checks, leaving 114 of 117 valid replay cells. Fixed structure with changed values passed. Rebuilding just the CSR descriptor on each call passed the full changed-pattern check on all three suites. Charging that work to the request gave ABBA / BAAB speedups of 1.039× / 1.026×, 0.975× / 0.994× and 1.267× / 0.977×. These post hoc results remain separate. A dash denotes an unmeasured comparison or an excluded invalid result. Library controls use their own host paths and give reference points for those implementations.

[Three-seed summary](autoopt/runs/paper-v13-multiseed/v13_summary.json) · [Selections and raw arms](autoopt/runs/paper-v13-multiseed/v13_sessions.json.xz) · [Follow-up summary](autoopt/runs/paper-v14-ablation/v14_summary.json) · [Template and CSR observations](autoopt/runs/paper-v14-ablation/v14_sessions.json.xz)

### Earlier single-seed CUDA and three-seed routing evaluation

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

The [summary](autoopt/runs/paper-v10-self-evolving/v10_summary.json) and [source and timing archive](autoopt/runs/paper-v10-self-evolving/v10_sessions.json.xz) store these runs under `matched_a100`. The verifier recomputes both orders, the held-out comparisons and the timing diagnostics from the archived observations. Submillisecond fields ending in `_ms` may use engineering notation and always denote milliseconds.

![Matched A100 results with order and shape sensitivity](docs/figures/f10.svg)

### Earlier experiments under mixed search conditions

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

On seed 101, the L1 log records maze API error `-1` for a packed candidate with capacity four on a five-query tile. The L1 champion reserved eight slots per tile, while the first L2 tile required nine. The L2 gate selected the serial configuration. The packed API returns `-1` when a tile exceeds that capacity, before workspace allocation. Later runs used packed capacities of 16, 32 or 64 for datasets with up to ten queries per tile. On the earlier `sm_86` routing run, AutoOpt-Evolve reached 12.685× over CPU and 2.361× over serial GPU. [Aggregated measurements](autoopt/runs/paper-v10-self-evolving/v10_summary.json) · [Compressed session records](autoopt/runs/paper-v10-self-evolving/v10_sessions.json.xz)

### Does a local gain survive integration?

On held-out routing snapshots the query-only choice spent 0.71 ms searching and 116.64 ms in the process. The cost-aware choice finished in 66.33 ms. A separate native worker experiment combined early rejection with jemalloc and achieved 1.033× with all 107 geometry markers matching. This result covers one restored worker. [Native evidence](autoopt/v2/EDA_CPU.md) · [Admission and throughput](docs/figures/f9.svg)

![Routing selection, PA2 GPU closure, native worker checks and sparse row sorting by reference tier](docs/figures/f8.svg)

## Offline verification

Run the release check in a fresh full clone before creating local run state. It verifies the English and manuscript exclusions, archive contents, size limits, seven study manifests, platform index, evaluator identities and reconstructed decisions. Maintainers can supply a private file with `identifiers` and `ports` arrays through `AUTOOPT_PRIVACY_POLICY`. The history check scans all objects reachable from the supplied revision.

```sh
python3 -B tools/check_publication.py
python3 -B tools/verify_multiseed.py
python3 -B tools/verify_ablation.py
python3 -B -m autoopt.v2.paired_evidence
python3 -B -m autoopt.v2.check_timeslice
python3 -B tools/release_check.py --history HEAD
python3 -B -m autoopt.v2.check_gpu_targets
python3 -B -m autoopt.v2.verify_gpu
python3 -B -m autoopt.web.check_http
python3 -B tools/render_figures.py
git diff --exit-code -- docs/figures
```

To inspect a sealed implementation on Linux or macOS, extract its exact CUDA translation units, changed-input checks and timing records into a new directory. These commands validate the archive digests and use no GPU or model. The original vendor CSR record retains the failed validation and has no score.

```sh
python3 -B tools/extract_cuda.py --workload open_gemm_silu --method stream_evolve --seed 101 --output ../gemm-s101
python3 -B tools/extract_cuda.py --workload open_spmv_csr --method vendor_refresh --output ../csr-refresh
```

The V13 and V14 archives include all selected sources. Some earlier intermediate Naive AI and Kernel-Only trials retain identifiers, checks and metrics only. The multiseed ledger records 228 model calls, 222 replies, five errors and one interrupted call without a final receipt.

For interactive tests install Chrome or Chromium and a recent Node.js with global WebSocket support. Set `CHROME_EXECUTABLE` when needed. Run `python3 -B -m autoopt.web.check_ui` and `python3 -B -m autoopt.web.check_platforms --browser`. Use `check_ui --capture-demo` through the same module to refresh the gallery.

The reader opens compressed JSON, per-study ZIP files and indexed XZ bundles directly. Identical evidence may share a relative symlink. To inspect unpacked records, use `python3 -m autoopt.packed_evidence --unpack` in a disposable copy. Source normalization metadata records how to recover registered evaluator bytes. Historical IDs remain stable across exports.

This edition starts a new public history. Use a fresh clone if you have an earlier checkout.

## Repository structure

| Path | Contents |
| --- | --- |
| [autoopt/cli.py](autoopt/cli.py) | Command line, task aliases and Studio launcher |
| [autoopt/tasks](autoopt/tasks/) | Built-in contracts and acceptance criteria |
| [autoopt/v2](autoopt/v2/) | Planner, coder, guards, ledger, schedulers and measurement adapters |
| [GPU target engine](autoopt/v2/gpu_targets.py) | Capability discovery, device properties and compiler selection |
| [autoopt/web](autoopt/web/) | Studio server, client and browser tests |
| [autoopt/runs](autoopt/runs/) | Recorded studies, decisions, measurements and manifests |
| [fixtures](fixtures/) | Routing inputs and native replay headers |
| [examples](examples/) | Standalone attention project and task manifests |
| [tools](tools/) | Verification, packaging and deterministic SVG generation |
| [docs/figures](docs/figures/) · [docs/demo](docs/demo/) | Generated diagrams, charts and Studio captures |
