# AutoOpt

[![Artifact verification](https://github.com/leoz32/autoopt/actions/workflows/ci.yml/badge.svg)](https://github.com/leoz32/autoopt/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-32658a)
![Measured on A100, RTX 3090 and H20](https://img.shields.io/badge/measured-A100%20%C2%B7%20RTX%203090%20%C2%B7%20H20-477619)
![Targets sm_70 to sm_120](https://img.shields.io/badge/targets-sm__70–sm__120-6b7a3a)
[![License](https://img.shields.io/badge/license-MIT-48566a)](LICENSE)

AutoOpt searches for changes to GPU programs, simulated microarchitecture and host software. It uses profiles and previous experiments to choose **where to intervene** and **which measurement can justify adopting the change**.

A faster sparse kernel can lose its advantage when the caller sorts rows and restores output order. A routing algorithm can win on query time and lose on process time. AutoOpt records both measurements, preserves failed predictions and evaluates the selected implementation on a reserved input.

[Paper](#paper) · [Quickstart](#quickstart) · [GPU targets](#gpu-targets) · [Studio gallery](#web-studio) · [Paired CUDA measurements](#paired-cuda-measurements) · [Three-seed CUDA results](#a100-three-seed-cuda-comparison) · [Results](#recorded-experiments) · [Offline verification](#offline-verification) · [Earlier experiments](docs/HISTORY.md)

## Paper

**AutoOpt: Attributing GPU Speedups to Kernels, Host Code, and Model Edits.** Zhu Yifan, 2026.

The paper asks which layer and which decision produced a measured GPU speedup. It replays selected kernels under a common host schedule, compares every model edit with its immediate parent, and retains every synchronized request.

- **Host code explains most of the sparse advantage.** On the seven SuiteSparse Williams matrices, AutoOpt ran 1.441× as fast as OpenTuner. With the selected kernels kept and the host code matched, the ratio fell to 1.009×.
- **Model edits rarely change the selected program.** With four of twelve decisions reserved for the model, guided edits changed 5 of 18 A100 selections, all in attention. Counting identical implementations as ties, guided search gave 1.035× over templates on new values and 1.018× on new shapes; a neutral prompt gave 1.005× and 1.002×.
- **The timing metric can change the conclusion.** On a shared H20, the same GEMM requests gave 57.08× by median latency and 3.23× by total elapsed time.

### Reproduce the paper's numbers

The replication archive contains the observations, exact CUDA sources and scripts behind every table. It needs only the Python standard library, with no GPU, compiler, network or model account.

```sh
curl -LO https://github.com/leoz32/autoopt/releases/download/v1.0-paper/autoopt-replication.zip
shasum -a 256 autoopt-replication.zip   # 8439361706f2fbc3aac947d9a25bcda03347a79e24d5d934c716b36e144d8048
unzip autoopt-replication.zip -d autoopt-replication && cd autoopt-replication
python3 -B verify.py              # recompute every ratio and check every digest (about 5 s)
python3 -B report.py > tables.md  # the paper's tables as Markdown
```

The archive's `README.md` maps each research question to its observation files and reconstruction scripts. The commands under [Offline verification](#offline-verification) check the separate records stored in this repository.

| Paper | What it reproduces | Archive files | Script |
| --- | --- | --- | --- |
| Abstract, Table 1 | Request speedups over scalar CUDA | `original.json` | `original.py`, `verify.py` |
| RQ1, Tables 2–3 | Kernel–host factorial and matched host paths | `factorial.json`, `deployment.json` | `verify.py` |
| RQ1, external matrices | 1.441× → 1.009× against OpenTuner | `williams.json` | `williams.py`, `williams_score.py` |
| RQ2, Table 4, Figures 3–4 | Template versus model-assisted search, parent comparisons | `paired.json`, `choices.json`, `guidance.json` | `robustness.py`, `contributions.py`, `selection.py` |
| RQ2, Table 5 | Six-seed replay of Template, Neutral and Guided | `six.json`, `common.json` | `cohorts.py`, `six_score.py`, `common_replay.py` |
| RQ3, Figure 5 | H20 request distributions, median versus total time | `factorial.json`, `temporal.json` | `deployment_timing.py`, `timing_outcomes.py` |
| RQ3, Figure 6 | Policy matrix across targets and models | this repository: `tools/policy_matrix.csv` | `python3 -B tools/verify_matrix.py` |
| RQ4 | Routing preparation, file order and batch width | `domains.json`, `order.json` | `cpu_control.py`, `routing_order.py`, `batch_width.py` |
| RQ5 | CycleSim budget sweep | `domains.json` | `domains.py` |

### Names in the paper and in this repository

| Paper | Repository and archives |
| --- | --- |
| AutoOpt (original search: 8 automatic + 4 model decisions) | V13, `stream_evolve` |
| Coop. (5 automatic + 7 model decisions) | V12 cooperative, `cooperative_evolve` |
| Template (matched slots, zero model calls) | V14 matched-slot control |
| Independent, Structured, Fragments, Shared, Neutral, Guided | Follow-up policies in the replication archive |
| Suites I, II, III | Original, second and third input suites |
| Luna, Sol, GLM, Qwen | `gpt-6-luna`, `gpt-6.2-sol`, `glm-5.3`, `qwen4-max` |
| React, One, Full | Policies in the [policy matrix](tools/policy_matrix.csv) |

### Citation

```bibtex
@misc{zhu2026autoopt,
  title        = {AutoOpt: Attributing {GPU} Speedups to Kernels, Host Code, and Model Edits},
  author       = {Zhu, Yifan},
  year         = {2026},
  howpublished = {\url{https://github.com/leoz32/autoopt}}
}
```

## Studio

[![Preview of a transfer comparison in AutoOpt Studio](docs/demo/preview.webp)](https://cdn.jsdelivr.net/gh/leoz32/autoopt@8fc4036d343b4bfd3f8d6a5eac601509acf56e38/docs/demo/walkthrough.mp4)

**[Play the captioned MP4](https://cdn.jsdelivr.net/gh/leoz32/autoopt@8fc4036d343b4bfd3f8d6a5eac601509acf56e38/docs/demo/walkthrough.mp4)** · [Download the recording](https://raw.githubusercontent.com/leoz32/autoopt/main/docs/demo/walkthrough.mp4) · [Start Web Studio](#quickstart)

This continuous screen recording uses archived experiments. You can follow along without a GPU or a model account.

| Time | What to do |
| --- | --- |
| 0:00 | Open **GPU Targets & Matrix**. Filter by **Ampere GDDR6X** and **Softmax cross-entropy**. |
| 0:12 | Click **Compare** on the first transfer. Cold search leads in both timing orders. Scroll down to compare stream counts and pinned staging. |
| 0:24 | Open **Search Trajectories**, select **Tiled GEMM** and follow the curve to the trials table. |
| 0:33 | Click **Inspect trial** to read the proposal and check the measured counters. |

## System overview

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

### Multi-generation self-evolution and external anchors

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

**How much do model edits add?** A direct A100 comparison gives the model four of twelve decisions. Two attention edits beat their immediate parents by 1.12–1.17×. The template and model-assisted searches picked identical source in six of nine comparisons. The raw template-to-model time ratios were 1.035× and 1.044× in the two timing orders. Giving identical source a ratio of one reduced these to 1.024× and 1.023×.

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
