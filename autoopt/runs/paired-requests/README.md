# Paired request observations

Run `python3 -B -m autoopt.v2.paired_evidence` at the repository root with Python 3.11 or newer. This checks the index digest, vector digest, contiguous coverage, positive durations, search grid and retained numerical checks. It computes all ratios locally. The records contain measurements and identifiers for the selected sources. This command does not compile or execute CUDA code.

## How the records are stored

`index.json` gives each vector a zero-based offset and length in doubles. `observations.f64` contains 89,928 little-endian IEEE 754 binary64 values in milliseconds. The three sections have different measurement boundaries.

| Section | Unit | Observations |
| --- | --- | --- |
| six | Synchronized wall and device event intervals | 48 physical pairs × 3 sweeps × 8 arms × 31 calls × 2 intervals |
| crossed | Synchronized wall latency | 2 devices × 3 tasks × 3 seeds × 2 sweeps × 4 programs × 4 arms × 31 calls |
| direct | Median wall latency per arm | 3 comparisons × 3 tasks × 3 seeds × 3 blocks × 2 orders × 4 arms |

All ratios divide reference time by candidate time. Timing repeats are nested in a search and do not increase its seed count. Timed requests include transfers and synchronization. The original allocation, host registration and compilation are outside this warm boundary.

## Six-seed replay

T is Template, N is Neutral and H is Guided. T uses only automatic proposals. N and H spend four of twelve decisions on model edits. H suggests an algorithm. M selects from a separate 24-combination menu. For example, TH divides template time by guided time. The search cohorts are 101, 202, 303 and 404, 505, 606. All choices are fixed before the two common replays. The panel inputs and dimensions are listed in [the scorer](../../v2/paired_evidence.py).

Each unique source pair on a workload and input runs once, with the smaller source digest first in the physical ABBA block. Sweeps use ABBABAAB, BAABABBA and ABBABAAB. The scorer restores the reference direction. It divides sums of all wall times for equal work and reports separate geometric ratios of arm medians for ABBA and BAAB. Three FP64 reference checks with guards accompany each program and input. The scaled absolute error must be at most 0.001.

The 216 logical comparisons share 48 physical pairs. Equal compiled identities contribute zero log gain. The `raw` field preserves the ratios before the adjustment. The descriptive rule requires over 1.03× for all three metrics in each cohort on both panels and over 1× for each seed across tasks. No comparison met that rule.

## Parent and host controls

In `direct`, the first program is the reference. The three comparisons use Template vs Fragments, parent vs selected Fragments, and parent vs selected Template. Each order averages the first A/B and second A/B ratios, followed by geometric averaging across blocks. The identity adjustment in this study uses exact source hashes. Both selected attention edits at seeds 101 and 202 differ from their template selections. Seed 303 chose the same program under both policies.

In `crossed`, A is the original program, B changes the kernel, C changes host code and D changes both. For each task, the median-based A/D ratio divides geometric means of arm medians. The equal-work ratio divides sums per search and then takes a geometric mean across searches. The H20 records describe a shared partition. All timed calls, including those at or above 9 ms, contribute to total elapsed time.

## Applying the timing check

Pass alternating ABBA and BAAB blocks to [assess](../../v2/deployment_timing.py) after checking correctness. Each arm contains its role and a vector of synchronized `wall_ms` values. Keep the sample count fixed. A repeat decision asks the caller to collect the next block within its declared bound. A threshold crossing flags the measurement for additional scrutiny. No timing tail is trimmed. [Executable examples](../../v2/check_timeslice.py) cover skewed distributions, inconsistent totals and invalid inputs.
