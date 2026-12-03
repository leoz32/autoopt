# CPU routing experiments

The two experiments use separate programs. The first compares bounded model choices on CPU tile replay. The second measures independently written OpenROAD worker extensions. Both use a Linux x86-64 CPU with CUDA hidden. Run `python3 -m autoopt.v2.check_eda` to reconstruct the selections, paired speedups and marker checks offline. The published records live under `runs/paper-exp10-platforms/eda`.

## Replaying the snapshot search

Use a fresh writable Linux workspace. Set `AUTOOPT_EDA_LOCAL` to its absolute path and `AUTOOPT_EDA_OUT` to an empty output directory outside the published study. Run from the repository root.

```sh
python3 -m autoopt.v2.exp10_eda setup
python3 -m autoopt.v2.exp10_eda search
python3 -m autoopt.v2.exp10_eda finalize
```

Setup uses the routing snapshot adapter, a C++17 compiler and 28 tile captures. Search calls the two configured local Codex providers. One logical provider dispatch selects the queue and storage rewrite together. The provider wrapper can request a formatting repair within the same timeout. The records count logical slots. The grammar applies only registered transformations. Full can consume a slot without a model call by combining positive independent axes. The reference and candidate run as different modes of the same freshly started executable. Their ordered traces must match. Compilation is cached by variant within this frozen workspace. Use a new workspace after any source or toolchain change.

Each of six sessions gets six proposal slots. The protocol fixes the 1/5/8/14 tile split. These are slices of one historical capture, previously used in other studies. The two fastest legal L1 variants per session receive L2 ABBA. Every session seals its selection before L3 ABBA. Ratios use complete process time and include reading the fixtures and writing the trace. The two pair ratios are retained and combined geometrically. A deliberately retained reference counts as 1, with same-code timing variation recorded in the raw holdout. Search and confirmation reuse compiled binaries but launch fresh processes.

## Replaying native OpenROAD

The native study requires the separately supplied, ABI-matched OpenROAD binary, development sources and captured worker. See `worker/inputs.json` and `worker/artifacts.json` for file digests. The `openroad` field in the former identifies the launcher. The executable and runtime libraries are fingerprinted separately in `worker/runtime.json`. The tested combination used OpenROAD source revision `b16bda7e`, GCC 11.4, Tcl, OpenMP, Boost 1.78, Eigen 3, fmt 9.1 and spdlog 1.11. Use the same two environment variables as above. Set `AUTOOPT_EDA_BUNDLE` to a directory containing `bin/openroad-native`, `case/design.odb`, `case/init_globals.bin` and the saved `case/workerx193200_y193200` directory. The binary must export the DRT symbols needed by the extension.

In the workspace place the pinned source tree as `source/`, compatible headers in `headers/include/`, and copy `eda_worker.py`, `eda_queue_variants.py` and `eda_cpu/pa2_tcl.cpp` from this directory to the workspace root. Place Debian's libjemalloc2 package there as `allocator.deb`. Check the official package digest in `worker/protocol.json` before unpacking it. The wrapper selects the optional allocator in the benchmark child only.

```sh
dpkg-deb -x allocator.deb allocator
python3 eda_worker.py build baseline
python3 eda_queue_variants.py
```

Back at the repository root run `python3 -m autoopt.v2.exp10_worker`. A single timing lock serializes all native and tile measurements sharing the workspace. Other tenants and OS scheduling remain uncontrolled. The procedure screens seven variants, seals a source variant and an allocator, then measures each and their combination in ABBA and BAAB order. One extra instrumented run verifies dispatch through the selected search code. All of these runs replay the same captured worker. The geometry gate compares a sorted multiset of violation type, source identifiers and box coordinates, retaining multiplicity. The 107 reference markers describe an intermediate state. Final routing quality and full-design runtime require separate experiments.

The outer worker timer includes the child launch and Python process wait, which polls at intervals of up to about 50 ms. A separate Tcl timer measures the worker command in microseconds. The reported ratios describe these runs and include host scheduling noise.
