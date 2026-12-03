# Paged scaled dot-product attention

The CPU task computes FP32 attention over four-key pages with a permuted page table for each head. The C++17 baseline maintains a stable online maximum, normalizer and vector accumulator while traversing KV tiles. The CUDA task uses cooperative page loads to shared memory and a tilewise softmax. The caller passes a batch of queries and paged keys and values through a binary request interface.

## Run

Run these commands from the repository root. Python 3.11+ and a C++17 compiler are needed for CPU execution. On macOS the executor uses system Seatbelt. On Linux install Bubblewrap and enable unprivileged user namespaces; for example, an Ubuntu environment with user namespaces available can install it via `sudo apt-get install bubblewrap`. Execution stops with an error when process isolation is unavailable.

```sh
python3 -m autoopt.v2.generic_check
python3 -m autoopt.cli optimize --task custom:examples/flash_tile_demo/task.json \
  --study attention-local --budget-s 60 --max-steps 1
```

To use an already configured pair of model providers, supply both role IDs. Each model's proposal is data containing allowed knob values or complete replacements of named numerical regions.

```sh
python3 -m autoopt.cli optimize --task custom:examples/flash_tile_demo/task.json \
  --planner-provider opencode_deepseek --coder-provider opencode_glm \
  --study attention-open --budget-s 200 --max-steps 1
```

The GPU version uses [the CUDA manifest](task.cuda.json), a CUDA 12 toolchain supporting sm_90, and an H20-class device exposed to the isolated process. The paper's separate fixed-CUDA width control used the staged, frozen example and a remote exclusive lease. Its paired timings do not validate a CPU model edit on the device.

## Register another project

Supply a trusted JSON manifest without modifying AutoOpt. YAML is also accepted for local CLI manifests when PyYAML is installed. Start from [the CPU manifest](task.json).

- `workspace_dir` resolves relative to the local manifest. Only explicitly listed sources enter the fresh workspace.
- `editable_files` maps each editable file to a region name and a regular expression with exactly one named `body` capture. Region spans must be unique and disjoint. Other bytes in the file and every `frozen_files` entry remain fixed. The model sees the designated editable sources. Put private data, account details and secrets outside those files.
- `knobs_domain` gives finite legal values and `default_knobs` sets the starting values. A trusted argv may interpolate a knob into one argument, for example `"{kv_tile}"`.
- `build_cmd`, `l0_oracle_cmd`, `l1_screen_cmd`, `l2_confirm_cmd` and `l3_holdout_cmd` are argv arrays without shell evaluation. Python tasks can use an empty build array. Commands must be supplied by the local operator. Source proposals cannot change them.
- `result` selects JSON fields or a regular expression with named `correct` and `metric` groups and optional numeric counter groups; `direction` is `min` or `max`. Supply a positive metric with an explicit unit. A trusted driver owns the numerical oracle and should run candidate code in a separate process.
- `deterministic=true` permits a cached observation only for the same task, sources, actual build artifacts, tool context and fidelity. For wall time, use `false` to obtain exclusive A/B/B/A process samples. L1 screens, at most two alternatives receive L2, and a candidate must pass both validation pairs to be sealed in front of L3. Where the baseline is retained, its final check produces one process observation.
- `resource` selects CPU or CUDA and `timeout_s` bounds each subprocess. Provider latency, build, leases and evaluations also spend the campaign budget.

In the local Web Studio, open **Run Console → External project**. Choose a trusted base task, edit its description, select editable regions and set legal defaults. The form saves a new local task and can launch it with separate planner and coder selections. Set `AUTOOPT_TRUSTED_TASKS` to a platform-separated list of trusted local manifest paths to add other projects. Creating new executable commands requires an operator-authored manifest.

## Oracle and scope

Search, validation and holdout use disjoint, deterministically generated inputs. For each size a trusted Python driver computes all outputs using double-precision dot products and a max-shifted softmax. Every FP32 output must be finite and within `0.0002 + 0.0002 * abs(reference)`. Nonmultiple widths and page tails are included. L3 uses 4 heads, 41 queries, 193 keys and dimension 48, verifying 7,872 outputs per process. Timing covers a fresh process, request/response pipes and the declared number of forward passes. Oracle construction and comparison are outside this boundary.

[CPU model sessions and H20 width control](../../autoopt/runs/paper-exp9-generic-attention/paper-metrics.json)

### Author a first task card in the browser

Start the local server after registering a directory that you control. The directory can contain only your project source, with no existing manifest. Run the following from the AutoOpt repository, substituting the project directory.

```sh
export AUTOOPT_TRUSTED_WORKSPACES="$(python3 -c 'import json,sys,pathlib; print(json.dumps({"project":str(pathlib.Path(sys.argv[1]).resolve())}))' /path/to/project)"
python3 -m autoopt.cli serve
```

Open the printed loopback address and select **Run Console → Create a workspace task**. Choose the workspace ID, enter each function body as a file, name and inclusive 1-based line range, and list every frozen file needed to build or judge the program. Set the knob domain and defaults, build and four evaluation argv arrays, measurement unit, objective direction, oracle field, device and timeout. Use an empty build array for an interpreted project. The JSON result can also name a regular expression with `metric` and `correct` capture groups.

**Validate and preview** checks the source spans, command schemas and defaults without compiling or calling a model. **Save previewed task** checks the preview fingerprint against the current sources. **Download task.json** exports a portable manifest to place in the registered project directory. **Run saved baseline L0** runs the baseline and frozen oracle in an isolated copy. **Use in search** selects the saved task for a separately launched optimization. Removing the workspace from the trusted registry on restart removes its saved cards from the Web launcher.

```sh
python3 -m autoopt.web.check_workspace_card
```
