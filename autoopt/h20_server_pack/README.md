# Native replay bundle

These commands reproduce the original CNN and routing protocols on a separately provisioned Linux CUDA worker. Copy the entire directory with its drivers and quality checks. The default invocation prints a plan. Add `--execute` on an allocated device to run it. Each invocation writes a fresh result directory with candidate identity, input hashes, logs and outcomes.

For discovery and portable benchmarks use the [GPU target registry](../../README.md#gpu-targets).

## CNN input and checkpoint controls

Supply the CUDA sources, reference weights and raw MNIST IDX inputs. The first comparison changes the number of reader threads from two to one. Use `--candidate-guide` for a different implementation. The unified entry point trains or installs a checkpoint, then classifies 10,000 float32 NCHW images. An independent process checks the predictions. Match the full weight digest with `--expected-weights-sha` before comparing latency across entry points. The original reference and unified checkpoints had different fingerprints. The canonical variant fixes all 2,930 values.

```sh
python3 run.py pa1 --pa1 /work/cnn --candidate-id read-threads-1
python3 run.py pa1-unified --pa1 /work/cnn --unified-source /work/unified \
  --train-images /train/images.f32 --train-labels /train/labels.i32 --train-count 60000
python3 run.py pa1-unified --canonical-c2 --pa1 /work/cnn --unified-source /work/unified \
  --train-images /train/images.f32 --train-labels /train/labels.i32 --train-count 60000
```

## Detailed routing and physical design

Supply the OpenROAD build, the original design and the matching global-routing checkpoint. Keep worker, stage and full-flow timings separate. Check path adoption, violations, slack, area and signoff reports for the scope being measured.

```sh
python3 run.py pa2 --level all --candidate-id packed-v3-server --gpu-variant packed \
  --trust-ratio 2 --repo /work --odb /work/input/5_grt.odb --openroad /work/bin/openroad-native
```

## Reproduce the historical Hopper study

Use an independent study ID for fresh measurements. The remote bridge needs access to a CUDA-capable H20. The CNN source and training inputs are resolved through `AUTOOPT_COURSE_ROOT`. Configure both OpenCode providers before running the model campaigns.

```sh
export AUTOOPT_H20_STUDY=h20-replica-1
python3 -m autoopt.v2.exp7_hardware protocol
python3 -m autoopt.v2.exp7_hardware deploy-h2
python3 -m autoopt.v2.exp7_hardware deploy-h1
python3 -m autoopt.v2.exp7_hardware canonical
python3 -m autoopt.v2.exp7_hardware smoke --workload H1
python3 -m autoopt.v2.exp7_hardware smoke --workload H2
python3 -m autoopt.v2.adapters.h1_schema_check prepare
python3 -m autoopt.v2.exp7_hardware primary --workload H1
python3 -m autoopt.v2.adapters.h1_schema_check measure
python3 -m autoopt.v2.exp7_hardware campaigns --workload H1
python3 -m autoopt.v2.exp7_hardware campaigns --workload H2
```

The H1 primary and typed supplementary screens retain separate proposal counts. The global selection uses their paired validation results. A single official ABBA block compares the sealed candidate with the reference.

For the native worker, set `AUTOOPT_PA2_NATIVE_BUNDLE` to the v3 release archive and `AUTOOPT_PA2_CHECKPOINT` to its matching non-FENCE `5_grt.odb`. The CUDA library sources are selected from `AUTOOPT_PA2_MAZE_SOURCE`, the included `fixtures/pa2_drt/native/` directory, or an external source checkout in that order. Deployment checks the release and checkpoint hashes. Each process restores the captured 148-net worker and has a 120-second limit.

```sh
python3 -m autoopt.v2.adapters.pa2_native --hot-source deploy
python3 -m autoopt.v2.adapters.pa2_native --hot-source run
python3 -m autoopt.v2.adapters.pa2_native --hot-source memory-check
python3 -m autoopt.v2.exp7_hardware memory-probe
python3 -m autoopt.v2.exp7_hardware metrics
python3 -m autoopt.v2.exp7_hardware audit
```

The final audit reads the saved arm records and writes `acceptance.json`. To check the distributed evidence offline, use `AUTOOPT_H20_STUDY=paper-exp7-h20-live` with the `audit` command.
