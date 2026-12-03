# Native routing and layout checks

The capture restores a first-iteration TritonRoute region touching 148 guide nets in OpenROAD revision `b16bda7e`. The worker runs search, writeback and local DRC. An allocator-only change must preserve the full marker multiset. A GPU integration also records paths accepted by `FlexDRWorker::routeNet` and any CPU fallback.

## Allocator control

The original container experiment used two CPU cores, 2 GiB and two routing threads. ABBA process times were 37.6972 and 37.6444 seconds at the default glibc setting, and 38.1517 and 38.1186 seconds with `tcache_count=32`. The ratio of means was 0.9878×. This control has its own environment and inputs.

From `autoopt/`, supply the matching capture and Docker image. Select the context with `AUTOOPT_DOCKER_CONTEXT`. The adapter checks the image, snapshot and revision before timing.

```sh
python3 flow.py run openroad --study worker-local --budget 2
python3 flow.py board openroad --study worker-local
```

## Whole-design quality

From this directory compare the one-row metrics files with the candidate's KLayout XML and LVS log. Exit codes are 0 for pass, 1 for failure and 2 for incomplete evidence.

```sh
python3 compare_qor.py "$BASE/baseline_result.csv" "$CANDIDATE/baseline_result.csv" \
  --candidate-drc "$CANDIDATE/rpt/drc_klayout.lyrdb" \
  --candidate-lvs-log "$CANDIDATE/logs/10_lvs.log"
```

The reference took 9,714.30 seconds with zero routing violations, WNS −259.24 and TNS −593471.81. It skipped signoff. Later checks on the same layout found eight li.3 violations and an LVS failure. Including validation brought the archived total to 21,406.41 seconds. A partitioned variant improved timing slack but raised the routing violation count to 1,285. Check the design, timing scope and resources alongside the quality comparison.

[Quality records](evidence/archive_quality.json) · [Native CPU study](../v2/EDA_CPU.md)
