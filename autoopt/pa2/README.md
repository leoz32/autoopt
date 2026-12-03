# Wavefront queues on routing snapshots

The fixture contains 28 detailed-routing snapshots and 119 ordered requests from one worker. The CPU oracle checks paths, costs and status in order. A binary heap orders entries by distance and vertex ID. A four-way heap shortens the tree at the cost of more comparisons per level. A radix queue exploits monotone extracted distances on positive integer edges. Equal distances preserve the predecessor rule by selecting the smallest eligible CSR arc.

Run the original menu from `autoopt/` with a C++17 compiler.

```sh
python3 flow.py run pa2 --study maze-local
python3 flow.py board pa2 --study maze-local
python3 flow.py confirm pa2 --study maze-local --pairs 2
```

Follow-up trials can reuse queue capacity within a tile or change heap arity. Reset keys, buckets and counts for each request. Report search, preparation and process time separately. Confirm promoted edits with fresh interleaved processes. Adoption, writeback and geometry require a native worker run.

[Snapshot inputs](../../fixtures/pa2_drt/) · [Native replay](../v2/EDA_CPU.md)
