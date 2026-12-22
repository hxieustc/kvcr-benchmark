# APIs (v0.3, 2026-12-18): atrium-kvcr, atrium-sglang, atrium-kvcr-sglang

Implemented, CPU-tested and run on B200 (PD 2P+2D, Qwen3-32B): `sglang-overlay/.../composite_linker.py`, atrium
`ATRIUM_SGL_COMPOSITE` (`atrium/adapters/sglang/composite.py`, branch kvcr-integration).

v0.3 corrections from hardware runs:
- **Linker ownership by deployment.** kvcr + atrium: `ATRIUM_SGL_COMPOSITE=1` (atrium joins the composite as a late child).
  atrium only (no kvcr): leave `ATRIUM_SGL_COMPOSITE` UNSET so atrium owns the linker slot; setting it without a kvcr child
  crashes prefill hooks (`'NoneType' object has no attribute 'cache_linker'`).
- **Decode sizing is part of the contract.** Decode `--mem-fraction-static` must leave room for several long requests
  (0.88 on B200 for Qwen3-32B), and `gen_watermarks=low,high` (free-pool fractions) must be high enough (0.35,0.45) that
  atrium demotes finished-turn KV before decode pre-allocation starves. At 0.15,0.20 requests stalled 300 s in
  `KVPoll.Bootstrapping` / `WaitingForInput` (miniature runs m3 vs m4).
- **Rank naming:** atrium ranks are CUDA ordinals: use `--base-gpu-id`, never `CUDA_VISIBLE_DEVICES`.
- **Failure semantics:** a failed external load retracts and recomputes once (aggregated); PD prefill still returns 503.
- Integration walkthrough with diagrams: `kvcr-atrium-integration-design.md` (pending).

Principle: SGLang sees ONE existing interface (`UnifiedCacheLinker`, unchanged). Everything new lives behind the `kvcr`
linker backend. Three small interfaces, all in-process Python except atrium's existing directory wire protocol.

## A. atrium-sglang (unchanged surface, role added)
SGLang -> atrium: nothing new. atrium attaches as a `UnifiedCacheLinker` provider and via the plugin entry
`sglang.srt.plugins: atrium = atrium.adapters.sglang.connector:register`.
New env (v1, implemented): `ATRIUM_SGL_COMPOSITE=1` (default 0): with `ATRIUM_ROLE=ctx` + a service address, atrium's prefill
joins SGLang's CompositeLinker as a late child (`add_child`) instead of owning the linker slot; it then skips
`init_cache_linker` and the pool counter registration, and no longer refuses an existing linker when that linker is a
composite. Existing: `ATRIUM_ROLE`, `ATRIUM_SERVICE`, `ATRIUM_OFF=1`.
Phase 2 (NOT built): `ATRIUM_ROLE=agg` for aggregated workers; needs a way to export live radix pages (architecture 6b).

## B. atrium-kvcr (composite <-> children): NO NEW INTERFACE
Both atrium (prefill `AtriumLinker`) and kvcr (`KVCRDirectLinker`) already implement SGLang's `UnifiedCacheLinker` ABC, so the
composite wraps two ordinary linkers: `CompositeLinker([kvcr_linker, atrium_linker])` (SGLang overlay file
`mem_cache/unified_cache/composite_linker.py`, CPU-tested). Rules (v1):
- `lookup`: every child; the longer restorable prefix wins, first child wins ties (put kvcr first); a raising child = miss.
- `load`/`confirm_lookup`/`cancel_queued_load`: the winner only.
- `start_layer_wise_loading`: starts only children with queued loads; one merged `layer_done_counter` waits on each of them
  (a batch may mix providers); `finish_layer_wise_loading` finishes all (no short-circuit).
- `offload`: first child only (kvcr write-through; atrium publishes via its own prefill hooks).
- request context, kv_hint_sources, storage removals: fan-out / concatenate. `reset`/`close`: all.
Constraint: identical page size across children (checked at start by the factory, loud failure).

## C. atrium-kvcr-sglang (what a deployer configures; no SGLang change)
```
--enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr
--unified-cache-external-linker-config '{<the usual kvcr config>, "atrium": {"service": "host:port"}}'
env: ATRIUM_ROLE=ctx ATRIUM_SERVICE=host:port ATRIUM_SGL_COMPOSITE=1
```
The backend name stays `kvcr` (Dynamo's kvcr hint-topology check requires it, V6 confirmed). The `"atrium"` key selects
`AtriumKvcrLinker` via a 4-line factory patch (`sglang-overlay/linker_factory.patch`). `scripts/launch_composite_worker.sh`
assembles this. Router: unchanged `kv_hints` (`kv.fetch`) for DRAM peers; HBM placement comes from atrium's directory.
Measured: composite with kvcr child only is equivalent to kvcr alone (smoke r1/r2).
Metrics required for validation: per-tier hits (hbm_pool / dram_local / dram_peer / local_radix), `recompute_tokens`,
`load_failed`, composite `child_errors`. (Counters for the composite are not yet exported: work item.)

## Stability rules
- B is the only new interface; additions are optional methods only. Provider failure => provider disabled, recompute.
- Page size mismatch between providers => composite refuses to start (loud), never silently degrades.

## Examples
Launch: see C. Composite behaviour is specified by `sglang-overlay/tests/test_composite_linker.py` (winner by longer prefix,
tie to the first child, mixed-provider batch waits on both children's counters, late child join/leave, a raising child =
miss) and atrium's side by `tests/adapters/sglang/test_sglang_composite.py` (join rules, attach/detach, counter ownership).

Failure semantics: a child raising in `lookup` is counted in `child_errors` and treated as a miss (recompute). A failed
atrium load has NO recompute fallback on the #54916 base (V3); page-size mismatch between children is not yet checked
by the composite (work item: assert in `AtriumKvcrLinker`).

## Launch example: Dynamo PD, TP2 attention-DP, kvcr + atrium (validated)
Prefill: `ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=<addr> ATRIUM_SGL_COMPOSITE=1 python3 -m dynamo.sglang --disaggregation-mode prefill --tp-size 2 --attn-dp-size 2 --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr --unified-cache-external-linker-config '{"dram_size_gb":64,"publish_inventory":true,"atrium":{"service":"none"},...}'`
Decode: `ATRIUM_ROLE=gen ATRIUM_SERVICE_ADDR_FILE=<addr> ATRIUM_SGL_ARENA_GIB=0 python3 -m dynamo.sglang --disaggregation-mode decode --tp-size 2 --attn-dp-size 2`
Service: `python3 -m atrium.service --expect <total ranks> --address-file <addr> --gen-pool`. Full script: `scripts/stack_dyn_pd_tp2.sh`.
