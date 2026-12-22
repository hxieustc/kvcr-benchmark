# Test plan (ready to run once a B200 pod + SGLang base are available)

Pod: NONE selected (AGENTS.md pod missing; user chose to wait for a B200 pod). Outputs go to /workspace on the
shared workspace volume (local policy); postprocessing runs locally, not on the pod.

## Base image
kvcr quick-start Dockerfile (`Dockerfile.quick-start-sglang`, QS_MODE=linker): SGLang nightly daba845f + #54916 overlay
(b671a0a1), Dynamo pinned, kvcr from `wt-kvcr` (== HEAD 20b2a97). Add atrium from `wt-atrium` (branch kvcr-integration,
7ace42c9) and `sglang-overlay/` (composite_linker.py). Atrium prefill hooks: AST-checked compatible (W1); decode side needs
the layered SGLang (NOT available) -> v1 = prefill/aggregated side only.

## Arms (same model, trace, concurrency, router source hashes per AGENTS.md SGLang protocol)
| arm | linker | notes |
|-----|--------|-------|
| A  native      | none (radix only)                         | baseline |
| B  kvcr        | `--unified-cache-external-linker-backend kvcr` | existing |
| C  atrium+kvcr | `kvcr`+`"atrium"` key -> AtriumKvcrLinker + ATRIUM_SGL_COMPOSITE=1 | this work |
Model: Qwen3-32B BF16 (kvcr-validated). Topologies: 2x TP1, 2x TP4 (state kvcr TP>1 = local reuse only; atrium TP>1
publish-only), 4x TP2 if GPUs allow. Load: aiperf + semianalysis agentic traces, fixed concurrency sweep.

## Pass criteria (not throughput alone)
1. Server logs `plugin registered` for atrium AND kvcr child up; composite `child_errors == {}`.
2. Per-tier hit counters nonzero in arm C: hbm_pool/atrium hits, kvcr DRAM local, kvcr DRAM peer; recompute tokens reported.
3. Temperature-0 output equality: arm C vs arm A on a fixed prompt set (cache-hit and cache-miss paths).
4. No load-failure aborts (V3: no recompute fallback on this base).
5. Then perf: TTFT/ITL p50/p99, output tok/s, cache hit rates vs A and B, with 3 repeats.

## Known gaps to report, not work around
TP>1 limits of both systems; atrium decode side not exercised; V2/V3/V6 unverified until first run.
