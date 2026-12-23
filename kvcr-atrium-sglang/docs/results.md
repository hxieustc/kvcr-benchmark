# Results (Qwen3-32B BF16, B200 pod, SGLang daba845f + #54916 overlay, kvcr 20b2a97, Dynamo 1.8.0.dev20261202)

Workload: aiperf weka-trace (semianalysis cc-traces-weka-with-subagents-051926, one trace per file), `--ignore-trace-delays`,
900 s + 120 s grace, YaRN 131k context, prompts avg ~57k tokens. One run per cell: treat differences under ~10% as noise (measured ~8%).
Hit = usage_prompt_cache_read_tokens / usage_prompt_tokens (aiperf). Raw: `results/perf-*/profile_export_aiperf.json`.

## Correctness (smoke, 2xTP1, temperature 0)
kvcr alone and composite (kvcr child): cold reuse 0, peer restore 4224 tokens, warm local 4224, secret recalled, token-identical, no failed loads.

## Performance
| config | arm | reqs | TTFT p50 / p99 | ITL p50 | out tok/s | hit |
|---|---|---|---|---|---|---|
| 2xTP1 conc16 | A native | 247 | 30.0s / 51.7s | 97 ms | 93.6 | 0.8% |
| | B kvcr | 256 | 35.6s / 61.2s | 73 ms | 92.5 | 7.0% |
| | C composite | 259 | 35.1s / 62.4s | 67 ms | 91.8 | 10.6% |
| 2xTP4 conc8 | A native | 2104 | 0.15s / 2.1s | 8.3 ms | 873 | 94.9% |
| | B, C | not runnable: kvcr inventory requires TP1 | | | | |
| 8xTP1 conc32 | A native | 2727 | 0.24s / 9.5s | 24 ms | 1099 | 92.7% |
| | B kvcr | 1759 | 0.45s / 25.0s | 28 ms | 680 | 80.6% |
| | C composite | 1777 | 0.41s / 26.9s | 28 ms | 722 | 81.8% |

## Reading
- C == B in every configuration: the composite is free when atrium has not joined (the integration seam adds no cost).
- kvcr arms are NOT better than native here. In 2xTP1 they raise reuse (HBM thrashes) but TTFT does not improve; in 8xTP1 they
  are worse (lower hit 81% vs 93%, lower throughput). Most likely cause (not yet isolated): the kvcr router policy changes
  placement versus plain `--router-mode kv`, losing local radix affinity. Needs a router-policy A/B before blaming the cache.
- Not done: atrium PD arm (needs PD prefill + layered decode build, which was not found), TP>1 with kvcr, repeats.

## Atrium PD arm (wiring), `results`: pd-atrium-smoke-20261216-r2 (logs on the PVC)
Atrium service + 1 prefill (ATRIUM_ROLE=ctx, ATRIUM_SGL_COMPOSITE=1, kvcr + atrium) + 1 plain decode + sglang-router (PD).
- atrium's prefill adapter needed one compat fix for this SGLang (`Scheduler.enable_overlap` is gone): atrium commit 1c1c111b.
- Observed: `CompositeLinker up: children=['KVCRDirectLinker']`, then `late child joined: AtriumLinker`; atrium ctx0 ready; PD requests
  complete through the router; a repeated 6342-token prompt: 0.89s then 0.29s / 0.28s (prefill-local radix reuse).
- NOT validated: atrium HBM-pool hits (hit_pages=0, because no decode rank runs atrium; the layered decode build was not found) and
  kvcr peer pooling in PD (publish_inventory=False here).

## PD arm with atrium HBM pooling (2 prefill + 2 decode, TP1, Qwen3-32B BF16, YaRN 131k)

Stack: `scripts/stack_pd_atrium2.sh` (sglang-router PD; prefill = kvcr+atrium CompositeLinker, `ATRIUM_ROLE=ctx`; decode = `ATRIUM_ROLE=gen`; atrium service `--gen-pool`, no host arenas), aiperf weka-trace, conc 16, 600 s + 120 s grace, `--ignore-trace-delays`. SGLang: daba845f + #54916 (b671a0a1) overlay + composite linker + admission-id patch; atrium `kvcr-integration` rebased on main 27c148009. Single runs (noise ~8%).

| Arm | Reqs | TTFT avg / p50 / p99 | ITL p50 | Out tok/s |
|---|---|---|---|---|
| PD native (no atrium) `perf-pd-native-2p2d-20261216-r2` | 227 | 40.2 s / 39.6 s / 96.9 s | 11.5 ms | 132.7 |
| PD + atrium `perf-pd-atrium-2p2d-20261216-r2` | 230 | 41.2 s / 37.5 s / 108.8 s | 11.2 ms | 133.8 |

Atrium counters (service): admits 258, hits 14 (5.4 %), hit blocks 11861, claims 230; prefill ranks loaded 9726 pages from the pool, load_batches_failed 0, load_errors 0, fatal 0, no Tracebacks in any log.

Reading: correctness holds under load (no failed loads), but there is no measurable perf difference. The PD system is prefill-bound (conc 16 over 2 TP1 prefill GPUs, ~55k-token prompts: TTFT ~40 s is queueing) and the router (sglang-router, cache-unaware) sends a follow-up turn to a random prefill, so only 5 % of admits find a pooled prefix. A cache-aware PD router would raise the hit rate; not tested. Not run: kvcr peer pooling in PD (`publish_inventory=True` needs the Dynamo router), TP>1 (kvcr linker inventory is TP1-only), host-arena demotion (`ATRIUM_SGL_ARENA_GIB`, needs `atrium.hostd`).

## PD arm at TP2 (attention-DP 2), atrium HBM pooling

1 prefill (2 GPUs, `--tp-size 2 --attn-dp-size 2`, kvcr+atrium CompositeLinker) + 1 decode (2 GPUs, same shape), `scripts/stack_pd_tp2.sh`, concurrency 8, 600 s + 120 s grace. Plain TP2 (sliced KV heads) is refused by atrium on upstream daba845f ("the engine pool does not report its global head interval"); attention-DP gives each rank whole heads. kvcr child runs with `publish_inventory=False` (inventory needs TP1).

| Arm | Reqs | TTFT avg / p50 / p99 | ITL p50 | Out tok/s |
|---|---|---|---|---|
| PD native `perf-pdtp2dp-native-20261216-r1` | 262 | 15.4 s / 12.0 s / 46.0 s | 10.9 ms | 128.5 |
| PD + atrium `perf-pdtp2dp-atrium-20261216-r1` | 248 | 16.0 s / 12.8 s / 49.6 s | 11.3 ms | 126.1 |

Atrium: admits 262, hits 95 (36 %), hit blocks 96595, claims 242; prefill ranks loaded 36334 pages (23143 + 13191), load_batches_failed 0, load_errors 0, fatal 0, no Tracebacks. Hit rate is far higher than the 2P+2D TP1 run (5 %) because a single prefill server sees every follow-up turn. Performance is equal within the ~8 % single-run noise (slightly worse: -3 % tok/s, +6 % TTFT p50): in a one-prefill-per-decode PD layout the pool's hits mostly duplicate what the prefill's own radix cache already holds, and each load adds NIC traffic. The expected benefit needs many prefill servers behind a cache-aware router, or decode-resident history the prefill has evicted.

## Dynamo PD: kvcr peer pooling + atrium together (2 prefill + 2 decode, TP1)

`scripts/stack_dyn_pd.sh`: `dynamo.frontend --router-mode kv` with policy `worker_selection: prefill: {type: kvcr}`, `dynamo.kv_state_agent`, 2 prefill workers (`--disaggregation-mode prefill`; kvcr `publish_inventory=True`; with atrium: `ATRIUM_ROLE=ctx ATRIUM_SGL_COMPOSITE=1`) and 2 decode workers (atrium: `ATRIUM_ROLE=gen`). aiperf weka-trace, conc 16, 600 s + 120 s grace. Arm A = kvcr only (no atrium service/env), arm B = kvcr + atrium.

| Arm | Reqs (errors) | TTFT avg / p50 / p99 | ITL p50 | Out tok/s |
|---|---|---|---|---|
| A kvcr only `perf-dynpd-kvcronly-20261216-r1` | 259 (7) | 33.5 s / 33.7 s / 59.5 s | 14.3 ms | 147.3 |
| B kvcr + atrium `perf-dynpd-kvcr-atrium-20261216-r1` | 253 (7) | 34.3 s / 38.0 s / 60.7 s | 14.1 ms | 140.5 |

- kvcr peer pooling is live in both arms (`connected_remotes`=1 on each prefill, CompositeLinker `wins.KVCRDirectLinker`), through the Dynamo-routed PD path with the composite on the prefill worker.
- Atrium in this layout: admits 261, claims 250, **hits 0**. The Dynamo KV router pins a conversation to the prefill worker that already holds its prefix, so cross-worker reuse that atrium's pool would serve is rare here, and kvcr (first child, ties go to it) serves what is left. B is therefore A plus overhead: -4.6 % tok/s, +4.3 s TTFT p50 (within single-run noise).
- Errors: 7 of ~260 requests in BOTH arms: 503 "External KV cache load failed" (kvcr linker load failure surfaced as a request error; this is the missing recompute-on-failure of the #54916 base, architecture.md V3) and 500 "Decode transfer failed ... Aborted by AbortReq". They occur without atrium (arm A: 2x500, 5x503), so they are not caused by the composite or atrium.

## kvcr peer pooling at TP>1 (2026-12-17)

Stack: SGLang `upstream-fork/kvcr-direct-linker-perf-tp` @7954e5dc6 (descends from b671a0a1) + composite_linker + factory patch;
kvcr `upstream-fork/perf-progress-metadata-probe` @edb5fbd; Dynamo with the one-line `tp_size` removal from
`is_supported_kvcr_linker_topology` (commit 9c47519871); atrium kvcr-integration @6d87536da. Qwen3-32B BF16, 2 workers,
`scripts/smoke_agg.sh` -> `verify_peer_reuse.py` (cold on worker 0, same prompt on worker 1, replay on worker 0).

| Run | Config | cold reuse | peer-restore reuse | warm reuse | remote_deliver blocks | token-identical | failed |
|---|---|---|---|---|---|---|---|
| smoke-kvcr-2xtp2-20261217-r1 | 2 workers x TP2 | 0 | all verdicts true | local | 2112 | yes | none |
| smoke-kvcr-2xtp4-20261217-r1 | 2 workers x TP4 | 0 | 4224 tokens | 4224 | 4224 | yes | none |

Raw: `/workspace/atrium-kvcr-sglang/results/<run>/` on the PVC.

Open: TP2 perf arms (native vs kvcr) not started (cluster access expired); atrium at TP>1 untested. Conflict: atrium needs
`--attn-dp-size` at TP>1 (plain TP refused), kvcr/Dynamo require `attn_dp_size=1`, so atrium+kvcr peer pooling at TP>1 under Dynamo is not possible with these branches.
Pod r2 and r1 were both stopped externally; r3 created (8 GPU, opt-out to 2026-12-20T12:00Z).

### Aggregated 2 workers x TP2, Dynamo kv router, conc16, 600 s (single runs, new upstream kvcr/sglang build)

| Arm | Reqs (errors) | TTFT avg / p50 / p99 | ITL p50 | Out tok/s |
|---|---|---|---|---|
| native `perf-native-2xtp2-20261217-r1` | 1018 (0) | 0.7 / 0.2 / 13.1 s | 21.5 ms | 613.9 |
| kvcr `perf-kvcr-2xtp2-20261217-r1` | 1064 (2) | 0.5 / 0.2 / 5.6 s | 21.6 ms | 626.5 |

kvcr: +4.5% requests, +2% tok/s, TTFT p99 5.6 vs 13.1 s; the two errors are 503 "External KV cache load failed" (kvcr load failure, no recompute fallback in this base: V3). Single run each, so the p99 gap and throughput delta are not yet outside noise.

### Atrium + kvcr composite, PD, 1 prefill TP2 + 1 decode TP2, attention-DP 2, conc8, 600 s, new kvcr/sglang build (`perf-pdtp2dp-atrium-newkvcr-20261217-r1`)

229 reqs (1 error), TTFT avg/p50/p99 18.0 / 13.1 / 57.6 s, ITL p50 11.4 ms, 113.5 out tok/s (prior-build atrium run on the same config: 248 reqs, 16.0 / 12.8 / 49.6 s, 126.1; native 262, 15.4 / 12.0 / 46.0, 128.5; the arms ran on a different pod/day, single runs, so the ~10% gap to native is not attributable).
Atrium service (final seen): admits 242, hits 96 (~40%), hit_blocks 98469, claims 224; no Tracebacks in any log. This is the integrated atrium (HBM pool, TP2 attn-DP) + kvcr child (new TP>1 build) on multiple TP ranks; no Dynamo (kvcr inventory off; Dynamo and atrium topologies are incompatible, see above). No speedup over native in PD.

### Integrated atrium + kvcr under Dynamo, PD 2 prefill + 2 decode, each TP2 with attention-DP 2 (8 GPUs), conc16, 600 s

`perf-dynpd-tp2dp-kvcr-atrium-20261217-r9`: 626 reqs (2 errors, 503), TTFT avg/p50/p99 10.6 / 8.8 / 32.8 s, ITL p50 14.6 ms, 372.0 out tok/s.
Atrium: admits 628, hits 329 (52%), hit_blocks 337109, claims 626; 0 HBM-read timeouts, 0 "Decode transfer failed". kvcr peer pooling live (connected_remotes=1) but wins few requests: the Dynamo kv router keeps a conversation on the prefill that holds it.
Requires: Dynamo topology check relaxed for `tp_size` AND `attn_dp_size` (the kvcr linker itself has no attn-DP restriction), and the SGLang upstream TP>1 build.

Setup findings that cost the earlier attempts (all kept as `INVALID-*`/`PARTIAL-*` result dirs):
1. Attention-DP makes SGLang's KV-events publisher and Dynamo's system/RPC servers bind one port per DP rank: per-worker port blocks must be spaced >=10 apart (and not overlap between roles). Colliding workers silently die and atrium (`--expect 8`) then never opens, so counters read 0.
2. Atrium reads decode HBM with its own per-GPU NIC rule; GPU6 -> `mlx5_6:1` timed out ("probe of its hbm: READ did not end in time"), reproducibly, turning into 503 "External KV cache load failed" (no recompute fallback in this base). `ATRIUM_SGL_NIC_DEVICES` with GPU6 -> `mlx5_10:1` fixes it. Pinning each worker to a different NUMA-local UCX NIC (`UCX_NET_DEVICES`) instead broke the prefill-to-decode NIXL transfer (distinct NICs are separate rails); every worker uses `mlx5_0:1,mlx5_4:1`.

Same stack, kvcr only (`perf-dynpd-tp2dp-kvcronly-20261217-r1`, no atrium service): 676 reqs (0 errors), TTFT 9.6 / 7.5 / 36.6 s, ITL p50 15.1 ms, 398.6 out tok/s.
Integrated (r9) vs kvcr-only: -7% requests, -7% tok/s, p50 TTFT +1.3 s, p99 TTFT -3.8 s, ITL -0.5 ms. Single runs each; the gap is within the run-to-run spread seen elsewhere, so this is no speedup from atrium. Atrium hit 52% of its admits but the router already co-locates conversations, so cross-worker HBM pooling has little to add on this trace.

### Host-arena demotion attempt (2026-12-17): pod OOM-killed
`perf-pd-atrium-arena-2p2d-20261217-r1` (2P2D TP1 PD, `atrium.hostd --numa 0`, `ATRIUM_SGL_ARENA_GIB=64`, decode `--mem-fraction-static 0.5`, `gen_demote_targets=host_same_node`): the pod's container was OOMKilled (exit 137, 700Gi limit) and no results were produced. Cause: `atrium.hostd` sizes its arena as the NUMA node's free memory minus `TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB` (default 24), i.e. ~the whole node, far above the pod limit. Rerun needs a bounded arena (large reserve) and a replacement pod.

### Host-arena demotion, functional evidence (`perf-pd-atrium-arena-2p2d-20261217-r4`, 2P2D TP1 PD, pod r5)
Setup: `atrium.hostd --numa 0` (arena fixed at 48 GiB: `TRTLLM_ATRIUM_HOST_GIB=48`, `TRTLLM_ATRIUM_RECLAIM=0`, `TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy`), `ATRIUM_SGL_ARENA_GIB=32` per decode rank, service `--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=0.15,0.20 --set evict_global=1`, `--mem-fraction-static 0.5`, conc16.
Evidence: decode rank gen.3 `moves_started=5 moves_ok=5 move_pages=933 move_bytes=15.65e9` (HBM to host arena demotions, none failed); prefill requests then loaded pages from the host arena (`host_pages=906 / 790 / 764` on three requests); no Tracebacks in any log (hostd, service, workers).
This run is NOT a performance result: with the HBM pool halved, decode ran out of KV room (shortfalls kept growing) and only 16 requests completed in 600 s (2 errors, 2.0 tok/s).
Correction to the sizing note above: the reserve variable alone did not bound the arena (a second pod was OOM-killed with `TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB=580`); the automatic size counts reclaimable cache as free and is capped at 400 GiB, so a 700 GiB pod must fix it with `TRTLLM_ATRIUM_HOST_GIB`. The daemon's default UCX transports `rc,self` are refused by NIXL when GPUs are present, hence `TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy`.

### V3 recompute fallback, fault injection (`smoke-kvcr-fallback-20261217-r10`, `-r11-clean`, 2 x TP2 aggregated, pod r5)
Pod-only injection (not committed) reported the peer-restored request's load as failed. Result: no 503, the request was recomputed (second 4.2k-token prefill with 0 cached on the restoring worker) and its output equals the cold run (`tokens_equal_*` true). Without injection (`-r11-clean`) all verdicts are unchanged.
Bug found on the way: the first version emitted one extra leading token (`-r2` to `-r8`, kept locally in the pod's results only); with the overlap schedule a decode step launched before the requeue still carried the request and was committed after the retry prefill was admitted. Fixed by stamping the request with the launch counter at requeue and ignoring rows of earlier steps. Runs `-r5` to `-r8` injected on every request and compared equal to each other, so they were false passes.
Limits: injected failures only (no real transfer timeout exercised); `reused` in `verify.out` still counts the peer hit for the recomputed request; no performance run, no KV-leak check beyond no leak warnings in the logs.

### Spread routing, kvcr-only vs kvcr+atrium (`perf-spread-*-20261217-r1/r2`, Dynamo PD 2P+2D, each TP2 attn-DP, conc16, 600 s, pod r5)
Router: `DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT=0` (load-balanced instead of co-located; the kvcr policy and hints stay on). All runs 0 errors.

| Arm | Run | Reqs | TTFT avg / p50 / p99 | ITL p50 | Out tok/s |
|---|---|---|---|---|---|
| kvcr only | r1 | 471 | 17.5 / 16.2 / 41.0 s | 12.1 ms | 255.0 |
| kvcr only | r2 | 454 | 17.7 / 16.4 / 41.6 s | 12.5 ms | 263.2 |
| kvcr+atrium | r1 | 449 | 17.6 / 16.1 / 48.0 s | 12.5 ms | 262.9 |
| kvcr+atrium | r2 | 488 | 15.9 / 15.2 / 41.9 s | 13.0 ms | 280.4 |

Mean tok/s: kvcr-only 259.1, kvcr+atrium 271.6 (+4.8%); mean p50 TTFT 16.3 vs 15.7 s. The two runs of the same arm differ by 3% (kvcr-only) and 7% (atrium), so +4.8% is at the edge of run-to-run spread: a small positive trend, not a proven speedup. Atrium hit ~42% of admits (183 of 417 at the last log line, 174k blocks) with no moves, no tracebacks. Spreading costs far more than atrium recovers: co-located routing gave 676 requests / 398.6 tok/s (kvcr-only, `perf-dynpd-tp2dp-kvcronly-20261217-r1`), so the co-located router stays the better configuration on this trace; the native (no kvcr) arm was not run in this comparison.

## Host arena ON vs OFF (PD 2P+2D TP1, conc16, 600 s, MEMFRAC 0.65)

| Arm | Run | Reqs | TTFT avg / p50 / p99 (s) | ITL p50 (ms) | Out tok/s | Errors |
|---|---|---|---|---|---|---|
| arena on | r1 | 203 | 46.2 / 42.3 / 115.4 | 11.0 | 105.6 | 0 |
| arena on | r2 | 213 | 43.5 / 44.6 / 87.4 | 11.3 | 115.5 | 1 |
| arena off | r1 | 209 | 44.5 / 40.9 / 92.5 | 10.7 | 111.0 | 1 |
| arena off | r2 | 203 | 46.6 / 52.1 / 83.5 | 10.7 | 106.9 | 1 |

Mean tok/s 110.6 (on) vs 109.0 (off): no measurable difference (arms differ by less than the 9% spread inside the on arm). No tracebacks in any log. Raw data: `results/perf-arena-*-20261217-r{1,2}`.

## Memory-pressure PD arms (2P+2D Qwen3-32B, MEMFRAC 0.55, CONC 32, 12 min window), per-tier hits

Runs `mp-{native,kvcr,kvcratrium}-20261218-r1`, downloaded from the PVC; hit rates from `scripts/tier_hits.py` (tokens = 64 x pages, miss = `#new-token`).

| arm | reqs | out tok/s | TTFT avg / p50 / p99 (s) | ITL p50 (ms) | local HBM | kvcr DRAM | atrium peer HBM | miss | decode KV usage mean/max | retracts |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 206 | 103.5 | 101.1 / 92.4 / 224.0 | 10.5 | 0.7% | 0.0% | 0.0% | 99.3% | 0.81 / 0.99 | 0 |
| kvcr | 209 | 99.5 | 101.1 / 104.4 / 180.6 | 10.4 | 0.0% | 0.7% | 0.0% | 99.8% | 0.78 / 1.00 | 0 |
| kvcr+atrium | 120 | 58.3 | 64.3 / 58.4 / 132.9 | 11.1 | 0.0% | 1.8% | 4.7% | 94.9% | 0.81 / 0.98 | 0 |

Findings (single run per arm, no repeats):
- No arm shows a gain. Native and kvcr are equal within noise (103.5 vs 99.5 tok/s); all three arms are prefill/transfer-bound (decode runs about 1 request at a time, TTFT about 100 s), and 94.9-99.8% of prompt tokens miss every tier.
- Atrium peer HBM serves 4.7% of tokens (88 admits, 7 hits, 6512 hit blocks), but that arm completed only 120 requests: aiperf's benchmark_duration is 364 s of the 720 s window and decode logs show KV-transfer aborts ("Aborted by AbortReq") starting at 00:15, about 4.5 min in. Its throughput is therefore a stall/abort result, not a measured steady state. Diagnosis from the logs: the first prefill-side failures are "timed out after 300.0s in KVPoll.Bootstrapping" (00:18), i.e. requests accepted around 00:13 never got a decode slot. Decode token usage sat at 0.70-0.84 with 7-27 `#prealloc-req` pending and one running request, so the decode KV pool (MEMFRAC 0.55) could not pre-allocate and bootstrap waited out the 300 s timeout; the router also logged repeated health-check failures for one worker from 00:11. This is decode-pool exhaustion under the memory-pressure setting, not an atrium transfer error (prefill atrium stats show load_batches_failed 0), but the atrium arm degraded far more than native/kvcr and the arms are not comparable until it is rerun with a decode-side KV budget that avoids the 300 s timeout.
- aiperf reports no request errors in any arm; native/kvcr show 13/5 abort lines concentrated at window end, kvcr+atrium shows 74 spread over the run.

## Miniature of the Race-F comparison: sizing (offline, `scripts/size_sim.py`, `scripts/trace_stats.py`)

Reference: `the Race-F reference deployment` (`deploy/sglang/race_f`). Its atrium arm keeps finished-turn KV at rest on the decode GPUs plus host arenas (pool about 12 TB against a 10 TB live set, so a session's prefix survives about 330 s and the hit rate is about 95%). Its baseline is SGLang PD with HiCache on prefill. The client is aiperf on the same weka trace with real pacing (`--trace-idle-gap-cap-seconds 300`, trajectory start ratio 0.25-0.75, per-lane warmup).

Why the memory-pressure runs above could not show a gain, from the logs and the trace:
- Prefill KV capacity at `MEMFRAC 0.55` is 145,536 tokens per GPU (2,274 blocks of 64 tokens, 16 MiB each); one weka session is about 45k tokens, so a prefill GPU holds about 3 sessions while 16-32 lanes were active. Real local radix hit was 0.7% (1 of 309 prefill batches had cached tokens), although later turns of a session extend the previous turn by about 1k tokens.
- Those runs used `--ignore-trace-delays` (back-to-back turns), unlike Race F.
- Measured prefill rate is about 8.2k tok/s per GPU (16384-token chunks in about 2 s), so each full miss costs about 5 s per 45k tokens.

Trace (219 files, 196 usable after truncating at the first request above 120k tokens): 10,135 requests, input p50 110k / p90 395k tokens over all turns, idle gap p50 3 s / p99 236 s, intra-trajectory block-reuse ceiling 98%.

Sim (3 seeds, 40 min window after 10 min warm-up, sticky routing, LRU, capacities in blocks; hit radix-only -> radix+pool, %):

| setup | pool blocks | L8 | L16 | L24 | L32 |
|---|---|---|---|---|---|
| 2P+2D MEMFRAC 0.55, no host arena | 3,411 | 65->84 | 52->76 | 50->75 | 47->74 |
| 2P+2D MEMFRAC 0.55, 64 GiB host arena | 7,507 | 67->97 | 57->97 | 55->98 | 52->98 |
| 2P+2D MEMFRAC 0.8, 64 GiB host arena | 11,746 | 94->98 | 94->99 | 95->99 | 95->99 |

At MEMFRAC 0.8 the prefill radix alone already holds the live set, so there is nothing for atrium to win; at MEMFRAC 0.55 with the arena the pool covers the live set and radix does not. The sim assumes sticky routing and no queueing, so it overstates radix-only hit (real native run: 0.7%); the first miniature run calibrates it.

Planned miniature: 2P+2D TP1 Qwen3-32B, MEMFRAC 0.55, 24 lanes, real pacing, warmup 4 per lane, 2100 s window (`scripts/run_pd2.sh`, `scripts/mini_driver.sh`). Phase 1: native vs atrium-only (hit curve, tok/s, TTFT). Phase 2 only if atrium wins: kvcr-only and kvcr+atrium on the Dynamo stack.

## Memory-pressure rerun at CONC=8 (`mp-*-20261218-r2`, MEMFRAC 0.55, 600 s window, single run per arm)

| arm | reqs | out tok/s | TTFT avg / p50 / p99 (s) | local HBM | kvcr DRAM | atrium peer HBM | miss | errors |
|---|---|---|---|---|---|---|---|---|
| native | 137 | 65.8 | 32.6 / 27.8 / 73.7 | 8.8% | 0.0% | 0.0% | 91.2% | 0 |
| kvcr | 133 | 67.0 | 33.5 / 37.7 / 74.9 | 23.8% | 0.5% | 0.0% | 75.7% | 0 |
| kvcr+atrium | 109 | 47.9 | 27.1 / 26.5 / 73.2 | 30.7% | 0.1% | 9.3% | 59.8% | 2 |

Lower concurrency raised every tier's hit rate (local radix 0.7% -> 8.8-30.7%) and cut TTFT by about 3x. kvcr+atrium has the highest combined hit (40.1% vs 8.8% native) and the lowest TTFT p50, yet completed the fewest requests (109 vs 137/133) and logged 2 errors plus KV-transfer failures again, so its tok/s is lower. The atrium arm's throughput deficit with a better hit rate points at a transfer/decode-side problem in that arm, not at cache effectiveness; it still needs root-causing before any gain can be claimed. The single-run native vs kvcr difference (65.8 vs 67.0) is within noise.

## Miniature phase 1 (`mini-{native,atrium}-20261218-m2`): atrium-only vs native, CONC 24, 2P+2D, MEMFRAC 0.55

| arm | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM hit | atrium peer hit | miss |
|---|---|---|---|---|---|---|---|
| native | 478 | 0 | 78.1 | 104.5 / 221.2 | 0.1% | - | 99.9% |
| atrium-only | 136 | 770 | 18.7 | 76.5 / 182.2 | 0.0% | 7.1% | 92.9% |

Not a valid atrium win. Findings:
- Native radix hit is 0.1%, far below the sim's 47-67%: the sglang router is not cache/session-aware, so a session's turns scatter across the 2 prefill GPUs and 3-session-sized radix thrashes. The sim assumed sticky routing.
- Atrium arm: only 19 hits in 183 admits; errors are 300 s `KVPoll.WaitingForInput` timeouts and router health-check failures from 03:21 on; prefill0 shows `gate_held` 16-17 of 20-39 gate checks (atrium prefill gate holding requests). Decode pool usage mean 0.80.
- Next: add session-sticky routing for both arms and root-cause the prefill gate holds / WaitingForInput timeouts before any rerun.

## Miniature phase 1, rerun m3 (`mini-{native,atrium}-20261218-m3`): DMEMFRAC 0.88, CONC 12, 1500 s window

| arm | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM hit | atrium peer hit | miss |
|---|---|---|---|---|---|---|---|
| native | 383 | 0 | 83.4 | 35.7 / 79.0 | 6.8% | - | 93.2% |
| atrium-only | 157 | 12 | 34.8 | 14.7 / 112.2 | 0.0% | 26.0% | 74.0% |

- Per request atrium is clearly better (hit 26% vs 6.8%, TTFT p50 14.7 s vs 35.7 s, latency p50 20 s), atrium service: 82 hits / 345 admits, 76.8k hit blocks.
- But total requests are 2.4x lower: 35 `timed out after 300 s` lines (23 `KVPoll.Bootstrapping`, 12 `WaitingForInput`) with decode usage only ~0.15, so each stuck request pins a lane for 300 s. Enlarging the decode pool (m2 -> m3) did NOT remove the stalls: the earlier pool-exhaustion diagnosis is incomplete.
- Open: why decode never hands KV indices to prefill for some requests in the atrium arm (prefill never gets them = decode side stalls after atrium admit/claim). Suspect the atrium gen-side claim/prealloc path; no evidence yet. Not a valid win until the stalls are gone.

## m4 (`mini-atrium-20261218-m4`): atrium-only with `gen_watermarks=0.35,0.45`, CONC 12, 900 s window

270 reqs, 0 errors, 96.3 out tok/s, TTFT p50/p99 30.9/80.8 s, atrium peer hit 18.0% (miss 82.0%), 69 hits / 230 admits, no 300 s timeouts.
Diagnosis behind it: in m3 decode usage was 0.83-0.99 with 1-2 running requests (native ~0.15) and atrium gen `shortfalls`/`deficits` kept growing (~35k) while only ~32k pages were dropped, so at-rest KV held by atrium starved decode pre-allocation (prefill never got KV indices -> 300 s timeouts). Raising the watermarks removed the stalls. Window differs from m3 native (900 s vs 1500 s): a same-window native/atrium pair (m5) follows.

## m5 (`mini-{native,atrium}-20261218-m5`): same-window pair, CONC 12, 900 s, DMEMFRAC 0.88, `gen_watermarks=0.35,0.45`

| arm | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM hit | atrium peer hit | miss |
|---|---|---|---|---|---|---|---|
| native | 241 | 0 | 83.1 | 40.0 / 93.7 | 8.9% | - | 91.1% |
| atrium-only | 255 | 0 | 89.2 | 33.0 / 83.3 | 0.0% | 16.7% | 83.3% |

Atrium-only vs native: +7% tok/s, +6% requests, TTFT p50 -17%, miss 91.1% -> 83.3%, zero errors/timeouts. m4 (same config, atrium only) gave 96.3 tok/s, TTFT p50 30.9 s, so the direction repeats (2 atrium runs vs native 83.1 / 83.4). Gain is modest: the hit rate is only 17%, far below the sim (97%), because prefill radix thrash + decode pool pressure dominate at this size; Race-F's +26-40% needs the pool to cover the live set.

## m6 (`mini-{kvcr,kvcratrium}-20261218-m6`): kvcr and kvcr+atrium, same config as m5 (CONC 12, 900 s, DMEMFRAC 0.88, `gen_watermarks=0.35,0.45`)

SGLang router (not Dynamo): kvcr peer-DRAM hints are NOT exercised, only kvcr local DRAM.

| arm | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM | kvcr DRAM | atrium peer HBM | miss |
|---|---|---|---|---|---|---|---|---|
| native (m5) | 241 | 0 | 83.1 | 40.0 / 93.7 | 8.9% | - | - | 91.1% |
| atrium-only (m5) | 255 | 0 | 89.2 | 33.0 / 83.3 | 0.0% | - | 16.7% | 83.3% |
| kvcr | 259 | 0 | 90.7 | 34.6 / 82.2 | 13.9% | 0.3% | - | 85.8% |
| kvcr+atrium | 258 | 1 | 90.9 | 35.2 / 80.5 | 14.1% | 0.1% | 10.2% | 75.5% |

- All three non-native arms are +7-9% tok/s and 12-18% lower TTFT p50 than native (single runs; noise ~8%): they are statistically indistinguishable from each other on throughput/TTFT.
- kvcr+atrium has the lowest miss (75.5% vs 85.8% kvcr, 83.3% atrium) but no extra throughput or TTFT gain: tiers add up in hit rate (local 14.1 + atrium 10.2 + kvcr 0.1) yet the run is paced by trace idle gaps at CONC 12, so tok/s does not follow hit rate. 1 error in the kvcr+atrium arm not investigated; no 300 s timeouts.
- kvcr's DRAM tier contributes ~0 here (0.1-0.3%): prefill radix (0.55 MEMFRAC) already holds what DRAM would, and without Dynamo hints there are no peer-DRAM hits.
- Not shown: a combined gain. Next lever is a larger live set (higher CONC with a big enough pool) and Dynamo-router run.

- m6 kvcr+atrium error root cause (partial): prefill1 logged `External linker load failed; aborting 1 request(s)` at 07:16:15 and decode then failed that request's transfer (`Aborted by Abort`); client got a 500. This is the known PD-prefill case with no recompute fallback (design doc section 8). Which child's load failed (kvcr or atrium) is not identifiable from the logs: atrium `load_errors` counter and kvcr telemetry gave no distinguishing line. 1 of 258 requests.

## m7: 2P+2D TP1, Qwen3-32B, CONC24 DUR900 WARM300, decode 0.88 / wm 0.35,0.45 (raw in results/mini-*-20261218-m7)

| arm | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM | kvcr DRAM | atrium peer HBM | miss |
|---|---|---|---|---|---|---|---|---|
| native | 311 | 0 | 107.8 | 65.2 / 154.3 | 0.9% | - | - | 99.1% |
| atrium-only | 339 | 0 | 120.8 | 61.5 / 150.4 | 0.0% | - | 10.1% | 89.9% |
| kvcr | 303 | 0 | 108.7 | 77.2 / 161.6 | 7.7% | 0.2% | - | 92.1% |
| kvcr+atrium | 313 | 2 | 107.7 | 73.0 / 136.7 | 2.1% | 0.3% | 7.8% | 89.8% |

- atrium-only is +12% tok/s vs native (single run, ~8% noise); kvcr and kvcr+atrium are not distinguishable from native on throughput.
- kvcr+atrium has the lowest miss with kvcr but no throughput gain; its local-HBM hit drops (2.1% vs kvcr 7.7%) because atrium serves part of the prefix from a peer instead. Its 2 errors are not yet root-caused.
- kvcr peer-DRAM hits are 0.0% in every arm: no Dynamo router (KV hints) in this miniature, so kvcr pooling is not exercised across workers.

### m7 error root-cause note
- kvcr+atrium: 3 `External linker load failed; aborting 1 request(s)` lines on prefill workers (3 client 500s: `Decode transfer failed ... KVTransferError`). kvcr-only had 1 of the same line (prefill1), atrium-only 0. In 2 of the 3 kvcr+atrium cases the previous `CompositeLinker stats` shows only `wins.KVCRDirectLinker` (no atrium win), and atrium's own `load_errors`/`load_batches_failed` stayed 0, so the failures are not attributable to atrium; they come from the kvcr local-fill path (no recompute fallback in PD prefill aborts the request). Open item: kvcr-side cause of the local_fill failure, and a recompute fallback in PD prefill.

## c32: Dynamo PD 2P+2D TP1, kvcr-only vs kvcr+atrium, CONC32 DUR900 (pod r10; raw results/dynpd-*-20261218-c32-r{1,2}; script scripts/dyn_c32_driver.sh)

| run | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM | kvcr DRAM local / peer | atrium peer HBM | miss |
|---|---|---|---|---|---|---|---|---|
| kvcr-only r1 | 344 | 15 | 129.2 | 88.5 / 124.7 | 3.6% | 0.3% / 0.0% | - | 96.1% |
| kvcr-only r2 | 351 | 10 | 137.6 | 91.1 / 118.3 | 2.5% | 0.3% / 0.0% | - | 97.2% |
| kvcr+atrium r1 | 344 | 19 | 129.9 | 86.5 / 131.5 | 5.4% | 0.3% / 0.0% | 0.0% (2 of 366 admits) | 94.3% |
| kvcr+atrium r2 | 345 | 11 | 130.0 | 87.1 / 136.7 | 2.5% | 0.3% / 0.0% | 0.0% (1 of 358 admits) | 97.2% |

- Mean tok/s: kvcr-only 133.4, kvcr+atrium 130.0 (-2.6%): no difference. Both arms are prefill-saturated (TTFT p50 ~87-91 s at conc32).
- Under the Dynamo kv router atrium hits almost nothing (1-2 admits of ~360): the router already co-locates a conversation on the prefill that holds it, so cross-worker HBM pooling has nothing to add; kvcr peer DRAM also stays 0.0%. The router, not the cache, is what captures reuse in this layout.
- Errors (10-19 of ~350 per run) occur in both arms, so they are not atrium-caused.

## c32 spread routing (DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT=0): Dynamo PD 2P+2D TP1, CONC32 DUR900 (pod r10; r1 only, r2 not run: paused at the user's request; script scripts/dyn_spread_c32_driver.sh)

| run | reqs | errors | out tok/s | TTFT p50 / p99 (s) | local HBM | kvcr DRAM local / peer | atrium peer HBM | miss |
|---|---|---|---|---|---|---|---|---|
| kvcr-only r1 | 354 | 0 | 135.1 | 92.6 / 122.9 | 0.0% | 0.2% / 0.0% | - | 99.9% |
| kvcr+atrium r1 | 354 | 0 | 140.2 | 92.0 / 123.0 | 0.0% | 0.4% / 0.0% | 0.0% (1 of 355 admits) | 99.9% |

- With conversations spread, local radix hits drop to 0% and everything misses (99.9%): at conc32 each worker's HBM turns over before a conversation returns. Atrium still hits only 1 of 355 admits and kvcr peer DRAM stays 0.0%, so pooling recovers almost nothing; +3.8% tok/s is noise (single pair).
- Not run: r2 of each arm (user paused the pending tests).

## m8: GB200 five-arm comparison (raw in results/mini-*-20261222-m8-*)
Setup: 4x GB200 node (arm64), Qwen3-32B bf16, page 64, 2P+2D TP1 (one GPU per worker), PD-disaggregated, aiperf agentic trace CONC24 DUR900 WARM300, decode mem fraction 0.88 / watermarks 0.35,0.45. The router sends no kv hints, so kvcr peer-DRAM cannot hit. Arms: `native` (no external cache), `kvcr` (kvcr only; runs inside the composite wrapper with one kvcr child), `atrium` (atrium only), `kvcratrium` (both), `kvcratrium_nooff` (both, kvcr lookup-only via `COMPOSITE_PRIMARY_OFFLOAD=0`). 3 valid runs per arm. The atrium, kvcratrium and nooff arms ran first with arm order rotated; the native and kvcr baselines ran afterwards (native r2 failed on a router port conflict, all requests errored, and was replaced by native r4), so node drift is possible.

Cache sizes: HBM KV pool per prefill worker 162,880 tokens (about 40 GB), per decode worker 410,944 tokens (about 100 GB); kvcr `dram_size_gb` 64 on each prefill worker; atrium host arena 48 GiB pinned (one NIC), decode arena 32 GiB.

Performance (mean of 3 runs; times in s, ITL = TPOT in ms):

| arm | out tok/s r1 / r2 / r3 (r4 for native) | mean | TTFT p50 | TTFT p90 | TTFT p99 | E2E p90 | E2E p99 | ITL p50 | ITL p90 | ITL p99 |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 115.8 / 115.0 / 115.8 | 115.5 | 63.3 | 111.3 | 144.0 | 115.6 | 152.1 | 9.8 | 14.0 | 16.5 |
| kvcr only | 121.1 / 123.3 / 121.9 | 122.1 | 63.4 | 105.1 | 134.3 | 109.7 | 139.9 | 9.7 | 14.1 | 16.9 |
| atrium only | 110.0 / 127.2 / 127.3 | 121.5 | 62.3 | 111.8 | 143.6 | 117.3 | 148.1 | 10.3 | 15.1 | 18.5 |
| kvcr + atrium | 129.8 / 129.1 / 129.2 | 129.4 | 61.5 | 100.3 | 120.7 | 106.1 | 130.3 | 10.8 | 15.2 | 18.9 |
| kvcr + atrium, kvcr lookup-only | 120.2 / 133.1 / 126.1 | 126.5 | 60.7 | 99.4 | 122.8 | 105.5 | 129.1 | 10.2 | 14.7 | 18.5 |

Share of prompt tokens served per tier (%, mean of 3 runs; local HBM = cached tokens minus kvcr and atrium tokens):

| arm | local HBM | kvcr DRAM (local) | kvcr DRAM (peer) | atrium peer HBM | miss |
|---|---|---|---|---|---|
| native | 2.2 | 0 | 0 | 0 | 97.8 |
| kvcr only | 2.0 | 0.2 | 0.0 | 0 | 97.8 |
| atrium only | 0.0 | 0 | 0 | 8.9 | 91.1 |
| kvcr + atrium | 4.0 | 0.3 | 0.0 | 9.7 | 86.0 |
| kvcr + atrium, kvcr lookup-only | 0.4 | 0 | 0 | 8.8 | 90.9 |

Observations:
- kvcr + atrium has the highest throughput: 129.4 vs native 115.5 (+12%), kvcr only 122.1 (+6%), atrium only 121.5 (+6%). Its three runs (129.1-129.8) sit above every native run (115.0-115.8); the other arms overlap each other more (atrium only has a cold first run at 110.0; lookup-only spans 120.2-133.1). Baselines ran after the other arms, so drift is not excluded.
- Median TTFT and ITL are at parity in all arms (TTFT p50 60.7-64; ITL p50 9.7-10.8 ms). Atrium arms run about 0.5-1 ms higher ITL.
- Tails: kvcr + atrium TTFT p99 120.7 vs native 144.0 (-16%), kvcr only 134.3 (-10%); E2E p99 130.3 vs 152.1 (-14%) and 139.9 (-7%). kvcr only is also slightly better than native at p90/p99. The lookup-only arm has the same tails as kvcr + atrium, so the gain does not need kvcr's write-through offload. p99 rests on the slowest 3-4 of about 350 requests per run, so tails are suggestive, not established.
- Tier hits: native hits about 2% (local radix only); kvcr only adds 0.2% from DRAM; atrium adds 8-10% peer-HBM hits; the combination also raises local-HBM hits (4.0%) and misses least (86.0%). The 64 GB kvcr DRAM pools are almost unused (0.3% of tokens): this trace has little same-worker reuse beyond HBM. kvcr peer-DRAM is 0.0% in every arm because the router sends no hints.
- One aiperf error in kvcr + atrium r2; no tracebacks. Native r2 is excluded (router port conflict, 197/197 requests failed).
- Conclusion: kvcr + atrium is the best arm here (+12% throughput over native, about 14-16% lower p99 latency), median TTFT and TPOT are unchanged. Remaining uncertainty: baselines not interleaved with the other arms, 3 runs per arm, and tail percentiles.

## m9: GB200 five-arm comparison at reduced concurrency (raw in results/mini-*-20261222-m9-*, investigation in results/mini-*-20261223-inv*)
Setup as m8 (4x GB200 node, Qwen3-32B bf16, 2P+2D TP1, page 64, decode mem fraction 0.88 / watermarks 0.35,0.45, same cache sizes) but CONC 5 (not 24), DUR 900, so queueing no longer dominates. Native calibration of CONC against TTFT p50: CONC3 0.6 s, CONC4 0.8 s, CONC5 3.2 s, CONC6 13.5 s (saturation cliff between 5 and 6). 3 counted runs per arm, one run per arm on each of three nodes (round 1/2/3 = three different pods); atrium-only also had a cold first run (TTFT p50 6.1 s, 62.5 tok/s), excluded from the means.
Protocol confound: native and atrium-only used a 300 s duration warmup; the kvcr-family arms were rerun after aiperf's warmup-to-profiling handoff stalled (zero profiled requests when warmup ends with no request in flight) and use a fixed 87-request warmup. The investigation below shows this does not explain the differences.

Mean of 3 runs (times s, ITL ms):

| arm | out tok/s | TTFT p50 | p90 | p99 | E2E p90 | E2E p99 | ITL p50 | p90 | p99 | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 65.5 | 2.9 | 11.8 | 21.1 | 18.7 | 26.7 | 13.3 | 15.4 | 17.5 | 0 |
| kvcr only | 65.0 | 1.2 | 7.2 | 10.6 | 14.2 | 22.7 | 13.5 | 16.6 | 18.7 | 4 |
| atrium only | 62.7 | 6.0 | 14.6 | 21.0 | 20.7 | 27.6 | 12.8 | 15.2 | 17.4 | 0 |
| kvcr + atrium | 66.4 | 1.0 | 5.5 | 10.0 | 12.5 | 23.2 | 13.6 | 15.9 | 19.1 | 3 |
| kvcr + atrium, kvcr lookup-only | 66.3 | 1.0 | 9.2 | 17.7 | 14.8 | 26.3 | 13.4 | 15.5 | 17.6 | 0 |

Per-run TTFT p50: native 3.4/1.8/3.6; kvcr 1.24/1.10/1.14; atrium-only 4.3/7.0/6.7; kvcr+atrium 1.0/0.98/1.02; lookup-only 0.99/1.02/1.03. Only native reached the 3-4 s target band; atrium-only is above it and the kvcr-family arms below it. Errors are "Decode transfer failed" (kvcr 3,0,1; kvcr+atrium 2,0,1), too few to move TTFT p50.

Share of prompt tokens per tier (%, mean of 3 runs; local HBM = cached minus kvcr and atrium tokens, clamped at 0, so approximate in atrium arms; kvcr DRAM counters read 0 in all arms, so any DRAM-restored tokens in kvcr arms are folded into local HBM):

| arm | local HBM | kvcr DRAM | atrium peer HBM | miss |
|---|---|---|---|---|
| native | 57.3 | 0 | 0 | 42.7 |
| kvcr only | 79.6 | 0 | 0 | 20.4 |
| atrium only | 0.0 | 0 | 42.8 | 57.2 |
| kvcr + atrium | 72.9 | 0 | 11.7 | 15.4 |
| kvcr + atrium, lookup-only | 56.3 | 0 | 18.0 | 25.7 |

Observations:
- Throughput is within about 6% across arms (62.7-66.4 tok/s): at this load the system is arrival-limited, so the arms differ in latency, not throughput.
- kvcr only and kvcr + atrium cut TTFT p50 from 2.9 s to 1.0-1.2 s and p99 from 21.1 s to about 10 s; kvcr + atrium has the lowest p90. Lookup-only keeps the p50 gain but loses part of the p90/p99 gain.
- Correction to m8: there the arms looked at parity because queueing (TTFT p50 about 60 s) hid prefill differences.
- atrium only is worse than native (TTFT p50 6.0 vs 2.9 s, -4% tok/s); ITL is not worse, so the cause is prefill.

### Investigation: why atrium-only is slower than native (24 runs, 4 fresh GB200 pods)
Interleaved runs with the fixed 87-request warmup everywhere, order flipped between the two pods of a pair; CONC 4 (away from the cliff): native/atrium on two nodes, 3 runs each per arm per node; CONC 5: native, kvcr-only, atrium-only on two nodes, 2 runs each per node.

| CONC | arm | runs | TTFT p50 mean | p90 | out tok/s |
|---|---|---|---|---|---|
| 4 | native | 6 | 1.25 | 8.4 | 34.8 |
| 4 | atrium only | 6 | 1.78 | 12.0 | 34.6 |
| 5 | native | 4 | 2.41 | 10.6 | 65.5 |
| 5 | atrium only | 4 | 6.08 | 16.5 | 61.9 |
| 5 | kvcr only | 4 | 1.10 | 7.2 | 65.9 |

- The gap holds on every node and with the same warmup, so it is not a node or protocol artifact; it is smaller at CONC 4 and large near the cliff, where extra prefill becomes queueing. The kvcr-only advantage also holds under the same warmup.
- Prefill logs (same pod, CONC 5): cached tokens per prefilled sequence native 16.7k, atrium-only 7.7k, kvcr-only 29.1k; new tokens per sequence 10.4k / 11.8k / 7.3k; atrium-only runs more prefill batches (767 vs 600) with higher queue (mean 0.26 vs 0.14). Large-batch prefill throughput is similar (8.3-9.1k tok/s). Same pattern at CONC 4 (cached 11.0k vs 14.3k).
- So atrium-only reuses less prefix locally than native and its peer hits do not fully compensate, producing 25-45% more prefill work (earlier m9 logs: 9.0-10.1M vs 6.6-8.1M new tokens per run). The mechanism (atrium eviction/demotion policy such as evict_global and gen_demote_targets, or routing) is not yet isolated.
- Scripts: scripts/gb_m9.sh, gb_m9_round.sh, m9_keepalive.sh, gb_inv.sh (CONC 4), gb_inv5.sh (CONC 5).


## m9 root cause: atrium-only TTFT above native (raw in results/mini-*-20261223-inv*; per-worker #new-token/#cached-token from prefill logs)

Cause 1 confirmed: with the default `ATRIUM_SGL_P_RETAIN=0` atrium's `around_match` sets `skip_radix_cache_insert`, so SGLang's local radix tree keeps nothing on prefill and every reuse has to come from atrium peers. Then one prefill worker does 85-90% of all prefill compute (new tokens per worker, atrium-only, CONC 5: 8.4M/1.4M, 8.8M/1.1M, 8.2M/0.9M, 8.7M/1.2M) while the other serves cached load and never hits locally. Arm `atrium_retain` (`ATRIUM_SGL_P_RETAIN=1`, atrium as a lookup/load tier behind the local tree) balances them (1.2M/3.2M, 0.8M/3.3M new tokens) and removes the TTFT penalty.

| arm | CONC | runs | TTFT p50 (s) | TTFT p90 (s) | tok/s |
|---|---|---|---|---|---|
| native | 5 | 4 | 1.6-3.4 | 10.1-11.3 | 64.0-66.9 |
| kvcr-only | 5 | 4 | 1.06-1.14 | 6.9-7.7 | 65.1-66.8 |
| atrium-only (retain=0) | 5 | 6 | 4.0-6.9 | 15.0-17.3 | 60.4-63.9 |
| atrium-only retain=1 | 5 | 2 | 0.98, 0.99 | 10.3, 7.8 | 66.6, 65.3 |
| native | 4 | 6 | 0.98-1.76 | 7.4-10.2 | 33.9-36.1 |
| kvcr-only | 4 | 1 | 0.99 | 4.9 | 34.4 |
| atrium-only (retain=0) | 4 | 6 | 1.35-2.48 | 9.0-14.9 | 33.2-35.4 |
| atrium-only retain=1 | 4 | 3 | 0.72, 0.80, 0.80 | 6.5-7.4 | 34.7-35.2 |
| kvcr+atrium | 4 | 1 | 0.85 | 2.0 | 36.0 |
| kvcr+atrium lookup-only (`kvcratrium_nooff`) | 4 | 2 | 0.97, 0.87 | 6.6-7.4 | 34.6-34.8 |

- kvcr+atrium is not slow because the kvcr linker is first in the composite and keeps the local radix tree, so the retain problem never applies.
- Cause 2 (second prefill worker never joins the atrium service because `--expect 4` is one short of 2 ctx + 2 gen + host daemon) is still open; the EXPECT=5 rerun is recorded below once finished.
- Harness bug found: `scripts/stack_pd_tp2.sh` passed the kvcr JSON linker config through an unquoted `$(...)`, so TP2 kvcr and kvcr+atrium arms died at argument parsing (`invalid loads value`) in the first c8 round. Fixed with an argv array.
- TP2 native (1P+1D attn-dp, 4 GPUs): CONC 3 p50 0.59 s; CONC 6 0.73 s, 83.3 tok/s; CONC 8 1.11 and 1.65 s, 140-142 tok/s (p90 7.9-9.3); CONC 10 7.28 s, 153.7 tok/s. CONC 8 sits below the 3-4 s band; 9 would be the next step.

### Root-cause update (cause 2 confirmed) and TP2 integrated results

- **Cause 2 confirmed.** `stack_pd_atrium2_arena.sh` started `atrium.service --expect 4` while an atrium stack has 5 members (2 ctx + 2 gen + the host daemon). The fifth member said hello late and got no sources, so one prefill worker was cut off from atrium. With `EXPECT=5` (retain still off), atrium-only at CONC 5, two runs (`mini-atrium-20261223-inv5-x6-{1,2}`): TTFT p50 1.30 / 1.29 s, p90 2.25 / 1.95 s, 65.1 / 65.8 tok/s, new prefill tokens balanced (570k/555k and 381k/429k per worker), cached 8.1M-8.6M per worker. Same load before the fix: p50 4.0-6.9 s, p90 15-17 s. This is the best TTFT of any CONC 5 arm (native p50 1.6-3.4 s, p90 about 10 s; kvcr-only 1.1 s / 7 s).
- Fix: the script now defaults `--expect` to 4 + `HOSTD` (5 with the host daemon). Earlier m8/m9 atrium-only and kvcr+atrium numbers were measured with one prefill worker cut off; corrected reruns are listed below.
- Cause 1 (retain) still holds on its own at CONC 4/5 but is secondary once both workers are in the service.
- **TP2 attention-DP, 1P+1D on 4 GPUs, CONC 8** (`tp2-*-20261223-c8-*`): native 1.11 / 1.65 s p50, 7.9 / 9.3 s p90, 140.5 / 141.8 tok/s; kvcr-only 1.79 / 2.10 s, 9.5 / 9.6 s, 141.4 / 141.7 tok/s; kvcr+atrium 1.03 / 0.87 s, 6.4 / 4.7 s, 147.2 / 148.2 tok/s (all four TP ranks per worker joined atrium: `ready: loc 0..3`). kvcr+atrium prefill computes 2.2-2.7M new tokens against 5.2-5.5M for native/kvcr-only.
- Fixed `scripts/stack_pd_tp2.sh` (kvcr JSON config as an argv array); first TP2 kvcr round failed on that quoting only.

### Corrected kvcr+atrium at CONC 5 (`EXPECT=5`), and the executed pair C trace

Two runs (`results/mini-kvcratrium-20261223-inv5-x7-{1,2}`): TTFT p50 0.98 / 0.94 s, p90 2.03 / 2.23 s, 67.7 / 67.3 tok/s, new prefill tokens 252k/350k and 344k/308k per worker (cached 7.7M-9.0M each). Tier hits of prompt tokens (run 1 / run 2): local HBM 60.3 / 64.3 %, kvcr DRAM 0 / 0 (counters), atrium peer HBM 36.2 / 31.9 %, miss 3.5 / 3.8 %. Earlier m9 (one prefill worker cut off): kvcr+atrium p50 1.0 s, p90 5.5 s, 66.4 tok/s, miss 15.4 %; native p50 2.9 s, p90 11.8 s, miss 42.7 %.

Executed pair C (atrium-kvcr-sglang, from these runs): prefill workers launched with `--unified-cache-external-linker-backend kvcr` plus the `"atrium": {"service": ...}` block and env `ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=... ATRIUM_SGL_COMPOSITE=1`; decode workers with `ATRIUM_ROLE=gen`. Observed control flow in the logs of run x7-1: `atrium-svc listening ... (expect 5 workers)`; host daemon `ready: node 0 ... 48.0 GiB`; each ctx `ready: loc 0|1, 4 gpu locations, 3 arenas` with `capabilities ... engaged: ATRIUM_SGL_COMPOSITE...`; `ATRIUM_PROBE_DONE ok=5 fail=0` on ctx0. Data flow measured by the atrium service: 308 admits, 250 hits (257,973 hit blocks), 306 prefills, 268 claims, 0 moves. The kvcr linker is first in the composite and keeps the local tree (60-64 % local hits); atrium serves cross-worker prefix (32-36 %), so each token is served by exactly one provider.

### Output equality and failure injection (2P+2D TP1, 24 greedy requests: 6 long prefixes x 4 asks; `results/eq-*`, scripts `eq_client.py`, `eq_run.sh`)

Method: temperature 0, seed 1, 48 output tokens, round 1 (cold), round 2 (same requests shuffled, cache hits), optional round 3 after SIGKILL of prefill worker 2. Metric: mean fraction of the output that is a common prefix between two runs (1.0 = identical).

- Native vs native (two runs): 0.90 / 0.89 (rounds 1 / 2); the stack is not bit-deterministic, so the noise floor is about 0.9.
- kvcr-only vs native: 0.90-0.93 / 0.88-0.94, at the noise floor.
- kvcr+atrium vs native: 0.60-0.70 / 0.56-0.62. Split by request: the first ask per prefix (cold, no reuse) matches native at the noise floor (0.88); asks that reuse the cached prefix diverge much sooner (0.51-0.61 versus 0.90 native-native, 0.90 kvcr-only). kvcr+atrium run-to-run: 0.84 / 0.75.
- So with atrium in the stack, outputs of prefix-reuse requests differ from native more than run-to-run noise. All responses are coherent and complete (0 errors in every round), and the cause is not yet isolated: it may be numeric (different prefill chunking when a prefix is loaded from a peer, which changes bf16 results) or a real KV mismatch in the atrium load path. Not claimed as equal to native; an isolating check is to compare per-token logprobs for a reused prefix against a recomputed one.
- Failure injection: with kvcr+atrium, after rounds 1 and 2, prefill worker 2 was killed with SIGKILL and the 24 requests were resent: 24 of 24 completed with 0 errors via the surviving prefill worker, round took 158.5 s versus 17.9 s before the kill (the router waited on the dead worker), outputs matched the pre-kill round for 23 of 24 requests.

Logprob follow-up (`results/eqlp-*`, same prompts, `logprobs` on; round 2): mean absolute difference of the first three token logprobs between runs. Cold asks (no reuse): native vs native 0.0001, native vs kvcr+atrium 0.0037. Prefix-reuse asks: native vs native 0.0013, native vs kvcr+atrium 0.025-0.026 (about 20x the noise floor, n = 18 per pair). Common-prefix fraction of reuse asks in round 1: native vs native 0.91, native vs kvcr+atrium 0.59. Reading: the difference is small and systematic (hundredths of a nat, outputs stay coherent), not the large shifts that corrupted KV would produce; it appears only when the prefix is restored through the kvcr+atrium path. Cause still open (candidates: different prefill chunk boundaries after a restore, or a small restore mismatch); a targeted check is to compare logprobs with the restore forced off versus on for the same prompt.

Isolation of the reuse divergence (`results/eqlp-*`, arms on the same 24 prompts; mean |dlogprob| of the first three tokens against native, round 2, cold asks / reuse asks):

| arm | cold | reuse |
|---|---|---|
| native vs native | 0.0001 | 0.0013 |
| kvcr-only | 0.0006 | 0.0009 |
| atrium-only, retain off | 0.0002 | 0.0006 |
| atrium-only, retain on | 0.0004 | 0.0008 |
| kvcr+atrium (3 runs) | 0.0037 / 0.0493 / - | 0.0253 / 0.0304 / - |
| kvcr+atrium lookup-only (`COMPOSITE_PRIMARY_OFFLOAD=0`) | 0.0045 | 0.0304 |

- Neither provider alone differs from native; only the composite does, with offload on or off, so it is not the kvcr offload write path.
- The difference is concentrated, not spread: the median request differs by 0.001-0.002 nats (noise), but 9-11 of 24 requests differ by more than 0.01, the same ones in every composite run (prefix groups 2, 4 and 5; worst 0.10-0.29 nats). A fixed subset points at a deterministic path (requests that the router sends to the other prefill worker and that atrium serves), not at random nondeterminism.
- Reading the code: `CompositeLinker.lookup` calls every child's `lookup`, so atrium's lookup (ADMIT) runs even when kvcr wins, and only the winner is confirmed/loaded; candidate causes are side effects of the loser's lookup or a different restored prefix length when atrium wins. Not verified. Next step is a per-request trace of which child won and how many pages it restored for the 9-11 requests, compared with their logprob differences.
- Status: functional (0 errors, coherent outputs) but not claimed equal to native for requests restored through the composite; owner of the follow-up is the composite/atrium adapter.

Per-request composite trace (`results/eqlp-kvcratrium-t1`, `COMPOSITE_TRACE=1` logs each child's lookup; sequential client, 24 round-2 requests joined to logprob differences against `eqlp-native-t1`):
- The kvcr child reported 0 pages for every request (its DRAM tier never served a lookup at these capacities); atrium won every lookup that returned anything: mostly a one-page (64-token) offer beyond the local radix hit, and for 5 requests the full 321-page prefix.
- The divergence is not tied to a restore: requests with a full 321-page atrium restore differ by 0.034-0.112 nats, requests with a one-page offer by 0.0-0.29 (in the same range as many that match exactly), and request 3.1, where both children returned nothing and the prefix came purely from the local radix tree, still differs by 0.042. 13 of 24 requests differ by more than 0.01.
- Conclusion so far: the kvcr+atrium stack changes numerics of some requests independently of what is restored (kvcr-only and atrium-only stacks do not). Candidates not yet tested: the interaction of the unified-cache path with the atrium plugin on the decode side (publish/relabel/demotion), or prefill batching differences. The restore path itself is not shown to be wrong. Open item for the atrium adapter owner; instrumentation is the `COMPOSITE_TRACE` env flag in `composite_linker.py`.

Bisection of the divergence (`results/eqlp-kvcratrium-skip{1,2}`, `COMPOSITE_SKIP_LOOKUP=AtriumLinker`: atrium still runs on prefill and decode and publishes, but the composite never calls its lookup, so it never serves a request): mean |dlogprob| against native, cold / reuse = 0.0002 / 0.0012 and 0.0002 / 0.0007, with 1 and 0 of 18 reuse requests above 0.01, the same as native vs native (0.0003 / 0.0008-0.0009, 0 above 0.01). The ordinary composite in the same session: 0.0532 / 0.0278 with 10 of 18 above 0.01. So the divergence comes from atrium actually serving requests inside the composite (its lookup, its load, or the side effects of its lookup), not from the composite wrapper, the kvcr child, atrium publishing, or the decode role. Atrium-only through its own plugin path (no composite) matched native, and `load_mode` is `layer_wise` for both children, so the suspects narrow to how the composite drives atrium's load: shared `forward_stream` taken from the primary (kvcr) child, the merged layer-done counter, and the meaning of the page counts atrium's `lookup` returns (atrium offered 1 page for most requests, 321 for some). Not yet confirmed which; this is a reproducible bug report for the composite/atrium adapter (ablation env var `COMPOSITE_SKIP_LOOKUP`, trace env var `COMPOSITE_TRACE`). Until it is fixed, the kvcr+atrium throughput and TTFT results in this document stand as measurements, but equality of outputs with native is not established for requests that atrium serves.

Second bisection (`results/eqlp-kvcratrium-skipkvcr{1,2}`, `COMPOSITE_SKIP_LOOKUP=KVCRDirectLinker`: atrium is the only child that can serve): mean |dlogprob| against native cold / reuse = 0.0004 / 0.0231 (9 of 18 above 0.01) and 0.0475 / 0.0274 (11 of 18), unchanged from the ordinary composite (0.0532 / 0.0278, 10 of 18). So kvcr's lookup does not interfere; the divergence needs atrium to serve inside the composite stack. Combined with the first bisection and the standalone arms (atrium through its own plugin path, retain on or off, matched native at 0.0006-0.0008), the remaining difference is the path itself: the composite runs on SGLang's unified radix cache with an external linker (the kvcr backend flag), whereas the standalone atrium arms use the plain radix cache with atrium's hooks. In every composite trace the kvcr child returned 0 pages, so atrium was the only provider ever to restore pages through the unified-cache external-load path, and the unified-cache restore path with any provider is therefore untested here. Next discriminating test (not run): force kvcr to serve (small HBM pool so DRAM hits happen) and compare logprobs; if kvcr-served restores diverge the same way, the issue is SGLang's unified-cache external restore, not atrium.

Third bisection, kvcr forced to serve (`results/eqbig-*`, 14 prefixes of about 20k tokens each, 56 requests per round, so the working set (about 280k tokens) exceeds the 162k-token prefill HBM pool and reuse must come from kvcr DRAM; `COMPOSITE_SKIP_LOOKUP=AtriumLinker` for the composite arm): the composite trace shows the kvcr child serving 28 requests with 321-322 restored pages (the full prefix) and 1 with 65 pages; native round 2 took 80 s versus 58-66 s with kvcr restores. Mean |dlogprob| against native (round 2, 56 requests): native vs native 0.0013 (1 above 0.01), kvcr-only 0.0012 (1), composite with kvcr serving 0.0014 (1). So full-prefix restores through the composite and SGLang's unified radix cache are numerically indistinguishable from native when kvcr serves them.

Conclusion of the three bisections: the divergence appears only when atrium serves restores inside the composite stack (atrium's lookup skipped: no divergence; kvcr's lookup skipped: divergence unchanged; kvcr serving restores: no divergence; atrium through its own plugin path on the plain radix cache: no divergence). The suspect is therefore the way the atrium prefill linker loads into the unified radix cache (the device indices it is handed, its read fence against the forward stream the composite takes from the kvcr child, or its one-page tail offers), not SGLang's unified-cache restore, not kvcr and not the composite wrapper. Repro: `scripts/eq_run_lp.sh kvcratrium NAME` against `native`, with `COMPOSITE_TRACE=1`; fix owner: the atrium SGLang adapter (`atrium/adapters/sglang/prefill.py`, `AtriumLinker.load`).
