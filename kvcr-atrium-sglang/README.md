# kvcr + atrium on SGLang (HBM + DRAM KV pooling)

atrium pools KV in GPU HBM (one main copy per block, prefill/decode disaggregated); kvcr pools KV in host DRAM (multiple copies, router hints).
This folder records how the two were combined for SGLang, how the combination was tested, and what was measured.

## Contents
| Path | What |
|---|---|
| [docs/architecture.md](docs/architecture.md) | components, data and control flow, design decisions |
| [docs/kvcr-atrium-integration-design.md](docs/kvcr-atrium-integration-design.md) | integration design (phase I), open items |
| [docs/api.md](docs/api.md) | API surface between atrium, kvcr and SGLang, with examples |
| [docs/test-plan.md](docs/test-plan.md) | test design |
| [docs/results.md](docs/results.md) | every measured run with setup, numbers and observations |
| [scripts/](scripts) | stack launchers, benchmark drivers, per-tier hit analysis |

## Design in one paragraph
SGLang has one external-cache slot (`UnifiedRadixCache.linker`). A `CompositeLinker` (new file in the SGLang branch, plus a 4-line factory branch) holds kvcr's linker as primary and atrium's prefill linker as a late child.
Both are queried on every lookup; the longest restorable prefix wins (ties go to kvcr); offload goes to the primary only. Atrium attaches through SGLang's plugin entry point and joins the composite when `ATRIUM_SGL_COMPOSITE=1`.
No other SGLang change is needed. Modes: atrium only = env (`ATRIUM_ROLE`, service address); kvcr only = the `--unified-cache-external-linker-*` flags; both = kvcr flags (with an `"atrium"` key in the JSON) plus the atrium env.

## Source
Google Repo manifest: `manifests/kvcr-atrium-sglang.xml` in kvcr-manifests (same branch name). Branch `harryx/kvcr-atrium-integration-composite-on-sglang` in each repo:
- sglang: `hxieustc/sglang` (base = upstream kvcr direct-linker TP build `7954e5dc6`, two aggregated-mode recompute-fallback commits, one composite commit).
- kvcr (internal repo, URL left as a placeholder in the manifest): kvcr at `edb5fbd` with atrium imported under `src/atrium/`, plus one commit with the atrium side of the integration (`ATRIUM_SGL_COMPOSITE`). Branch `atrium-sglang` holds the import alone.
- The tests below ran on `7954e5dc6` plus the composite; the two recompute-fallback commits act only in aggregated mode, which the PD runs do not use.

## Test setup (short)
Qwen3-32B BF16, 2 prefill + 2 decode workers (TP1) in PD mode over NIXL, 4 GPUs per node (B200 for m1-m7, GB200 for m8). aiperf 0.15.0 replaying the SemiAnalysis agentic weka traces, concurrency 24, 900 s after a 300 s warm-up,
decode memory fraction 0.88, atrium decode watermarks 0.35/0.45, host arena 48 GiB. Arms: native, atrium only, kvcr only, kvcr+atrium. Per-tier hit accounting by `scripts/tier_hits.py`. Details in docs/test-plan.md and docs/results.md.

## Results (summary)
| Run (B200, conc 24, 900 s) | out tok/s | TTFT p50 |
|---|---|---|
| native | 107.8 | 65.2 s |
| atrium only | 120.8 (+12%) | 61.5 s |
| kvcr only | 108.7 | 77.2 s |
| kvcr + atrium | 107.7 | 73.0 s |

- Correctness smokes pass at TP1, TP2 and TP4; the integration costs one extra lookup per request.
- With the Dynamo KV router (conversations pinned to the prefill worker holding the prefix), atrium cross-worker hits are about zero and kvcr+atrium is within noise of kvcr alone (133.4 vs 130.0 tok/s mean of two).
- In the m7 PD layout (B200) atrium only gained 12% while kvcr+atrium did not. The m8 ablation on GB200 (3 repeats per arm; no native or kvcr-only baseline there) did not reproduce the throughput gap: kvcr+atrium 129.4 tok/s mean, atrium only 121.5 (127.2 without a cold first run), kvcr lookup-only 126.5; throughput, median TTFT and TPOT are at parity, so kvcr's write-through offload is not the cause.
- m8 also suggests better tail latency with kvcr in the loop (TTFT p90 about 10% and p99 about 16% lower, E2E p90/p99 about 10%/12% lower than atrium only, same with offload off); with 3 runs per arm this is not established. See docs/results.md (m8).
- Run-to-run noise is about 8%, most arms are single runs.

## Reproducing
1. `repo init` with the manifest (fill in the internal kvcr remote), `repo sync`.
2. In the pod: `scripts/setup_gb200.sh` (or `setup_pod.sh`) installs the SGLang, kvcr and atrium sources.
3. `scripts/mini_driver.sh` runs the arms (`ARMS="native atrium kvcr kvcratrium kvcratrium_nooff"`, env `CONC DUR WARM_S GENWM`); `scripts/gb_m8.sh` is the m8 schedule.
4. Raw outputs stay on the run's volume; analyse offline with `scripts/tier_hits.py`.
Cluster-specific settings (pod specs, RDMA interface annotations, volume names) are not included.
