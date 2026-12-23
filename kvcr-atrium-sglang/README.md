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
decode memory fraction 0.88, atrium decode watermarks 0.35/0.45, host arena 48 GiB. Arms: native, atrium only, kvcr only, kvcr+atrium (and kvcr+atrium with kvcr lookup-only in m8). Per-tier hit accounting by `scripts/tier_hits.py`. Details in docs/test-plan.md and docs/results.md.

## Results (summary)
| Run (B200, conc 24, 900 s) | out tok/s | TTFT p50 |
|---|---|---|
| native | 107.8 | 65.2 s |
| atrium only | 120.8 (+12%) | 61.5 s |
| kvcr only | 108.7 | 77.2 s |
| kvcr + atrium | 107.7 | 73.0 s |

- Correctness smokes pass at TP1, TP2 and TP4; the integration costs one extra lookup per request.
- With the Dynamo KV router (conversations pinned to the prefill worker holding the prefix), atrium cross-worker hits are about zero and kvcr+atrium is within noise of kvcr alone (133.4 vs 130.0 tok/s mean of two).
- In the m7 PD layout (B200) atrium only gained 12% while kvcr+atrium did not. The m8 five-arm run on GB200 (3 valid runs per arm) did not reproduce that gap: out tok/s mean native 115.5, kvcr only 122.1, atrium only 121.5, kvcr+atrium 129.4 (+12% over native), kvcr+atrium with kvcr lookup-only 126.5. Median TTFT and TPOT are at parity across arms.
- Tail latency in m8: kvcr+atrium TTFT p99 is 16% lower than native (120.7 vs 144.0 s) and E2E p99 14% lower; the lookup-only arm matches it, so kvcr offload is not the source. Misses fall from 97.8% (native) to 86.0% (kvcr+atrium); kvcr peer-DRAM stays 0.0% without router hints. Baselines ran after the other arms and tails rest on 3 runs per arm, so the tail gain is suggestive. See docs/results.md (m8).
- m9 (GB200, concurrency 5 so queueing no longer dominates, 3 valid runs per arm): TTFT p50 native 2.9 s, kvcr only 1.2, kvcr+atrium 1.0, atrium only 6.0; throughput is within 6% across arms. The m8 parity held only under heavy queueing. A 24-run investigation (fresh pods, same warm-up, interleaved) shows atrium only is slower than native on every node because it reuses less prefix locally (cached tokens per prefill sequence 7.7k vs 16.7k) and so does more prefill work; the cause inside atrium is not yet isolated. See docs/results.md (m9).
- Run-to-run noise is about 8%, most arms are single runs.

## Reproducing
1. `repo init` with the manifest (fill in the internal kvcr remote), `repo sync`.
2. In the pod: `scripts/setup_gb200.sh` (or `setup_pod.sh`) installs the SGLang, kvcr and atrium sources.
3. `scripts/mini_driver.sh` runs the arms (`ARMS="native atrium kvcr kvcratrium kvcratrium_nooff"`, env `CONC DUR WARM_S GENWM`); `scripts/gb_m8.sh` is the m8 schedule.
4. Raw outputs stay on the run's volume; analyse offline with `scripts/tier_hits.py`.
Cluster-specific settings (pod specs, RDMA interface annotations, volume names) are not included.
