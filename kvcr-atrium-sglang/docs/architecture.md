# atrium + kvcr for SGLang: architecture (v0.3, 2026-12-18)

**v0.3 summary (supersedes conflicting text below; sections 6b and 9 are the validated view).**
- Engine mode is PD: prefill = `CompositeLinker[kvcr, atrium(ctx)]`, decode = atrium `gen` adapter; aggregated `agg` role is not built.
- HBM pool = decode-GPU main copies (finished-turn KV kept at rest); prefill-side DRAM = kvcr; decode-side host arena (hostd) = atrium.
- One provider per request, longest prefix wins, ties to kvcr; keys not unified; page size must match.
- Linker ownership: composite only with a kvcr child; atrium-only leaves `ATRIUM_SGL_COMPOSITE` unset.
- Measured (miniature, 2P+2D TP1, CONC 12, 900 s, real trace pacing): atrium-only vs native +7% tok/s, TTFT p50 -17%, miss 91.1% -> 83.3%,
  zero errors (m5). The earlier "no gain" runs had 95-99% miss, scattered turns and decode-pool starvation; kvcr arms: results.md (m6).
- Operational constraint found: decode KV pool pressure. Atrium keeps finished-turn KV in decode HBM; low demotion
  watermarks (0.15,0.20) starved decode pre-allocation (300 s KV-transfer timeouts); 0.35,0.45 with decode mem fraction 0.88 fixed it.
- Gaps: page-size assert and composite metrics not exported; peer-DRAM tier needs the Dynamo router (not exercised in the miniature);
  atrium commit gate inputs; V3 fallback validated only by injection.

v0.2 changes (advisor review): common SGLang base found; one provider per request; DemoteSink deleted (kvcr write-through
deposit already covers it); keys not unified; fixed source order; `match` ownership stated; composite hosted in the `kvcr`
backend. Topology decision (user): **both PD-prefill and aggregated in one design**; first hardware test = whichever runs first.

Evidence: `notes/atrium-notes.md`, `notes/kvcr-notes.md`, `notes/sglang-notes.md` (all read-only source studies;
nothing below is hardware-verified yet).

## 1. Facts that drive the design

| # | Fact | Source |
|---|------|--------|
| F1 | SGLang has ONE external-cache slot: `URC.linker` is a scalar; linker is mutually exclusive with HiCache/LMCache. | sglang-notes §2 |
| F2 | Both systems already attach through that same slot: kvcr as `KVCRDirectLinker(UnifiedCacheLinker)`, atrium prefill as `AtriumLinker(UnifiedCacheLinker)`. | kvcr-notes §2, atrium-notes §2 |
| F3 | atrium is PD-disaggregation only (connector rejects non-PD); decode needs radix cache OFF; needs a patched "layered" SGLang. | atrium-notes §3 |
| F4 | atrium keys blocks with its own 128-bit chain keys, decides placement in a central directory (ZMQ service); kvcr keys blocks by `storage_hash` and is steered by router `kv_hints`, no global directory. | both |
| F5 | atrium owns host-arena slot allocation/eviction on decode/hostd; a second DRAM manager would conflict. | atrium-notes §6 |
| F6 | kvcr can already register VRAM regions and serve peers from framework-pinned VRAM; SGLang glue declines every pin today. | kvcr-notes §7 S1 |
| F7 | kvcr SGLang glue is out of step with kvcr HEAD (`encode_to_router`, `control_channels` path). | kvcr-notes |
| F9 | Common base exists: kvcr's quick-start image is SGLang nightly `daba845f` (+ #54916 overlay `b671a0a1`); atrium's hook-contract pins `daba845f`. The moein tree has `pop_preallocated` but lacks `pop_transferred_with_outcomes` (atrium decode side needs a layered patch -> decode out of v1). | Dockerfile.quick-start-sglang:9,58; retention_contract.json |
| F8 | kvcr TP>1: sharded pools get local reuse only (remote hints disabled). | kvcr-notes §5 |

## 2. Decision: one composite linker, two providers, strict tier split

Because of F1/F2 the integration is a **composite `UnifiedCacheLinker`** (`AtriumKvcrLinker`, hosted behind the existing
`kvcr` backend) that SGLang sees as a single ordinary linker (zero SGLang interface change). Inside it:

```
              SGLang scheduler thread (UnifiedRadixCache, one linker)
                                   |  UnifiedCacheLinker ABC (unchanged)
                         +---------v----------+
                         |  AtriumKvcrLinker  |  union lookup, per-page source choice,
                         |  (composite)       |  merged layer counter, DRAM-only offload
                         +----+----------+----+
        HBM tier (atrium)     |          |     DRAM tier (kvcr)
   +--------------------------v-+      +-v--------------------------+
   | AtriumProvider             |      | KvcrProvider (existing     |
   |  rank agent -> directory   |      |  KVCRRuntime)              |
   |  peer-HBM reads (NIXL)     |      |  local DRAM, peer DRAM via |
   +----------------------------+      |  router kv_hints, Guard    |
                                       +----------------------------+
```

**Tier contract (the key simplification).** Each block has at most one *HBM main* copy (atrium's invariant: unique
bytes are capacity) and any number of *DRAM* copies (kvcr's model). The two tiers never share bookkeeping:

- atrium owns: who holds a block in HBM, peer-HBM reads, HBM dedup, "do not recompute what another GPU holds".
- kvcr owns: all host DRAM (so atrium's own host arena and hostd are **disabled** in this mode — resolves F5), router
  inventory/hints, peer-DRAM transfers, Guard resilience.
- No demotion coupling: kvcr's linker already write-through deposits every finished block at `offload`, so an atrium
  HBM drop is metadata-only (atrium "spill to host" is disabled; DRAM durability comes from kvcr's deposit).
- A DRAM hit loads into local HBM like any kvcr hit; the new local HBM copy is then published to atrium.
- Keys are NOT unified: each provider keeps its own keys (atrium chain keys, kvcr storage_hash). The ABC works in page
  prefix lengths; the only shared constraint is an identical page size (= atrium block).

**One provider per request (v1).** `lookup` asks both and the composite serves the request from whichever offers the longer
restorable prefix (tie -> kvcr, no directory round trip). No mixed-source loads, so no merged layer counter (atrium waits
with `cuStreamWaitValue32`, kvcr with Futures/`wait_until`: different mechanisms). Fixed preference order when the same
prefix is offered: local radix > peer HBM > local DRAM > peer DRAM. Mixed-source split is a v2 option.

**Who owns `match`.** Atrium AROUND-hooks `UnifiedCacheLinkerWrapper.match` (prefill) and kvcr's linker uses the same
`match` to hash the tail and `submit_hint`. The composite is the single wrapper target: its `match` runs both providers'
side-effect-free probes; merging happens in `match` and `lookup`, not only in `lookup`. Atrium's own `match` hook and
its `prefill.install` are replaced by the composite (atrium refuses external-linker flags today -> that check is relaxed
in composite mode).

**Where it lives.** Keep the SGLang backend name `kvcr` and enable the HBM provider with a config key
(`atrium: {service: host:port, role: ctx|agg}`), so no registry patch is needed; the `atrium_kvcr` backend name is only
a fallback.

## 3. Why not the alternatives

- **A. Run atrium and kvcr side by side as-is.** Impossible: F1 (one slot) and atrium prefill refuses an external linker.
- **B. Re-implement HBM pooling inside kvcr (S1, framework pins).** Rejected: duplicates atrium's directory, dedup and
  eviction value model; kvcr stays directory-free by design (kvcr design §Scalability). Kept as a later option for the
  *data path* only (peer reads from pinned VRAM) if atrium's mover proves redundant.
- **C. Fork SGLang to support N linkers.** Rejected (sglang-notes §6): large blast radius for no gain over a composite.

## 4. Required changes (minimized)

| Repo | Change | Size |
|------|--------|------|
| sglang | NEW FILE `composite_linker.py` (CPU-tested, `sglang-overlay/`) + linker backend `atrium_kvcr` in `registry.py` (or plugin REPLACE route); optionally pass cache handle + scheduler-thread poll hook (needed for atrium HBM *serving* pins) | ~10 lines; +small for pins |
| kvcr | none to core; glue re-sync to HEAD (F7) is a prerequisite fix; expose `deposit` completion callback to the demotion sink (already in API) | glue only |
| atrium | new **`agg` role** in the SGLang adapter (aggregated workers: lookup on arrival, publish held GPU pages on finish, serve pinned pages to peers, demote via sink); `host arena = off` + `DemoteSink` plug; non-PD guard relaxed for this role | the main work |

## 5. Data and control flow (typical workflow)

> **Superseded by the implementation (checked against `composite_linker.py`, 2026-12-22).** The walkthrough below is the original aggregated-worker sketch. As built: PD only (composite on prefill workers, atrium on decode), **one provider per request** (the child with the longest restorable prefix serves the whole request; no per-page mixing in one load), offload goes to the primary (kvcr) only, and a hit comes from atrium's decode-side main copies or prefill-HBM tier. The verified flow with sequence diagrams is `kvcr-atrium-integration-design.md` sections 5 and 6.

Notation: W1, W2 aggregated SGLang workers (each with a composite linker); D = atrium directory; R = Dynamo router.

1. **Cold prompt on W1.** R routes (KV overlap score), attaches `kv_hints` (none useful). W1 `match`: composite hashes tail
   once into both key spaces; `lookup`: kvcr miss, atrium ADMIT -> D says miss. Full prefill. On finish, SGLang calls
   `offload` -> kvcr `deposit` (DRAM copy, router inventory event); atrium publishes the finished pages (HBM main on W1).
2. **Returning session lands on W2.** R hint `kv.fetch` (DRAM on W1) arrives with the request; D (ADMIT) also knows W1 HBM
   holds the prefix. `lookup` = union -> longest prefix. Composite picks per-page source by cost, issues
   `load` = atrium peer-HBM reads for part, kvcr `deliver` for rest, both feeding ONE layer-wise counter so SGLang's
   per-layer wait is unchanged. W2 then publishes its HBM copy; D relabels W1's copy secondary (droppable free space).
3. **HBM pressure on W1.** SGLang evicts radix nodes as today; the block already has a kvcr DRAM copy (write-through at
   step 1), so the composite just tells D the HBM copy is gone (metadata only). Next hit comes from DRAM.
4. **Failure.** W1 dies: kvcr-Guard keeps its DRAM serving; D cuts W1's HBM chains (prefix-closed, atrium principle 7);
   W2 loads fall back to remaining sources, then recompute. SGLang has no recompute fallback for a linker load failure
   (sglang-notes §5); whether `confirm_lookup` + atrium leases prevent it is UNVERIFIED and is test item V3.

## 5b. Walkthrough of the built PD stack (2P+2D, TP1 or TP2 attention-DP), with executed evidence

Actors: R = sglang_router (cache-aware), P1/P2 = prefill workers (each: SGLang + `CompositeLinker[kvcr linker, atrium prefill linker]`), D1/D2 = decode workers (atrium role `gen`, own the main HBM copies), S = atrium service (directory, expects 5 members: P1, P2, D1, D2, host daemon H), K = kvcr DRAM pool per prefill worker. Evidence is from `results/mini-kvcratrium-20261223-inv5-x7-1` (CONC 5) and `results/tp2-kvcratrium-*-c8-c8b-*` unless noted.

**Control flow at start-up.** S listens and waits for 5 workers (`expect 5`); H registers its host arena; each worker registers its GPU locations (`ready: loc N, 4 gpu locations, 3 arenas`; TP2 pods register `loc 0..3`) and runs a probe (`ATRIUM_PROBE_DONE ok=5 fail=0`); the composite reports `engaged: ATRIUM_SGL_COMPOSITE`. Serving starts only after S has all members; a member short of `expect` joins late and gets no sources, which is what cut one prefill worker off in m8/m9 before the `EXPECT=5` fix.

**Per request (data flow).**
1. R picks P1 or P2 (cache-aware prefix routing) and a decode worker; SGLang runs `match` on the local radix tree. The kvcr linker is first in the composite and keeps the local tree (retain on), so local HBM hits need no external call: 60-64 % of prompt tokens in the measured runs.
2. For the remaining prefix, `lookup` asks both children: kvcr checks K (and router hints, if Dynamo is in front); atrium asks S (ADMIT) which blocks are readable. Atrium can only serve blocks whose main copy is on a decode GPU or a host arena (prefill HBM copies are private), so this is the cross-worker part: 32-36 % of prompt tokens at CONC 5 (S counters: 308 admits, 250 hits, 257,973 hit blocks).
3. The composite picks the child with the longest restorable prefix and that child alone serves the request (one provider per request, no per-page mixing), then `load` fills the pages while SGLang's per-layer wait is unchanged. Anything not restorable (3.5 % at CONC 5, was 15.4 % with one worker cut off, 42.7 % native) is prefilled by P1/P2 (about 250-350k new tokens per worker versus 2.0-3.7M native).
4. PD hand-off: P sends KV to its decode worker over the NIXL disaggregation path as today; the decode worker's HBM copy is the main copy S tracks (S counters at CONC 5: `prefills 306, claims 268, moves 0`; the exact meaning of `claims` was not traced). Offload from prefill goes to kvcr only (`COMPOSITE_PRIMARY_OFFLOAD`; lookup-only mode turns it off).
5. HBM pressure: SGLang evicts on P as today (the block has a kvcr DRAM copy); on D, `gen_watermarks=0.35,0.45` demote to the host arena; S relabels, so the next lookup finds the block in the host arena instead of recomputing.
6. Failure: a loss of a worker removes its locations from S; lookups then return the other sources or nothing and the request is prefilled normally (no SGLang change). Measured with SIGKILL of one prefill worker: all requests completed, with a slow round (router waited on the dead worker).

**Why it is correct and simple.** One provider per request keeps SGLang's single external-cache slot and its layer counter unchanged; tiers do not overlap (local tree, kvcr DRAM copies, atrium main copies), so no block has two owners; the only SGLang edit is the 4-line `linker_factory` entry. Evidence so far is functional: in the corrected CONC 5 runs kvcr+atrium completed 181 of 181 requests with no errors in both runs (native 181 of 181 in 4 runs; kvcr-only logged 1 error in 2 of 4 runs; TP2 CONC 8 runs had no errors), and the tier accounting above sums to 100 %. Output equality was measured (results.md, 'Output equality and failure injection'): kvcr-only matches native at the run-to-run noise floor, but with atrium in the stack requests that reuse a cached prefix diverge sooner than noise; cause not isolated (numerics vs atrium load path). Failure injection (SIGKILL of one prefill worker) was run: 24 of 24 requests completed, round time rose from 17.9 s to 158.5 s.

## 6. Scope decisions and risks

- **Engine mode (updated 2026-12-17):** atrium is PD-only: prefill workers carry the composite (kvcr first, atrium late
  child, `ATRIUM_ROLE=ctx`), decode workers run plain atrium (`ATRIUM_ROLE=gen`) because upstream SGLang daba845f already has the
  decode hooks (`move_transferred_with_outcomes`, `move_preallocated`). Aggregated workers run kvcr alone.
- **Parallelism (updated 2026-12-17):** F8 is superseded: the upstream kvcr/SGLang/Dynamo branches give kvcr peer
  pooling at single-node TP>1 (validated 2xTP2 and 2xTP4). Atrium refuses plain sharded TP>1 (needs the engine's global head
  interval), but accepts attention-DP (`--tp-size 2 --attn-dp-size 2`). Both together: PD with TP2 attn-DP workers, validated
  with 2 prefill + 2 decode instances under Dynamo (needs Dynamo's topology check relaxed for `tp_size` and `attn_dp_size`).
- **Top risks:** (1) atrium `agg` role is net-new code against a radix-cache-on engine (pin/serve of in-use pages);
  (2) layered SGLang build vs the moein tree; (3) double hashing cost on the scheduler thread; (4) key-space mismatch
  (unify on one page hash, derive both keys from it); (5) F7 glue drift.
- **Rejected for v1:** unified directory+router (keep router for DRAM hints, directory for HBM).

## 6b. V1 RESOLVED (code read, atrium SGLANG.md "Prefill-HBM tier", enginecopies.py, tierpolicy.py:312)

- A SGLang prefill/ctx server's HBM copies are **private** (`ctx_private_copies`): its own radix-tree copies are not pooled
  or readable by peers. atrium's HBM pool in SGLang = (a) **decode ranks' main copies** and (b) the opt-in **Prefill-HBM
  tier** (`ATRIUM_SGL_P_TIER[_PEERS]`): whole-head prefill servers park host-victim blocks in spare HBM and peers fetch them
  (ORDERS move "pull"/"fetch"). There is NO existing mode in which an aggregated worker's own live radix pages are shared.
- Consequence 1 (corrects §2): host DRAM ownership is **per role, not global**. Prefill-side DRAM = kvcr (composite on the
  prefill worker); decode-side host arena / hostd stays atrium's (different processes, no conflict). The "atrium host arena
  disabled" rule applies only to workers where the composite runs.
- Consequence 2 (corrects §4): the PD path reuses existing atrium machinery (decode main copies + prefill tier); the
  net-new atrium work is only (i) being a *provider* inside the composite instead of owning the linker slot, and
  (ii) sourcing tier "victims" from kvcr's DRAM eviction instead of atrium host arenas (or leaving the tier off in v1).
  The aggregated `agg` role is genuinely new (needs an export-of-live-pages mechanism) and is **phase 2**.
- Therefore v1 test topology = PD: atrium+kvcr composite on prefill workers (HBM pool = decode main copies, DRAM = kvcr
  across prefill workers), phase 2 = aggregated `agg`.

## 7. Verify before claiming (open items)

- V1: RESOLVED, see 6b (ctx copies private; no live-page sharing among workers today).
- V2: MOOT: registration is a factory branch (backend `kvcr` + `"atrium"` config key), not a plugin REPLACE.
- V3: MITIGATED for aggregated serving (SGLang worktree branch `atrium-kvcr-recompute-fallback`, commits ad2a5c9b4 + 6e6ed3cb3): a failed external load retracts and requeues the request once with the external linker skipped; rows of steps launched before the requeue are ignored (overlap schedule). PD prefill, logprob, beam and grammar requests still return 503. Validated only with injected failures (docs/results.md).
- V6: CONFIRMED and FIXED: Dynamo requires backend name `kvcr`; the `dynamic` backend would disable hints. Registration keeps `kvcr`.
- V4: MEASURED 2026-12-16: atrium `test_sglang_hook_targets.py` vs kvcr's pinned tree (linhu-nv/sglang b671a0a1, #54916): 33 failed / 42 passed (contract hash-pins daba845f); vs moein tree: fails at first hash check. No tree satisfies both today. kvcr's Dockerfile overlays b671a0a1 files onto the daba845f image, so the deployable base is that overlay; atrium's contract needs a re-pin or per-file audit against it (work item W1).
  **W1 RESULT (AST check, scripts/check_atrium_prefill_hooks.py):** all 6 atrium PREFILL hook targets exist with compatible
  leading parameters on the #54916 tree; the 33 failures are the hash-contract gate plus the DECODE targets
  (`pop_transferred_with_outcomes`, `pop_preallocated`, `release_kv_cache`, `session_held_tokens`, `Scheduler.__init__`/`process_input_requests` decode forms). So atrium's **prefill side can attach on kvcr's base; only atrium's decode side needs the layered build.** Not yet verified at runtime.
- V5: RESOLVED 2026-12-16: the #54916 (b671a0a1) glue defines `encode_to_router` and every `kvcr.*` name it imports exists in kvcr HEAD 20b2a97 (checked by import/AST). F7 applied only to the stale moein tree; no re-sync needed on the #54916 base.

## 8. Validation criteria (not throughput alone)

Every test reports per-tier hit counters (HBM-pool hits, DRAM-local, DRAM-peer, recompute tokens) and requires nonzero
HBM-pool and DRAM hits, plus temperature-0 output equality versus recompute. TP>1 limits of both systems are stated in the
report, not worked around.

## 9. Validated status (2026-12-17; numbers in results.md)

- Correctness: token-identical peer restore for kvcr at 2xTP2 and 2xTP4; atrium HBM-pool hits at 1P1D, 2P2D TP1, 1P1D TP2 attn-DP,
  and 2P2D TP2 attn-DP under Dynamo with kvcr peer pooling live (atrium hit 52% of admits, 0 load failures after the setup fixes).
- Deployment rules found by testing: per-DP-rank ports (KV events, Dynamo system/RPC) need >=10 spacing and no overlap between
  roles; atrium's NIC rail for a GPU must reach its peers (GPU6 default `mlx5_6` failed, override `ATRIUM_SGL_NIC_DEVICES`);
  per-worker distinct UCX NICs break PD transfer (separate rails), give every worker both NUMA NICs.
- Performance: no speedup from atrium on the agentic trace (router already co-locates conversations); kvcr vs native at 2xTP2 +2% tok/s, lower TTFT tail.
- Open: atrium commit gate (needs pinned engine sources, workload inputs), host-arena demotion (hostd) untested, V3 fallback.
