# kvcr + atrium on SGLang: integration design - Phase I

Status 2026-12-18. 
- Built and run on B200 pods with Qwen3-32B.
- SGLang prefill/decode (PD) disaggregation.
- Items marked **[open]** are not built or not validated. 

Rationale:
- first priority: have a working version with sufficiently good performance, minimizing changes to existing frameworks
- second priority: evolve KVCR and Atrium to reach a mature, tightly integrated, performant state

Open Items:
- Atrium directory vs. dynamo router scopes
- Host arena in DRAM vs. Framework DRAM vs. KVCR DRAM
- SSD pooling

---

## 1. Introduction

Pool KV cache across inference workers in **two tiers**, with **no new** SGLang interface:

| Tier | System | What it pools | Copies per block |
|---|---|---|---|
| HBM (GPU memory) | **atrium** | GPU memory of decode workers, read by prefill workers over RDMA | one main copy |
| DRAM (host memory) | **kvcr** | host memory of prefill workers, shared peer to peer | many copies allowed |

Both plug into SGLang's single external-cache slot through one small class, `CompositeLinker`. For each request the
source that can restore the **longest prefix** serves it. Whatever no source holds is recomputed.

### Glossary

| Term | Meaning |
|---|---|
| **Block / page** | 64 tokens of KV cache; the unit both systems store and move. Qwen3-32B: 256 KiB/token, so 16 MiB/block. |
| **Prefix reuse** | A request begins with tokens whose KV already exists; only the remaining tokens are computed. Agent turns re-send the whole history, so most of a prompt is reusable. |
| **TP / attention-DP** | Tensor parallel (one model over several GPUs) / data-parallel attention. atrium refuses plain sharded TP>1 but accepts attention-DP. |
| **Radix cache** | SGLang's local HBM prefix tree, checked first for every request. |
| **Linker** | SGLang's one external-cache slot (`UnifiedRadixCache.linker`, interface `UnifiedCacheLinker`). It is a scalar: only one linker can be active. |
| **CompositeLinker** | The only new SGLang file. A linker that holds several child linkers. |
| **atrium** | HBM pool. Keeps one main copy of each block; works in PD mode only. |
| **atrium service (directory)** | One process per deployment. Answers "who holds block X" and orders moves and drops over ZMQ. |
| **ctx / gen** | atrium roles: ctx = prefill worker, gen = decode worker. |
| **Rank** | One GPU's atrium agent. Ranks are named by CUDA ordinal (`--base-gpu-id`). |
| **hostd / host arena** | atrium's host-memory spill area on a decode node, owned by a separate daemon. |
| **Watermarks** | `gen_watermarks=low,high`, free-pool fractions of decode HBM. Below `low`, atrium demotes cold finished-turn KV to the host arena until free space reaches `high`. |
| **kvcr** | DRAM pool. Each worker keeps DRAM copies and learns where peers hold blocks from the router. |
| **kv_hint** | Router-to-worker message: "peer P holds these blocks". |
| **Write-through offload** | kvcr copies every finished block to DRAM when the request completes. |
| **Bootstrap / WaitingForInput** | PD handshake states. Prefill waits for decode to hand back destination KV indices; a 300 s timeout fails the request. |

---

## 2. System architecture

### Design rules

1. **SGLang sees one linker.** `CompositeLinker` implements the existing `UnifiedCacheLinker` and forwards calls to its children, so SGLang's interface does not change.
2. **Tier split.** HBM main copies live on decode GPUs (atrium). Prefill-side DRAM belongs to kvcr. The decode-side host arena belongs to atrium. They live in different processes, so no memory manager is shared.
3. **One provider per request.** `lookup` asks every child; the child with the longest restorable prefix serves the request; ties go to kvcr (listed first). No mixed-source loads inside one request.
4. **Keys are not unified.** atrium uses its own chain keys, kvcr uses `storage_hash`. The interface exchanges page counts, so only the page size (64 tokens) must match.
5. **Failure means recompute.** A child that raises is a miss. A failed external load retracts the request once and recomputes it (aggregated serving; see section 8).
6. **Backend name stays `kvcr`.** Dynamo's kvcr hint-topology check requires it. The `"atrium"` config key under that backend selects the composite.

### Architecture Diagram

```mermaid
flowchart TB
  C[Client] --> R[Router<br/>PD pairing + kv_hints for DRAM peers]
  R --> P1
  R --> P2
  subgraph PF[Prefill workers - ATRIUM_ROLE=ctx]
    direction TB
    subgraph P1[Prefill worker A]
      RA[Radix cache<br/>local HBM] --- CLA[CompositeLinker]
      CLA --> KA[KVCRDirectLinker<br/>DRAM tier]
      CLA --> AA[AtriumLinker<br/>HBM pool client]
    end
    subgraph P2[Prefill worker B]
      RB[Radix cache] --- CLB[CompositeLinker]
      CLB --> KB[KVCRDirectLinker]
      CLB --> AB[AtriumLinker]
    end
  end
  subgraph DC[Decode workers - ATRIUM_ROLE=gen]
    D1[Decode worker 1<br/>radix OFF<br/>atrium decode adapter<br/>finished-turn KV kept in HBM]
    D2[Decode worker 2]
  end
  S[(atrium service<br/>directory, ZMQ)]
  H[(hostd host arena<br/>per decode node)]
  AA <-->|admit / claim| S
  AB <-->|admit / claim| S
  D1 <-->|publish / orders| S
  D2 <-->|publish / orders| S
  P1 ==>|PD KV transfer| D1
  P2 ==>|PD KV transfer| D2
  AA -.->|RDMA read of main copy| D2
  KA <-.->|DRAM peer transfer| KB
  D1 -->|demote cold blocks| H
```



### Deployment matrix

```mermaid
flowchart LR
  subgraph N[native SGLang]
    n1[prefill: no linker] --- n2[decode: plain]
  end
  subgraph K[kvcr only]
    k1[prefill: KVCRDirectLinker] --- k2[decode: plain]
  end
  subgraph A[atrium only]
    a1[prefill: AtriumLinker owns the slot<br/>ATRIUM_SGL_COMPOSITE unset] --- a2[decode: ATRIUM_ROLE=gen]
  end
  subgraph KA[kvcr + atrium]
    ka1[prefill: CompositeLinker kvcr, atrium<br/>ATRIUM_SGL_COMPOSITE=1] --- ka2[decode: ATRIUM_ROLE=gen]
  end
```

`ATRIUM_SGL_COMPOSITE=1` **requires a kvcr child**. Without one, prefill hooks fail with
`'NoneType' object has no attribute 'cache_linker'`, so atrium-only must leave it unset.

---

## 3. Interfaces

Three interfaces glue the systems together. Only the second one is new code.

```mermaid
flowchart LR
  SG[SGLang scheduler] -- "1. UnifiedCacheLinker ABC<br/>(unchanged)" --> CL[CompositeLinker]
  CL -- "2. same ABC<br/>(child calls)" --> KV[kvcr child]
  CL -- "2. same ABC" --> AT[atrium child]
  AT -- "3. ZMQ wire protocol<br/>(existing)" --> SV[atrium service]
  KV -- "4. router kv_hints<br/>(existing)" --> RT[router]
```

### 3.1 atrium <-> SGLang (no new interface)

atrium attaches through SGLang's existing hooks and is configured by environment.

| Setting | Where | Meaning |
|---|---|---|
| `ATRIUM_ROLE=ctx` / `gen` | worker | prefill / decode role |
| `ATRIUM_SERVICE_ADDR_FILE` | worker | file holding the service `host:port` (written by the service at start) |
| `ATRIUM_SGL_COMPOSITE=1` | prefill | join the composite as a late child instead of owning the linker slot; skips atrium's own linker init and counter registration |
| `ATRIUM_SGL_NIC_DEVICES` | worker | RDMA devices, e.g. `mlx5_0:1\|mlx5_1:1\|...`; each GPU's NIC must reach its peers |
| `--base-gpu-id N` | worker | atrium names ranks by CUDA ordinal; never use `CUDA_VISIBLE_DEVICES` |
| `--page-size 64` | worker | must equal atrium's block size and kvcr's page size |
| radix cache off | decode | required by atrium's decode side |

atrium's side of the composite is three small functions (`atrium/adapters/sglang/composite.py`):

```python
def joins(cache, composite):            # True if atrium may join the existing linker
    return composite and hasattr(cache.linker.cache_linker, "add_child")

def attach(cache, linker, composite):   # prefill start-up
    if composite: cache.linker.cache_linker.add_child(linker)   # late join
    else:         cache.init_cache_linker(linker)               # atrium owns the slot

def detach(cache, linker, composite):   # prefill shutdown
    if composite and linker is not None: cache.linker.cache_linker.remove_child(linker)
```

When composite, atrium also stops registering its own layer-transfer counter; the pools wait on the composite's merged
counter that SGLang already registered.

### 3.2 kvcr <-> atrium: `CompositeLinker`

Both children already implement `UnifiedCacheLinker`, so the composite is a thin fan-out. It lives in
`mem_cache/unified_cache/composite_linker.py` (about 170 lines), plus a 4-line factory branch:

```python
# linker_factory.py
elif backend == "kvcr" and "atrium" in extra_config:      # atrium HBM pool + kvcr DRAM
    from ...composite_linker import AtriumKvcrLinker as linker_cls
elif backend == "kvcr":
    ...                                                   # unchanged
```

Method contract (what each call does in the composite):

| Method | Composite behaviour |
|---|---|
| `lookup(rid, transfers)` | Ask every child (a raising child counts as a miss). Winner = largest restorable prefix; strict `>` so ties keep the earlier child (kvcr). Remember `winner[rid]`. Returns the winner's per-page lengths. |
| `confirm_lookup(rid, transfers, hit_pages)` | Winner only. Drops the winner record if nothing was confirmed. |
| `load(rid, transfers)` | Winner only; queues that child for the next batch. |
| `start_layer_wise_loading()` | Starts only children with queued loads; returns a composite batch index. |
| `finish_layer_wise_loading(idx)` | Finishes **every** child of the batch (no short-circuit); `all()` of the results. |
| `layer_done_counter` | One merged counter: `wait_until(l)` waits on each child active in the batch. SGLang's per-layer wait is unchanged. |
| `offload(transfers, session_id)` | First child only (kvcr write-through). atrium publishes through its own hooks. |
| `set/release_request_context`, `pop_storage_removals`, `get_kv_hint_sources` | Fan out or concatenate. |
| `reset`, `close` | All children. |
| `add_child` / `remove_child` | Late join / leave (atrium's rank is built after the cache). |
| `stats()` | `wins.<Child>` and `errors.<Child>` counters: per-tier hit evidence. |

Core pseudo code (matches the implementation):

```python
def lookup(self, rid, transfers):
    best, best_top, best_lens = None, 0, []
    for child in self.children:                       # [kvcr, atrium]
        try:    lens = child.lookup(rid, transfers)   # restorable prefix, in pages
        except: self.child_errors[child] += 1; continue          # raising child = miss
        top = max(lens, default=0)
        if top > best_top:                            # strict: kvcr keeps ties
            best, best_top, best_lens = child, top, lens
    if best: self.winner[rid] = best; self.wins[best] += 1
    return best_lens

def start_layer_wise_loading(self):
    idx = self.next; self.next += 1
    self.batches[idx] = [(c, c.start_layer_wise_loading()) for c in self.queued]
    self.queued = []
    return idx                                        # SGLang consumes it via layer_done_counter

class _MergedCounter:
    def set_consumer(self, idx):  [c.layer_done_counter.set_consumer(i) for c, i in batches[idx]]
    def wait_until(self, layer):  [c.layer_done_counter.wait_until(layer) for c, _ in active]
```

Why a per-request winner and a merged counter are enough: one request is served by one child, but a **batch** can hold
requests from both children, and SGLang waits layer by layer, so the counter must wait on whichever children have loads.

Start-up rule: children must agree on page size, else refuse to start loudly. **[open]** The assert is not in the code yet.

### 3.3 Router <-> kvcr (existing)

The Dynamo router attaches `kv_hints` (`kv.fetch`) to a request when a peer holds a prefix in DRAM. kvcr's linker reads them in
`set_request_context` and `get_kv_hint_sources`. The composite forwards both to all children, so atrium ignores them and
kvcr uses them. HBM placement comes from atrium's directory, not from the router.

### 3.4 atrium service wire protocol (existing)

Prefill and decode ranks talk to the service over ZMQ. The calls that matter for this design are listed below by
**concept**: the names follow the service counters and logs (`admits`, `claims`, `gen_dones`, `orders`), not the exact wire
message names, which an implementer should take from `atrium/service/client.py`. The diagrams use the same conceptual names.

| Call | From | Meaning |
|---|---|---|
| `admit(blocks)` | prefill rank | "which of these blocks does anyone hold?" Returns hit blocks, their holder rank and tier (peer HBM or host arena). |
| `claim` / `prefill` | prefill rank | reserve the hit blocks (lease) and report the prefill. |
| `gen_done` | decode rank | a finished turn; its blocks are now the pooled main copy |
| `orders` (`move`, `drop`) | service to ranks | pull a block, demote it to hostd, or drop it under pressure |

Service counters shown in logs: `admits`, `hits`, `hit_blocks`, `prefills`, `claims`, `moves`.

---

## 4. Deployer configuration

```bash
# 1. atrium service (once per deployment)
python3 -m atrium.service --expect <total ranks> --address-file $ADDR --gen-pool \
  --set gen_demote_targets=host_same_node \
  --set gen_watermarks=0.35,0.45 \
  --set evict_global=1

# 2. host-arena daemon environment (decode nodes)
TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32

# 3. prefill worker: kvcr + atrium
ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_COMPOSITE=1 \
python3 -m sglang.launch_server --disaggregation-mode prefill --page-size 64 --base-gpu-id 0 \
  --mem-fraction-static 0.55 \
  --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr \
  --unified-cache-external-linker-config '{"dram_size_gb":64,"publish_inventory":true,"atrium":{"service":"none"}}'

# 4. decode worker
ATRIUM_ROLE=gen ATRIUM_SERVICE_ADDR_FILE=$ADDR \
python3 -m sglang.launch_server --disaggregation-mode decode --page-size 64 --base-gpu-id 2 \
  --mem-fraction-static 0.88
```

For atrium-only, drop `ATRIUM_SGL_COMPOSITE` and the linker flags. For kvcr-only, drop all `ATRIUM_*` variables.
Full scripts: `scripts/stack_pd_atrium2_arena.sh`, `scripts/mini_driver.sh`, `scripts/stack_dyn_pd_tp2.sh` (Dynamo, TP2 attention-DP).

### Sizing rules found by testing

```mermaid
flowchart TD
  A[Decode HBM] --> B{free fraction<br/>below low watermark?}
  B -- no --> C[keep finished-turn KV in HBM<br/>pooled main copy]
  B -- yes --> D[atrium demotes oldest finished blocks to host arena]
  D --> E{free fraction >= high?}
  E -- no --> D
  E -- yes --> C
  C --> F{new request needs pre-allocation<br/>and pool is full?}
  F -- yes --> G[prefill never gets KV indices<br/>KVPoll.Bootstrapping timeout 300 s]
  F -- no --> H[request proceeds]
```

| Rule | Evidence |
|---|---|
| Decode `--mem-fraction-static` high (0.88). At 0.55 a decode GPU holds 145k tokens, so one 110k-token request takes 77-99% of the pool. | runs m1-m2: decode token usage 0.76-0.99 with 1 request running |
| `gen_watermarks=0.35,0.45`, not `0.15,0.20`. At `0.15,0.20` atrium demotes too late: `shortfalls`/`deficits` kept growing, pre-allocation starved, and requests stalled 300 s. | m3 (stalls, 157 requests, 12 errors) vs m4/m5 (zero errors) |
| Host arena: `TRTLLM_ATRIUM_HOST_GIB=48`, `TRTLLM_ATRIUM_RECLAIM=0` on a 700 GiB cgroup. | pod bring-up |
| Per-DP-rank ports (KV events, Dynamo system/RPC) spaced >= 10 and not overlapping across roles. | TP2 attention-DP bring-up |
| Give every worker both NUMA NICs; per-worker distinct UCX NICs break PD transfer. | bring-up |
| Capacity vs live working set decides the gain (Race F: gain vanished when session survival fell below the 300 s trace return peak). | Race F notes |

---

## 5. Control flow: one agent session, three turns

Worked example. Qwen3-32B, 16 MiB per block. Turn 1 prompt = 45,056 tokens = **704 blocks** (11 GiB). Turn 2 re-sends the
history plus 1,024 new tokens (46,080 tokens = 720 blocks).

### Turn 1: cold prompt

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant R as Router
  participant P as Prefill A (Composite)
  participant S as atrium service
  participant D as Decode 1 (gen)
  C->>R: turn 1, 45,056 tokens
  R->>P: prefill, pair with Decode 1
  P->>P: radix lookup: miss
  P->>P: Composite.lookup: kvcr 0 pages, atrium 0 pages
  P->>S: admit(704 blocks)
  S-->>P: no holder
  P->>P: compute all KV (about 5.5 s at 8.2k tok/s)
  P->>D: PD KV transfer (704 blocks)
  D-->>C: stream output tokens
  D->>S: gen_done: blocks stay in Decode 1 HBM as main copy
  P->>P: offload: kvcr write-through to DRAM (704 blocks)
  Note over P,D: Result: HBM main copy on Decode 1, DRAM copy on Prefill A
```

### Turn 2: same session, may land on another prefill worker

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant R as Router
  participant P as Prefill B (Composite)
  participant S as atrium service
  participant D as Decode 1 (gen)
  participant K as Prefill A (kvcr DRAM)
  C->>R: turn 2, 46,080 tokens
  R->>P: prefill (kv_hint: Prefill A holds 704 blocks in DRAM)
  P->>P: radix lookup: miss (different worker)
  P->>P: Composite.lookup asks kvcr child
  Note over P: kvcr offers 704 blocks via peer DRAM (hint)
  P->>S: Composite.lookup asks atrium child: admit(720 blocks)
  S-->>P: hit 704 blocks, holder Decode 1, tier = peer HBM
  Note over P: tie at 704 pages: kvcr wins (listed first)
  P->>P: confirm_lookup + load (winner only)
  alt atrium wins (kvcr hint absent or shorter)
    P->>D: RDMA read 704 blocks, layer by layer
  else kvcr wins (tie)
    P->>K: kvcr peer-DRAM transfer, layer by layer
  end
  P->>P: compute only 16 new blocks (1,024 tokens)
  P->>D: PD KV transfer of the 16 new blocks
  D-->>C: stream output tokens
```

The winner depends on what each child can restore: a hint-less router (as in our miniature) leaves only atrium, which then
serves the whole 704-block prefix. With hints and equal prefixes, kvcr serves it from DRAM and atrium's HBM copy stays
unread; the HBM tier earns its place when the DRAM copy was evicted or the peer is busy. **[open]** A cost-based choice
between equal-length sources is not implemented (v2).

### Turn 3: after a 5 minute idle gap, under memory pressure

```mermaid
sequenceDiagram
  autonumber
  participant D as Decode 1 (gen)
  participant S as atrium service
  participant H as hostd arena
  participant P as Prefill (Composite)
  Note over D: free HBM falls below the low watermark
  D->>S: pressure report
  S-->>D: order: demote oldest finished blocks
  D->>H: copy cold blocks to host arena (RDMA/UCX)
  D->>D: free the HBM pages, until free >= high watermark
  Note over D,H: 5 minutes later, turn 3 arrives
  P->>S: admit(blocks)
  S-->>P: hit in hostd (host_pages), not in HBM
  P->>H: read host blocks into prefill HBM
  Note over P: if hostd and kvcr DRAM also lost them: recompute
```

### Source order and decision rule

```mermaid
flowchart TD
  Q[new request prompt] --> RX{local radix hit?}
  RX -- yes, covers all --> DONE[compute only the tail]
  RX -- partial --> LK
  RX -- none --> LK
  LK[Composite.lookup: ask kvcr and atrium] --> W{longest restorable prefix}
  W -- kvcr longer or tie --> KV[kvcr: local DRAM or peer DRAM]
  W -- atrium longer --> AT[atrium: peer HBM or host arena]
  W -- both zero --> RC[recompute]
  KV --> LD[load into local HBM layer by layer]
  AT --> LD
  LD --> DONE
```

Tier accounting used by `scripts/tier_hits.py` (tokens = 64 x pages): local HBM = `#cached-token` minus kvcr DRAM minus
kvcr remote minus atrium peer HBM; miss = `#new-token`.

---

## 6. Data flow

```mermaid
flowchart LR
  subgraph PREFILL[Prefill node]
    PH[Prefill HBM]
    PD[(kvcr DRAM)]
  end
  subgraph DECODE[Decode node]
    DH[Decode HBM<br/>pooled main copies]
    HA[(hostd arena)]
  end
  PH == "1. PD KV transfer (SGLang disagg)" ==> DH
  DH -- "2. RDMA read, pooled reuse (atrium mover)" --> PH
  DH -- "3. demote cold blocks (atrium)" --> HA
  HA -- "4. host read (atrium)" --> PH
  PH -- "5. write-through offload (kvcr)" --> PD
  PD -- "6. load / peer DRAM (kvcr)" --> PH
```

| # | Data | Path | Trigger | Owner |
|---|---|---|---|---|
| 1 | new KV | prefill HBM to decode HBM | after prefill | SGLang disaggregation (NIXL) |
| 2 | reused KV | decode HBM to prefill HBM | atrium wins lookup | atrium mover |
| 3 | cold finished-turn KV | decode HBM to host arena | free HBM below low watermark | atrium |
| 4 | spilled KV | host arena to prefill HBM | atrium hit with `host_pages` | atrium |
| 5 | finished blocks | prefill HBM to DRAM | `offload` on request finish | kvcr |
| 6 | DRAM KV | local or peer DRAM to prefill HBM | kvcr wins lookup | kvcr |
| - | metadata | block holders, leases (ZMQ); `kv_hints` (router) | every request | atrium / kvcr |

Block lifecycle across tiers:

```mermaid
stateDiagram-v2
  [*] --> Computed: prefill computes
  Computed --> DecodeHBM: PD transfer (main copy)
  Computed --> PrefillDRAM: kvcr offload (copy)
  DecodeHBM --> PeerRead: atrium hit, RDMA read
  PeerRead --> DecodeHBM: main copy stays
  DecodeHBM --> HostArena: demote (watermark)
  HostArena --> PeerRead: atrium hit, host read
  DecodeHBM --> Dropped: evict_global
  HostArena --> Dropped: arena full
  PrefillDRAM --> Dropped: DRAM eviction
  Dropped --> [*]: next use recomputes
```

---

## 7. Layer-wise load with a mixed batch

SGLang runs a forward pass layer by layer and waits for each layer's loaded KV. A batch can hold request X served by kvcr
and request Y served by atrium, so the composite exposes one counter that waits on both.

```mermaid
sequenceDiagram
  participant SG as SGLang scheduler
  participant CL as CompositeLinker
  participant K as kvcr child
  participant A as atrium child
  SG->>CL: lookup(X), lookup(Y)
  CL-->>SG: X -> kvcr, Y -> atrium (winners recorded)
  SG->>CL: load(X), load(Y)
  CL->>K: load(X)
  CL->>A: load(Y)
  SG->>CL: start_layer_wise_loading()
  CL->>K: start (idx k)
  CL->>A: start (idx a)
  CL-->>SG: composite batch index n
  loop each layer l
    SG->>CL: layer_done_counter.wait_until(l)
    CL->>K: wait_until(l)
    CL->>A: wait_until(l)
    SG->>SG: run layer l
  end
  SG->>CL: finish_layer_wise_loading(n)
  CL->>K: finish(k)
  CL->>A: finish(a)
  CL-->>SG: all(results)
```

---

## 8. Failure and safety

```mermaid
flowchart TD
  F[lookup] --> E{child raises?}
  E -- yes --> M[count child_errors, treat as miss] --> R[next child or recompute]
  E -- no --> L[load]
  L --> OK{load ok?}
  OK -- yes --> RUN[run forward]
  OK -- no --> MODE{serving mode}
  MODE -- aggregated --> RQ[retract, requeue once<br/>external linker skipped, recompute]
  MODE -- PD prefill --> ER[return 503 - OPEN]
```

| Event | Behaviour |
|---|---|
| child `lookup` raises | counted in `child_errors`, miss, recompute |
| external load fails | aggregated: retract and requeue once without the linker (SGLang commits `ad2a5c9b4`, `6e6ed3cb3`; stale step rows after requeue are ignored); PD prefill, logprob, beam and grammar requests still return 503 **[open]**; validated by injected failures only |
| decode pool full | requests stall in `KVPoll.Bootstrapping` / `WaitingForInput` (300 s). Fix: raise watermarks and decode memory fraction (section 4) |
| atrium service unreachable | atrium child errors, composite continues with kvcr (`errors.AtriumLinker`) |
| worker dies | kvcr Guard keeps its DRAM serving; the directory cuts that worker's HBM chains (prefix-closed) so peers fall back to other sources or recompute |
| page size mismatch | must refuse to start **[open]** |

Correctness evidence so far: token-identical peer restore for kvcr at 2xTP2 and 2xTP4; atrium HBM-pool hits at 1P1D, 2P2D
TP1, 1P1D TP2 attention-DP and 2P2D TP2 attention-DP under Dynamo (0 load failures after setup fixes).

---

## 9. Metrics for validation

Every test must report per-tier hits, because they decide performance.

| Metric | Source |
|---|---|
| local radix hit, kvcr DRAM local / peer, atrium peer HBM, miss | `scripts/tier_hits.py` over SGLang prefill logs (`#cached-token`, `#new-token`) and atrium logs |
| `wins.KVCRDirectLinker`, `wins.AtriumLinker`, `errors.*` | `CompositeLinker.stats()` log lines (not yet exported as metrics **[open]**) |
| `admits`, `hits`, `hit_blocks`, `claims`, `moves` | atrium service log |
| gate counters `gate_held`, `gate_timeouts`, `load_errors` | `[ATRIUM_SGL] prefill stage stats` |
| decode token usage, `#prealloc-req`, 300 s timeouts | decode / prefill logs |
| requests, tok/s, TTFT p50/p99, errors | aiperf `profile_export_aiperf.json` |

---

## 10. Measured results

Setup: Qwen3-32B BF16, 2 prefill + 2 decode (TP1), real trace pacing (semianalysis weka traces through aiperf,
`--trace-idle-gap-cap-seconds 300`), concurrency 12, 900 s window, decode memory fraction 0.88, `gen_watermarks=0.35,0.45`.

| Arm | requests | errors | out tok/s | TTFT p50 | TTFT p99 | local HBM hit | atrium peer hit | miss |
|---|---|---|---|---|---|---|---|---|
| native SGLang | 241 | 0 | 83.1 | 40.0 s | 93.7 s | 8.9% | - | 91.1% |
| atrium only | 255 | 0 | 89.2 | 33.0 s | 83.3 s | 0.0% | 16.7% | 83.3% |
| kvcr alone | 259 | 0 | 90.7 | 34.6 s | 82.2 s | 13.9% (+0.3% kvcr DRAM) | - | 85.8% |
| kvcr + atrium | 258 | 1 | 90.9 | 35.2 s | 80.5 s | 14.1% (+0.1% kvcr DRAM) | 10.2% | 75.5% |

- All three non-native arms are 7-9% above native in tok/s and 12-18% lower in TTFT p50 (single runs, noise about 8%), and are indistinguishable from each other. kvcr + atrium has the lowest miss (75.5%) but no extra throughput: tiers add in hit rate, yet the paced workload at concurrency 12 does not turn hits into tok/s. kvcr's DRAM tier contributes about 0 here (no Dynamo hints, radix already holds the working set). The 1 error in the kvcr + atrium arm was not investigated.
- atrium-only gives a modest repeatable gain (+7% tok/s, TTFT p50 -17%); a second atrium run (m4, 900 s) gave 96.3 tok/s and TTFT p50 30.9 s.
- The gain is small because only 17% of tokens hit: the pool does not cover the live working set. The offline sizing sim predicted 97% with a pool larger than the live set; Race F saw +26-40% with a pool larger than its working set.
- Earlier "no gain" results are explained: 95-99% of tokens missed every tier, turns scattered across prefill GPUs (router not session-sticky), decode pool starvation (m1-m3).
- The peer-DRAM tier of kvcr needs the Dynamo router; the miniature used the SGLang router, so only kvcr's local DRAM hits are exercised **[open]**.

---

## 11. Implementation checklist for the team

| # | Task | State |
|---|---|---|
| 1 | SGLang: `composite_linker.py` and the 4-line factory branch | done (overlay) |
| 2 | atrium: `ATRIUM_SGL_COMPOSITE` late join (`composite.py`, 3 call sites in `prefill.py`) | done (branch `kvcr-integration`) |
| 3 | atrium compat fix for this SGLang (`Scheduler.enable_overlap` removed) | done |
| 4 | Assert page-size equality across children in `AtriumKvcrLinker` | **[open]** |
| 5 | Export `CompositeLinker.stats()` as metrics | **[open]** |
| 6 | Dynamo-router run with kv_hints to exercise kvcr peer DRAM + atrium together | **[open]** |
| 7 | Recompute fallback for PD prefill load failures (today 503) | **[open]** |
| 8 | Cost-based choice between equal-length sources (v2) | **[open]** |
| 9 | Aggregated workers (`ATRIUM_ROLE=agg`): needs export of live radix pages | not built |
| 10 | atrium commit gate inputs (workload files, pinned engine sources) from atrium maintainers | external |
