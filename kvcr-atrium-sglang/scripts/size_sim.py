"""Offline hit-rate sizing: L lanes replay weka trajectories in (idle-gap-capped) real time; compare per-prefill-worker radix LRU alone
vs radix + one global atrium pool LRU. Capacities in 64-token blocks (Qwen3-32B: 16 MiB/block). Service time is a crude model; it only sets LRU survival time."""
import random, sys, heapq
from collections import OrderedDict
from trace_stats import load

CAP_IN = 120000; GAP_CAP = 300.0
PF_TPS = 8200.0; DEC_TPS = 60.0   # per-request prefill tok/s on a miss, decode tok/s (model constants, not measured)

class LRU:
    def __init__(s, cap): s.cap, s.d = cap, OrderedDict()
    def prefix_hit(s, hs):
        n = 0
        for h in hs:
            if h in s.d: n += 1
            else: break
        return n
    def touch(s, hs):
        for h in hs:
            s.d[h] = 1; s.d.move_to_end(h)
        while len(s.d) > s.cap: s.d.popitem(last=False)

def prep(T):
    out = []
    for r in T:
        k = next((i for i, x in enumerate(r) if x["in"] > CAP_IN), len(r))
        r = r[:k]
        if len(r) >= 10: out.append(r)
    return out

def run(T, L, P, cp, ca, win, warm, seed, sticky=True):
    rnd = random.Random(seed); order = list(range(len(T))); rnd.shuffle(order)
    rad = [LRU(cp) for _ in range(P)]; pool = LRU(ca) if ca else None
    ev = []; nxt = 0
    def lane_start(now, lane):
        nonlocal nxt
        ti = order[nxt % len(order)]; nxt += 1; r = T[ti]
        i0 = int(len(r) * rnd.uniform(0.25, 0.75)); return [ti, i0]
    st = {l: None for l in range(L)}
    for l in range(L):
        st[l] = lane_start(0, l); heapq.heappush(ev, (rnd.uniform(0, 5), l))
    tot = {"in": 0, "rad": 0, "pool": 0}; end = warm + win
    while ev:
        now, l = heapq.heappop(ev)
        if now > end: break
        ti, i = st[l]; r = T[ti]
        if i >= len(r): st[l] = lane_start(now, l); ti, i = st[l]; r = T[ti]
        x = r[i]; hs = x["hash_ids"]; w = (ti % P) if sticky else rnd.randrange(P)
        hr = rad[w].prefix_hit(hs); hp = pool.prefix_hit(hs) if pool else 0; h = max(hr, hp)
        if now >= warm:
            tot["in"] += len(hs); tot["rad"] += hr; tot["pool"] += max(hr, hp)
        svc = (len(hs) - h) * 64 / PF_TPS + x["out"] / DEC_TPS + 0.2
        rad[w].touch(hs)
        if pool: pool.touch(hs)
        st[l][1] = i + 1
        gap = min(x.get("think_time") or 0.0, GAP_CAP)
        heapq.heappush(ev, (now + svc + gap, l))
    return 100 * tot["rad"] / max(tot["in"], 1), 100 * tot["pool"] / max(tot["in"], 1)

if __name__ == "__main__":
    T = prep(load(sys.argv[1])); print("usable trajectories", len(T), "reqs", sum(map(len, T)))
    for P, D, KB, tag in ((2, 2, 2274, "MEMFRAC0.55"), (2, 2, 5100, "MEMFRAC0.8"), (4, 4, 5100, "MEMFRAC0.8")):
        for H in (0, 4096, 12288):   # host arena blocks across the pool (4096 = 64 GiB)
            ca = int(D * KB * 0.75 + H)
            row = []
            for L in (8, 16, 24, 32):
                rs = [run(T, L, P, KB, ca, 2400, 600, s) for s in range(3)]
                row.append(f"L{L}: {sum(a for a,_ in rs)/3:4.0f}->{sum(b for _,b in rs)/3:4.0f}")
            print(f"{P}P+{D}D {tag} pool {ca:6d}b (host {H:5d}) radix {KB}b/worker | " + "  ".join(row))
