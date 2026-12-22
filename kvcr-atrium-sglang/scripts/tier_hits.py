#!/usr/bin/env python3
"""Per-tier cache hit accounting for one PD run directory (local postprocessing of downloaded logs).

Usage: tier_hits.py RUN_DIR [RUN_DIR ...]
Tokens are page_size (64) * pages. Tiers: local HBM radix = cached - kvcr DRAM - atrium peer HBM; miss = new tokens.
"""
import ast
import glob
import json
import re
import sys

PAGE = 64
BATCH = re.compile(r"Prefill batch.*?#new-token: (\d+), #cached-token: (\d+)")
KV_BLK = re.compile(r'"kvcr_transfer_blocks\[([a-z_]+)\]\.counter": (\d+)')
ATR = re.compile(r"ATRIUM_SGL prefill stage \d+ stats (\{.*?\}) relay")
SVC = re.compile(r"admits (\d+) hits (\d+) hit_blocks (\d+) prefills (\d+) claims (\d+) open \d+ moves (\d+)")
DEC = re.compile(r"Decode batch.*?token usage: ([0-9.]+)")


def prefill(path):
    new = cached = 0
    kv = {}
    atr = {}
    for ln in open(path, errors="replace"):
        m = BATCH.search(ln)
        if m:
            new += int(m[1])
            cached += int(m[2])
        for k, v in KV_BLK.findall(ln):
            kv[k] = int(v)
        m = ATR.search(ln)
        if m:
            atr = ast.literal_eval(m[1])
    return new, cached, kv, atr


def run(d):
    tot_new = tot_cached = 0
    kv_all = {}
    atr_hit_pages = atr_load_pages = 0
    for p in sorted(glob.glob(d + "/logs/prefill*.log")):
        n, c, kv, atr = prefill(p)
        tot_new += n
        tot_cached += c
        for k, v in kv.items():
            kv_all[k] = kv_all.get(k, 0) + v
        atr_hit_pages += atr.get("lookup_hit_pages", 0)
        atr_load_pages += atr.get("load_pages", 0)
    dram = kv_all.get("local_fill", 0) * PAGE
    peer_kvcr = sum(v for k, v in kv_all.items() if k not in ("local_fill", "local_deliver")) * PAGE
    peer_hbm = atr_load_pages * PAGE
    local = max(tot_cached - dram - peer_kvcr - peer_hbm, 0)
    total = tot_new + tot_cached
    svc = None
    try:
        last = [ln for ln in open(d + "/logs/atrium-service.log", errors="replace") if "admits" in ln][-1]
        svc = dict(zip(("admits", "hits", "hit_blocks", "prefills", "claims", "moves"), map(int, SVC.search(last).groups())))
    except (OSError, IndexError, AttributeError):
        pass
    use = []
    retracts = 0
    for p in glob.glob(d + "/logs/decode*.log"):
        for ln in open(p, errors="replace"):
            m = DEC.search(ln)
            if m:
                use.append(float(m[1]))
            if "Retract" in ln or "KV cache pool is full" in ln:
                retracts += 1
    pct = lambda x: round(100 * x / total, 1) if total else 0.0
    j = json.load(open(d + "/aiperf/profile_export_aiperf.json"))
    g = lambda k, s: j.get(k, {}).get(s)
    return {
        "run": d.rstrip("/").split("/")[-1],
        "prompt_tokens": total,
        "hit_pct": {"local_hbm": pct(local), "kvcr_dram_local": pct(dram), "kvcr_dram_peer": pct(peer_kvcr),
                    "atrium_peer_hbm": pct(peer_hbm), "miss": pct(tot_new)},
        "atrium_service": svc,
        "decode_token_usage": {"max": max(use, default=0), "mean": round(sum(use) / len(use), 3) if use else 0},
        "decode_retract_lines": retracts,
        "reqs": g("request_count", "avg"),
        "ttft_s": {k: round(g("time_to_first_token", k) / 1000, 1) for k in ("avg", "p50", "p99")},
        "itl_p50_ms": g("inter_token_latency", "p50"),
        "out_tok_s": round(g("output_token_throughput", "avg"), 1),
        "errors": g("error_request_count", "avg"),
    }


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(run(d)))
