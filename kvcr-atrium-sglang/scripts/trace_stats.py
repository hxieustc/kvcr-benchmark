"""Flatten the weka traces (subagent entries nest 'requests') and print session structure + intra-trajectory block reuse."""
import json, glob, statistics as st, sys

def flat(rs):
    for x in rs:
        if "requests" in x: yield from flat(x["requests"])
        else: yield x

def load(d):
    return [sorted(flat(json.load(open(f))["requests"]), key=lambda x: x["t"]) for f in sorted(glob.glob(d + "/*.json"))]

if __name__ == "__main__":
    T = load(sys.argv[1]); q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    ins = [x["in"] for r in T for x in r]; gaps = [b["t"] - a["t"] for r in T for a, b in zip(r, r[1:])]
    print("trajectories", len(T), "reqs/traj p50", q([len(r) for r in T], .5), "max", max(len(r) for r in T))
    print("input tok/req p50", q(ins, .5), "p90", q(ins, .9), "max", max(ins))
    print("traj span s p50", q([r[-1]["t"] for r in T], .5), "p90", q([r[-1]["t"] for r in T], .9))
    print("gap s p50", q(gaps, .5), "p90", q(gaps, .9), "p99", q(gaps, .99))
    seen = tot = 0
    for r in T:
        s = set()
        for x in r:
            tot += len(x["hash_ids"]); seen += sum(h in s for h in x["hash_ids"]); s.update(x["hash_ids"])
    print("intra-trajectory block reuse ceiling %.1f%%" % (100 * seen / tot))
