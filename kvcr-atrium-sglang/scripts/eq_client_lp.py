"""Output-equality and failure client: greedy requests through the router, two rounds (cold, cache-hit), optional kill of prefill worker 2 then a third round."""
import json, random, sys, time, subprocess, urllib.request
URL = "http://localhost:24000/v1/chat/completions"; MODEL = sys.argv[1]; OUT = sys.argv[2]; KILL = len(sys.argv) > 3 and sys.argv[3] == "kill"
rng = random.Random(7); words = [f"w{rng.randrange(100000)}" for _ in range(4000)]
prefixes = [" ".join(rng.choice(words) for _ in range(3500)) for _ in range(int(__import__("os").environ.get("NPREF","6")))]
asks = ["Summarize the text in one sentence.", "List five of the words that appear most often.", "Reply with the first word only.", "Count the words in the first line."]
reqs = [(i, j, f"{p}\n\n{a}") for i, p in enumerate(prefixes) for j, a in enumerate(asks)]
def ask(text):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 48, "seed": 1, "logprobs": True, "top_logprobs": 1}).encode()
    try:
        r = urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=300)
        c = json.load(r)["choices"][0]
        return c["message"]["content"] + "\u0001" + json.dumps([round(t["logprob"], 4) for t in (c.get("logprobs") or {}).get("content", [])[:8]])
    except Exception as e:
        return "ERR:" + repr(e)[:80]
res = {}
def rnd(name, order):
    t = time.time(); res[name] = {f"{i}.{j}": ask(t_) for i, j, t_ in order}
    print(name, "done", round(time.time() - t, 1), "s errors", sum(v.startswith("ERR:") for v in res[name].values()), flush=True)
rnd("round1_cold", reqs)
order = reqs[:]; random.Random(3).shuffle(order); rnd("round2_hit", order)
if KILL:
    pid = subprocess.run("pgrep -f '[-]-port 24011'", shell=True, capture_output=True, text=True).stdout.split()
    print("killing prefill-2 pids", pid, flush=True); subprocess.run(["kill", "-9"] + pid)
    time.sleep(10); rnd("round3_after_prefill2_kill", order)
json.dump(res, open(OUT, "w"))
