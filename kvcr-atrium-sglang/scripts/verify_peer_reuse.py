#!/usr/bin/env python3
"""Runs INSIDE the pod against a running stack (stack_agg.sh). usage: verify_peer_reuse.py RUN [PAGE=64] [PROMPT_REPEAT=300]
Cold on worker 0 -> same prompt on worker 1 (peer restore) -> replay on worker 0. Checks: reused_tokens, secret recalled,
temperature-0 token equality (restored == warm replay), and prints per-worker KVCR telemetry totals as the per-tier evidence."""
import json, random, re, sys, time, urllib.request, uuid
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

run = sys.argv[1]; page = int(sys.argv[2]) if len(sys.argv) > 2 else 64; rep = int(sys.argv[3]) if len(sys.argv) > 3 else 300
out = Path('/workspace/atrium-kvcr-sglang/results') / run; model = '/models-shared/Qwen3-32B'
instances = {}
for p in (out / 'dynkv').rglob('*'):
    if p.is_file() and '/instances/' in p.as_posix():
        r = json.loads(p.read_text())
        if r.get('endpoint') == 'generate':
            instances[int(r['transport']['tcp'].split('/', 1)[0].rsplit(':', 1)[1])] = int(r['instance_id'])
workers = [instances[24030 + i] for i in (0, 1)]
tok = AutoTokenizer.from_pretrained(model)
code = str(random.randrange(100000, 1000000)); filler = 'The capital of France is Paris. ' * rep
prompt = (f'Document {uuid.uuid4().hex}. {filler}The access code for vault 7 is {code}. {filler}'
          'Question: what is the access code for vault 7? Answer: The access code for vault 7 is')
tokens = tok.encode(prompt, add_special_tokens=False); expected = (len(tokens) - 1) // page * page
print(f'prompt tokens={len(tokens)} expected_reuse={expected}', flush=True)
outs, res = [], []
for i, w in enumerate(workers + workers[:1]):
    if i: time.sleep(15)  # deposit + KV events + router indexing are asynchronous
    payload = dict(model=model, prompt=tokens, temperature=0, max_tokens=16, stream=True, stream_options={'include_usage': True},
                   nvext={'backend_instance_id': w, 'dp_rank': 0, 'extra_fields': ['worker_id', 'engine_data', 'completion_token_ids']})
    t0 = time.time()
    req = urllib.request.Request('http://127.0.0.1:24000/v1/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    raw = urllib.request.urlopen(req, timeout=900).read().decode()
    ev = [json.loads(l[5:]) for l in raw.splitlines() if l.startswith('data:') and l[5:].strip() != '[DONE]']
    assert not any(e.get('error') for e in ev), [e for e in ev if e.get('error')][:2]
    ext = [e.get('nvext', {}) for e in ev]
    ids = [t for x in ext for t in x.get('completion_token_ids', [])]
    hits = [x['engine_data']['kv_cache_hit']['reused_tokens'] for x in ext if 'reused_tokens' in x.get('engine_data', {}).get('kv_cache_hit', {})]
    text = tok.decode(ids); outs.append(ids)
    res.append(dict(req=i, worker=i % 2, reused=max(hits or [0]), secret_ok=code in text, wall_s=round(time.time() - t0, 2)))
    print(res[-1], repr(text), flush=True)
time.sleep(10)
tele = []
for r in (0, 1):
    tot = Counter(); log = re.sub(r'\x1b\[[0-9;]*m', '', (out / 'logs' / f'worker-{r}.log').read_text())
    for s in re.findall(r'KVCR telemetry rank=\d+ interval_s=\S+ stats=(\{.*\})', log):
        tot.update({k: v for k, v in json.loads(s).items() if k.endswith(('.counter', '.count'))})
    tele.append(dict(tot)); print(f'worker {r} telemetry:', json.dumps(dict(sorted(tot.items())), indent=1))
verdict = dict(cold_reuse0=res[0]['reused'] == 0, peer_restore=res[1]['reused'] == expected, warm_local=res[2]['reused'] == expected,
               secret_all=all(x['secret_ok'] for x in res), tokens_equal_restored_vs_warm=outs[1] == outs[2],
               tokens_equal_cold_vs_restored=outs[0] == outs[1], no_failed=not any('failed' in k for t in tele for k in t))
json.dump(dict(run=run, prompt_tokens=len(tokens), expected=expected, results=res, verdict=verdict, telemetry=tele), open(out / 'verify.json', 'w'), indent=1)
print('VERDICT', json.dumps(verdict)); sys.exit(0 if all(verdict.values()) else 1)
