#!/bin/bash
# Inside the pod. ARM=kvcr|composite TP=2 WORKERS=2 RUN=<name>: start stack_agg, wait, run verify_peer_reuse.py, stop stack.
set -u; W=/workspace/atrium-kvcr-sglang; R=$W/results/$RUN; mkdir -p $R
export CTXLEN=${CTXLEN:-65536}
if curl -s -m 3 localhost:24000/v1/models >/dev/null; then echo 'port 24000 busy'; exit 2; fi
$W/stack_agg.sh > $R/stack.out 2>&1 & SP=$!
for i in $(seq 1 120); do curl -s -m 5 localhost:24000/v1/models | grep -q Qwen && break; sleep 10; done
curl -s -m 5 localhost:24000/v1/models | grep -q Qwen || { echo "stack failed"; kill -TERM $SP; exit 1; }
sleep 20
python3 $W/verify_peer_reuse.py $RUN 64 300 2>&1 | tee $R/verify.out
kill -TERM $SP; sleep 40; echo done
