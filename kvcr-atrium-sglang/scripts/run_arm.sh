#!/bin/bash
# Inside the pod. ARM=native|kvcr|composite RUN=<name> WORKERS TP [DUR=900] [CONC=16]. Starts the stack, waits, runs aiperf, stops the stack.
set -u; W=/workspace/atrium-kvcr-sglang; R=$W/results/$RUN; mkdir -p $R/aiperf
export CTXLEN=131072 YARN=1
# preflight: refuse to start on a busy port or GPU (a leftover stack once served the next arm's requests)
if curl -s -m 3 localhost:24000/v1/models >/dev/null; then echo 'port 24000 busy'; exit 2; fi
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 5000 ] || { echo 'GPU busy'; exit 2; }
$W/stack_agg.sh > $R/stack.out 2>&1 & SP=$!
for i in $(seq 1 120); do curl -s -m 5 localhost:24000/v1/models | grep -q Qwen && break; sleep 10; done
curl -s -m 5 localhost:24000/v1/models | grep -q Qwen || { echo "stack failed"; kill -TERM $SP; exit 1; }
sleep 15
cd $W; venv-aiperf/bin/aiperf profile -m /models-shared/Qwen3-32B --tokenizer /models-shared/Qwen3-32B --url localhost:24000 \
  --endpoint-type chat --streaming --input-file traces-dir --custom-dataset-type weka-trace --max-context-length 120000 \
  --ignore-trace-delays --concurrency ${CONC:-16} --benchmark-duration ${DUR:-900} --benchmark-grace-period 120 \
  --output-artifact-dir $R/aiperf > $R/aiperf.out 2>&1
kill -TERM $SP; sleep 40; echo done
