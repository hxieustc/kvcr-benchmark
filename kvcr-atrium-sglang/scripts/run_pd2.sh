#!/bin/bash
# Race-F-style client (real trace delays capped at 300 s, trajectory start 0.25-0.75, per-lane warmup) on the 2P+2D stack. ARM=pd-native|pd-atrium RUN=<name> [DUR=2100] [CONC=24] [WARM=4].
set -u; W=/workspace/atrium-kvcr-sglang; R=$W/results/$RUN; mkdir -p $R/aiperf
if curl -s -m 3 localhost:24000/health >/dev/null; then echo 'port 24000 busy'; exit 2; fi
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 5000 ] || { echo 'GPU busy'; exit 2; }
A=1; [ "$ARM" = pd-native ] && A=0
ATRIUM=$A RUN=$RUN $W/${STACK:-stack_pd_atrium2.sh} > $R/stack.out 2>&1 & SP=$!
for i in $(seq 1 150); do grep -q 'stack up' $R/stack.out 2>/dev/null && break; sleep 10; done
if case "${STACK:-}" in *stack_dyn_pd*) true;; *) false;; esac; then  # dynamo: ready when the frontend lists the model
  for i in $(seq 1 90); do o=$(curl -s -m 5 localhost:24000/v1/models); case "$o" in *Qwen*) break;; esac; sleep 10; done
  case "$o" in *Qwen*) ;; *) echo "stack failed"; kill -TERM $SP; exit 1;; esac
else grep -Eq 'n=(2|4)$' $R/stack.out || { echo "stack failed"; kill -TERM $SP; exit 1; }; fi
sleep 20
cd $W; venv-aiperf/bin/aiperf profile -m ${MODEL:-/models-shared/Qwen3-32B} --tokenizer ${MODEL:-/models-shared/Qwen3-32B} --url localhost:24000 \
  --endpoint-type chat --streaming --input-file traces-dir --custom-dataset-type weka-trace --max-context-length 120000 \
  --trace-idle-gap-cap-seconds 300 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 --random-seed 42 --warmup-duration ${WARM_S:-300} --warmup-grace-period 600 --use-server-token-count --concurrency ${CONC:-16} --benchmark-duration ${DUR:-600} --benchmark-grace-period 120 \
  --output-artifact-dir $R/aiperf > $R/aiperf.out 2>&1
kill -TERM $SP; sleep 45; echo done
