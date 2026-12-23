#!/bin/bash
# Inside the pod. TP2 PD with atrium: 1 prefill (GPU0-1, TP2, kvcr+atrium composite, ctx) + 1 decode (GPU2-3, TP2, gen) + router.
# RUN=<name>; ATRIUM=0 -> plain PD. atrium --expect 4 = 2 prefill ranks + 2 decode ranks.
W=/workspace/atrium-kvcr-sglang; MODEL=${MODEL:-/models-shared/Qwen3-32B}; OUT=$W/results/$RUN; mkdir -p $OUT/logs
HOST=$(hostname -i | awk '{print $1}'); pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait; exit' INT TERM EXIT
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONHASHSEED=0 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
ADDR=$OUT/atrium.addr
if [ "${ATRIUM:-1}" != 0 ]; then python3 -m atrium.service --expect 4 --address-file $ADDR --gen-pool > $OUT/logs/atrium-service.log 2>&1 & pids+=($!); sleep 5; fi
YARN=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}')
COMMON=(--model-path $MODEL --host 127.0.0.1 --dtype bfloat16 --attention-backend trtllm_mha --page-size 64 --context-length 131072 "${YARN[@]}" --mem-fraction-static 0.8 --kv-cache-dtype bfloat16 --disaggregation-transfer-backend nixl --enable-metrics --tp-size 2 ${EXTRA_ARGS:-})
CFG=$(python3 -c "import json;print(json.dumps({'kvcr_service_socket_path':None,'dram_size_gb':64,'advertise_host':'$HOST','control_port':24100,'nixl_port':24200,'publish_inventory':False,'startup_timeout_seconds':300,'operation_timeout_ms':20000,'abandon_timeout_ms':60000,'enable_telemetry':True,'atrium':{'service':'none'}}))")
LINK=(--enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr --unified-cache-external-linker-config "$CFG"); [ "${NATIVE:-0}" = 1 ] && LINK=()  # array: the JSON must stay one argv word
ATR=(env ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_COMPOSITE=${COMPOSITE:-1}); [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
"${ATR[@]}" python3 -m sglang.launch_server "${COMMON[@]}" --base-gpu-id 0 --port 24010 --disaggregation-mode prefill --disaggregation-bootstrap-port 24050 \
  "${LINK[@]}" > $OUT/logs/prefill.log 2>&1 & pids+=($!)
ATR=(env ATRIUM_ROLE=gen ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_ARENA_GIB=0); [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
"${ATR[@]}" python3 -m sglang.launch_server "${COMMON[@]}" --base-gpu-id 2 --port 24020 --disaggregation-mode decode > $OUT/logs/decode.log 2>&1 & pids+=($!)
for i in $(seq 1 120); do n=0; for p in 24010 24020; do curl -s -m 3 localhost:$p/health >/dev/null && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
$W/venv-router/bin/python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:24010 24050 --decode http://127.0.0.1:24020 --host 127.0.0.1 --port 24000 > $OUT/logs/router.log 2>&1 & pids+=($!)
echo "pdtp2 stack up: $OUT n=$n"; wait
