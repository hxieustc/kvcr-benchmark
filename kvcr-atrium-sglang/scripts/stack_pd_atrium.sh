#!/bin/bash
# Inside the pod. PD arm: atrium service + 1 prefill (GPU0, ATRIUM_ROLE=ctx, composite kvcr+atrium) + 1 decode (GPU1, plain) + sglang-router.
# RUN=<name>  [ATRIUM=0 -> prefill without the atrium env, composite linker only]
W=/workspace/atrium-kvcr-sglang; MODEL=/models-shared/Qwen3-32B; OUT=$W/results/$RUN; mkdir -p $OUT/logs
HOST=$(hostname -i | awk '{print $1}'); pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait; exit' INT TERM EXIT
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONHASHSEED=0 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
ADDR=$OUT/atrium.addr   # unique per run (RUN is unique), so nothing to clean up
python3 -m atrium.service --expect 1 --address-file $ADDR > $OUT/logs/atrium-service.log 2>&1 & pids+=($!)
sleep 5
YARN=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}')
CFG=$(python3 -c "import json;print(json.dumps({'kvcr_service_socket_path':None,'dram_size_gb':64,'advertise_host':'$HOST','control_port':24100,'nixl_port':24200,'publish_inventory':False,'startup_timeout_seconds':300,'operation_timeout_ms':20000,'abandon_timeout_ms':60000,'enable_telemetry':True,'atrium':{'service':'none'}}))")
ATR=(env ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_COMPOSITE=1)
[ "${ATRIUM:-1}" = 0 ] && ATR=(env)
CUDA_VISIBLE_DEVICES=0 "${ATR[@]}" python3 -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port 24010 --dtype bfloat16 \
  --attention-backend trtllm_mha --page-size 64 --context-length 131072 "${YARN[@]}" --mem-fraction-static 0.8 \
  --disaggregation-mode prefill --disaggregation-transfer-backend nixl --disaggregation-bootstrap-port 24050 \
  --kv-cache-dtype bfloat16 --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr \
  --unified-cache-external-linker-config "$CFG" --enable-metrics > $OUT/logs/prefill.log 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=1 python3 -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port 24011 --dtype bfloat16 \
  --attention-backend trtllm_mha --page-size 64 --context-length 131072 "${YARN[@]}" --mem-fraction-static 0.8 \
  --disaggregation-mode decode --disaggregation-transfer-backend nixl --kv-cache-dtype bfloat16 > $OUT/logs/decode.log 2>&1 & pids+=($!)
for i in $(seq 1 90); do curl -s -m 3 localhost:24010/health >/dev/null && curl -s -m 3 localhost:24011/health >/dev/null && break; sleep 10; done
$W/venv-router/bin/python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:24010 24050 --decode http://127.0.0.1:24011 \
  --host 127.0.0.1 --port 24000 > $OUT/logs/router.log 2>&1 & pids+=($!)
echo "pd stack up: $OUT"; wait
