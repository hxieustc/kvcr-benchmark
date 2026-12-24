#!/usr/bin/env bash
# Inside the pod. Dynamo PD + kvcr peer pooling (prefill workers, inventory published) + atrium (prefill ctx + decode gen), TP1.
# 2 prefill (GPU0,1: kvcr+atrium composite) + 2 decode (GPU2,3: atrium gen). RUN=<name>; ATRIUM=0 -> no atrium env/service.
set -uo pipefail
: "${RUN:?}"; MODEL=/models-shared/Qwen3-32B; W=/workspace/atrium-kvcr-sglang; OUT=$W/results/$RUN; mkdir -p $OUT/logs
HOST=$(hostname -i | awk '{print $1}')
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 DYN_NAMESPACE=kvcrqs DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_DISCOVERY_BACKEND=file DYN_FILE_KV=$OUT/dynkv \
  DYN_SYSTEM_HOST=127.0.0.1 DYN_RUNTIME_NUM_WORKER_THREADS=4 DYN_RUNTIME_MAX_BLOCKING_THREADS=8 TOKENIZERS_PARALLELISM=false \
  SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONHASHSEED=0 RUST_LOG=info OMP_NUM_THREADS=4 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
unset NATS_SERVER; mkdir -p $DYN_FILE_KV
YARN=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}')
printf 'worker_selection:\n  prefill:\n    type: kvcr\n' > $OUT/router-policy.yaml
pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait; exit' INT TERM EXIT
ADDR=$OUT/atrium.addr
if [ "${ATRIUM:-1}" != 0 ]; then python3 -m atrium.service --expect 4 --address-file $ADDR --gen-pool > $OUT/logs/atrium-service.log 2>&1 & pids+=($!); sleep 5; fi
DYN_SYSTEM_PORT=24004 python3 -m dynamo.kv_state_agent --max-slots 4 > $OUT/logs/state-agent.log 2>&1 & pids+=($!)
DYN_SYSTEM_PORT=24003 python3 -m dynamo.frontend --http-host 127.0.0.1 --http-port 24000 --namespace kvcrqs --router-mode kv --router-policy-config $OUT/router-policy.yaml > $OUT/logs/frontend.log 2>&1 & pids+=($!)
COMMON=(--model-path $MODEL --served-model-name $MODEL --host $HOST --dtype bfloat16 --attention-backend trtllm_mha --page-size 64 --context-length 131072 "${YARN[@]}" --mem-fraction-static 0.8 --kv-cache-dtype bfloat16 --disaggregation-transfer-backend nixl --incremental-streaming-output --enable-metrics)
for r in 0 1; do
  CFG=$(python3 -c "import json;print(json.dumps({'kvcr_service_socket_path':None,'dram_size_gb':64,'advertise_host':'$HOST','control_port':$((24100+r*32)),'nixl_port':$((24200+r*32)),'publish_inventory':True,'startup_timeout_seconds':300,'operation_timeout_ms':20000,'abandon_timeout_ms':60000,'enable_telemetry':True,'atrium':{'service':'none'}}))")
  ATR=(env ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_COMPOSITE=1); [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
  DYN_SYSTEM_PORT=$((24001+r)) DYN_TCP_RPC_PORT=$((24030+r)) "${ATR[@]}" python3 -m dynamo.sglang --endpoint dyn://kvcrqs.prefill.generate "${COMMON[@]}" --base-gpu-id $r --port $((24010+r)) \
    --disaggregation-mode prefill --disaggregation-bootstrap-port $((24050+r)) \
    --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr --unified-cache-external-linker-config "$CFG" \
    --kv-events-config "{\"publisher\":\"zmq\",\"format\":\"dynamo\",\"topic\":\"\",\"endpoint\":\"tcp://*:$((24020+r))\"}" > $OUT/logs/prefill$r.log 2>&1 & pids+=($!)
  ATR=(env ATRIUM_ROLE=gen ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_ARENA_GIB=0); [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
  DYN_SYSTEM_PORT=$((24006+r)) DYN_TCP_RPC_PORT=$((24040+r)) "${ATR[@]}" python3 -m dynamo.sglang --endpoint dyn://kvcrqs.backend.generate "${COMMON[@]}" --base-gpu-id $((r+2)) --port $((24060+r)) \
    --disaggregation-mode decode > $OUT/logs/decode$r.log 2>&1 & pids+=($!)
done
echo "dynpd stack up: $OUT" ; wait
