#!/usr/bin/env bash
# Runs INSIDE the pod. One foreground process owns the whole aggregated stack (state agent, router, N workers);
# Ctrl-C / kill tears everything down. usage: ARM=native|kvcr|composite RUN=<name> WORKERS=2 TP=1 stack_agg.sh
set -uo pipefail
: "${ARM:?}" "${RUN:?}"; WORKERS="${WORKERS:-2}"; TP="${TP:-1}"; MODEL="${MODEL:-/models-shared/Qwen3-32B}"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1; YARN_ARGS=(); [ "${YARN:-0}" = 1 ] && YARN_ARGS=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}')
DRAM_GB="${DRAM_GB:-64}"; CTXLEN="${CTXLEN:-65536}"; MEMFRAC="${MEMFRAC:-0.8}"
OUT=/workspace/atrium-kvcr-sglang/results/$RUN; mkdir -p "$OUT/logs"
HOST=$(hostname -i | awk '{print $1}')
export DYN_NAMESPACE=kvcrqs DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_DISCOVERY_BACKEND=file DYN_FILE_KV=$OUT/dynkv \
  DYN_SYSTEM_HOST=127.0.0.1 DYN_RUNTIME_NUM_WORKER_THREADS=4 DYN_RUNTIME_MAX_BLOCKING_THREADS=8 TOKENIZERS_PARALLELISM=false \
  SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONHASHSEED=0 RUST_LOG=info OMP_NUM_THREADS=4 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
unset NATS_SERVER
mkdir -p "$DYN_FILE_KV"
cat > "$OUT/router-policy.yaml" <<'YAML'
worker_selection:
  aggregated:
    type: kvcr
YAML
pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait; exit' INT TERM EXIT
if [ "$ARM" != native ]; then
  DYN_SYSTEM_PORT=24004 python3 -m dynamo.kv_state_agent --max-slots 4 > "$OUT/logs/state-agent.log" 2>&1 & pids+=($!)
fi
ROUTER_ARGS=(--router-mode kv); [ "$ARM" != native ] && [ "${PLAIN_ROUTER:-0}" != 1 ] && ROUTER_ARGS+=(--router-policy-config "$OUT/router-policy.yaml")  # PLAIN_ROUTER=1: kvcr workers behind the stock kv router (diagnostic)
DYN_SYSTEM_PORT=24003 python3 -m dynamo.frontend --http-host 127.0.0.1 --http-port 24000 --namespace kvcrqs "${ROUTER_ARGS[@]}" \
  > "$OUT/logs/frontend.log" 2>&1 & pids+=($!)
for r in $(seq 0 $((WORKERS-1))); do
  gpus=$(seq -s, $((r*TP)) $((r*TP+TP-1)))
  MODE_ARGS=(--mem-fraction-static "$MEMFRAC")
  if [ "$ARM" = kvcr ] || [ "$ARM" = composite ]; then
    CFG=$(python3 -c "import json;print(json.dumps({'kvcr_service_socket_path':None,'dram_size_gb':$DRAM_GB,'advertise_host':'$HOST','control_port':$((24100+r*32)),'nixl_port':$((24200+r*32)),'publish_inventory':True,'startup_timeout_seconds':300,'operation_timeout_ms':20000,'abandon_timeout_ms':60000,'enable_telemetry':True,**({'atrium':{'service':'none'}} if '$ARM'=='composite' else {})}))")
    MODE_ARGS+=(--kv-cache-dtype bfloat16 --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr --unified-cache-external-linker-config "$CFG")
  fi
  CUDA_VISIBLE_DEVICES=$gpus DYN_SYSTEM_PORT=$((24001+r)) DYN_TCP_RPC_PORT=$((24030+r)) \
  python3 -m dynamo.sglang --endpoint dyn://kvcrqs.backend.generate --model-path "$MODEL" --served-model-name "$MODEL" \
    --tp-size "$TP" --host 127.0.0.1 --port $((24010+r)) --dtype bfloat16 --attention-backend trtllm_mha --page-size 64 \
    --context-length "$CTXLEN" "${YARN_ARGS[@]}" "${MODE_ARGS[@]}" --incremental-streaming-output --enable-metrics \
    --kv-events-config "{\"publisher\":\"zmq\",\"format\":\"dynamo\",\"topic\":\"\",\"endpoint\":\"tcp://*:$((24020+r))\"}" \
    > "$OUT/logs/worker-$r.log" 2>&1 & pids+=($!)
done
echo "stack up: ARM=$ARM workers=$WORKERS tp=$TP out=$OUT" ; wait
