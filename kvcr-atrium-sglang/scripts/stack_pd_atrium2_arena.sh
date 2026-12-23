#!/bin/bash
# Inside the pod. (ranks are named by CUDA ordinal: use --base-gpu-id, never CUDA_VISIBLE_DEVICES, or ranks collide)
# PD arm with atrium on BOTH sides: service + 2 prefill (GPU0,1: kvcr+atrium composite, ATRIUM_ROLE=ctx)
# + 2 decode (GPU2,3: ATRIUM_ROLE=gen) + sglang-router. RUN=<name>; ATRIUM=0 -> plain SGLang PD (baseline).
W=/workspace/atrium-kvcr-sglang; MODEL=${MODEL:-/models-shared/Qwen3-32B}; OUT=$W/results/$RUN; mkdir -p $OUT/logs
HOST=$(hostname -i | awk '{print $1}'); pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait; exit' INT TERM EXIT
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONHASHSEED=0 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
ADDR=$OUT/atrium.addr
SET=(${ATRIUM_SET:---gen-pool})
if [ "${ATRIUM:-1}" != 0 ]; then
python3 -m atrium.service --expect ${EXPECT:-$((4+${HOSTD:-0}))} --address-file $ADDR "${SET[@]}" > $OUT/logs/atrium-service.log 2>&1 & pids+=($!)
sleep 5
if [ "${HOSTD:-0}" = 1 ]; then python3 -m atrium.hostd --numa 0 --service $ADDR > $OUT/logs/hostd.log 2>&1 & pids+=($!); sleep 8; fi
fi
YARN=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}')
COMMON=(--model-path $MODEL --host 127.0.0.1 --dtype bfloat16 --attention-backend trtllm_mha --page-size 64 --context-length 131072 "${YARN[@]}" --mem-fraction-static ${MEMFRAC:-0.8} --kv-cache-dtype bfloat16 --disaggregation-transfer-backend nixl --enable-metrics)
for i in 0 1; do
 CFG=$(python3 -c "import json;print(json.dumps({'kvcr_service_socket_path':None,'dram_size_gb':64,'advertise_host':'$HOST','control_port':$((24100+i)),'nixl_port':$((24200+i)),'publish_inventory':False,'startup_timeout_seconds':300,'operation_timeout_ms':20000,'abandon_timeout_ms':60000,'enable_telemetry':True,'atrium':{'service':'none'}}))")
 LINK=(--enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr --unified-cache-external-linker-config "$CFG"); [ "${NATIVE:-0}" = 1 ] && LINK=()  # NATIVE=1: plain SGLang PD, no kvcr linker
 ATR=(env ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_COMPOSITE=1); [ "${NATIVE:-0}" = 1 ] && ATR=(env ATRIUM_ROLE=ctx ATRIUM_SERVICE_ADDR_FILE=$ADDR)  # no kvcr linker: atrium owns the linker slot
 [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
 "${ATR[@]}" python3 -m sglang.launch_server "${COMMON[@]}" --base-gpu-id $i --port $((24010+i)) --disaggregation-mode prefill --disaggregation-bootstrap-port $((24050+i)) \
  "${LINK[@]}" ${PF_EXTRA:-} > $OUT/logs/prefill$i.log 2>&1 & pids+=($!)
 d=$((i+2)); ATR=(env ATRIUM_ROLE=gen ATRIUM_SERVICE_ADDR_FILE=$ADDR ATRIUM_SGL_ARENA_GIB=${ARENA_GIB:-0}); [ "${ATRIUM:-1}" = 0 ] && ATR=(env)
 "${ATR[@]}" python3 -m sglang.launch_server "${COMMON[@]}" --base-gpu-id $d --port $((24020+i)) --disaggregation-mode decode --mem-fraction-static ${DMEMFRAC:-${MEMFRAC:-0.8}} > $OUT/logs/decode$i.log 2>&1 & pids+=($!)
done
for i in $(seq 1 120); do n=0; for p in 24010 24011 24020 24021; do curl -s -m 3 localhost:$p/health >/dev/null && n=$((n+1)); done; [ $n = 4 ] && break; sleep 10; done
RUST_LOG=${ROUTER_LOG:-info} $W/venv-router/bin/python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:24010 24050 --prefill http://127.0.0.1:24011 24051 \
  --decode http://127.0.0.1:24020 --decode http://127.0.0.1:24021 --host 127.0.0.1 --port 24000 > $OUT/logs/router.log 2>&1 & pids+=($!)
echo "pd2 stack up: $OUT n=$n"; wait
