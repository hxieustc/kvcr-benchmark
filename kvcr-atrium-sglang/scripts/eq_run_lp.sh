#!/bin/bash
# usage: eq_run.sh ARM(native|kvcratrium) RUN [kill]; brings up the 2P+2D stack as run_pd2.sh does, runs eq_client_lp.py instead of aiperf.
set -u; W=/workspace/atrium-kvcr-sglang; ARM=$1; RUN=$2; R=$W/results/$RUN; mkdir -p $R
export DMEMFRAC=0.88 MEMFRAC=0.55 STACK=stack_pd_atrium2_arena.sh EXPECT=5
if [ "$ARM" = native ]; then ENVV="NATIVE=1 ATRIUM=0"; elif [ "$ARM" = kvcr ]; then ENVV="NATIVE=0 ATRIUM=0"; elif [ "$ARM" = kvcratrium_nooff ]; then ENVV="NATIVE=0 ATRIUM=1 COMPOSITE_PRIMARY_OFFLOAD=0 TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32"; elif [ "$ARM" = atrium ] || [ "$ARM" = atrium_retain ]; then ENVV="NATIVE=1 ATRIUM=1 ATRIUM_SGL_P_RETAIN=$([ $ARM = atrium_retain ] && echo 1 || echo 0) TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32"; else ENVV="NATIVE=0 ATRIUM=1 TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32"; fi
env $ENVV RUN=$RUN ATRIUM_SET="--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=0.35,0.45 --set evict_global=1" $W/$STACK > $R/stack.out 2>&1 & SP=$!
for i in $(seq 1 150); do grep -q 'stack up' $R/stack.out 2>/dev/null && break; sleep 10; done
grep -Eq 'n=(2|4)$' $R/stack.out || { echo "stack failed"; kill -TERM $SP; exit 1; }
sleep 20
python3 $W/eq_client_lp.py /models-shared/Qwen3-32B $R/eq.json ${3:-} > $R/eq.out 2>&1
kill -TERM $SP; sleep 45; echo EQDONE$RUN
