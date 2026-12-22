#!/bin/bash
# Miniature of the Race-F comparison: same 2P+2D TP1 stack, MEMFRAC 0.55, real trace pacing. Phase 1: native vs atrium-only (no kvcr). Env: CONC DUR WARM D R ARMS.
W=/workspace/atrium-kvcr-sglang; cd $W
export DMEMFRAC=${DMEMFRAC:-0.88} MEMFRAC=${MEMFRAC:-0.55} CONC=${CONC:-24} DUR=${DUR:-2100} WARM=${WARM:-4} STACK=stack_pd_atrium2_arena.sh
D=${D:-20261218}; R=${R:-m1}
for a in ${ARMS:-native atrium}; do
  echo "== $a"
  case $a in
    native) NATIVE=1 ARM=pd-native RUN=mini-native-$D-$R $W/run_pd2.sh;;
    atrium) TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32 \
      ATRIUM_SET="--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=${GENWM:-0.15,0.20} --set evict_global=1" \
      NATIVE=1 ARM=pd-atrium RUN=mini-atrium-$D-$R $W/run_pd2.sh;;
    kvcr) NATIVE=0 ARM=pd-native RUN=mini-kvcr-$D-$R $W/run_pd2.sh;;
    kvcratrium) TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32 \
      ATRIUM_SET="--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=${GENWM:-0.15,0.20} --set evict_global=1" \
      NATIVE=0 ARM=pd-atrium RUN=mini-kvcratrium-$D-$R $W/run_pd2.sh;;
    kvcratrium_nooff) COMPOSITE_PRIMARY_OFFLOAD=0 TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32 \
      ATRIUM_SET="--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=${GENWM:-0.15,0.20} --set evict_global=1" \
      NATIVE=0 ARM=pd-atrium RUN=mini-kvcratrium_nooff-$D-$R $W/run_pd2.sh;;
  esac
done
echo ALLDONE
