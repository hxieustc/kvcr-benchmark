#!/bin/bash
W=/workspace/atrium-kvcr-sglang; cd $W
export MEMFRAC=${MEMFRAC:-0.55} CONC=${CONC:-32} DUR=${DUR:-600} STACK=stack_pd_atrium2_arena.sh
D=${D:-20261218}; R=${R:-r1}
echo "== native"; NATIVE=1 ARM=pd-native RUN=mp-native-$D-$R $W/run_pd.sh
echo "== kvcr";   NATIVE=0 ARM=pd-native RUN=mp-kvcr-$D-$R $W/run_pd.sh
echo "== kvcr+atrium"
TRTLLM_ATRIUM_HOST_GIB=48 TRTLLM_ATRIUM_RECLAIM=0 TRTLLM_ATRIUM_HOSTD_NIC_TLS=rc,cuda_copy HOSTD=1 ARENA_GIB=32 \
 ATRIUM_SET="--gen-pool --set gen_demote_targets=host_same_node --set gen_watermarks=0.15,0.20 --set evict_global=1" \
 NATIVE=0 ARM=pd-atrium RUN=mp-kvcratrium-$D-$R $W/run_pd.sh
echo ALLDONE
