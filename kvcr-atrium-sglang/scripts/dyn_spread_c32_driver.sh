#!/bin/bash
# Inside the pod. Dynamo-router PD, kvcr-only vs kvcr+atrium, high concurrency, alternating, 2 repeats.
export DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT=0
W=/workspace/atrium-kvcr-sglang; cd $W
for R in r1 r2; do for A in pd-native pd-atrium; do
  n=kvcronly; [ $A = pd-atrium ] && n=kvcratrium
  ARM=$A RUN=dynpd-spread-$n-20261218-c32-$R STACK=stack_dyn_pd.sh CONC=32 DUR=900 bash $W/run_pd.sh
  echo "finished $n $R"
done; done
