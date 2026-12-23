#!/bin/bash
# atrium-only vs native investigation: usage gb_inv5.sh TAG "arm arm ..." (arms run in order, repeats allowed). CONC=5, fixed-count warmup.
[ "$(ps aux | grep -c "[g]b_inv.sh")" -gt 2 ] && { echo "driver already running"; exit 3; }
source /workspace/atrium-kvcr-sglang/gb200.env; cd /workspace/atrium-kvcr-sglang
export D=20261223 GENWM=0.35,0.45 CONC=5 DUR=900 WARM_S=300 WARM_N=87
free() { for i in $(seq 1 60); do busy=0; for p in 24000 24010 24011 24020 24021; do (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && busy=1; done; [ $busy = 0 ] && return 0; sleep 10; done; return 1; }
idle() { while ps aux | grep -q "[r]un_pd2.sh"; do sleep 20; done; }
real() { [ -f $1 ] && ! grep -q placeholder $1; }
idle; k=0
for a in $2; do
  k=$((k+1)); out=results/mini-$a-$D-inv5-$1-$k
  real $out/aiperf/profile_export_aiperf.json && { echo "skip $a $k"; continue; }
  for try in 1 2; do free || echo "ports busy before $a"; ARMS=$a R=inv5-$1-$k bash mini_driver.sh; real $out/aiperf/profile_export_aiperf.json && break; echo "retry $a $k"; sleep 60; done
  sleep 30
done
echo INV5DONE$1
