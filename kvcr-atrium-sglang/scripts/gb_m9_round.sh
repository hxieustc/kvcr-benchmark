#!/bin/bash
# m9 parallel round: usage gb_m9_round.sh ROUND "arm arm ...". Runs one round of the m9 suite on this pod (CONC=5, DUR900, WARM300).
# A run counts as done only when its aiperf export is a real result (a placeholder file marks runs reserved for another pod).
[ "$(ps aux | grep -c "[g]b_m9_round.sh")" -gt 2 ] && { echo "driver already running"; exit 3; }  # this shell and its subshell count as 2
source /workspace/atrium-kvcr-sglang/gb200.env; cd /workspace/atrium-kvcr-sglang
export D=20261222 GENWM=0.35,0.45 CONC=5 DUR=900 WARM_S=300
free() { for i in $(seq 1 60); do busy=0; for p in 24000 24010 24011 24020 24021; do (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && busy=1; done; [ $busy = 0 ] && return 0; sleep 10; done; return 1; }
idle() { while ps aux | grep -q "[r]un_pd2.sh"; do sleep 20; done; }  # an orphaned run from a dropped session must finish first
real() { [ -f $1 ] && ! grep -q placeholder $1; }
idle
for a in $2; do
  out=results/mini-$a-$D-m9-r$1
  real $out/aiperf/profile_export_aiperf.json && { echo "skip $a"; continue; }
  for try in 1 2; do free || echo "ports busy before $a"; ARMS=$a R=m9-r$1 bash mini_driver.sh; real $out/aiperf/profile_export_aiperf.json && break; echo "retry $a"; sleep 60; done
  sleep 30
done
echo ROUNDDONE$1
