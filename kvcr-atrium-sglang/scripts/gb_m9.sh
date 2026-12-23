#!/bin/bash
# m9: five arms at CONC=5 (native median TTFT 3-4 s), 3 counted repeats, arm order rotated; atrium-only gets an extra cold first run (m9-cold, not counted).
# Restartable: a run with aiperf/profile_export_aiperf.json is skipped. Waits for the router/worker ports to be free between runs.
source /workspace/atrium-kvcr-sglang/gb200.env; cd /workspace/atrium-kvcr-sglang
export D=20261222 GENWM=0.35,0.45 CONC=5 DUR=900 WARM_S=300
free() { for i in $(seq 1 60); do busy=0; for p in 24000 24010 24011 24020 24021; do (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && busy=1; done; [ $busy = 0 ] && return 0; sleep 10; done; return 1; }
one() { # arm tag
  local out=results/mini-$1-$D-$2
  [ -f $out/aiperf/profile_export_aiperf.json ] && { echo "skip $1 $2"; return; }
  for try in 1 2; do free || echo "ports busy before $1 $2"; ARMS=$1 R=$2 bash mini_driver.sh; [ -f $out/aiperf/profile_export_aiperf.json ] && return; echo "retry $1 $2"; sleep 60; done
}
one atrium m9-cold
for r in 1 2 3; do
  case $r in
    1) ORDER="native kvcr atrium kvcratrium kvcratrium_nooff";;
    2) ORDER="kvcr atrium kvcratrium kvcratrium_nooff native";;
    3) ORDER="atrium kvcratrium kvcratrium_nooff native kvcr";;
  esac
  for a in $ORDER; do one $a m9-r$r; sleep 30; done
done
echo M9DONE
