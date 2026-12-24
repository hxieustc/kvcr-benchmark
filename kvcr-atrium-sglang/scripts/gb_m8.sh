#!/bin/bash
# Inside the GB200 pod. m8: atrium-only vs kvcr+atrium vs kvcr+atrium with kvcr write-through offload off; 3 repeats, arm order rotated per repeat.
source /workspace/atrium-kvcr-sglang/gb200.env; cd /workspace/atrium-kvcr-sglang
export D=20261222 GENWM=0.35,0.45 CONC=24 DUR=900 WARM_S=300
ARMS="atrium kvcratrium kvcratrium_nooff" R=m8-r1 bash mini_driver.sh
ARMS="kvcratrium kvcratrium_nooff atrium" R=m8-r2 bash mini_driver.sh
ARMS="kvcratrium_nooff atrium kvcratrium" R=m8-r3 bash mini_driver.sh
echo M8DONE
