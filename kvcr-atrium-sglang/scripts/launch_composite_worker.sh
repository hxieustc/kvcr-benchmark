#!/usr/bin/env bash
# Launch ONE aggregated/prefill SGLang worker with the atrium+kvcr composite linker (arm C). Not yet run on hardware.
# usage: RANK=0 TP=1 MODEL_PATH=/model ATRIUM_SERVICE=host:port KVCR_CFG='{...}' launch_composite_worker.sh
set -euo pipefail
: "${RANK:?}" "${MODEL_PATH:?}" "${ATRIUM_SERVICE:?}" "${KVCR_CFG:?}"
TP="${TP:-1}"
# the composite is selected by an "atrium" key in the kvcr config (backend name stays kvcr: Dynamo's hint check needs it)
LINKER_CFG=$(python3 - <<PY
import json, os
c = json.loads(os.environ["KVCR_CFG"]); c["atrium"] = {"service": os.environ["ATRIUM_SERVICE"]}
print(json.dumps(c))
PY
)
ATRIUM_ROLE=ctx ATRIUM_SERVICE="$ATRIUM_SERVICE" ATRIUM_SGL_COMPOSITE=1 \
exec python3 -m dynamo.sglang --model-path "$MODEL_PATH" --tp-size "$TP" --page-size 64 \
  --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr \
  --unified-cache-external-linker-config "$LINKER_CFG" "$@"
