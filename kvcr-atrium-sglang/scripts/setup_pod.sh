#!/bin/bash
# Run from the local host: ./setup_pod.sh <pod>. Reinstalls the test stack into a fresh sglang daba845f image pod (PVC /workspace already holds src/).
set -e; P=$1; N=${NS:?namespace}
kubectl exec -n $N $P -- bash -c '
set -e; W=/workspace/atrium-kvcr-sglang/src; SG=/sgl-workspace/sglang
cp -r $W/sgl-oand/python/sglang/. $SG/python/sglang/
cp $W/overlay/python/sglang/srt/mem_cache/unified_cache/composite_linker.py $SG/python/sglang/srt/mem_cache/unified_cache/
cd $SG && patch -p1 < $W/overlay/linker_factory.patch
PIP=/opt/sglang/bin/pip
$PIP install --no-deps $W/kvcr-oand 2>&1 | tail -1
$PIP install --no-deps --no-build-isolation $W/atrium-6d87 2>&1 | tail -1
f=$(/opt/sglang/bin/python -c "import dynamo.sglang.kv_hints as m;print(m.__file__)")
sed -i "/^ *\"tp_size\",$/d; /^ *\"attn_dp_size\",$/d" $f   # Dynamo topology check: allow TP>1 and attention-DP
/opt/sglang/bin/python -c "import kvcr,atrium;from sglang.srt.mem_cache.unified_cache.composite_linker import AtriumKvcrLinker;print(\"ok\")"'
