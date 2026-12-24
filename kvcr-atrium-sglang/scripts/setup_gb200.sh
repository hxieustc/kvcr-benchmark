#!/bin/bash
# Inside a GB200 pod (arm64, lmsysorg/sglang nightly-dev-cu13-20261203-daba845f, PVC /workspace holds src/). Reinstalls the test stack.
set -e; W=/workspace/atrium-kvcr-sglang/src; SG=/sgl-workspace/sglang; PIP=/opt/sglang/bin/pip
cp -r $W/sgl-oand/python/sglang/. $SG/python/sglang/
cp $W/overlay/python/sglang/srt/mem_cache/unified_cache/composite_linker.py $SG/python/sglang/srt/mem_cache/unified_cache/
cd $SG && patch -p1 < $W/overlay/linker_factory.patch
$PIP install --no-deps $W/kvcr-oand 2>&1 | tail -1
$PIP install --no-deps --no-build-isolation $W/atrium-6d87 2>&1 | tail -1
/opt/sglang/bin/python -c "import kvcr,atrium;from sglang.srt.mem_cache.unified_cache.composite_linker import AtriumKvcrLinker;print('ok')"
