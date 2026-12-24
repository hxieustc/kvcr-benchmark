import ast, sys, pathlib
src = pathlib.Path(sys.argv[1])
want = {  # target -> leading params atrium's hook takes (prefill.SIGNATURES)
 "sglang.srt.managers.scheduler.Scheduler.process_input_requests": ("self","recv_reqs"),
 "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_reqs_to_next_stage": ("self","recv_reqs"),
 "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.check_prefetch_progress": ("self","request"),
 "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.match": ("self","key","req","result"),
 "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill": ("self","batch"),
 "sglang.srt.managers.scheduler_components.request_retirer.RequestRetirer.release": ("self","req"),
}
for tgt, params in want.items():
    parts = tgt.split("."); cls, fn = parts[-2], parts[-1]; mod = "/".join(parts[:-2]) + ".py"
    p = src / mod
    if not p.exists(): print("NOFILE", tgt); continue
    found = None
    for n in ast.walk(ast.parse(p.read_text())):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == fn:
                    found = [a.arg for a in m.args.args]
    print("OK  " if found and tuple(found[:len(params)]) == params else "DIFF", tgt.split(".",3)[-1], found)
