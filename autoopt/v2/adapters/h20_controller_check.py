"""Offline decision-control checks. Synthetic observations exist only in a temporary directory."""
from pathlib import Path
import tempfile
from unittest.mock import patch

from . import h20_suite as h
from ..schemas import digest,card
from ..policy_studio import defaults,validate as validate_profile


def alternative(layer="program_kernel",mech="blocked-sum",k="request_ms",f=.7,cost=2):
    return dict(layer=layer,mechanism=mech,hypothesis="change one measured axis",expected_counter=k,direction="down",
                falsification="paired counter fails to decrease",f=f,local_speedup=2,cost_s=cost)


def check():
    meta={"host_wall_s":1,"metric":10.0,"kernel_event_ms":0.0}
    slow=alternative(mech="small",f=.1,cost=10000); fast=alternative()
    down=alternative(mech="zero",k="kernel_event_ms")
    selected,rank=h.rank_interventions({"alternatives":[down,slow,fast]},meta,[],"parent")
    assert selected["mechanism"]==fast["mechanism"] and rank[0]["eliminated"]=="already zero" and rank[1]["charged_cost_s"]==16
    prior=[{"parent_sha":"parent","selected_plan":selected,"counter_falsified":True}]
    chosen,_=h.rank_interventions({"alternatives":[fast,slow]},meta,prior,"parent")
    assert chosen["mechanism"]=="small"
    assert h.rank_interventions({"alternatives":[fast,slow]},meta,prior,"other-parent")[0]["mechanism"]==fast["mechanism"]

    def arm(w,spec,level,gpu,base,ticket=None):
        axis=h.actual_layer(w,spec)
        value={"program_kernel":8.0,"io_or_host_device":7.0,"joint_2x2":6.0,"none":10.0}[axis]
        return dict(metric=value,unit="control only",kernel_event_ms=value/2,host_wall_s=1,correct=True,
                    device={"model":"control fixture"},binary_sha256=digest(spec["edits"]),source_digest=digest(spec),
                    spec_sha256=digest(spec))

    def fixture(host_slot):
        def provider(ident,request,timeout):
            slot=request["slot"];layer="io_or_host_device" if slot==host_slot else "program_kernel"
            if "plan" not in request:
                p=alternative(layer=layer,mech="staging" if layer=="io_or_host_device" else "reduction")
                other=alternative(layer="program_kernel",mech="low-gain",f=.01)
                return {"alternatives":[other,p]},{}
            assert request["plan"]["layer"]==layer
            return {"layer":layer,"knobs":{"pinned":True} if layer=="io_or_host_device" else {"threads":64},"edits":[]},{}
        return provider

    with tempfile.TemporaryDirectory() as work,patch.object(h,"OUT",Path(work)),patch.object(h,"measure",arm):
        for sid,host_slot in enumerate((2,6)):
            with patch.object(h.providers,"invoke",fixture(host_slot)):
                result=h.campaign("H2","autoopt_full","deepseek",sid,0,"isolated-offline")
            dest=Path(work)/"open/H2/deepseek/autoopt_full"/str(sid)
            trace=h.lines(dest/"trace.jsonl")
            assert len(trace)==6 and all(r["parent_sha"]==trace[0]["parent_sha"] for r in trace)
            if host_slot==2:
                joint=trace[2]
                assert joint["parents"]==[1,2] and not joint["model_calls"] and joint["both_pairs_improve"]
                assert sum("parents" in r for r in trace)==1
                diag=result["diagnostic_factorial"]
                assert diag["available"] and diag["level"]=="L2" and set(diag["cells"])=={"P","P+A","P+B","P+A+B"}
                assert diag["interaction_savings_ms"]==8+7-10-6
                assert len(result["validation_results"])==2 and result["seal"]["slot"]==3
                with patch.object(h,"measure",side_effect=AssertionError("completed campaign redispatched")):
                    assert h.campaign("H2","autoopt_full","deepseek",sid,0,"isolated-offline")==result
            else:
                assert not any("parents" in r for r in trace) and not result["diagnostic_factorial"]["available"]
        # Interrupt after the saved proposal. A resumed observation uses the original model response.
        seen=[]
        source=fixture(2)
        def count_calls(ident,request,timeout):
            seen.append((ident,request["slot"]))
            return source(ident,request,timeout)
        with patch.object(h.providers,"invoke",count_calls):
            try:
                with patch.object(h,"abba",side_effect=KeyboardInterrupt):
                    h.campaign("H2","autoopt_full","deepseek",7,0,"isolated-offline")
            except KeyboardInterrupt:pass
            result=h.campaign("H2","autoopt_full","deepseek",7,0,"isolated-offline")
        assert len([e for e in seen if e[1]==1])==2 and result["attempted_slots"]==6
    h1_host={"layer":"io_or_host_device","knobs":{"read_threads":8,"chunks":"1,9999","hostbuf":"wc","wake":"cv"},"edits":[]}
    assert h.actual_layer("H1",h.validate("H1",h1_host,"autoopt_full"))=="io_or_host_device"
    try:h.validate("H1",h1_host,"forgekernel_like_single_layer")
    except ValueError:pass
    else:raise AssertionError("single-layer H1 accepted a host intervention")
    contracts={}
    for ident in ("pa1-basic","pa1-contest","pa2-basic","pa2-contest"):
        f=card(ident);profile=validate_profile(defaults(ident))
        assert f["task_id"]==ident and set(profile["layers"])==set(f["allowed_layers"])
        contracts[ident]={"layers":f["allowed_layers"],"source_allowlist":f["mutable_files_allowlist"],
                          "invariants":f["frozen_invariants_check"],"default_metric":profile["metric"]}
    return {"scope":"CPU-side decision control and task card inspection only; no model or GPU called",
            "passed":["Amdahl ranking and cost clipping","zero-counter guard","negative evidence keyed by parent",
                      "effective host/kernel composition in the next slot","no seventh slot",
                      "separate post-seal L2 four-cell audit","completed campaign resumed without redispatch","prepared proposal survived an interrupted first measurement without a second model call pair"],
            "four_course_contracts":contracts,
            "framework_evidence":"paper-exp3-4tasks-audit/summary.json: contract handoffs on all four course tasks; search/evaluation fidelity differs by task",
            "h1_research_extension":{"source":"guide_bench.cu fixed frame permits pread/copy helpers and registered pooled read loop; fused_h2_u8.cuh only fused_h2u8 kernel body. The latter extends the original two-file course card.",
                "parameters":{"read_threads":[1,2,4,8],"chunks":"1–32 positive partitions totalling exactly 10000","hostbuf":["thp","hostalloc","wc"],"wake":["spin","cv"]},
                "fixed":"overlap variant, pread reader, original IDX, weights and 10000 predictions, warm-up and official score; no scheduling-model or pipeline-stage edits",
                "counters":"H1 has per-request timings and predictions; separate I/O, H2D, kernel and D2H times are unavailable here"},
            "h2_research_extension":{"scope":"independent seeded affine RMSNorm pipeline; pinned/pageable buffers, 1/2/4/8 streams, fixed-power-of-two block sizes and kernel-body edits",
                "counters":"whole request and summed kernel cudaEvent durations. Inter-stream overlap prevents additive decomposition."},
            "policy_boundaries":{"vanilla_reactive":"same six logical attempts, public score-only feedback, no deterministic Amdahl ranking",
                "forgekernel_like_single_layer":"kernel-only edits and available measured counters, no deterministic ranking or auto-composition; an in-house ablation, not the published ForgeKernel implementation",
                "autoopt_full":"2–8 alternative public hypotheses, rank estimated f*(1-1/s)/clipped future cost; two same-direction paired gains on each single axis can reserve the following slot for one composition. L2 diagnostic cells cannot influence promotion."},
            "native_h20_system_measurements":None}
