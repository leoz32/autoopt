"""Three external JSON decisions for one counter-guided PA1 source edit."""
import json
import time
from pathlib import Path
from . import providers
from .schemas import folder, card, save
from .ledger import append
from .adapters import pa1_contest as pa1
from .sandbox import materialize
from .exp1 import measure

STUDY="paper-exp4-live-llm"


def run():
    out=folder(STUDY)
    done=out/"summary.json"
    if done.exists():
        previous=json.loads(done.read_text())
        if previous.get("successful_model_calls") or (out/"second-attempt.json").exists():
            return previous
        save(out/("second-attempt.json" if (out/"initial-attempt.json").exists() else "initial-attempt.json"),previous)
    out.mkdir(exist_ok=True,parents=True)
    ident=next((p for p in ("codex_cli","claude_code","deepseek","openai","gemini","openai_compatible") if providers.status(p)["available"]),None)
    summary={"study":STUDY,"provider":ident,"live":bool(ident),"steps":[],"prior_attempt":"initial-attempt.json" if (out/"initial-attempt.json").exists() else None,"scope":"bounded assembly-edit exercise using one known search slice; separate from the cold-start policy comparison"}
    def record(step, **extra):
        event={"step":step,**extra}
        append(out/"decisions.jsonl",event)
        summary["steps"].append(event)
        save(out/"progress.json",summary)
    if ident:
        try:
            base=measure(STUDY,pa1.baseline(),"L1",session="trace-reference")
            counters=base["observation"]["counters"]
            example=next(c for c in pa1.proposals(counters) if c["id"]=="fc_shift")
            edit=example["payload"]["region_replace"][0]
            asm=edit["old"]
            plan,meta=providers.invoke(ident,{"task":"PA1 deterministic c2. Return only compact JSON with layer, expected_counter, rationale (one public sentence). Plan an equivalent optimization of the following unsigned coordinate conversion; available layers program_kernel/sim_microarch.","source_anchor":asm,"dynamic_IDIV":counters["issued_idiv"]},80)
            record("plan",**meta,layer=str(plan["layer"])[:64],rationale=str(plan["rationale"])[:420])
            response,meta=providers.invoke(ident,{"task":"Return ONLY JSON with new (literal replacement source text), rationale (one public sentence). These are inline NutShell assembly strings. Use SHR for division of a nonnegative index by a power of two. Preserve quoting, spacing, destination and scratch registers; immediate shift via MOV32I. Do not add C code.","source_anchor":asm,"example_operand_syntax":'        "SHR %10, %10, %1, 0, 0;"',"plan":recorded_plan(plan)},80)
            new=response["new"]
            if not isinstance(new,str) or len(new)>8000 or new==asm:
                raise ValueError("no valid source change")
            c={**example,"id":"live_fc_edit","payload":{"region_replace":[{**edit,"new":new}]}}
            materialize(STUDY,c,pa1.SOURCES,card(pa1.TASK))
            save(out/"proposal.json",c)
            record("code",**meta,rationale=str(response.get("rationale",""))[:420],patch_path="proposal.json")
            smoke=measure(STUDY,c,"L0",session="trace")
            result=measure(STUDY,c,"L1",base,session="trace") if smoke["observation"]["correct"] else smoke
            record("evaluate",physical_key=result["physical_key"],source=result["artifact"],correct=result["observation"]["correct"],metric=result["observation"]["metric"],reused=bool(result.get("source_study")))
            answer,meta=providers.invoke(ident,{"instruction":"Return JSON with decision and rationale (one public sentence). Decide whether the experiment supports the predicted mechanism and whether it merits validation.","baseline_cycles":base["observation"]["metric"],"candidate_cycles":result["observation"]["metric"],"quality_pass":result["observation"]["correct"],"original_IDIV":counters["issued_idiv"],"candidate_IDIV":result["observation"]["counters"].get("issued_idiv")},55)
            record("assess",**meta,decision=str(answer["decision"])[:80],rationale=str(answer["rationale"])[:420])
        except Exception as exc:
            record("provider_or_candidate_failure",error=type(exc).__name__,detail=str(exc)[:140] if type(exc) in (ValueError,RuntimeError) else "")
    else:
        # Transport contract only, with an identifiable local mock executable.
        import os,sys,tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            stub=Path(tmp)/"stub.py"
            stub.write_text("import json,sys\nreq=json.load(sys.stdin)\nprint(json.dumps({'status':'ok','step':req['step']}))")
            with patch.dict(os.environ,{"AUTOOPT_LLM_CMD":sys.executable+" "+str(stub)}):
                for step in ("plan","code","assess"):
                    answer,meta=providers.invoke("command",{"step":step},5)
                    record(step,mock=True,**meta,parse_ok=answer.get("step")==step)
    summary["successful_model_calls"]=sum("provider" in s and not s.get("mock") for s in summary["steps"])
    save(done,summary)
    return summary


def recorded_plan(plan):
    return {k:str(plan.get(k,""))[:180] for k in ("layer","expected_counter","rationale")}


if __name__=="__main__":
    run()

