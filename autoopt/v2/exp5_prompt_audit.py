"""Reconstruct public prompts and compare their hashes; no providers or native workers are invoked."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import exp5
from .adapters import sim_suite as sim
from .schemas import digest


class CoderPromptSeen(Exception):
    pass


def audit(root):
    tested=matched=visible=vanilla_scores_only=vanilla_calls=auto=0
    failures=[]
    for completed in sorted((root/'sessions').glob('*/result.json')):
        record=exp5.read(completed);directory=completed.parent
        w=record['workload'];sid=record['session'];policy=record['policy'];provider=record['provider']
        base=sim.seed(w,sid);baseline=record['baseline_L1'];states={digest(base):(base,baseline)};hist=[]
        for actual in record['slots']:
            n=actual['slot'];here=directory/f'slot-{n}';seen=[]
            current,observation=min(states.values(),key=lambda item:item[1]['cycles'])
            def replay(provider_id,request,new_path):
                nonlocal tested,matched,visible,vanilla_scores_only,vanilla_calls
                name=new_path.stem;seen.append(name)
                expected=exp5.read(here/(name+'.json'));tested+=1
                hashed=digest(request)==expected['request_sha'];matched+=hashed
                full=request.get('current_source')==current['source'] and request.get('measured_counters')==observation['counters']
                visible+=full
                if policy=='vanilla_reactive':
                    vanilla_calls+=1
                    vanilla_scores_only+=all(not (set(item)-{'slot','status','score_cycles','running_best_L1_speedup','error'}) for item in request['history'])
                if not (hashed and full):
                    failures.append({'session':directory.name,'slot':n,'role':name,'hash_match':hashed,'current_source_and_counters':full})
                if name=='coder':raise CoderPromptSeen()
                reply=exp5.read(here/'planner-reply.json')['public_fields'] if expected['ok'] else None
                return reply,expected
            if actual.get('origin')=='automatic_composition':
                auto+=1
                pair=exp5.pending_joint(w,sid,states,hist)
                if not pair or (list(pair[:2])!=actual.get('composition_parents')):failures.append({'session':directory.name,'slot':n,'automatic_pair_mismatch':True})
            else:
                with TemporaryDirectory() as temp,patch.object(exp5,'call',replay),patch.object(exp5,'measure',side_effect=AssertionError('no native execution in prompt verification')):
                    try:exp5.slot(Path(temp),w,sid,provider,policy,n,hist,states,baseline)
                    except CoderPromptSeen:pass
                expected_roles=[role for role in ('planner','coder') if (here/(role+'.json')).is_file()]
                if seen!=expected_roles:failures.append({'session':directory.name,'slot':n,'expected_roles':expected_roles,'verified_roles':seen})
            if actual['status']=='valid':
                k=actual['state_sha'];states[k]=(exp5.read(root/'patches'/(k+'.json')),actual['observations'][-1])
            hist.append(actual)
    return {'prompt_hashes_recomputed':tested,'exact_matches':matched,'complete_current_source_and_registered_counters_visible':visible,
            'vanilla_role_calls':vanilla_calls,'vanilla_histories_score_and_diagnostics_only':vanilla_scores_only,
            'automatic_slots_replayed':auto,'mismatches':failures,'provider_calls_or_native_simulations_during_verification':0}
