"""Issue one physical measurement and share its result across policy sessions."""
from contextlib import nullcontext
from dataclasses import asdict
import json
import fcntl
import math
import time

from .boards import lease
from .ledger import Ledger, append
from .schemas import RUNS, Hypothesis, TrialRecord, card, digest, folder, name, save


def classify(obs, ref, hyp, deterministic):
    details = obs.get('details',{})
    if not obs['correct']:
        return 'compile_or_func_fail'
    if details.get('actual_calls') == 0:
        return 'not_wired'
    if not ref or obs.get('metric') is None:
        return 'reference' if not ref else 'noise_indistinguishable'
    parent=ref['observation']
    if not parent['correct'] or parent.get('metric') is None or parent['metric']<=0:
        return 'noise_indistinguishable'
    ratio=parent['metric']/obs['metric']
    eps=0.0 if deterministic else float(details.get('noise_fraction',.01))
    if ratio>1+eps:
        return 'verified_gain'
    if details.get('local_gain',False) and ratio<=1+eps:
        return 'local_gain_no_e2e'
    if ratio<1-eps:
        return 'regression'
    k=hyp.expected_counter
    if k and k in obs['counters'] and obs['counters'][k]==parent.get('counters',{}).get(k):
        return 'counter_unchanged'
    return 'noise_indistinguishable'


def trial(study,task,candidate,fidelity,slice_id,resource_budget,parent_sha,measure,baseline=None,
          session='default',conditions=None,mode='full'):
    config = card(task)
    conditions = dict(conditions or {})
    ident = name(candidate['id'])
    if fidelity not in config['fidelity_rungs'] or candidate['layer'] not in config['allowed_layers']:
        raise ValueError('unregistered fidelity or layer')
    h = candidate['hypothesis']
    hyp = Hypothesis(**{k:h[k] for k in Hypothesis.__dataclass_fields__})
    patch_sha = digest(candidate['payload'])
    key = digest([task,parent_sha,patch_sha,slice_id,resource_budget,fidelity])
    ledger = Ledger(study)
    base = folder(study)
    claims=base/'.claims'
    claims.mkdir(exist_ok=True,parents=True)
    cond={**conditions,'task':task,'slice_id':slice_id,'resource_budget':resource_budget,'fidelity':fidelity}
    cond.setdefault('working_set_desc',slice_id)
    deterministic=config['deterministic_metric']
    global_cache=RUNS/'.deterministic'
    namespace=global_cache if deterministic else claims
    namespace.mkdir(exist_ok=True,parents=True)
    cached=global_cache/(key+'.json')
    # Shared-cache reads must respect the same holdout seal as new simulator launches.
    if task=='pa1-contest' and fidelity=='L3':
        seal=base/'holdout-seal.json'
        if not seal.is_file():
            raise ValueError('holdout is not sealed for this study')
        locked=json.loads(seal.read_text())
        allowed={(locked['baseline'],locked['baseline_patch_sha']), (locked['selected'],locked['selected_patch_sha'])}
        allowed.update((x['id'],x['patch_sha']) for x in locked.get('selected_by_policy',{}).values())
        if locked['slice']!=slice_id or (ident,patch_sha) not in allowed:
            raise ValueError('cached or new holdout observation excluded by sealed selection')
    with (namespace/key).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prior = ledger.exact(key)
        if prior:
            if deterministic and not cached.exists():
                save(cached,prior)
            ledger.event('hard_duplicate',session=session,candidate_id=ident,physical_key=key)
            return prior
        # A crash after dispatch has unknown completion. Keep deterministic/holdout trials at most once.
        if deterministic and cached.exists():
            origin=json.loads(cached.read_text())
            reused={**origin,'study':study,'session':session,'wall_cost_s':0.0,
                    'source_study':origin['study'],'source_artifact':origin['artifact'],
                    'physical_cost_s':origin['wall_cost_s']}
            dest=base/'trials'/fidelity/(ident+'-'+key[:10]+'.json')
            reused['artifact']=str(dest.relative_to(base))
            save(dest,reused)
            append(ledger.path,reused)
            ledger.event('hard_duplicate',session=session,candidate_id=ident,physical_key=key,source_study=origin['study'])
            return reused
        dispatch = namespace/(key+'.dispatched')
        if dispatch.exists() or (claims/(key+'.dispatched')).exists():
            raise RuntimeError(f'previous dispatch incomplete: {key}; inspect evidence before retrying')
        deterministic=config['deterministic_metric']
        archived=conditions.get('read_only_archive', False)
        reservation = nullcontext() if archived else lease('cyclesim' if deterministic else 'host_wall_timer',session,f'{study}/{ident}/{fidelity}')
        with reservation:
            dispatch.touch(exist_ok=False)
            start=time.monotonic()
            try:
                obs=measure()
                if hasattr(obs,'data'):
                    obs=obs.data()
                if type(obs.get('correct')) is not bool or not obs['scope'] or not obs['unit']:
                    raise ValueError('invalid observation')
                metric=obs.get('metric')
                if metric is not None and (not isinstance(metric,(float,int)) or not math.isfinite(metric) or metric<=0):
                    raise ValueError('invalid lower-is-better metric')
            except Exception as exc:
                obs={'correct':False,'metric':None,'unit':baseline['observation']['unit'] if baseline else 'n/a',
                     'scope':baseline['observation']['scope'] if baseline else slice_id,
                     'details':{'error':f'{type(exc).__name__}: {exc}'},'counters':{}}
            elapsed=time.monotonic()-start
        obs.setdefault('details',{})
        obs.setdefault('counters',{})
        compare=baseline
        if compare and (compare['applicable_conditions']['slice_id']!=slice_id or compare['fidelity']!=fidelity or
                        compare['applicable_conditions']['resource_budget']!=resource_budget or
                        compare['observation']['scope']!=obs['scope'] or compare['observation']['unit']!=obs['unit']):
            compare=None
        ratio=None
        if compare and obs['correct'] and obs.get('metric') and compare['observation']['correct'] and compare['observation'].get('metric'):
            ratio=compare['observation']['metric']/obs['metric']
        outcome=classify(obs,compare,hyp,deterministic)
        r=asdict(TrialRecord(task,study,session,ident,parent_sha,patch_sha,candidate['layer'],candidate['mechanism_tag'],
                    {**h,'amdahl_saving_fraction':hyp.amdahl_saving_fraction},hyp.falsification_rule,cond,
                    fidelity,obs,ratio,outcome,elapsed,time.time(),key,compare['physical_key'] if compare else None))
        path=base/'trials'/fidelity/(ident+'-'+key[:10]+'.json')
        r['artifact']=str(path.relative_to(base))
        save(path,r)
        append(ledger.path,r)
        if deterministic:
            save(cached,r)
        return r



def run_open_evolution(study, controller="history-positive-2x2", action="run"):
    """Launch an isolated v6 campaign, inspect records, or replay the frozen v4 controller."""
    import subprocess
    import sys
    from .schemas import ROOT
    command=[sys.executable,"-B","-m","autoopt.v2.open_evolution","--study",name(study),
             "--controller",controller,"--action",action]
    proc=subprocess.run(command,cwd=ROOT.parent,text=True,stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"open-evolution worker exited with status {proc.returncode}")
    return json.loads(proc.stdout)
