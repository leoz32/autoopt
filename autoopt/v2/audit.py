"""Export an evidence-backed handoff without repeating deterministic simulations."""
import json
from pathlib import Path
from ..intake import intake
from .ledger import Ledger
from .planner import select_level
from .schemas import folder, save

STUDY='paper-exp3-4tasks-audit'


def observation(task, dest):
    path=dest/'smoke.json'
    if path.exists():
        return json.loads(path.read_text()), path
    if task=='pa1-basic':
        from .adapters.pa1_basic import smoke
        obs=smoke()
    elif task=='pa2-basic':
        from .adapters.pa2_basic import smoke
        obs=smoke()
    else:
        src={'pa1-contest':'paper-exp1-pa1-layers','pa2-contest':'paper-exp2-pa2-fidelity'}[task]
        row=next((r for r in Ledger(src).records() if r['candidate_id']=='baseline' and r['fidelity']=='L0'),None)
        if not row:
            raise ValueError(f'{src}: measured baseline L0 is required for handoff')
        obs={**row['observation'],'source_trial':str(Path('runs')/src/row['artifact']),'physical_trial_reused':True}
    save(path,obs)
    return obs,path


def run(study=STUDY):
    out=folder(study)
    handoffs={}
    rows=[]
    for task in ('pa1-basic','pa1-contest','pa2-basic','pa2-contest'):
        c=intake(task)
        directory=out/task
        obs,path=observation(task,directory)
        complete=task=='pa2-basic' and obs['correct']
        decision=select_level(correct=obs['correct'],wired=True,target_complete=complete,
                              credible_gain=False,remaining_s=1,next_cost_s=1)
        report={'task_id':task,'decision':decision,'scope':obs['scope'],'smoke_path':str(path.relative_to(out)),
                'quality_pass':obs['correct'],'historical_evidence':c['evidence'],'missing_sources':c['missing_sources'],
                'allowed_layers':c['allowed_layers'],'frozen_invariants_check':c['frozen_invariants_check'],
                'resource_requirements':c['resources'],'fidelity_rungs':c['fidelity_rungs'],'next_session':c['handoff']}
        if task=='pa1-basic' and not obs['correct']:
            report['next_session']='Bind the same checkpoint at both entry points, or assess the guide and unified model separately.'
        followup=directory/'canonical-host.json'
        if task=='pa1-basic' and followup.is_file():
            candidate=json.loads(followup.read_text())
            report['followup']={'candidate_id':candidate['candidate_id'],'path':str(followup.relative_to(out)),
                                'next_step':'VERIFY_ON_H20','scope':candidate['scope']}
        save(directory/'handoff.json',report)
        handoffs[task]={k:report[k] for k in ('decision','scope','smoke_path','quality_pass')}
        if 'followup' in report:
            handoffs[task]['followup_path']=report['followup']['path']
        handoffs[task]['handoff_path']=str((directory/'handoff.json').relative_to(out))
        rows.append({'task':task,'smoke_pass':obs['correct'],'decision':decision,'scope':obs['scope']})
    result={'study':study,'handoffs':handoffs,'board_rows':rows}
    save(out/'summary.json',result)
    return result
