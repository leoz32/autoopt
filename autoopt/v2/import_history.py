"""Import the two named pilot result sets without re-running either benchmark."""
import json

from .ledger import Ledger, append
from .schemas import RUNS, digest


def import_pilots(study):
    ledger=Ledger(study)
    for old, tgt, task in [('c2-screen-dec02','pa1','pa1-contest'),('maze-dec02','pa2','pa2-contest')]:
        files=sorted((RUNS/old/tgt/'results').glob('*.json'))
        raw=[json.loads(p.read_text()) for p in files]
        base=next(r['observation'] for r in raw if r['candidate']['id']=='baseline')
        for path, r in zip(files,raw):
            spec=r['candidate']; obs=r['observation']; ident=spec['id']
            key=digest([old, task, spec['changes'], obs['scope']])
            if ledger.exact(key):
                continue
            ratio=base['metric']/obs['metric'] if obs['correct'] else None
            layer='backend_algo' if tgt=='pa2' else ('sim_microarch' if ident.startswith('smem') else 'program_kernel')
            if 'smem' in ident and 'shift' in ident: layer='joint_2x2'
            outcome=('reference' if ident=='baseline' else 'compile_or_func_fail' if not obs['correct'] else
                     'verified_gain' if ratio>1.01 or (tgt=='pa1' and ratio>1) else
                     'regression' if ratio<.99 else 'noise_indistinguishable')
            if tgt=='pa1' and 'smem' in ident and ratio==1 and obs['details']['batches'][0]['l1_miss_sectors']==base['details']['batches'][0]['l1_miss_sectors']:
                outcome='counter_unchanged'
            append(ledger.path,dict(task_id=task,study=study,session='pilot-import',candidate_id=ident,
                  parent_sha=old,patch_sha=digest(spec['changes']),layer=layer,mechanism_tag=ident,
                  hypothesis={'source_text':spec['hypothesis'],'f':None,'amdahl_saving_fraction':None},
                  falsification_rule=None,applicable_conditions={'task':task,'slice_id':obs['scope'],
                  'working_set_desc':obs['scope'],'resource_budget':'archived','fidelity':'L1'},
                  fidelity='L1',observation=obs,speedup=ratio,outcome_class=outcome,
                  wall_cost_s=r['elapsed_s'],time=path.stat().st_mtime,physical_key=key,
                  reference_key=None,artifact=str(path.relative_to(RUNS)),source='archived'))
    return ledger
