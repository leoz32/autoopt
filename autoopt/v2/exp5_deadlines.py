"""Audit recorded role-call durations against the frozen protocol without recontacting any provider."""
from collections import Counter
from .exp5_eval import OUT,read
from .schemas import save


def audit(root=OUT):
    sessions={d.name:(read(d/'result.json') if (d/'result.json').is_file() else None) for d in (root/'sessions').iterdir() if d.is_dir()}
    calls=[]
    for role in ('planner','coder'):
        for f in sorted(root.glob('sessions/*/slot-*/'+role+'.json')):
            d=f.parent;name=d.parent.name;meta=read(f);provider=meta['provider'];limit=45 if provider=='deepseek' else 90
            saved_slot=read(d/'result.json') if (d/'result.json').is_file() else {}
            policy=sessions[name]
            row={'session':name,'slot':int(d.name[5:]),'role':role,'provider':provider,'ok':meta['ok'],
                 'inference_s':meta['inference_s'],'limit_s':limit,'over_s':max(0,meta['inference_s']-limit),
                 'error_class':meta.get('error_class'),'coder_dispatched':(d/'coder.json').is_file(),
                 'plan_selected':(d/'plan.json').is_file(),'layer':(read(d/'plan.json').get('layer') if (d/'plan.json').is_file() else None),
                 'slot_result':saved_slot.get('status'),'state_sha':saved_slot.get('state_sha'),
                 'selected_this_slot_state':bool(policy and saved_slot.get('state_sha') and policy['winner']==saved_slot['state_sha']),
                 'L1_positive':None}
            if saved_slot.get('status')=='valid' and policy:
                row['L1_positive']=saved_slot['observations'][-1]['cycles']<policy['baseline_L1']['cycles']
            calls.append(row)
    def group(arr):
        out={}
        for r in arr:
            k=r['provider']+('/success' if r['ok'] else '/failure')
            x=out.setdefault(k,{'n':0,'max_s':0,'sum_excess_s':0});x['n']+=1;x['max_s']=max(x['max_s'],r['inference_s']);x['sum_excess_s']+=r['over_s']
        return out
    strict=[v for v in calls if v['over_s']>0]
    material=[v for v in calls if v['over_s']>1]
    first={n:min(r['slot'] for r in material if r['session']==n) for n in sorted({r['session'] for r in material})}
    summary={'thresholds_s':{'deepseek':45,'deepseek_r1':90,'codex_cli':90},'calls':len(calls),'all_groups':group(calls),
             'over_nominal':group(strict),'over_nominal_plus_one_s':group(material),'first_material_overrun_slot':first,'material_overruns':material,
             'cumulative_over_nominal_plus_one_s':sum(r['over_s'] for r in material),
             'timing_scope':'Each inference_s begins inside the provider semaphore before registry access and ends after the invoke and public reply write. No simulator or semaphore queue is included. Wall time is monotonic. Frozen urllib socket inactivity timeouts could exceed total HTTP deadlines.',
             'interpretation':'The late response can change subsequent adaptive history even if its own proposal is rejected. Selected_this_slot_state only identifies a direct source match. The unaffected-session analysis is descriptive, not counterfactual.'}
    save(root/'deadline-audit.json',summary)
    return summary

if __name__=='__main__':
    s=audit()
    print(s['calls'],s['over_nominal_plus_one_s']);print(s['first_material_overrun_slot'])
