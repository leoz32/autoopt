"""Derive the generic attention table from sealed trials without re-executing a model or a timer."""
import json
from pathlib import Path
from .schemas import RUNS
from .schemas import save


def load(p):return json.loads(p.read_text())


def publish():
    key='paper-exp9-generic-attention'
    root=RUNS/key
    protocol=load(root/'protocol.json');arms=[]
    for prereg in protocol['arms']:
        study=key+'-'+prereg['name'];path=RUNS/study
        if not (path/'summary.json').exists():continue
        result=load(path/'summary.json');rec=load(path/'slot-1/record.json')
        patch=load(path/'slot-1/patch.json') if (path/'slot-1/patch.json').exists() else {}
        levels={}
        for label,f in [('L0','slot-1/L0.json'),('L1','slot-1/L1.json'),('L2','slot-1/L2.json'),('L3','holdout.json')]:
            if not (path/f).is_file():continue
            x=load(path/f);o=x['observations'];paired=x['paired_ratios']
            levels[label]={'correct':x['correct'],'paired_ratios':paired,
                'paired_candidate_speedup':x['speedup'] if paired else None,
                'reference_ms':[o[0]['metric'],o[3]['metric']] if len(o)==4 else [o[0]['metric']],
                'candidate_ms':[o[1]['metric'],o[2]['metric']] if len(o)==4 else [],
                'scope':'fresh CPU request process with repeated forwards',
                'metrics_unit':o[0]['unit'],'input_sha256':o[0]['input_sha256'],
                'values_each':o[0]['counters']['verified_values'],'max_abs_error':max(v['counters']['max_abs_error'] for v in o),
                'both_pairs_faster':bool(paired) and min(paired)>1,'artifact':study+'/'+f}
        models={c['role']:c.get('model') for c in rec['calls'] if c.get('received')}
        arms.append({'id':prereg['name'],'device':'local CPU','planner':prereg['planner'],'coder':prereg['coder'],
                 'planner_model':models.get('planner'),'coder_model':models.get('coder'),'received_calls':sum(c['received'] for c in rec['calls']),
                 'budget_s':protocol['budget_each_s'],'slots':result['slots'],'source_edits':len(patch.get('edits',[])),
                 'knobs':patch.get('knobs',{}),'sealed_before_L3':result['sealed_before_holdout'],'winner':result['candidate'],
                 'reference_candidate':load(path/'baseline.json')['source'],'status':rec['status'],
                 'winner_is_reference':result['candidate']=='baseline','levels':levels,'summary':study+'/summary.json'})
    hf=root/'cuda-control.json'
    cuda=load(hf) if hf.exists() else {'measured':False,'device':'CUDA/H20','status':'awaiting isolated device window',
              'scope':'fixed CUDA source tile 8 versus 16, separate from the CPU-generated candidates'}
    meta={'task':'paged SDPA with four-key physical pages and online softmax','device':'CPU / distinct CUDA control',
          'protocol':key+'/protocol.json','arms':arms,'cuda':cuda,'registered_arms':len(protocol['arms']),
          'correctness':'complete output vs independent Python/FP64 oracle, atol=2e-4, rtol=2e-4; 7872 values per L3 trial',
          'scope':'one session per role pairing; conditional transfer of each sealed implementation; no across-model significance test',
          'command':'python3 -m autoopt.v2.generic_evidence'}
    save(root/'paper-metrics.json',meta)
    save(root/'summary.json',{'study':key,**meta,'board_rows':[{'task_id':'paged-sdpa-cpu','candidate_id':a['winner'],
           'provider':a['id'],'fidelity':'L3','correct':a['levels']['L3']['correct'],'speedup':a['levels']['L3']['paired_candidate_speedup']}
           for a in arms if 'L3' in a['levels']]})
    return meta


if __name__=='__main__':
    print(json.dumps({a['id']:a['levels'].get('L3',{}).get('paired_candidate_speedup') for a in publish()['arms']}))
