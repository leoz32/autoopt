"""Prospective supplementary Codex controls; the previously sealed Full arm is never dispatched."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
import math
from . import exp5
from .exp5_eval import OUT,STUDY,read
from .schemas import folder,save
STUDY_ID='paper-exp5-codex-policy-controls'
PRIMARY='paper-exp5-live-open-evolution'


def run():
    if STUDY!=STUDY_ID:raise ValueError('select the separately registered control study')
    if (os.environ.get('AUTOOPT_CODEX_MODEL'),os.environ.get('AUTOOPT_CLI_REASONING'),os.environ.get('AUTOOPT_CODEX_ISOLATED'))!=('gpt-6.2-sol','low','1'):
        raise ValueError('match the original Codex model, reasoning setting and isolation setting')
    exp5.protocol()
    full=sorted(folder(PRIMARY).glob('sessions/codex_pair-*-autoopt_full-*/result.json'))
    if len(full)!=8:raise ValueError('all eight sealed Full sessions required')
    prior={q.parent.name:{'result':'sessions/'+q.parent.name+'/result.json','winner':read(q)['winner'],
                           'holdout_key':read(q)['holdout_winner']['physical_key']} for q in full}
    protocol={'registered_new_sessions':16,'slots':96,'sole_provider':'codex_cli','configured_model':'gpt-6.2-sol','reasoning':'low',
       'policies':['vanilla_reactive','single_layer'],'paired_full_study':PRIMARY,'previously_sealed_full':prior,
       'disclosure':'Full outcomes were known before scheduling the supplementary control cohort. Holdout rungs, search policy, sample budgets, model/effort and eligibility are held fixed. Different launch windows still confound model service conditions.',
       'no_new_full_or_deepseek_calls':True}
    prereg=OUT/'supplemental-protocol.json'
    if prereg.exists() and read(prereg)!=protocol:raise ValueError('supplement protocol drift')
    if not prereg.exists():save(prereg,protocol)
    jobs=[(exp5.CODEX,w,p,s) for s in (0,1) for p in ('vanilla_reactive','single_layer') for w in exp5.sim.WORKLOADS]
    with ThreadPoolExecutor(max_workers=16) as pool:
        fs={pool.submit(exp5.session,*j):j for j in jobs}
        for f in as_completed(fs):
            try:f.result()
            except Exception as ex:print('session error',fs[f],exp5.sim.clean(str(ex)),flush=True)
            summarize()
    return summarize()


def summarize():
    original=folder(PRIMARY)
    base=sorted(original.glob('sessions/codex_pair-*-autoopt_full-*/result.json'))
    controls=sorted(OUT.glob('sessions/*/result.json'))
    data=[read(p) for p in base+controls]
    s={'study':STUDY_ID,'protocol':'supplemental-protocol.json','coverage':{'closed_new_sessions':len(controls),
        'planned_new_sessions':16,'observed_new_slots':len(list(OUT.glob('sessions/*/slot-*/result.json'))),'planned_new_slots':96,
        'original_full_reused':len(base)},'by_workload':{},'aggregate':{},'sessions':[],'timing_confound':'previously observed Full and later controls'}
    def group(rows):
        d=exp5.aggregate(rows)
        hist=[x for r in rows for x in r['slots']]
        pred=[x for x in hist if 'direction_correct' in x]
        counters=Counter(x['status'] for x in hist)
        failures=Counter();calls=success=0
        for r in rows:
            origin=original if r['policy']=='autoopt_full' else OUT
            location=origin/'sessions'/f"{exp5.CODEX}-{r['workload']}-{r['policy']}-s{r['session']}"
            for role in ('planner','coder'):
                for f in location.glob('slot-*/'+role+'.json'):
                    info=read(f);calls+=1;success+=info['ok']
                    if not info['ok']:failures[str(info.get('error_class','unclassified'))]+=1
        d.update(first_slot_static_pass=sum(r['slots'][0].get('first_static_pass') is True for r in rows),
                 first_slot_compile_pass=sum(r['slots'][0].get('first_compile_pass') is True for r in rows),
                 first_slot_denominator=len(rows),counter_unchanged=sum(x['feedback']['before']==x['feedback']['after'] for x in pred),
                 direction_rate=sum(x['direction_correct'] for x in pred)/len(pred) if pred else None,
                 wall_excluding_active_inference_s=d['sum_session_wall_s']-d['model_s'],
                 provider_failed_slots=counters['coder_failed']+counters['planner_failed'],provider_attempts=calls,provider_success=success,
                 provider_error_classes=dict(failures))
        return d
    for w in exp5.sim.WORKLOADS:
        s['by_workload'][w]={p:group([r for r in data if r['workload']==w and r['policy']==p]) for p in exp5.POLICIES}
    for pol in exp5.POLICIES:s['aggregate'][pol]=group([r for r in data if r['policy']==pol])
    pairs=[];traces=[]
    for r in data:
        total_eval=active_model=elapsed=0
        label=(r['workload'],r['session'],r['policy'])
        for slot in r['slots']:
            total_eval+=slot['charged_eval_s'];active_model+=slot['inference_s'];elapsed+=slot['elapsed_s']
            traces.append({'workload':label[0],'session':label[1],'policy':label[2],'slot':slot['slot'],'level':'L1',
                           'search_best_speedup':slot['running_best_L1_speedup'],'status':slot['status'],'charged_eval_s':total_eval,
                           'active_model_s':active_model,'within_session_wall_s':elapsed})
        traces.append({'workload':label[0],'session':label[1],'policy':label[2],'level':'L3','slot':None,
                       'holdout_speedup':r['holdout_speedup'],'session_wall_s':r['end_to_end_s']})
    lookup={(r['workload'],r['session'],r['policy']):r for r in data}
    for w in exp5.sim.WORKLOADS:
        for sid in (0,1):
            group_rows={p:lookup.get((w,sid,p)) for p in exp5.POLICIES}
            if all(group_rows.values()):
                values={p:r['holdout_speedup'] for p,r in group_rows.items()}
                pairs.append({'workload':w,'session':sid,'speedup':values,'same_baseline':len({r['holdout_base']['cycles'] for r in group_rows.values()})==1})
    s.update(paired_endpoints=pairs,curves='curves.json',complete=len(controls)==16)
    save(OUT/'curves.json',traces)
    for path in base+controls:
        r=read(path);src=PRIMARY if path in base else STUDY_ID
        s['sessions'].append({'source_study':src,'path':'sessions/'+path.parent.name+'/result.json','workload':r['workload'],
                              'session':r['session'],'policy':r['policy'],'holdout_speedup':r['holdout_speedup']})
    if len(pairs)==8:
        s['paired_policy_comparison']={p:{'full_over_control_geomean':math.prod(q['speedup']['autoopt_full']/q['speedup'][p] for q in pairs)**(1/8),
             'full_wins':sum(q['speedup']['autoopt_full']>q['speedup'][p] for q in pairs),'ties':sum(q['speedup']['autoopt_full']==q['speedup'][p] for q in pairs)}
             for p in ('vanilla_reactive','single_layer')}
    if (OUT/'final-integrity.json').exists():s['verified']='final-integrity.json'
    save(OUT/'summary.json',s)
    return s

def verify():
    from .exp5_prompt_audit import audit
    from .exp5_binary_cache import identity
    import json
    import math
    base=folder(PRIMARY)
    rows=list(OUT.glob('sessions/*/result.json'))
    if len(rows)!=16:raise ValueError('wait for the 16 new control sessions')
    own=read(OUT/'protocol.json');prior=read(base/'protocol.json')
    if any(own[k]!=prior[k] for k in ('trusted_source_sha','inputs','logical_budget','validation','shapes','registered_counters','knobs','auto_joint','full_scoring')):
        raise ValueError('registered controls differ from the earlier Full contract')
    prereg=read(OUT/'supplemental-protocol.json')
    for ident,held in prereg['previously_sealed_full'].items():
        r=read(base/held['result'])
        if r['winner']!=held['winner'] or r['holdout_winner']['physical_key']!=held['holdout_key']:
            raise ValueError('a pre-existing full endpoint changed')
    result=summarize()
    assert len(result['paired_endpoints'])==8 and all(p['same_baseline'] for p in result['paired_endpoints'])
    observations=[read(f) for f in (OUT/'measurements').glob('*.json')]
    keyed=[r for r in observations if r.get('execution_key')]
    launched=[r for r in keyed if not r['cache_hit']]
    references={};drift=[]
    for r in keyed:
        k=r['execution_key']; state=read(OUT/'patches'/(r['state_sha']+'.json'))
        pk,code=identity(r['workload'],r['input_layout'],r['level'],state)
        if pk!=k or (r.get('executable_sha') and code['bytecode_sha']!=r['executable_sha']):drift.append(r['physical_key'])
        signature=(r['correct'],r.get('cycles'),r.get('output_sha'))
        if k in references and references[k]!=signature:drift.append(k)
        references[k]=signature
    evidence={'preregistered_full_reused':8,'new_closed_sessions':16,'new_slots':96,'same_source_hashes_and_rung_shapes':True,
       'paired_sessions_with_identical_baseline_cycles':8,'prompt_replay':audit(OUT),'source_records':len(observations),
       'native_records_with_execution_fingerprint':len(keyed),'distinct_compiled_executions_represented':len(references),
       'new_native_evaluations':len(launched),'reused_native_evaluations':len(keyed)-len(launched),
       'compile_rejected_before_any_native_execution':len(observations)-len(keyed),
       'repeat_new_native_executions':len(launched)-len({r['execution_key'] for r in launched}),'compiled_identity_or_score_mismatches':drift,
       'protocol_match':'original Full versus 16 newly registered single/vanilla sessions; launch windows differ'}
    save(OUT/'final-integrity.json',evidence)
    return summarize()


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');ap.add_argument('--summarize',action='store_true')
    opts=ap.parse_args()
    if opts.verify:verify()
    elif opts.summarize:summarize()
    else:run()
