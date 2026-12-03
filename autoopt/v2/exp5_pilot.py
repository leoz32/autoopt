"""Open, session-isolated model search on native NutShellGPU. No model-generated host code runs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from threading import BoundedSemaphore,Thread
import argparse
import fcntl
import json
import math
import os
import statistics
import time

from . import providers
from .adapters import sim_suite as sim
from .exp5_eval import STUDY,OUT,measure,read,snapshot
from .schemas import digest,save

POLICIES=['vanilla_reactive','single_layer','autoopt_full']
SLOTS=6
LIMITS={'deepseek_r1':BoundedSemaphore(10),'deepseek':BoundedSemaphore(10),'codex_cli':BoundedSemaphore(4)}
COUNTERS=['cycles','instructions','l1_hits','l1_miss_sectors','memory_sectors','dram_reads','smem_accesses','sb_wait','registers']
PUBLIC={'hypothesis':'brief falsifiable public statement','expected_counter':COUNTERS,'direction':'up or down'}
RULES='Only standalone educational NTCC source, host and inputs frozen. Types int,uint,float and single-level pointers. No CUDA libraries, C++/preprocessor or helper functions. Float / unsupported; rcpf, rsqrtf, fmaf are supported. Block is positive [x,y] <=256 threads except fixed 416 for c2. No IDE, external files or tools. Do not hardcode test values. Return exactly one JSON object.'
DEEP='deepseek_pair'
CODEX='codex_pair'


def protocol():
    p={'version':1,'slots_per_session':6,'sessions_per_arm':2,'primary_provider_roles':{'planner':'deepseek_r1','coder':'deepseek'},
       'comparison_provider_roles':{'planner':'codex_cli','coder':'codex_cli'},'comparison_policies':['autoopt_full'],
       'primary_policies':POLICIES,'workloads':list(sim.WORKLOADS),'shapes':sim.SHAPES,'knobs':sim.DOMAIN,
       'mutable':'NTCC kernel, block geometry, equal-budget cache and issue settings; no host edits',
       'baseline':{'c2_cnn':'cold archived serial FC with 32/32 SRAM (session 0); packed-FC/obuf67 near-saturated with 48/16 (session 1)',
                   'other':'identical row-major FP32 source and fixture seeds for both independently prompted sessions'},
       'policy':'vanilla gets scores and compiler outcomes; single_layer gets counters and software edits only; full gets counters and source or cache/scheduler edits, independently or together.',
       'logical_budget':'6 planned model pairs/arm. Planner or coder failure, invalid syntax, wrong answer and exact duplicates each consume one slot. Commit slot before sending; no retry.',
       'validation':'top two unique passing L1 alternatives by cycles plus baseline on L2; baseline remains eligible; secure unique best before L3. Equivalence and FP32 gates on every native run.',
       'audit':'For a joint winner or other correct measured joint candidate, isolate its program and architecture on L2. Otherwise combine fastest genuinely changed single-axis candidates observed within that session when both exist. Audits do not select winners.',
       'metrics':'native cold launch cycles for each shape. L3 speedups relative to matching session baseline. Failed arms fall back to baseline, retained in group summaries. Latency recorded per call; inference and evaluation reported separately.',
       'equal_hardware':'16 NSM and 64 KiB shared+L1 per NSM; if sector size changes, L2 sector granularity follows the transferred sector. L2 capacity and L2 line size stay fixed.',
       'provider_deadline_s':{'deepseek_r1':90,'deepseek':45,'codex_cli':90},
       'inputs':{w:[digest(sim.seed(w,s)) for s in (0,1)] for w in sim.WORKLOADS},
       'trusted_source_sha':{'adapter':sim.pa.legacy.sha(Path(sim.__file__)),'sim_binary':sim.pa.legacy.sha(sim.binary()),
                            'compiler':sim.pa.legacy.sha(sim.pa.legacy.MODS/'ntcc_ext.py'),
                            'c2_logits':sim.pa.legacy.sha(sim.pa.legacy.MODEL/'c2_reference_logits.f32'),
                            'c2_images':sim.pa.legacy.sha(sim.pa.legacy.DATA/'test_images.u8')}}
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(p)):raise ValueError('study protocol drift')
    if not path.exists():save(path,p)
    return p


def call(ident,req,file):
    time_limit=45 if ident=='deepseek' else 90
    with LIMITS[ident]:
        begin=time.monotonic()
        meta={'provider':ident,'request_sha':digest(req),'requested_alias':providers.config(ident)['model'] or
                  (os.getenv('AUTOOPT_CODEX_MODEL') if ident=='codex_cli' else None)}
        try:
            answer,remote=providers.invoke(ident,req,time_limit)
            meta.update(actual_model=remote['model'],ok=True)
        except Exception as e:
            answer=None
            meta.update(ok=False,error_class=type(e).__name__)
        meta['inference_s']=time.monotonic()-begin
    save(file,meta)
    return answer,meta


def describe(row,policy):
    info={k:row[k] for k in ('slot','status','running_best_L1_speedup') if k in row}
    if row.get('error'):info['error']=row['error']
    if 'feedback' in row and policy!='vanilla_reactive':info['feedback']=row['feedback']
    return info


def slot(study_dir,w,sid,provider,policy,i,hist,states,baseline):
    start=time.monotonic()
    loc=study_dir/f'slot-{i}'
    loc.mkdir(exist_ok=True)
    rowfile=loc/'result.json'
    if rowfile.exists():return read(rowfile)
    if (loc/'dispatched.json').exists():
        row={'slot':i,'status':'interrupted_prior_dispatch','observations':[],'inference_s':0,'eval_s':0,'charged_eval_s':0,
             'elapsed_s':0,'error':'slot was dispatched previously; not resent'}
        return row
    save(loc/'dispatched.json',{'time':time.time(),'slot':i})
    current=min(states.values(),key=lambda item:item[1]['cycles'])
    parent,prior=current
    hist_view=[describe(x,policy) for x in hist]
    public={'workload':w,'operation':sim.SPECS[w],'shape_L1':sim.SHAPES[w]['L1'],'session':sid,'slot':i,'max_slots':SLOTS,
            'learning_rule':RULES,'source_is_final_parent':True,'parent_cycles':prior['cycles'],'parent_block':parent['block'],
            'history':hist_view,'allowed_changes':'program and launch only' if policy=='single_layer' else 'program, launch and/or equal-budget architecture',
            'parent_knobs':parent['knobs']}
    if policy!='single_layer':public['legal_hardware_values']=sim.DOMAIN
    if policy!='vanilla_reactive':public['measured_counters']=prior['counters']
    ids=('deepseek_r1','deepseek') if provider==DEEP else ('codex_cli','codex_cli')
    plan,report=call(ids[0],{**public,'instruction':'Act as GPU optimization planner. Return a concise public experimental hypothesis identifying a measurable intervention; no chain of thought. No candidate menu exists.',
                   'required_response':{'layer':'program or architecture or joint','hypothesis':'short testable proposal','expected_counter':COUNTERS,'direction':'up or down'}},loc/'planner.json')
    row={'slot':i,'parent_sha':digest(parent),'status':'planner_failed','inference_s':report['inference_s'],'observations':[],'eval_s':0,'charged_eval_s':0}
    if isinstance(plan,dict):
        public_plan={k:sim.clean(str(plan.get(k,''))) for k in ('layer','hypothesis','expected_counter','direction')}
        save(loc/'plan.json',public_plan)
        prompt={**public,'instruction':'Act as kernel engineer. Implement a NEW measured experiment by editing the current source/launch/hardware. Return concrete JSON only. Put an exact old/new substring in edits (count defaults to 1), or a complete replacement source in source for short kernels. Only changed knobs need be present. Any nonempty change is eligible. Do not use markdown.',
                'plan':public_plan,'current_source':parent['source'],'response_format':{'edits':[{'old':'exact existing text','new':'replacement'}],
                         'knobs':'object of changed settings or {}','block':'optional unchanged or new [x,y]','hypothesis':'brief public rationale','expected_counter':'one name','direction':'up or down'},
                'entry_point':'The returned kernel must preserve parameter types, names and symbol. Fixed launcher, reference and input generation cannot be edited.'}
        suggestion,meta=call(ids[1],prompt,loc/'coder.json')
        row['inference_s']+=meta['inference_s'];row['status']='coder_failed'
        if isinstance(suggestion,dict):
            try:
                cand=sim.patch(parent,suggestion,w,policy);row['state_sha']=key=snapshot(cand)
                row['first_static_pass']=True
                pred= {'counter':str(suggestion.get('expected_counter') or public_plan.get('expected_counter',''))[:64],
                       'direction':str(suggestion.get('direction') or public_plan.get('direction','')).strip().lower()[:16],
                       'hypothesis':sim.clean(str(suggestion.get('hypothesis') or public_plan.get('hypothesis','')))}
                row['prediction']=pred
                seed_key=digest(sim.seed(w,sid))
                seen={r.get('state_sha') for r in hist}|{seed_key}
                if key in seen:row['status']='logical_duplicate'
                else:
                    row['status']='measurement_failed'
                    for level in ('L0','L1'):
                        t=time.monotonic();obs=measure(w,sid,level,cand);row['eval_s']+=time.monotonic()-t
                        row['observations'].append(obs);row['charged_eval_s']+=obs['eval_s']
                        if level=='L0':row['first_compile_pass']=obs.get('compiled')
                        if not obs['correct']:
                            row['error']=obs.get('error') or 'numerical or hardware gate';break
                    else:
                        row['status']='valid'
                        k=pred['counter'];direction=pred['direction']
                        if k in prior['counters'] and direction in ('up','down','increase','decrease','lower','higher'):
                            delta=obs['counters'][k]-prior['counters'][k]
                            row['direction_correct']=delta>0 if direction in ('up','increase','higher') else delta<0
                            row['feedback']={'counter':k,'before':prior['counters'][k],'after':obs['counters'][k],
                                             'direction_correct':row['direction_correct'],'cycles':obs['cycles']}
                        states[key]=(cand,obs)
            except (ValueError,KeyError,TypeError) as exc:
                row['status']='static_rejection';row['first_static_pass']=False;row['error']=sim.clean(str(exc))
                row['rejected_response_sha']=digest(suggestion)
    row['elapsed_s']=time.monotonic()-start
    row['cumulative_eval_s']=sum(v['charged_eval_s'] for v in hist)+row['charged_eval_s']
    row['running_best_L1_speedup']=baseline['cycles']/min(x[1]['cycles'] for x in states.values())
    save(rowfile,row)
    return row


def session(provider,w,policy,sid):
    path=OUT/'sessions'/f'{provider}-{w}-{policy}-s{sid}'
    path.mkdir(parents=True,exist_ok=True)
    with (path/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (path/'result.json').exists():return read(path/'result.json')
        start=time.monotonic()
        base=sim.seed(w,sid);bk=snapshot(base);baseline=measure(w,sid,'L1',base)
        if not baseline['correct']:raise RuntimeError('workload baseline failed '+w)
        states={bk:(base,baseline)};history=[]
        for i in range(1,SLOTS+1):
            row=slot(path,w,sid,provider,policy,i,history,states,baseline)
            if row['status']=='valid':
                k=row['state_sha'];states[k]=(read(OUT/'patches'/(k+'.json')),row['observations'][-1])
            history.append(row)
            save(path/'progress.json',{'finished_slots':i,'status':row['status']})
        ranked=sorted((k for k in states if k!=bk),key=lambda k:(states[k][1]['cycles'],k))[:2]
        valid={k:measure(w,sid,'L2',states[k][0]) for k in [bk]+ranked}
        winner=min((k for k,r in valid.items() if r.get('correct')),key=lambda k:(valid[k]['cycles'],k!=bk,k))
        seal={'winner':winner,'baseline':bk,'basis':{k:o['artifact'] for k,o in valid.items()},'holdout_shape':sim.SHAPES[w]['L3']}
        f=path/'holdout-seal.json'
        if f.exists() and read(f)!=json.loads(json.dumps(seal)):raise RuntimeError('holdout selection drift')
        if not f.exists():save(f,seal)
        ref=measure(w,sid,'L3',base)
        promoted=ref if winner==bk else measure(w,sid,'L3',states[winner][0])
        speed=ref['cycles']/promoted['cycles'] if ref['correct'] and promoted['correct'] else None
        audit=factorial(w,sid,base,states,bk,winner)
        correct=[r for r in history if 'direction_correct'in r]
        result={'workload':w,'policy':policy,'provider':provider,'session':sid,'planned_slots':SLOTS,'slots':history,
                'baseline_L1':baseline,'validated_L2':valid,'winner':winner,'baseline':bk,'holdout_base':ref,'holdout_winner':promoted,
                'holdout_speedup':speed,'end_to_end_s':time.monotonic()-start,'model_s':sum(r['inference_s'] for r in history),
                'L1_eval_charged_s':sum(r['charged_eval_s'] for r in history),'L1_eval_observed_s':sum(r['eval_s'] for r in history),
                'direction_hits':sum(r['direction_correct'] for r in correct),'direction_tested':len(correct),'factorial':audit}
        save(path/'result.json',result)
        print(provider,w,policy,sid,'finished',speed,flush=True);return result


def factorial(w,sid,base,states,bk,winner):
    def axes(s):return (s['source'],s['block'])!=(base['source'],base['block']),s['knobs']!=base['knobs']
    def top(options):
        return min(options,key=lambda k:(k!=winner,states[k][1]['cycles'],k)) if options else None
    joint=top([k for k in states if axes(states[k][0])==(True,True)])
    if joint:software=hardware=states[joint][0]
    else:
        sw=top([k for k in states if axes(states[k][0])==(True,False)])
        hw=top([k for k in states if axes(states[k][0])==(False,True)])
        if not sw or not hw:return {'available':False,'reason':'session did not produce both valid intervention axes'}
        software,hardware=states[sw][0],states[hw][0]
    group={'00':base,'10':{**software,'knobs':base['knobs']},'01':{**base,'knobs':hardware['knobs']},
           '11':{**software,'knobs':hardware['knobs']}}
    rows={k:measure(w,sid,'L2',v) for k,v in group.items()}
    passed=all(r['correct'] for r in rows.values())
    return {'available':True,'origin':'decompose_joint' if joint else 'cross_observed_single_axes','cells':rows,'correct':passed,
            'interaction_cycles':rows['11']['cycles']-rows['10']['cycles']-rows['01']['cycles']+rows['00']['cycles'] if passed else None}

def aggregate(rows):
    obs=[v for r in rows for v in r['slots']]
    speed=[r['holdout_speedup'] for r in rows if r['holdout_speedup'] is not None]
    tested=sum(r['direction_tested'] for r in rows)
    kinds=Counter(v['status'] for v in obs)
    return {'sessions':len(rows),'L3_n':len(speed),'mean':statistics.mean(speed) if speed else None,'min':min(speed,default=None),
            'max':max(speed,default=None),'geomean':statistics.geometric_mean(speed) if speed else None,
            'fallback_adjusted_geomean':statistics.geometric_mean(r['holdout_speedup'] if r['holdout_speedup'] is not None else 1.0 for r in rows) if rows else None,
            'baseline_retained':sum(r['winner']==r['baseline'] for r in rows),'validations_passed':sum(r['holdout_winner']['correct'] for r in rows),
            'slots':len(obs),'status_counts':dict(kinds),'static_pass_n':sum(v.get('first_static_pass')==True for v in obs),
            'compiled_n':sum(v.get('first_compile_pass')==True for v in obs),'compile_tested_n':sum(v.get('first_compile_pass') is not None for v in obs),
            'direction_hits':sum(r['direction_hits'] for r in rows),'direction_tested':tested,'model_s':sum(r['model_s'] for r in rows),
            'sum_session_wall_s':sum(r['end_to_end_s'] for r in rows),'search_cold_eval_s':sum(r['L1_eval_charged_s'] for r in rows)}


def summarize():
    rows=[read(f) for f in sorted((OUT/'sessions').glob('*/result.json'))]
    out={'study':STUDY,'protocol':'protocol.json','coverage':{'planned_sessions':32,'finished':len(rows),'planned_slots':192,
         'finished_slots':sum(len(r['slots']) for r in rows)},'workloads':sim.WORKLOADS,'policies':POLICIES,'by_workload':{},'aggregate':{},'factorials':[]}
    for w in sim.WORKLOADS:
        unit=out['by_workload'][w]={}
        for p in (DEEP,CODEX):
            unit[p]={}
            for pol in POLICIES:
                group=[r for r in rows if (r['workload'],r['provider'],r['policy'])==(w,p,pol)]
                if not group:continue
                summary=aggregate(group)
                summary['session_results']=[f"sessions/{p}-{w}-{pol}-s{r['session']}/result.json" for r in group]
                unit[p][pol]=summary
    for p in (DEEP,CODEX):
        out['aggregate'][p]={pol:aggregate([r for r in rows if r['provider']==p and r['policy']==pol]) for pol in POLICIES if any(r['provider']==p and r['policy']==pol for r in rows)}
    out['factorials']=[{'provider':r['provider'],'policy':r['policy'],'workload':r['workload'],'session':r['session'],**r['factorial']} for r in rows if r['factorial']['available']]
    calls=[read(path) for f in ('planner.json','coder.json') for path in (OUT/'sessions').glob('*/slot-*/'+f)]
    out['provider_calls']={p:{'attempts':len(xs),'success':sum(x['ok'] for x in xs),'actual_models':dict(Counter(x.get('actual_model') for x in xs if x['ok']))}
                           for p in ('deepseek','deepseek_r1','codex_cli') if (xs:=[x for x in calls if x['provider']==p])}
    from .exp5_report import annotate
    annotate(out,rows)
    save(OUT/'summary.json',out);return out


def run():
    protocol()
    main=[(DEEP,w,p,s) for s in (0,1) for p in POLICIES for w in sim.WORKLOADS]
    compare=[(CODEX,w,'autoopt_full',s) for s in (0,1) for w in sim.WORKLOADS]
    # Sessions own their state, decision history, and unopened test. Only physical
    # measurements keyed by candidate, initial layout, workload and shape are shared.
    with ThreadPoolExecutor(max_workers=32) as pool:
        jobs={pool.submit(session,*args):args for args in main+compare}
        for future in as_completed(jobs):
            try:future.result()
            except Exception as exc:print('session error',jobs[future],sim.clean(str(exc)),flush=True)
            summarize()
    return summarize()


if __name__=='__main__':
    raise SystemExit('Completed pilot archive; use autoopt.v2.exp5 for the formal study.')
    parser=argparse.ArgumentParser();parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    report=summarize() if args.summarize else run()
    print(json.dumps(report['coverage']))
