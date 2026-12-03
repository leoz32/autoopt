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
import re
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
    p={'version':2,'study':STUDY,'slots_per_session':6,'sessions_per_arm':2,'primary_provider_roles':{'planner':'deepseek_r1','coder':'deepseek'},
       'comparison_provider_roles':{'planner':'codex_cli','coder':'codex_cli'},'comparison_policies':['autoopt_full'],
       'primary_policies':POLICIES,'workloads':list(sim.WORKLOADS),'shapes':sim.SHAPES,'knobs':sim.DOMAIN,
       'mutable':'NTCC kernel, block geometry, equal-budget cache and issue settings; no host edits',
       'baseline':{'c2_cnn':'cold archived serial FC with 32/32 SRAM (session 0); packed-FC/obuf67 near-saturated with 48/16 (session 1)',
                   'other':'identical row-major FP32 source and fixture seeds for both independently prompted sessions'},
       'policy':'Every planner and coder receives the same complete current NTCC source, current registered profile counters and hardware. Vanilla history reveals score, status and diagnostic only. Single-layer uses software only. Full ranks costed open plans, consults conditional negative evidence, and reserves the next slot for a positive two-axis combination.',
       'registered_counters':COUNTERS,
       'full_scoring':'Require at least two distinct open layer/mechanism hypotheses per model planning step. For each use f*(1-1/local_speedup)/(clamped predicted evaluation seconds); clamp to [0.5,4] times current observed L1 cost. Reject direction-down on already zero counters and previously falsified same mechanism/counter/direction under exactly the same parent state.',
       'auto_joint':'When independent software-only and architecture-only improvements against the original L1 baseline first coexist, materialize their composition in the immediate next of the six slots. At most one automatic slot; outcomes first seen in slot six cannot purchase a seventh.',

       'logical_budget':'6 planned model pairs/arm. Planner or coder failure, invalid syntax, wrong answer and exact duplicates each consume one slot. Commit slot before sending; no retry.',
       'validation':'Two L2 promotion seats and unchanged baseline per session. A passing positive mandatory composition, if triggered, occupies one L2 seat; remaining seats are the fastest unique passing L1 alternatives. All four L2 attribution cells are materialized before sealing. Extra attribution cells never become selection candidates unless they already earned a seat.',

       'audit':'A direct joint candidate is decomposed on L2 (the mandatory composition, if observed, has priority), otherwise an observed pair may be crossed diagnostic-only. Attribution cannot introduce a new eligible winner. Positive savings interaction = C10+C01-C00-C11.',

       'metrics':'native cold launch cycles for each shape. L3 speedups relative to matching session baseline. Failed arms fall back to baseline, retained in group summaries. Latency recorded per call; inference and evaluation reported separately.',
       'equal_hardware':'16 NSM and 64 KiB shared+L1 per NSM; if sector size changes, L2 sector granularity follows the transferred sector. L2 capacity and L2 line size stay fixed.',
       'provider_deadline_s':{'deepseek_r1':90,'deepseek':45,'codex_cli':90},
       'inputs':{w:[digest(sim.seed(w,s)) for s in (0,1)] for w in sim.WORKLOADS},
       'trusted_source_sha':{'adapter':sim.pa.legacy.sha(Path(sim.__file__)),'sim_binary':sim.pa.legacy.sha(sim.binary()),
                            'compiler':sim.pa.legacy.sha(sim.pa.legacy.MODS/'ntcc_ext.py'),
                            'c2_logits':sim.pa.legacy.sha(sim.pa.legacy.MODEL/'c2_reference_logits.f32'),
                            'c2_images':sim.pa.legacy.sha(sim.pa.legacy.DATA/'test_images.u8')}}
    if STUDY!='paper-exp5-live-open-evolution':
        p['cache_revision']=2
        p['cache_key']='native binary hash, ABI and register count, exact input/oracle digest, full native runtime, level, launch geometry and architecture'
    if STUDY=='paper-exp5-codex-policy-controls':
        p.update(primary_provider_roles={'planner':'codex_cli','coder':'codex_cli'},primary_policies=['vanilla_reactive','single_layer'],
                 comparison_provider_roles={'planner':'codex_cli','coder':'codex_cli'},comparison_policies=['autoopt_full'],
                 comparison_source='all eight previously sealed formal Codex sessions from paper-exp5-live-open-evolution',
                 sessions_to_launch=16,planned_new_slots=96,design_timing='supplemental controls registered after the full-arm results were visible; different API time window')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(p)):raise ValueError('study protocol drift')
    if not path.exists():save(path,p)
    return p


def public_text(value,limit=120000):
    text=str(value)
    text=re.sub(r'/(?:Users|home)/[^\s"\']+', '[local path]',text)
    text=re.sub(r'(?i)s[k][-][A-Za-z0-9_-]{12,}|bearer\s+[A-Za-z0-9_.-]+','[redacted]',text)
    return text[:limit]


def public_reply(obj):
    # Record the exact visible patch/plan fields. Keep credential-shaped and
    # provider-private reasoning fields out of the portable research archive.
    allowed={'alternatives','layer','mechanism','hypothesis','expected_counter','direction','falsification',
             'f','local_speedup','cost_s','edits','old','new','count','source','knobs','block',*sim.DOMAIN}
    def redact(value,depth=0):
        if depth>6:return None
        if isinstance(value,dict):
            return {k:redact(v,depth+1) for k,v in value.items() if k in allowed}
        if isinstance(value,list):return [redact(v,depth+1) for v in value[:20]]
        return public_text(value) if isinstance(value,str) else value if value is None or type(value) in (int,float,bool) else None
    return {'response_sha':digest(obj),'returned_keys':[public_text(k,50) for k in obj if k in allowed],
            'public_fields':redact(obj)}


def call(ident,req,file):
    time_limit=45 if ident=='deepseek' else 90
    with LIMITS[ident]:
        begin=time.monotonic()
        meta={'provider':ident,'request_sha':digest(req),'requested_alias':providers.config(ident)['model'] or
                  (os.getenv('AUTOOPT_CODEX_MODEL') if ident=='codex_cli' else None)}
        try:
            hard_transport=STUDY=='paper-exp5-harddeadline-deepseek'
            allowance=max(.1,time_limit-(time.monotonic()-begin)-.4) if hard_transport else time_limit
            answer,remote=providers.invoke(ident,req,allowance)
            if hard_transport and time.monotonic()-begin>=time_limit:
                raise TimeoutError('absolute provider deadline')
            if hard_transport:
                reason=remote.get('reasoning_summary') or answer.get('hypothesis') or ' / '.join(
                    str(x.get('hypothesis','')) for x in answer.get('alternatives',[]) if isinstance(x,dict))
                meta.update(reasoning_summary=public_text(reason,400),summary_source='public final decision',format_retry=remote.get('format_retry',0),
                            timeout_s=time_limit,transport_version='absolute-v2')
            if STUDY=='paper-exp5-codex-policy-controls':
                h=answer.get('hypothesis') or answer.get('rationale') or ''
                meta.update(reasoning_summary=public_text(h,400),summary_source='public final decision',format_retry=remote.get('format_retry',0),timeout_s=time_limit)
            meta.update(actual_model=remote['model'],ok=True)
            save(file.with_name(file.stem+'-reply.json'),public_reply(answer))
        except Exception as e:
            answer=None
            meta.update(ok=False,error_class=type(e).__name__,http_status=getattr(e,'code',None))
            if STUDY=='paper-exp5-harddeadline-deepseek':
                meta.update(reasoning_summary=None,summary_source='no final decision',timeout_s=time_limit,transport_version='absolute-v2')
        meta['inference_s']=time.monotonic()-begin
    save(file,meta)
    return answer,meta


def describe(row,policy):
    info={k:row[k] for k in ('slot','status','running_best_L1_speedup') if k in row}
    if row.get('error'):info['error']=row['error']
    scored=next((o for o in row.get('observations',[]) if o['level']=='L1' and o.get('correct')),None)
    if scored:info['score_cycles']=scored['cycles']
    if policy!='vanilla_reactive':
        for key in ('feedback','prediction','parent_sha','mechanism','state_sha'):
            if key in row:info[key]=row[key]
    return info


def axis_name(parent,state):
    program=(state['source'],state['block'])!=(parent['source'],parent['block'])
    architecture=state['knobs']!=parent['knobs']
    return 'joint' if program and architecture else 'program' if program else 'architecture' if architecture else 'none'


def rank_plans(raw,prior,parent_sha,hist):
    plans=raw.get('alternatives')
    if not isinstance(plans,list) or not 2<=len(plans)<=8:
        raise ValueError('full planner must propose 2–8 independent alternatives')
    ranked=[];unique=set()
    for v in plans:
        if not isinstance(v,dict):continue
        try:
            p={k:sim.clean(str(v[k])) for k in ('layer','mechanism','hypothesis','expected_counter','direction','falsification')}
            layer=p['layer'].lower().strip()
            aliases={'program_kernel':'program','kernel':'program','sim_microarch':'architecture','hw':'architecture','joint_2x2':'joint'}
            layer=aliases.get(layer,layer);direction=p['direction'].strip().lower()
            direction={'lower':'down','decrease':'down','increase':'up','higher':'up'}.get(direction,direction)
            k=p['expected_counter']; mech=p['mechanism'].strip().lower()
            if layer not in ('program','architecture','joint') or k not in COUNTERS or direction not in ('up','down') or not mech:continue
            f,s,t=(float(v[a]) for a in ('f','local_speedup','cost_s'))
            if not 0<f<=1 or not 1<s<=1000 or not math.isfinite(t) or t<=0:continue
            cost=min(max(t,.5*prior['eval_s']),4*prior['eval_s'])
            reason=None
            if direction=='down' and prior['counters'][k]==0:reason='already zero'
            if any(h.get('parent_sha')==parent_sha and h.get('mechanism','').strip().lower()==mech and h.get('prediction',{}).get('counter')==k
                   and h.get('prediction',{}).get('direction')==direction and h.get('counter_falsified') for h in hist):reason='falsified under same parent'
            if (layer,mech) in unique:continue
            unique.add((layer,mech))
            p.update(layer=layer,mechanism=mech,direction=direction,f=f,local_speedup=s,predicted_cost_s=t,charged_cost_s=cost,
                     predicted_fraction_saved=f*(1-1/s),score=f*(1-1/s)/cost,eliminated=reason)
            ranked.append(p)
        except (KeyError,TypeError,ValueError,OverflowError):continue
    eligible=[p for p in ranked if not p['eliminated']]
    if len(ranked)<2 or not eligible:raise ValueError('insufficient valid or unfalsified planning alternatives')
    winner=max(eligible,key=lambda p:p['score'])
    return winner,{'parent':parent_sha,'alternatives':ranked,'selected':winner}


def pending_joint(w,sid,states,history):
    if any(r.get('origin')=='automatic_composition' for r in history):return None
    base=sim.seed(w,sid);b=states[digest(base)][1]['cycles']
    positives={k:s for k,s in states.items() if s[1]['cycles']<b}
    pg=[k for k,x in positives.items() if axis_name(base,x[0])=='program']
    hw=[k for k,x in positives.items() if axis_name(base,x[0])=='architecture']
    if not pg or not hw:return None
    a=min(pg,key=lambda k:(positives[k][1]['cycles'],k));h=min(hw,key=lambda k:(positives[k][1]['cycles'],k))
    joint={**positives[a][0],'knobs':positives[h][0]['knobs']}
    if digest(joint) in states:return None
    return a,h,joint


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
    ids=('deepseek_r1','deepseek') if provider==DEEP else ('codex_cli','codex_cli')
    public['current_source']=parent['source']
    public['measured_counters']=prior['counters']
    public['observed_parent_evaluator_s']=prior['eval_s']
    public['registered_counters']=COUNTERS
    scheduled=pending_joint(w,sid,states,hist) if policy=='autoopt_full' else None
    row={'slot':i,'parent_sha':digest(parent),'status':'planner_failed','inference_s':0,
         'observations':[],'eval_s':0,'charged_eval_s':0,'origin':'automatic_composition' if scheduled else 'open_model'}
    suggestion=None
    if scheduled:
        software,hardware,joined=scheduled
        row.update(composition_parents=[software,hardware],parent_sha=digest(sim.seed(w,sid)))
        parent,prior=sim.seed(w,sid),baseline
        public_plan={'layer':'joint','mechanism':'independent_positive_axes','hypothesis':'Program and architecture each beat the fixed L1 baseline; test the commuted combination.','expected_counter':'cycles','direction':'down'}
        suggestion={'source':joined['source'],'block':joined['block'],'knobs':joined['knobs'],**{k:public_plan[k] for k in ('hypothesis','expected_counter','direction')}}
        meta={'inference_s':0}
        save(loc/'composition.json',{'parents':[software,hardware],'charge':'one of six proposal slots'})
    else:
        fields={'layer':'program or architecture or joint','mechanism':'short stable name','hypothesis':'brief testable statement',
                'expected_counter':'one registered name','direction':'up or down'}
        if policy=='autoopt_full':
            fields.update(f='0 < attributable time fraction <= 1',local_speedup='number > 1',cost_s='positive estimated new L1 evaluation seconds',
                          falsification='observable decision rule')
            shape={'alternatives':[fields]}
            instruction='Return at least two distinct actionable alternatives, with numerical f, local_speedup, cost_s. Use measured counters, original code and previous falsification evidence. A deterministic controller chooses the surviving plan with maximum fractional savings per evaluation second.'
        else:
            shape=fields
            instruction='Choose one actionable kernel experiment using current raw counters and current source. Emphasize a generalizable patch. No candidate list or prior optimum is provided.'
        plan,report=call(ids[0],{**public,'instruction':instruction+' Short public hypotheses only. Return JSON.',
                         'required_response':shape},loc/'planner.json')
        row['inference_s']=report['inference_s']
        if isinstance(plan,dict):
            try:
                if policy=='autoopt_full':
                    public_plan,audit=rank_plans(plan,prior,digest(parent),hist)
                    save(loc/'ranked-plans.json',audit)
                else:
                    public_plan={k:sim.clean(str(plan.get(k,''))) for k in fields}
                    if policy=='single_layer':public_plan['layer']='program'
                row['planned_layer']=public_plan['layer']
                row['mechanism']=public_plan.get('mechanism','')
                save(loc/'plan.json',public_plan)
                prompt={**public,'instruction':'Implement the selected plan in its declared layer. Return concrete JSON only. Use exact old/new substring edits or complete source for short kernels. Only changed knobs need be supplied. Preserve the entry function ABI and avoid test-specific constants.',
                        'plan':public_plan,'response_format':{'edits':[{'old':'exact existing text','new':'replacement'}],
                        'knobs':'object, optional','block':'optional [x,y]','hypothesis':'short experiment','expected_counter':'one name','direction':'up or down'}}
                suggestion,meta=call(ids[1],prompt,loc/'coder.json')
                row['inference_s']+=meta['inference_s']
                row['status']='coder_failed'
            except (ValueError,KeyError,TypeError) as exc:
                row.update(status='planner_contract_rejection',error=sim.clean(str(exc)))
    if suggestion is not None:
        if isinstance(suggestion,dict):
            try:
                cand=sim.patch(parent,suggestion,w,policy)
                if policy=='autoopt_full' and axis_name(parent,cand)!=public_plan['layer']:
                    raise ValueError('patch changed a different layer than the selected open plan')
                row['state_sha']=key=snapshot(cand)
                row['first_static_pass']=True
                pred= {'counter':str(suggestion.get('expected_counter') or public_plan.get('expected_counter',''))[:64],
                       'direction':str(suggestion.get('direction') or public_plan.get('direction','')).strip().lower()[:16],
                       'hypothesis':sim.clean(str(suggestion.get('hypothesis') or public_plan.get('hypothesis','')))}
                if policy=='autoopt_full':
                    pred.update(counter=public_plan['expected_counter'],direction=public_plan['direction'])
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
    if 'direction_correct' in row:
        row['counter_falsified']=not row['direction_correct']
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
        shortlist=sorted((k for k in states if k!=bk),key=lambda k:(states[k][1]['cycles'],k))
        mandatory=next((v['state_sha'] for v in history if v.get('origin')=='automatic_composition' and v['status']=='valid'
                        and states[v['state_sha']][1]['cycles']<baseline['cycles']),None)
        ranked=([mandatory]+[k for k in shortlist if k!=mandatory])[:2] if mandatory else shortlist[:2]
        audit=factorial(w,sid,base,states,bk,mandatory or (ranked[0] if ranked else bk))
        save(path/'preseal-factorial.json',audit)

        valid={k:measure(w,sid,'L2',states[k][0]) for k in [bk]+ranked}
        winner=min((k for k,r in valid.items() if r.get('correct')),key=lambda k:(valid[k]['cycles'],k!=bk,k))
        seal={'winner':winner,'baseline':bk,'basis':{k:o['artifact'] for k,o in valid.items()},'holdout_shape':sim.SHAPES[w]['L3'],'audit':'preseal-factorial.json','eligible_L2_seats':ranked,'mandatory_seat':mandatory}
        f=path/'holdout-seal.json'
        if f.exists() and read(f)!=json.loads(json.dumps(seal)):raise RuntimeError('holdout selection drift')
        if not f.exists():save(f,seal)
        ref=measure(w,sid,'L3',base)
        promoted=ref if winner==bk else measure(w,sid,'L3',states[winner][0])
        speed=ref['cycles']/promoted['cycles'] if ref['correct'] and promoted['correct'] else None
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
    return {'available':True,'interaction_cost_cycles':rows['11']['cycles']-rows['10']['cycles']-rows['01']['cycles']+rows['00']['cycles'] if passed else None,
            'interaction_savings_cycles':rows['10']['cycles']+rows['01']['cycles']-rows['00']['cycles']-rows['11']['cycles'] if passed else None,'origin':'decompose_joint' if joint else 'cross_observed_single_axes','cells':rows,'correct':passed,
            'interaction_cycles':rows['11']['cycles']-rows['10']['cycles']-rows['01']['cycles']+rows['00']['cycles'] if passed else None}

def aggregate(rows):
    obs=[v for r in rows for v in r['slots']]
    speed=[r['holdout_speedup'] for r in rows if r['holdout_speedup'] is not None]
    tested=sum(r['direction_tested'] for r in rows)
    kinds=Counter(v['status'] for v in obs)
    effective=sum(any(z.get('status')=='valid' for z in r['slots']) for r in rows)
    proposed=sum(any(z.get('first_static_pass') is not None for z in r['slots']) for r in rows)
    return {'sessions':len(rows),'effective_sessions':effective,'evaluable_sessions':effective,'sessions_with_model_patch':proposed,
            'strategy_effect_estimable':effective>0,'evaluated_policy_geomean':statistics.geometric_mean(speed) if speed and effective else None,'L3_n':len(speed),'mean':statistics.mean(speed) if speed else None,'min':min(speed,default=None),
            'max':max(speed,default=None),'geomean':statistics.geometric_mean(speed) if speed else None,
            'fallback_adjusted_geomean':statistics.geometric_mean(r['holdout_speedup'] if r['holdout_speedup'] is not None else 1.0 for r in rows) if rows else None,
            'baseline_retained':sum(r['winner']==r['baseline'] for r in rows),'validations_passed':sum(r['holdout_winner']['correct'] for r in rows),
            'slots':len(obs),'status_counts':dict(kinds),'static_pass_n':sum(v.get('first_static_pass')==True for v in obs),
            'compiled_n':sum(v.get('first_compile_pass')==True for v in obs),'compile_tested_n':sum(v.get('first_compile_pass') is not None for v in obs),
            'direction_hits':sum(r['direction_hits'] for r in rows),'direction_tested':tested,'model_s':sum(r['model_s'] for r in rows),
            'sum_session_wall_s':sum(r['end_to_end_s'] for r in rows),'search_cold_eval_s':sum(r['L1_eval_charged_s'] for r in rows)}


def summarize():
    if STUDY=='paper-exp5-codex-policy-controls':
        from .exp5_codex_controls import summarize as summarize_controls
        return summarize_controls()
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
    if STUDY in ('paper-exp5-transport-v1','paper-exp5-harddeadline-deepseek'):
        out['coverage'].update(planned_sessions=24,planned_slots=144)
    from .exp5_report import annotate
    annotate(out,rows)
    save(OUT/'summary.json',out);return out


def run():
    if STUDY=='paper-exp5-codex-policy-controls':
        from .exp5_codex_controls import run as run_controls
        return run_controls()
    if STUDY in ('paper-exp5-open','paper-exp5-transport-v1'):
        return read(OUT/'summary.json')
    if STUDY=='paper-exp5-harddeadline-deepseek':
        if len(list(OUT.glob('sessions/*/result.json')))==24:return summarize()
        raise ValueError('use the separately registered 24-session primary-transport runner')
    if (OUT/'composition.json').exists() and (OUT/'summary.json').is_file():
        return read(OUT/'summary.json')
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
    parser=argparse.ArgumentParser();parser.add_argument('--summarize',action='store_true');parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if args.verify:
        from .exp5_binary_cache import verify_completed
        verify_completed(OUT)
    report=summarize() if args.summarize or args.verify else run()
    print(json.dumps(report['coverage']))
