"""Controlled PA1 experiment; deterministic observations are physically shared."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

from .adapters import pa1_contest as pa
from .orchestrator import trial
from .ledger import Ledger
from .schemas import digest,folder,save

STUDY='paper-exp1-pa1-layers'


def measure(study,c,fidelity,base=None,session='exp1',full=False):
    sl='full_10k' if full else pa.SLICE[fidelity]
    parent_sha=digest([pa.provenance()['baseline']['files_sha256'],pa.RESOURCE,'v2-quantized-c2-protocol-1',
                       pa.ISSUE_NEW,pa.CURSOR_NEW])
    budget=pa.resource_budget(pa.knobs(c['payload']))
    conditions={**pa.CONDITIONS,'resource_neutral':budget==pa.RESOURCE}
    if base and base['applicable_conditions']['resource_budget']!=budget:
        base=None
    row=trial(study,pa.TASK,c,fidelity,sl,budget,parent_sha,
              lambda:pa.evaluate(study,c,fidelity,full),baseline=base,session=session,conditions=conditions)
    print(f'{fidelity} {c["id"]} {row["outcome_class"]} {row["observation"].get("metric")} '
          f'{row["wall_cost_s"]:.2f}s',flush=True)
    return row


def require(row):
    if not row['observation']['correct']:
        raise RuntimeError(f'{row["candidate_id"]} failed: {row["observation"]["details"]}')
    return row


def step(budget_s=30,study=STUDY):
    begin=time.monotonic()
    require(measure(study,pa.baseline(),'L0',session='startup'))
    base=require(measure(study,pa.baseline(),'L1',session='startup'))
    c=pa.proposals(base['observation']['counters'])[0]
    if time.monotonic()-begin>=budget_s:
        return base
    smoke=measure(study,c,'L0',session='startup')
    return (measure(study,c,'L1',base,session='startup') if smoke['observation']['correct'] else smoke)


def metric(row):
    return row['observation']['metric'] if row['observation']['correct'] else None


def screen(study):
    b=pa.baseline()
    smoke_ref=require(measure(study,b,'L0'))
    ref=require(measure(study,b,'L1'))
    pool=pa.proposals(ref['observation']['counters'])
    def screen_one(c):
        smoke=measure(study,c,'L0',smoke_ref)
        if not smoke['observation']['correct']:
            return c['id'],smoke
        return c['id'],measure(study,c,'L1',ref)
    with ThreadPoolExecutor(max_workers=2) as executor:
        rows=dict(executor.map(screen_one,pool))
    return ref,{c['id']:c for c in pool},rows


def matrix(study,base,pool,rows):
    def best_layer(layer):
        viable=[k for k,v in pool.items() if v['layer']==layer and metric(rows[k]) is not None]
        return pool[min(viable,key=lambda k:metric(rows[k]))]
    a,b=best_layer('program_kernel'),best_layer('sim_microarch')
    ab=pa.joint(a,b)
    p=pa.baseline()
    reference=require(measure(study,p,'L2',session='validation'))
    # The combination was not in the single-factor L1 sweep; validate its code before L2.
    require(measure(study,ab,'L0',session='validation'))
    configs={'P':p,'P+A':a,'P+B':b,'P+A+B':ab}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures={key:executor.submit(measure,study,c,'L2',reference,'validation')
                 for key,c in configs.items() if key!='P'}
        val={'P':reference,**{key:require(f.result()) for key,f in futures.items()}}
    y={key:metric(r) for key,r in val.items()}
    delta_a=y['P']-y['P+A']
    delta_b=y['P']-y['P+B']
    delta_ab=y['P']-y['P+A+B']
    best=min(y,key=y.get)
    report={'A':a['id'],'B':b['id'],'validation':{k:{'id':r['candidate_id'],'cycles_per_image':metric(r),
              'artifact':r['artifact']} for k,r in val.items()},
            'main_savings_cycles_per_image':{'A':delta_a,'B':delta_b,'A+B':delta_ab},
            'interaction_savings_cycles_per_image':delta_ab-delta_a-delta_b,
            'interaction_definition':'(P - AB) - (P - A) - (P - B), all on val[320:920]',
            'selected':configs[best]['id'],'selection_rule':'minimum passing L2 cycles/image'}
    save(folder(study)/'matrix.json',report)
    return configs[best],report


def policy_experiment(study,base,pool):
    """Nine proposal slots per arm; the evaluator's physical cache is invisible to planning."""
    from .planner import choose
    import copy
    counters=base['observation']['counters']
    menu=dict(pool)
    menu['capacity56']={**copy.deepcopy(pool['split44']),'id':'capacity56','payload':{'knobs':{'smem_kib':56}}}
    menu['repeat_fc']={**copy.deepcopy(pool['fc_shift']),'id':'repeat_fc'}
    menu['repeat_split']={**copy.deepcopy(pool['split44']),'id':'repeat_split'}
    # Coverage estimates are heuristic fractions of modeled SM cycles, derived only
    # from the baseline. Pipeline overlap keeps these from being measured time shares.
    cycles=16*counters['cycles']
    f_div=min(.95,32*counters['issued_idiv']/cycles)
    f_l1=min(.95,180*counters['l1_miss_sectors']/cycles)
    f_issue=min(.95,counters['sb_wait']/(64*cycles))
    fractions={'fc_division':f_div*2/9,'conv_division':f_div*4/9,'independent_load_schedule':f_issue*.15,
               'redundant_integer_negative_control':0.0,'l1_capacity':f_l1,'l1_associativity':f_l1,
               'warp_issue_order':f_issue*.5}
    menu={k:{**c,'hypothesis':{**c['hypothesis'],'f':fractions[c['mechanism_tag']]}} for k,c in menu.items()}
    # The identical menus deliberately reintroduce two aliases in later sessions.
    # Both alternatives are available in those sessions even if a different layer won earlier.
    schedule=[['fc_shift','split44','conv_coords','reorder_load','redundant_move','assoc8','reverse_rr'],
              ['repeat_fc','repeat_split','capacity56','reverse_rr','reorder_load','redundant_move','conv_coords','assoc8','split44','fc_shift'],
              ['repeat_split','capacity56','repeat_fc','assoc8','reverse_rr','conv_coords','reorder_load','redundant_move','split44','fc_shift']]
    ledger=Ledger(study)
    reports={}
    for policy in ['vanilla_reactive','forgekernel_like_single_layer','autoopt_full']:
        history,log=[],[]
        logical_cost=0.0
        best=float(base['observation']['metric'])
        best_time=0.0
        seen=set()
        for session,ids in enumerate(schedule,start=1):
            for slot in range(1,4):
                score_mode=policy=='vanilla_reactive'
                if score_mode:
                    visible=[{'candidate_id':r['candidate_id'],'layer':r['layer'],'score':metric(r)} for r in history]
                else:
                    visible={'records':history.copy(),'open_hypotheses':[]}
                # Facts and counterfactuals in the physical cache are inaccessible here.
                c,reason=choose([menu[i] for i in ids],counters,visible,policy,slice_id=pa.SLICE['L1'])
                before=[r['candidate_id'] for r in history]
                event={'session':session,'slot':slot,'visible_ids':before,'reason':reason,'budget_slots':1}
                if c is None:
                    log.append({**event,'selected':None,'cold_cost_s':0})
                    continue
                sha=digest(c['payload'])
                alias=sha in seen
                if alias:
                    prior=next(r for r in history if r['patch_sha']==sha)
                    record=prior
                    cost=0.0
                    ledger.event('policy_hard_duplicate',policy=policy,session=session,candidate_id=c['id'],slice_id=pa.SLICE['L1'])
                else:
                    smoke=measure(study,c,'L0',session=policy+str(session))
                    if smoke['observation']['correct']:
                        record=measure(study,c,'L1',base,policy+str(session))
                        cost=smoke['wall_cost_s']+record['wall_cost_s']
                    else:
                        record=smoke;cost=smoke['wall_cost_s']
                seen.add(sha)
                history.append({**record,'candidate_id':c['id'],'mechanism_tag':c['mechanism_tag']})
                obs=record['observation']
                logical_cost+=cost
                if record['fidelity']=='L1' and obs['correct'] and obs['metric']<best:
                    best=obs['metric'];best_time=logical_cost
                event.update(selected=c['id'],physical_candidate=record['candidate_id'],patch_sha=sha,
                             planner_hypothesis=c['hypothesis'],same_patch_seen=alias,outcome=record['outcome_class'],
                             artifact=record['artifact'],cold_cost_s=cost,cumulative_s=logical_cost,best_so_far=best)
                log.append(event)
        qualified=[x for x in log if x['selected'] is not None and not x['same_patch_seen']]
        hits=sum(x['outcome']=='verified_gain' for x in qualified)
        reports[policy]={'trace':log,'budget_slots':9,'selected_slots':sum(x['selected'] is not None for x in log),
                         'hard_duplicate_slots':sum(x.get('same_patch_seen',False) for x in log),
                         'hard_duplicate_rate_per_slot':sum(x.get('same_patch_seen',False) for x in log)/9,
                         'unique_mechanisms_evaluated':len({menu[x['selected']]['mechanism_tag'] for x in qualified}),
                         'verified_gain_per_unique_patch':hits/len(qualified) if qualified else None,
                         'verified_gain_per_slot':hits/9,'best_cycles_per_image':best,
                         'cold_s_to_arm_best':best_time,'total_cold_evaluation_s':logical_cost}
    target=min(q['best_cycles_per_image'] for q in reports.values())
    for r in reports.values():
        r['cold_s_to_shared_best']=next((slot['cumulative_s'] for slot in r['trace'] if slot.get('best_so_far')==target),None)
    result={'policies':reports,'common_best_cycles_per_image':target,'menus':schedule,'profile_fractions':fractions,
            'budget':'3 sessions × 3 logical slots. Skips/duplicate proposals consume one slot, zero physical seconds. '
                     'The first reveal of a patch charges the same recorded L0+L1 cold cost to each policy; '
                     'shared baseline and planning CPU are excluded. An exhausted frontier consumes an idle slot.',
            'design':'Paired deterministic trace replay over one fixed c2 workload and deliberately reintroduced candidate aliases. '
                     'Mechanism hit is a passing, faster L1 point; source/score ordering is shared. No policy sees other-arm outcomes.'}
    add_mechanism_hits(study,result)
    save(folder(study)/'policy-ablation.json',result)
    return result


def add_mechanism_hits(study,ablation):
    # A faster observed metric cannot, by itself, verify a directional mechanism.
    refs=[r for r in Ledger(study).records() if r['candidate_id']=='baseline' and r['fidelity']=='L1']
    base=refs[0]['observation']['counters']
    for arm in ablation['policies'].values():
        counted=[]
        for slot in arm['trace']:
            if not slot.get('selected') or slot['same_patch_seen']:
                continue
            record=json.loads((folder(study)/slot['artifact']).read_text())
            counter=slot['planner_hypothesis']['expected_counter']
            actual=record['observation'].get('counters',{}).get(counter)
            match=record['outcome_class']=='verified_gain' and actual is not None and actual<base[counter]
            slot['predicted_counter_baseline']=base[counter]
            slot['predicted_counter_actual']=actual
            slot['directional_gain']=match
            counted.append(match)
        arm['directional_hits']=sum(counted)
        arm['directional_hits_per_unique_patch']=sum(counted)/len(counted) if counted else None
        arm['directional_hits_per_slot']=sum(counted)/arm['budget_slots']
    ablation['mechanism_hit_definition']='A unique evaluated L1 patch is a directional hit only if it passes, '
    ablation['mechanism_hit_definition']+='improves cycles/image and lowers its stated bottleneck counter. '
    ablation['mechanism_hit_definition']+='The redundant arithmetic negative control is not a positive mechanism hit.'


def memory_load_profile(study):
    """Split observed LD counts by address space using the archived uniform loop structure.

    CycleSim aggregates LD in its opcode table. Recover warp-issue multiplicities from
    the two CTA-uniform branches and check every reconstructed total against that table.
    Do not apply this derivation when a new kernel changes the control-flow structure.
    """
    rows=[]
    for record in Ledger(study).records():
        obs=record['observation']
        if not obs['correct'] or 'artifacts' not in obs['details']:
            continue
        work=pa.ROOT/obs['details']['artifacts']
        src=(work.parent/'c2f.ntcu').read_text().splitlines()
        branches=[l for l in src if ' BRA ' in l]
        if len(branches)!=2 or 'BRA NOPF' not in branches[0] or 'BRA IMG_LOOP' not in branches[1]:
            continue
        def index(marker):
            return next(j for j,l in enumerate(src) if marker in l)
        loop,skip,resume,end=index('IMG_LOOP:'),index('BRA NOPF'),index('NOPF:'),index('BRA IMG_LOOP')
        types={0:0,56:0,57:0}
        lo,hi=obs['details']['bounds']
        for off in range(lo,hi,pa.legacy.BATCH):
            n=min(hi-off,pa.legacy.BATCH)
            per=(n+29)//30
            grid=(n+per-1)//per
            for j,l in enumerate(src):
                op=re.search(r'\bLD %\d+, \[[^\]]+\], (\d+), \d+;',l)
                if op:
                    count=grid if j<loop or j>end else (n-grid if skip<j<resume else n)
                    code=int(op[1])
                    types[code]=types.get(code,0)+count*((pa.legacy.THREADS+31)//32)
        observed=obs['counters']['issued_ld']
        valid=set(types)=={0,56,57} and sum(types.values())==observed
        rows.append({'trial':record['artifact'],'fidelity':record['fidelity'],'id':record['candidate_id'],
                     'observed_issued_LD':observed,'reconstruction_matches':valid,
                     'derived_issued_LDG':types[0]+types[56] if valid else None,
                     'derived_issued_LDS':types[57] if valid else None})
    save(folder(study)/'load-address-spaces.json',{'method':'The compiled c2 kernel has two CTA-uniform '
         'branches. Compute statically identified LD counts times actual loop visits and warp count. '
         'For c2, generic byte loads (x=0) read global image data, x=56 reads global words, x=57 reads shared words. '
         'Preserve values only when their sum matches CycleSim dynamic LD. These are derived counts, not new measurements.',
         'trials':rows})
    return rows


def seal(study,selected,matrix_data,full=False,basis='matrix.json'):
    import fcntl
    path=folder(study)/'holdout-seal.json'
    material={'baseline':'baseline','baseline_patch_sha':digest(pa.baseline()['payload']),'selected':selected['id'],
              'selected_patch_sha':digest(selected['payload']),'slice':'full_10k' if full else pa.SLICE['L3'],
              'bounds':[0,10000] if full else list(pa.RANGES['L3']),'selection_basis':basis,
              'l2_evidence':matrix_data['validation'],'rule':matrix_data['selection_rule']}
    with path.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if path.exists() and json.loads(path.read_text())!=material:
            raise ValueError('holdout already sealed to a different selection or slice')
        if not path.exists():
            save(path,material)
    return path


def run(study=STUDY,full_10k=False):
    expected_slice='full_10k' if full_10k else pa.SLICE['L3']
    seal_path=folder(study)/'holdout-seal.json'
    if seal_path.exists() and json.loads(seal_path.read_text())['slice']!=expected_slice:
        raise ValueError('this study is already sealed to a different holdout slice')
    b,pool,rows=screen(study)
    selected,matrix_data=matrix(study,b,pool,rows)
    ablation=policy_experiment(study,b,pool)
    seal(study,selected,matrix_data,full_10k)
    # Baseline and winner run once each. The reference is needed to classify the winner.
    reference=require(measure(study,pa.baseline(),'L3',session='holdout',full=full_10k))
    champ=require(measure(study,selected,'L3',reference,'holdout',full_10k))
    board=[{'rung':'L1','candidate':r['candidate_id'],'cycles/image':metric(r),'state':r['outcome_class'],
            'issued_idiv':r['observation']['counters'].get('issued_idiv'),
            'l1_miss_sectors':r['observation']['counters'].get('l1_miss_sectors')} for r in [b,*rows.values()]]
    for key,val in matrix_data['validation'].items():
        board.append({'rung':'L2','cell':key,'candidate':val['id'],'cycles/image':val['cycles_per_image']})
    board.append({'rung':'L2','2x2 interaction savings (cycles/image)':matrix_data['interaction_savings_cycles_per_image']})
    for policy,q in ablation['policies'].items():
        board.append({'policy':policy,'slots':q['budget_slots'],'duplicate_slots':q['hard_duplicate_slots'],
                      'gain_per_unique':q['verified_gain_per_unique_patch'],'directional_hits_per_unique':q['directional_hits_per_unique_patch'],'best_L1':q['best_cycles_per_image'],
                      'cold_s_to_shared_best':q['cold_s_to_shared_best']})
    for r in ([reference] if reference['physical_key']==champ['physical_key'] else [reference,champ]):
        board.append({'rung':'L3','candidate':r['candidate_id'],'cycles/image':metric(r),'accuracy':r['observation']['details']['accuracy']})
    memory_load_profile(study)
    summary={'load_address_spaces':'load-address-spaces.json','study':study,'board_rows':board,'screen':{k:r['artifact'] for k,r in rows.items()},'screen_baseline':b['artifact'],
             'matrix':matrix_data,'policy_ablation':'policy-ablation.json','seal':'holdout-seal.json',
             'holdout':{'baseline':reference['artifact'],'candidate':champ['artifact'],'winner':selected['id'],
                        'baseline_cycles_per_image':metric(reference),'cycles_per_image':metric(champ),
                        'savings_percent':100*(1-metric(champ)/metric(reference)), 'speedup':metric(reference)/metric(champ),
                        'distinct_AB':reference['physical_key']!=champ['physical_key'],
                        'interpretation':'the unchanged policy winner reuses its one baseline observation' if reference['physical_key']==champ['physical_key'] else 'paired distinct physical measurements'},
             'scope':'Simulated complete c2 forward pass. Holdout does not establish a new full-10k record.'}
    scaled=next((r for r in Ledger(study).records() if r['candidate_id']=='scaled32_sram96'),None)
    if scaled is not None:
        summary['resource_scaled_smoke']={'artifact':scaled['artifact'],'resource_budget':scaled['applicable_conditions']['resource_budget'],
                                          'rung':'L0','count':scaled['observation']['details']['count'],'in_main_comparison':False}
    save(folder(study)/'summary.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',default=STUDY)
    parser.add_argument('--full-10k',action='store_true')
    opts=parser.parse_args()
    print(json.dumps(run(opts.study,opts.full_10k)['holdout'],indent=2))
