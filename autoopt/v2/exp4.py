"""Cold-start study on the archived serial-FC c2 kernel. Run from the project root."""
import argparse
import difflib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .adapters import pa1_contest as pa
from .ledger import Ledger
from .orchestrator import trial
from .planner import choose
from .sandbox import materialize
from .schemas import card,digest,folder,save

STUDY='paper-exp4-pa1-coldstart'
SEED=2612
P2=pa.legacy.ROOT/'pa1/part2_nutshellgpu'
ARCHIVE=P2/'explore/c2_compare/build'
SOURCES={'c2f.ntcu':ARCHIVE/'src_pf1_u81_ob0/c2f.ntcu','c2f.ntas':ARCHIVE/'c2f_pf1_u81_ob0.ntas'}
POLICIES=['vanilla_reactive','forgekernel_like_single_layer','autoopt_full']
SEARCH_SLOTS=3
VAL_SLOTS=2
LIMIT=600


def make_pool(out):
    """The only large transformation is the existing parameterized FC parallelization.
    Generate exactly the parallel FC variation against the archived source; output staging stays off."""
    cache=out/'inputs'
    cache.mkdir(exist_ok=True,parents=True)
    target=cache/'partial_fc.ntcu'
    if not target.exists():
        generator="""import sys,json; from pathlib import Path
sys.path.insert(0,sys.argv[1]); from gen_c2f import gen
src,meta=gen(pf=1,u8=True,obuf=0,fcp=True)
Path(sys.argv[2]).write_text(src)
Path(sys.argv[3]).write_text(json.dumps(meta,indent=2))"""
        subprocess.run(['uv','run','--offline','--no-project','--with','numpy','python','-B','-c',generator,
                        str(P2/'scripts'),str(target),str(cache/'partial_fc.json')],check=True,stdout=subprocess.PIPE)
    raw=SOURCES['c2f.ntcu'].read_text()
    new=target.read_text()
    mk=pa.make
    def region(i,t,ed,k):
        return mk(i,'program_kernel',t,{'region_replace':ed,'knobs':{'smem_kib':32}},k,'Counter or cycles should fall for a positive gain.')
    diff=''.join(difflib.unified_diff(raw.splitlines(keepends=True),new.splitlines(keepends=True),
                                     fromfile='a/c2f.ntcu',tofile='b/c2f.ntcu'))
    base=mk('baseline_unopt','probe','cold_serial_fc',{'knobs':{'smem_kib':32}},'cycles','FP32 reference must pass.')
    fc=mk('partial_fc','program_kernel','parallel_fc',
          {'unified_diff':diff,'knobs':{'smem_kib':32}},'instructions','Reducing three serial dot products in groups should reduce issued instructions and cycles.')
    old=pa.emit(['NOPF: MOV32I %1, 0, 0','MOV32I %1, 287, 0'])
    new_label=pa.emit(['NOPF: MOV32I %1, 287, 0'])
    prune=region('elide_dead_move','elide_dead_move',[pa.edit(old,new_label)],'instructions')
    # These coordinates and ordinal positions are exactly the third convolution of this
    # archived kernel; the FP32 forward path and original class labels remain unchanged.
    conv=next(c for c in pa.proposals({'issued_idiv':1}) if c['id']=='conv_coords')
    coord=region('conv_shift','conv_division',conv['payload']['region_replace'],'issued_irem')
    for cand in (prune,coord):
        for r in cand['payload']['region_replace']:
            if raw.count(r['old'])!=r['count']:
                raise ValueError('incompatible source anchor: '+cand['id'])
    split=mk('split48','sim_microarch','shared_residency',{'knobs':{'smem_kib':48}},'resident_cta_limit',
             'Higher shared-memory residency should reduce cycles; a larger L1 may instead help the starting point.')
    reverse=mk('reverse_rr','sim_microarch','warp_arbitration',{'knobs':{'smem_kib':32,'scheduler':'reverse_rr'}},
               'sb_wait','Reverse round robin should lower scoreboard stalls or lose the claim.')
    joint=mk('partial_fc_split48','joint_2x2','parallel_fc_and_residency',
             {'unified_diff':diff,'knobs':{'smem_kib':48}},'instructions','FC reduction and two resident CTAs should beat either single change.')
    pool={c['id']:c for c in (fc,prune,coord,split,reverse,joint)}
    return base,pool


def make_protocol(study):
    out=folder(study)
    base,pool=make_pool(out)
    order=sorted(pool); random.Random(SEED).shuffle(order)
    cfg={'task':pa.TASK,'study':study,'seed':SEED,'schedule':order,
         'L1_slots':SEARCH_SLOTS,'L2_slots':VAL_SLOTS,'L3_slots':1,'hard_deadline_s':LIMIT,
         'slices':pa.RANGES,'resource_budget':pa.RESOURCE,'base_smem_kib':32,
         'kernel_origin':'unmodified archived src_pf1_u81_ob0/c2f.ntcu; integer division, serial FC sums, direct output writes.',
         'baseline_construction':'The archived early kernel is genuine. The uniform 32 KiB shared / 32 KiB L1 split '
                                 'and slice launch grids are experimental choices, not an archived hardware baseline.',
         'reference_weights':pa.legacy.sha(pa.legacy.INPUTS[0]),'seed_source_sha':pa.legacy.sha(SOURCES['c2f.ntcu']),
         'generator_sha':pa.legacy.sha(P2/'scripts/gen_c2f.py'),'parallel_source_sha':pa.legacy.sha(out/'inputs/partial_fc.ntcu'),
         'config_origin':str((ARCHIVE/'src_pf1_u81_ob0/config.json').relative_to(pa.legacy.ROOT)),
         'holdout_selection':'predeclare the fastest passing L2 candidate of each policy; allow the unchanged baseline',
         'rank_policy':'all arms see the same baseline profile, seeded menu and per-arm observations. '
                       'Forge-like is restricted to program candidates. Vanilla follows the best revealed layer. '
                       'Full ranks declared mechanism estimates and filters already falsified conditional hypotheses. '
                       'Joint template is available to vanilla/full from the first turn; a joint is one compiled evaluation.',
         'cold_cost':'charge measured host costs for first logical reveal per arm including L0, even when another arm filled the cache',
         'holdout_overlap':'same 2000-image split as exp1, sealed within exp4 but not a newly collected independent test set'}
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(cfg)):
        raise ValueError('experiment protocol drift')
    if not path.exists():save(path,cfg)
    return cfg,base,pool


def worker(spec):
    pa.SOURCES=SOURCES
    meta_path=Path(spec['metadata'])
    meta=json.loads(meta_path.read_text())
    pa.legacy.SMEM_PER_CTA=meta['smem_bytes']
    if not meta.get('fcp',False):
        pa.legacy.packed_weights=lambda:pa.legacy.INPUTS[0].read_bytes()
    observation=pa.worker(spec)
    observation['details'].update(fc_weight_layout='partial_sum_reordered' if meta.get('fcp') else 'training_order',
                                  kernel_dynamic_smem_bytes=meta['smem_bytes'],early_kernel_trial=True)
    return observation


def eval_one(study,c,fidelity,remaining):
    out=folder(study)
    root=materialize(study,c,SOURCES,card(pa.TASK))
    work=root/fidelity
    work.mkdir(exist_ok=True)
    options=pa.knobs(c['payload'])
    split_source=bool(c['payload'].get('unified_diff'))
    meta=out/'inputs/partial_fc.json' if split_source else ARCHIVE/'src_pf1_u81_ob0/config.json'
    spec={'sandbox':str(root),'metadata':str(meta),'bounds':pa.RANGES[fidelity],'fidelity':fidelity,'slice':pa.SLICE[fidelity],
          'binary':str(pa.build(options)),'payload':c['payload']}
    env={**os.environ,'PYTHONPATH':str(pa.ROOT.parent),'PYTHONDONTWRITEBYTECODE':'1'}
    proc=subprocess.run([sys.executable,'-B','-m','autoopt.v2.exp4','--worker',json.dumps(spec)],
                        cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                        timeout=min(15 if fidelity=='L0' else 300,remaining))
    (work/'stderr.log').write_text(proc.stderr)
    if proc.returncode:
        raise ValueError(proc.stderr[-1800:])
    res=json.loads(proc.stdout)
    save(work/'observation.json',res)
    return res


def measure(study,c,fidelity,cfg,deadline,base=None,session='exp4'):
    left=deadline-time.monotonic()
    if left<1:raise TimeoutError('cold-start time budget exhausted')
    h=digest(['cold-start-v1',cfg['seed_source_sha'],cfg['generator_sha'],cfg['reference_weights'],
              cfg['parallel_source_sha'],pa.provenance()['baseline']['files_sha256']])
    row=trial(study,pa.TASK,c,fidelity,pa.SLICE[fidelity],pa.RESOURCE,h,
              lambda:eval_one(study,c,fidelity,left),baseline=base,session=session,
              conditions={'working_set_desc':'archived early c2, 416-thread CTAs; 32/32 KiB initial split','resource_neutral':True})
    print(f'{fidelity} {c["id"]}: {row["observation"]["metric"]} {row["outcome_class"]}',flush=True)
    return row


def good(r):
    return r['observation']['correct'] and r['observation']['metric'] is not None


def need(r):
    if not good(r):raise RuntimeError(r['observation']['details'])
    return r


def estimated(pool,profile):
    # No measured candidate outcome appears in these estimates. Charge approximate
    # per-issue latency to identify the integer and scheduling alternatives. The
    # FC fraction uses its known 128-input dot product & static source instruction mix.
    budget=16*profile['cycles']
    f_fc=min(.85, max(.04,(128*3/len(SOURCES['c2f.ntcu'].read_text().splitlines()))))
    f_res=min(.45,max(0,(2-profile['resident_cta_limit'])/2)*.8)
    f_int=min(.5,32*profile['issued_irem']/budget)
    f_warp=min(.5,profile['sb_wait']/(64*budget))
    estimates={'parallel_fc':(f_fc,3.0),'elide_dead_move':(.002,2),'conv_division':(f_int,2),
               'shared_residency':(f_res,1.6),'warp_arbitration':(f_warp,1.15),
               'parallel_fc_and_residency':(1-(1-f_fc)*(1-f_res),2.0)}
    for c in pool.values():
        f,s=estimates[c['mechanism_tag']]; c['hypothesis'].update(f=f,local_speedup=s)


def cold_cost(record):
    return record.get('physical_cost_s',record['wall_cost_s'])


def occupy(study,c,level,base,cfg,deadline,arm):
    low=measure(study,c,'L0',cfg,deadline,session=arm)
    if not good(low):return low,cold_cost(low)
    r=measure(study,c,level,cfg,deadline,base,arm)
    return r,cold_cost(low)+cold_cost(r)


def run(study=STUDY):
    out=folder(study)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        return json.loads((out/'summary.json').read_text())
    start=time.monotonic();deadline=start+LIMIT
    cfg,b,pool=make_protocol(study)
    need(measure(study,b,'L0',cfg,deadline))
    ref=need(measure(study,b,'L1',cfg,deadline))
    estimated(pool,ref['observation']['counters'])
    candidates=[pool[k] for k in cfg['schedule']]
    histories={}
    decisions={}
    for policy in POLICIES:
        trace=[];records=[]
        for slot in range(1,SEARCH_SLOTS+1):
            ctx=([{'candidate_id':r['candidate_id'],'layer':r['layer'],'score':r['observation']['metric']} for r in records]
                 if policy=='vanilla_reactive' else {'records':records,'open_hypotheses':[]})
            c,reason=choose(candidates,ref['observation']['counters'],ctx,policy,slice_id=pa.SLICE['L1'])
            if c is None:break
            row,charge=occupy(study,c,'L1',ref,cfg,deadline,policy)
            records.append(row)
            trace.append({'slot':slot,'id':c['id'],'reason':reason,'trial':row['artifact'],'cold_cost_s':charge,
                          'correct':good(row),'cycles_per_image':row['observation']['metric']})
        histories[policy]=records;decisions[policy]={'search':trace}
    vr=need(measure(study,b,'L2',cfg,deadline))
    for policy,records in histories.items():
        ordered=sorted((r for r in records if good(r)),key=lambda r:r['observation']['metric'])[:VAL_SLOTS]
        tested=[measure(study,pool[r['candidate_id']],'L2',cfg,deadline,vr,policy) for r in ordered]
        selected=min([vr]+[r for r in tested if good(r)],key=lambda r:r['observation']['metric'])
        decisions[policy].update(validation={r['candidate_id']:{'trial':r['artifact'],'cycles_per_image':r['observation']['metric']}
                                             for r in tested},winner=selected['candidate_id'])
    ids=sorted({d['winner'] for d in decisions.values()}|{b['id']})
    pool[b['id']]=b
    multi={'baseline':b['id'],'baseline_patch_sha':digest(b['payload']),'slice':pa.SLICE['L3'],
           'selected_candidates':{k:digest(pool[k]['payload']) for k in ids},
           'policy_winners':{k:q['winner'] for k,q in decisions.items()},'selection_basis':'decisions.json'}
    save(out/'decisions.json',decisions)
    selected=decisions['autoopt_full']['winner']
    multi.update(selected=selected,selected_patch_sha=digest(pool[selected]['payload']),
                 selected_by_policy={policy:{'id':d['winner'],'patch_sha':digest(pool[d['winner']]['payload'])}
                                     for policy,d in decisions.items()})
    path=out/'holdout-seal.json'
    if path.exists() and json.loads(path.read_text())!=multi:
        raise ValueError('exp4 sealed policy choice changed')
    if not path.exists():save(path,multi)
    return finish(study,cfg,decisions,pool,b,ref,vr,deadline,start)


def compact(r,baseline):
    obs=r['observation']
    return {'trial':r['artifact'],'correct':good(r),'cycles_per_image':obs['metric'],
            'accuracy':obs['details'].get('accuracy'),'samples':obs['details'].get('count'),
            'max_abs_logit_error':obs['details'].get('max_abs_logit_error'),
            'speedup':baseline['observation']['metric']/obs['metric'] if good(r) else None}


def finish(study,cfg,decisions,pool,b,ref,vr,deadline,start):
    out=folder(study)
    seal=json.loads((out/'holdout-seal.json').read_text())
    hr=need(measure(study,b,'L3',cfg,deadline))
    hold={b['id']:hr}
    for ident in seal['selected_candidates']:
        if ident!=b['id']:
            hold[ident]=measure(study,pool[ident],'L3',cfg,deadline,hr)
    rows=Ledger(study).records()
    by_candidate={(r['candidate_id'],r['fidelity']):r for r in rows}
    baselines={'L1':ref,'L2':vr,'L3':hr}
    policies={}
    board=[]
    for policy,d in decisions.items():
        ident=d['winner']
        levels={level:compact(by_candidate[ident,level],r) for level,r in baselines.items()}
        cold=sum(z['cold_cost_s'] for z in d['search'])
        cold+=sum(cold_cost(by_candidate[k,'L2']) for k in d['validation'])
        cold+=cold_cost(hold[ident]) if ident!=b['id'] else 0
        policies[policy]={**d,'levels':levels,'logical_candidate_cost_s':cold}
        board.append({'policy':policy,'winner':ident,**{k+'_speedup':v['speedup'] for k,v in levels.items()}})
    result={'study':study,'protocol':'protocol.json','holdout':'holdout-seal.json','decisions':'decisions.json',
            'ledger':'ledger.jsonl','baselines':{k:compact(r,r) for k,r in baselines.items()},
            'policies':policies,'board_rows':board,'budget_actual_wall_s':time.monotonic()-start,
            'unique_physical_measurements':len({r['physical_key'] for r in rows}),
            'resource_budget':pa.RESOURCE,'sealed_holdout_images':2000,
            'interpretation':'Fixed seed, six predeclared adapters, constructed SRAM split, an archived early fused c2 kernel, '
                             'and a reused image split. Costs are per-arm original host seconds, separate from shared physical wall time.'}
    save(out/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker')
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker))))
    else:
        print(json.dumps(run()['board_rows'],indent=2))
