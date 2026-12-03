"""AutoOpt cross-layer optimization, replay and device discovery."""
import argparse
import json
import os
from pathlib import Path
from .paths import availability, MissingCourseAssets, require_assets, TASK_ALIASES, resolve_task
from .v2 import policy_studio, providers, profile_run
import time

from .v2 import audit
from .v2.boards import board, registry
from .v2.budget_policies import POLICIES
from .v2.coder import backend_name, generate
from .v2.ledger import Ledger, lines
from .v2.planner import changed_conditions, next_experiment
from .v2.schemas import RUNS, card, folder, name, save

TASKS=tuple(TASK_ALIASES.values())


def one_step(args):
    start=time.monotonic()
    task=args.task
    study=args.study or 'v2-step'
    if (folder(study)/'summary.json').is_file():
        return {'action':'STOP_COMPLETE','study':study,'summary':str(folder(study)/'summary.json')}
    if task in ('pa1-basic','pa2-basic'):
        dest=folder(study)/task
        obs,_=audit.observation(task,dest)
        if args.overlay:
            row={'physical_key':task+'-archive','task_id':task,'candidate_id':'baseline','observation':obs,'fidelity':'L0','outcome_class':'reference','speedup':None,'layer':'probe','applicable_conditions':{'task':task,'slice_id':'archived-protocol','resource_budget':'frozen study'},'wall_cost_s':0}
            observed=policy_studio.projection(study,args.contract,row)
            if task=='pa1-basic' and obs['counters'].get('correct_images',0)/10000<args.contract['gates']['accuracy']:
                observed['observation']['correct']=False
                observed['objective']['failed_gates'].append('accuracy')
            save(dest/'objective.json',observed)
            obs=observed['observation']
        return {'observation':obs,'action':'STOP_COMPLETE' if obs['correct'] and task=='pa2-basic' and obs.get('metric') is not None else 'VERIFY_MODEL_OR_TARGET'}
    if task=='pa1-contest':
        from .v2.exp1 import measure
        from .v2.adapters import pa1_contest as adapter
        base=adapter.baseline()
        run=lambda c,r,b=None:measure(study,c,r,b,session=args.session)
        sources=adapter.SOURCES
        slice_id=adapter.SLICE['L1']
    else:
        from .v2.exp2 import design,timestep
        from .v2.adapters import pa2_contest as adapter
        parent,candidates=design(study)
        base=candidates['baseline']
        run=lambda c,r,b=None:timestep(study,c,r,parent,b)
        sources=adapter.prepare(study)[1]
        slice_id=adapter.SLICE['L1']
    run=profile_run.guarded_runner(study,task,sources,run,args.contract,args.overlay)
    deadline=start+args.budget_s
    ledger=Ledger(study)
    smoke=run(base,'L0')
    if not smoke['observation']['correct']:
        return smoke
    if time.monotonic()>=deadline:
        return {'action':'STOP_BUDGET','latest':smoke['artifact']}
    baseline=run(base,'L1')
    if not baseline['observation']['correct']:
        return baseline
    profile=baseline['observation']['counters']
    mode='score_only' if args.policy=='vanilla_reactive' else 'full'
    context=ledger.retrieve_context(task,slice_id,{},mode)
    if mode=='full':
        # A passed smoke does not imply the mechanism was measured on the search slice.
        context['records']=[r for r in context['records'] if r['applicable_conditions']['slice_id']==slice_id]
    if args.overlay:
        projected={r['physical_key']:r for r in lines(folder(study)/'objectives.jsonl')}
        if mode=='full':context['records']=[projected.get(r['physical_key'],r) for r in context['records']]
        else:context=[{'candidate_id':r['candidate_id'],'layer':r['layer'],'score':(r['observation']['metric'] if args.contract['direction']=='min' else -r['observation']['metric']) if r['observation']['correct'] and r['observation']['metric'] is not None else None} for r in projected.values() if r['fidelity']=='L1']
    source_text={k:(v.read_bytes().hex() if v.suffix=='.ntas' else v.read_text())
                 for k,v in sources.items()} if backend_name()!='synthesis' else {}
    if time.monotonic()>=deadline:
        return {'action':'STOP_BUDGET','latest':baseline['artifact']}
    proposal,reason=generate(task,profile,context,args.policy,source_text,timeout=max(.1,deadline-time.monotonic()),slice_id=slice_id,layers=args.contract["layers"])
    objective_rows=lines(folder(study)/"objectives.jsonl") if args.overlay else ledger.records()
    decision=next_experiment(objective_rows,proposal,card(task),max(0,deadline-time.monotonic()),
                             audit_fraction=args.contract['audit_fraction'],probe_done=any(e['action']=='counter_probe' for e in lines(ledger.events)))
    if args.policy=='autoopt_full':
        ledger.event('next_action',session=args.session,**{'decision':decision})
        if decision['action'] in ('PROMOTE_L2','AUDIT_L2'):
            selected=decision['candidate_id']
            payload_path=folder(study)/'proposals'/(selected+'.json')
            if payload_path.is_file():
                previous=json.loads(payload_path.read_text())
                target_base=run(base,'L2')
                if target_base['observation']['correct'] and time.monotonic()<deadline:
                    return run(previous,'L2',target_base)
                return target_base
        if decision['action'] in ('STOP_BUDGET','FINISH_SEARCH'):
            return decision
    if not proposal:
        return {'action':'STOP_SEARCH','reason':reason}
    if proposal['id']=='baseline':
        raise ValueError('baseline is reserved')
    proposal_path=folder(study)/'proposals'/(name(proposal['id'])+'.json')
    if proposal_path.exists() and json.loads(proposal_path.read_text())['payload']!=proposal['payload']:
        raise ValueError('candidate id is already registered to a different patch')
    save(proposal_path,proposal)
    h=proposal['hypothesis']
    ledger.event('proposal',candidate_id=proposal['id'],task_id=task,session=args.session,
                 reason=reason,falsification_rule=h['falsification_rule'],layer=proposal['layer'],
                 provider_decisions=proposal.get('provider_decisions',[]))
    prev=next((r for r in reversed(objective_rows) if r['task_id']==task and r['layer']==proposal['layer'] and r['mechanism_tag']==proposal['mechanism_tag'] and r['applicable_conditions']['slice_id']==slice_id),None)
    if prev and mode=='full' and prev['outcome_class'] in ('counter_unchanged','not_wired','regression','local_gain_no_e2e') and not changed_conditions(proposal,prev):
        ledger.event('soft_duplicate',session=args.session,candidate_id=proposal['id'],prior=prev['physical_key'])
        return {'action':'SKIP_DUPLICATE','prior':prev['artifact']}
    low=run(proposal,'L0',smoke)
    if not low['observation']['correct'] or time.monotonic()>=deadline:
        return low
    result=run(proposal,'L1',baseline)
    if decision['action']=='PROBE_WITH_PATCH':
        k=h['expected_counter']
        ledger.event('counter_probe',session=args.session,task_id=task,candidate_id=proposal['id'],
                     counter=k,before=profile.get(k),after=result['observation']['counters'].get(k),
                     conclusion=result['outcome_class'],evidence=result['artifact'])
    return result


def finish_campaign(args, deadline):
    """Spend remaining budget on a sealed target only after search has ended."""
    study=args.study or 'v2-step'
    if args.task not in ('pa1-contest','pa2-contest'):
        return None
    directory=folder(study)
    if (directory/'summary.json').exists():
        return None
    rows=lines(directory/'objectives.jsonl') if args.overlay else Ledger(study).records()
    valid=[r for r in rows if r['fidelity']=='L2' and
           r['observation']['correct'] and r['observation']['metric'] is not None and
           r['applicable_conditions'].get('resource_neutral',True)]
    if not any(r['candidate_id']=='baseline' for r in valid) or len(valid)<2:
        return None
    if args.task=='pa2-contest':
        from .v2.adapters.pa2_contest import observe
        paired=[r for r in valid if r['candidate_id']!='baseline' and
                len(r['observation']['details'].get('paired_speedup',[]))==2 and
                min(r['observation']['details']['paired_speedup'])>1.02]
        if not paired:
            return {'action':'RETAIN_BASELINE','scope':'snapshot-process'}
        import statistics
        if args.overlay:
            paired=[r for r in paired if r['outcome_class']=='verified_gain']
            if not paired:return {'action':'RETAIN_BASELINE','scope':'snapshot-process'}
            winner=(min if args.contract['direction']=='min' else max)(paired,key=lambda r:r['observation']['metric'])
        else:
            winner=max(paired,key=lambda r:statistics.median(r['observation']['details']['paired_speedup']))
        result={'action':'HANDOFF_NATIVE_WORKER','candidate_id':winner['candidate_id'],'L2':winner['artifact'],
                'L3':observe(study,{'id':winner['candidate_id']},'L3')}
    else:
        from .v2 import exp1
        from .v2.adapters import pa1_contest as adapter
        finalists=[r for r in valid if not args.overlay or r['candidate_id']=='baseline' or r['outcome_class']=='verified_gain']
        winner=(min if args.contract['direction']=='min' else max)(finalists,key=lambda r:r['observation']['metric'])
        ident=winner['candidate_id']
        target_cost=card(args.task)['fidelity_rungs']['L3']['estimated_host_s']*(1 if ident=='baseline' else 2)
        if deadline-time.monotonic()<target_cost:
            return {'action':'DEFER_HOLDOUT_BUDGET','candidate_id':ident,'estimated_host_s':target_cost}
        baseline=adapter.baseline()
        selected=baseline if ident=='baseline' else json.loads((directory/'proposals'/(ident+'.json')).read_text())
        comparison={'validation':{r['candidate_id']:{'artifact':r['artifact'],'objective_value':r['observation']['metric'],'unit':r['observation']['unit']}
                                  for r in valid},'selection_rule':args.contract['direction']+' passing resource-neutral L2 '+args.contract['metric']}
        save(directory/'campaign-selection.json',comparison)
        exp1.seal(study,selected,comparison,basis='campaign-selection.json')
        lookup=profile_run.guarded_runner(study,adapter.TASK,adapter.SOURCES,lambda c,r,b=None:exp1.measure(study,c,r,b,session=args.session),args.contract,args.overlay)
        ref=lookup(baseline,'L3')
        final=ref if ident=='baseline' or not ref['observation']['correct'] else lookup(selected,'L3',ref)
        passed=final['observation']['correct']
        action='FINISH_HOLDOUT' if passed else 'HOLDOUT_FAILED'
        if passed and args.overlay:
            if final['observation']['metric'] is None:action='HOLDOUT_UNMEASURED'
            elif ident!='baseline' and final['outcome_class']!='verified_gain':action='RETAIN_BASELINE'
        result={'action':action,'candidate_id':ident,
                'reference':ref['artifact'],'target':final['artifact'],
                'speedup':(1. if ident=='baseline' else final.get('speedup')) if passed and final['observation']['metric'] is not None else None}
    save(directory/'summary.json',{'study':study,'terminal_decision':result,'board_rows':[result]})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('status')
    gpu = sub.add_parser('gpu-probe', help='Discover devices and compiler targets without running a workload')
    gpu.add_argument('--targets-file', type=Path, help='Override the GPU target registry')
    mode = gpu.add_mutually_exclusive_group()
    mode.add_argument('--target', default='local', help='Local or configured target ID')
    mode.add_argument('--list', action='store_true', help='List configured targets without connecting')
    web=sub.add_parser('serve')
    web.add_argument('--port',type=int,default=8765)
    pv=sub.add_parser('providers')
    pv.add_argument('action',choices=('status','login','test','bind','configure'))
    pv.add_argument('id',nargs='?',choices=tuple(providers.DEFAULTS))
    pv.add_argument('--planner',choices=(*providers.DEFAULTS,'synthesis'))
    pv.add_argument('--coder',choices=(*providers.DEFAULTS,'synthesis'))
    pv.add_argument('--file',type=Path)
    pf=sub.add_parser('profiles')
    pf.add_argument('action',choices=('list','show','save','check'))
    pf.add_argument('id',nargs='?',type=name)
    pf.add_argument('--file',type=Path)
    pf.add_argument('--task',type=resolve_task, choices=TASKS, metavar="TASK", help=", ".join(TASK_ALIASES))
    b=sub.add_parser('board');b.add_argument('--study',required=True,type=name)
    b.add_argument('--session',help='show a registered open-evolution session');b.add_argument('--slot',type=int,choices=range(1,7),help='show the recorded candidate change')
    for command in ('step','optimize'):
        s=sub.add_parser(command)
        s.add_argument('--task',required=True,type=resolve_task,help=', '.join(TASK_ALIASES) + ' or custom:path/to/task.json')
        s.add_argument('--budget-s',type=float)
        s.add_argument('--profile',type=name)
        for role in providers.ROLES:s.add_argument('--'+role+'-provider',choices=(*providers.DEFAULTS,'synthesis'))
        s.add_argument('--session',type=name,default='cli')
        s.add_argument('--study',type=name)
        s.add_argument('--policy',choices=POLICIES,default='autoopt_full')
        if command=='optimize':
            s.add_argument('--max-steps',type=int)
    r=sub.add_parser('run')
    r.add_argument('--study',required=True,type=name);r.add_argument('--task',type=resolve_task, choices=TASKS, metavar="TASK", help=", ".join(TASK_ALIASES))
    r.add_argument('--full-10k',action='store_true')
    r.add_argument('--evolution-controller',choices=('history-positive-2x2','frozen-exp5'),
                   help='select the cross-parent controller or reproduce a frozen v4 open study')
    r.add_argument('--evolution-action',choices=('run','report','check'),
                   help='run the chosen campaign, read its records, or check the composition gate offline')
    a=sub.add_parser('audit');a.add_argument('--study',default=audit.STUDY,type=name)
    h=sub.add_parser('handoff');h.add_argument('--study',default=audit.STUDY,type=name);h.add_argument('--task',type=resolve_task, choices=TASKS, metavar="TASK", help=", ".join(TASK_ALIASES),required=True)
    args=p.parse_args()
    if args.cmd == 'gpu-probe':
        if args.targets_file:
            os.environ['AUTOOPT_TARGETS_FILE'] = str(args.targets_file)
        from .v2 import remote_cluster
        try:
            result = remote_cluster.targets() if args.list else remote_cluster.status(args.target)
        except (ValueError, remote_cluster.Unavailable) as exc:
            p.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    if args.cmd=='run' and (args.evolution_controller or args.evolution_action or
                            args.study=='paper-exp8-multimodel-interleaved' or args.study.startswith('paper-exp5-')):
        if args.task or args.full_10k:
            p.error('open-evolution studies define their workloads and validation sizes in their own protocol')
        from .v2.orchestrator import run_open_evolution
        mode=args.evolution_controller or ('frozen-exp5' if args.study.startswith('paper-exp5-') else 'history-positive-2x2')
        result=run_open_evolution(args.study,mode,args.evolution_action or 'run')
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    if args.cmd in ('step','optimize'):
        for role in providers.ROLES:
            v=getattr(args,role+'_provider')
            if v:os.environ['AUTOOPT_'+role.upper()+'_PROVIDER']=v
        if args.task.startswith('custom:'):
            from .v2.adapters.generic_repo import campaign
            if args.profile: p.error('Custom task constraints come from its trusted manifest')
            raw=args.task.removeprefix('custom:')
            if not raw:p.error('a custom task requires a trusted manifest path')
            result=campaign(raw,args.study or 'custom-demo',
                    planner=providers.binding('planner') or 'synthesis',coder=providers.binding('coder') or 'synthesis',
                    budget=args.budget_s if args.budget_s is not None else 180,
                    steps=(getattr(args,'max_steps',None) if getattr(args,'max_steps',None) is not None else 1),
                    session=args.session)
            print(json.dumps(result,ensure_ascii=False,indent=2));return
        if args.task not in TASKS:p.error('unknown task')
        if args.study in ('paper-exp1-pa1-layers','paper-exp2-pa2-fidelity','paper-exp3-4tasks-audit'):
            p.error('this experimental study is sealed')
        if not (folder(args.study or 'v2-step')/'summary.json').is_file():
            require_assets(args.task)
        profile_run.bind(args)
    if args.cmd=='serve':
        from .web.server import serve
        serve(args.port);return
    elif args.cmd=='providers':
        if args.action=='status':result=providers.public()
        elif args.action=='bind':
            providers.update(roles={r:getattr(args,r) for r in providers.ROLES if getattr(args,r)})
            result=providers.public()
        elif not args.id:p.error('provider ID required')
        elif args.action=='login':result=providers.login(args.id)
        elif args.action=='test':result=providers.test_provider(args.id)
        else:
            if not args.file:p.error('--file required')
            providers.update(args.id,json.loads(args.file.read_text()));result=providers.status(args.id)
    elif args.cmd=='profiles':
        if args.action=='list':result=policy_studio.list_profiles()
        elif args.action=='check':result=policy_studio.simulate_violation_check(args.task,args.id)
        elif not args.id:p.error('profile ID required')
        elif args.action=='show':result=policy_studio.load_profile(args.id)
        else:
            if not args.file:p.error('--file required')
            result=policy_studio.save_profile(args.id,json.loads(args.file.read_text()))
    elif args.cmd=='status':
        with registry() as leases:
            result={'backend':backend_name(),'studies':sorted(d.name for d in RUNS.iterdir() if d.is_dir() and not d.name.startswith('.')),
                    'leases':list(leases),'tasks':list(TASKS),'task_aliases':TASK_ALIASES,'task_inputs':{t:availability(t) for t in TASKS}}
    elif args.cmd=='board':
        board(args.study,args.session,args.slot);return
    elif args.cmd=='step':
        if args.budget_s<=0:p.error('budget must be positive')
        result=one_step(args)
    elif args.cmd=='optimize':
        if args.budget_s<=0 or args.max_steps<1:p.error('budget and maximum steps must be positive')
        end=time.monotonic()+args.budget_s
        actions=[]
        for i in range(args.max_steps):
            args.budget_s=end-time.monotonic()
            if args.budget_s<=0:
                break
            result=one_step(args)
            actions.append({k:result[k] for k in ('action','candidate_id','artifact','outcome_class') if k in result})
            if result.get('action') or not result.get('observation',{}).get('correct',False):
                break
        if args.policy=='autoopt_full':
            terminal=finish_campaign(args,end)
            if terminal:
                actions.append(terminal)
        result={'backend':backend_name(),'steps':actions,'remaining_s':max(0,end-time.monotonic())}
    elif args.cmd=='audit':
        result=audit.run(args.study)
    elif args.cmd=='handoff':
        path=folder(args.study)/args.task/'handoff.json'
        if not path.exists():audit.run(args.study)
        result=json.loads(path.read_text())
    else:
        completed=folder(args.study)/'summary.json'
        if completed.exists():
            result=json.loads(completed.read_text())
            if args.full_10k:
                seal=folder(args.study)/'holdout-seal.json'
                if not seal.exists() or json.loads(seal.read_text())['slice']!='full_10k':
                    p.error('completed study used a different sealed target; its holdout cannot be reopened')
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return
        task=args.task or {'paper-exp1-pa1-layers':'pa1-contest','paper-exp2-pa2-fidelity':'pa2-contest','paper-exp3-4tasks-audit':'audit'}.get(args.study)
        require_assets(task)
        if task=='pa1-contest':
            from .v2 import exp1
            result=exp1.run(study=args.study,full_10k=args.full_10k)
        elif task=='pa2-contest':
            if args.full_10k:p.error('--full-10k applies to CycleSim only')
            from .v2 import exp2
            result=exp2.run(study=args.study)
        elif task in ('audit','pa1-basic','pa2-basic'):
            result=audit.run(args.study) if task=='audit' else audit.observation(task,folder(args.study)/task)[0]
        else:p.error('specify --task for a new study')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:
        main()
    except MissingCourseAssets as exc:
        raise SystemExit(str(exc)) from None
