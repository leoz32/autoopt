"""Derive paper evidence solely from sealed raw observations. No model or simulator calls."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from .schemas import digest,save
from .adapters import sim_suite as sim
from .exp5_eval import OUT,read


def annotate(out,rows):
    traces=[]
    session_stats=[]
    all_measures={}
    equiv=defaultdict(list)
    referenced=set()
    if OUT.name=='paper-exp5-transport-v1':
        for r in rows:
            candidates=[r['baseline_L1'],r['holdout_base'],r['holdout_winner'],*r['validated_L2'].values(),*r['factorial'].get('cells',{}).values()]
            for x in r['slots']:candidates.extend(x['observations'])
            referenced.update(o['physical_key'] for o in candidates)
    for f in sorted((OUT/'measurements').glob('*.json')):
        if referenced and f.stem not in referenced:continue
        q=read(f);all_measures[q['physical_key']]=q
        if q.get('correct'):
            st=read(OUT/'patches'/(q['state_sha']+'.json'))
            # Baseline c2 sessions have different fixed training weight layouts, which
            # are identified by the compiled entry point plus the model variant in key.
            layout=0
            if q.get('input_layout') is not None:
                layout=q['input_layout']
            elif q['workload']=='c2_cnn':
                layout=next(i for i in (0,1) if digest(['native-suite-v1',q['workload'],i,q['level'],q['state_sha'],sim.SHAPES[q['workload']][q['level']]])==q['physical_key'])
            equiv[(q['workload'],layout,q['level'],q['executable_sha'],tuple(st['block']),tuple(sorted(st['knobs'].items())))].append(q)
    for r in rows:
        tag={k:r[k] for k in ('workload','provider','session','policy')}
        keyset=set()
        for o in [r['baseline_L1'],*r['validated_L2'].values(),r['holdout_base'],r['holdout_winner']]:
            keyset.add(o['physical_key'])
        cumulative_model=0;elapsed=0;evaluation=0
        initial_response_compiles=None;first_valid=None
        for x in r['slots']:
            elapsed+=x['elapsed_s'];cumulative_model+=x['inference_s'];evaluation+=x['charged_eval_s']
            levels=x['observations']
            for o in levels:keyset.add(o['physical_key'])
            if initial_response_compiles is None and x.get('first_compile_pass') is not None:
                initial_response_compiles=bool(x['first_compile_pass'])
            if first_valid is None and x['status']=='valid':first_valid=x['slot']
            scored=next((o for o in levels if o['level']=='L1' and o['correct']),None)
            traces.append({**tag,'slot':x['slot'],'level':'L1','status':x['status'],'screening_cycles':scored['cycles'] if scored else None,
               'workload_shape':scored.get('shape') if scored else None,'running_best_L1_speedup':x['running_best_L1_speedup'],
               'cumulative_eval_s':evaluation,'cumulative_model_s':cumulative_model,'cumulative_wall_s':elapsed,
               'correct':bool(scored),'first_compile_pass':x.get('first_compile_pass'),'first_static_pass':x.get('first_static_pass'),
               'counter_prediction':x.get('prediction'),'counter_result':x.get('feedback')})
        cutoff=elapsed
        # A single end-point always follows the sealed choice. Test outputs do not
        # become intermediate learning-curve points.
        traces.append({**tag,'slot':None,'level':'L3','holdout_speedup':r['holdout_speedup'],'winner':r['winner'],
                        'cycles':r['holdout_winner'].get('cycles'),'correct':r['holdout_winner']['correct'],
                        'workload_shape':r['holdout_winner'].get('shape'),'session_wall_s':r['end_to_end_s']})
        session_stats.append({**tag,'selected':r['winner'],'seed_candidate':r['baseline'],
            'logical_unique_all_rung_eval_s':sum(all_measures[k]['eval_s'] for k in keyset),
            'search_charged_eval_s':evaluation,'model_active_s':cumulative_model,'total_session_wall_s':r['end_to_end_s'],
            'wall_s_excluding_active_inference':r['end_to_end_s']-cumulative_model,
            'search_queue_and_orchestration_s':cutoff-cumulative_model-r['L1_eval_observed_s'],
            'first_compilation_attempt_succeeded':initial_response_compiles,'first_passing_L1_slot':first_valid})
    for p,pols in out['aggregate'].items():
        for pol,g in pols.items():
            rs=[r for r in rows if r['provider']==p and r['policy']==pol]
            ss=[s for r in rs for s in r['slots']]
            valid=[s for s in ss if s['status']=='valid']
            directions=[s for s in valid if 'direction_correct' in s]
            rates={'direction_rate':sum(s['direction_correct'] for s in directions)/len(directions) if directions else None,
                   'direction_unchanged':sum(s['feedback']['before']==s['feedback']['after'] for s in directions),
                   'direction_eligible':len(directions),'numerically_eligible':len(valid),
                   'first_slot_static_success_rate':sum(r['slots'][0].get('first_static_pass') is True for r in rs)/len(rs),
                   'first_slot_compile_success_rate':sum(r['slots'][0].get('first_compile_pass') is True for r in rs)/len(rs),
                   'compile_conditional_on_test':g['compiled_n']/g['compile_tested_n'] if g['compile_tested_n'] else None,
                   'static_pass_per_planned_slot':g['static_pass_n']/g['slots'] if g['slots'] else None,
                   'compile_pass_per_planned_slot':g['compiled_n']/g['slots'] if g['slots'] else None}
            g.update(rates)
            for k in ('model_active_s','total_session_wall_s','wall_s_excluding_active_inference','logical_unique_all_rung_eval_s'):
                g[k]=sum(s[k] for s in session_stats if s['provider']==p and s['policy']==pol)
    for f in out['factorials']:
        cost=f.get('interaction_cycles')
        f['interaction_cost_cycles']=cost
        f['interaction_savings_cycles']=-cost if cost is not None else None
    out['coverage']['closed_session_slots']=out['coverage']['finished_slots']
    out['coverage']['finished_slots']=sum(1 for f in (OUT/'sessions').glob('*/slot-*/result.json'))
    out['coverage']['dispatched_slots']=sum(1 for f in (OUT/'sessions').glob('*/slot-*/dispatched.json'))
    out['timing_coverage']={'distinct_physical_cases':len(all_measures),'physically_observed_eval_s':sum(q['eval_s'] for q in all_measures.values()),
                            'physical_cases_passed':sum(q['correct'] for q in all_measures.values())}
    out['semantic_audit']={'successful_equivalence_groups':len(equiv),
      'groups_with_multiple_equivalent_compilations':sum(len(xs)>1 for xs in equiv.values()),
      'different_outputs_or_cycles_for_same_compiled_configuration':sum(len({(q['cycles'],q['output_sha']) for q in xs})>1 for xs in equiv.values())}
    integrity=[]
    for r in rows:
        tag=f"{r['provider']}-{r['workload']}-{r['policy']}-s{r['session']}"
        d=OUT/'sessions'/tag
        sealed=read(d/'holdout-seal.json')
        available=r['validated_L2']; baseline=r['baseline']
        chosen=min((k for k,q in available.items() if q['correct']),key=lambda k:(available[k]['cycles'],k!=baseline,k))
        slots=[x['slot'] for x in r['slots']]
        checks={'all_six_ordered_slots':slots==list(range(1,7)),
                'same_baseline_as_protocol':baseline==digest(sim.seed(r['workload'],r['session'])),
                'winner_sealed_from_valid_L2_only':chosen==sealed['winner']==r['winner'],
                'seal_before_session_publication':(d/'holdout-seal.json').stat().st_mtime<=(d/'result.json').stat().st_mtime,
                'every_observed_candidate_had_snapshot':all((OUT/'patches'/(x['state_sha']+'.json')).is_file() for x in r['slots'] if 'state_sha'in x),
                'attribution_report_before_seal':(d/'preseal-factorial.json').is_file() and (d/'preseal-factorial.json').stat().st_mtime<=(d/'holdout-seal.json').stat().st_mtime,
                'two_actual_L2_selection_seats':len(available)<=3 and set(available)==({baseline}|set(sealed['eligible_L2_seats'])),
                'holdout_pair_matches_selection':r['holdout_winner']['state_sha']==r['winner'] and r['holdout_base']['state_sha']==baseline}
        integrity.append({'session':tag,'checks':checks})
    out['integrity']={'sessions_checked':len(integrity),'violations':[x for x in integrity if not all(x['checks'].values())]}
    imports={p.stem for p in (OUT/'imports').glob('*.json') if p.stem in all_measures}
    imports.update(k for k,q in all_measures.items() if q.get('cache_revision')==2 and q.get('cache_hit'))
    out['timing_coverage'].update(imported_pilot_cases=len(imports),new_native_cases=len(all_measures)-len(imports),
       new_native_eval_s=sum(q['eval_s'] for key,q in all_measures.items() if key not in imports),
       reused_native_eval_s=sum(q['eval_s'] for key,q in all_measures.items() if key in imports))
    ranking=[]
    for file in (OUT/'sessions').glob('*/slot-*/ranked-plans.json'):
        item=read(file);alternatives=item['alternatives'];win=item['selected']
        good=[a for a in alternatives if not a['eliminated']]
        recomputed=all(abs(a['score']-(a['f']*(1-1/a['local_speedup'])/a['charged_cost_s']))<1e-11 for a in alternatives)
        ranking.append({'correct':bool(good) and recomputed and win==max(good,key=lambda a:a['score']),
                         'eliminations':sum(bool(a['eliminated']) for a in alternatives)})
    out['planner_audit']={'ranked_plans':len(ranking),'scores_and_selections_recomputed':sum(v['correct'] for v in ranking),
      'zero_or_falsification_filtered_hypotheses':sum(v['eliminations'] for v in ranking),
      'automatic_joint_slots':sum(x.get('origin')=='automatic_composition' for r in rows for x in r['slots']),
      'mandatory_joint_L2_seats':sum(bool(read((OUT/'sessions'/f"{r['provider']}-{r['workload']}-{r['policy']}-s{r['session']}")/'holdout-seal.json').get('mandatory_seat')) for r in rows)}
    actual=[p.stat().st_mtime for p in (OUT/'claims').glob('*.dispatch')]
    published=[p.stat().st_mtime for p in (OUT/'sessions').glob('*/result.json')]
    if actual and published:
        out['timing_coverage']['observed_study_wall_s']=max(published)-min(actual)
    if (OUT/'composition.json').is_file():
        out['cohorts']=read(OUT/'composition.json')
        out['interpretation']='A baseline retained after all planner calls failed has an operational ratio of 1. It yields no estimate of optimization policy effectiveness. Public decision rationale is absent when no final response was received.'
    out['time_definition']='sum reported session wall, active model inference, and charged evaluator seconds separately; concurrent arms share elapsed wall time. Full plus two isolated cells are explicitly marked as non-selecting audit.'
    if OUT.name=='paper-exp5-transport-v1':
        out.update(deadline_audit='deadline-audit.json',sensitivity='sensitivity.json',provider_call_index='provider-calls.json')
    if (OUT/'final-integrity.json').is_file():
        verified=read(OUT/'final-integrity.json')
        out['final_integrity']='final-integrity.json'
        out['compiled_equivalence']=verified['compiled_equivalence']
        out['prompt_verification']=verified['prompt_replay']
    out['curves']='curves.json';out['session_costs']='session-costs.json'
    save(OUT/'curves.json',traces);save(OUT/'session-costs.json',session_stats)
    return out
