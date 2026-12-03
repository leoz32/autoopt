"""Select an intervention from profile evidence visible to the current policy."""
from .schemas import Hypothesis, digest


def changed_conditions(proposal, record):
    """Only accept a declared condition change that the adapter will actually run."""
    changes = proposal.get('changed_conditions')
    if not isinstance(changes, dict) or not changes:
        return False
    prior = record['applicable_conditions']
    if prior['task'] == 'pa1-contest':
        from .adapters.pa1_contest import knobs, resource_budget
        measured = {'resource_budget': resource_budget(knobs(proposal['payload']))}
    else:
        measured = {}  # Current PA2 campaign fixes the input snapshots and CPU.
    return all(k in measured and measured[k] == v and prior.get(k) != v
               for k, v in changes.items())


def choose(candidates,profile,context,policy='autoopt_full',attempted=(),slice_id=None):
    seen=set(attempted)
    history=context.get('records',[]) if isinstance(context,dict) else context
    history=[r for r in history if slice_id is None or 'applicable_conditions' not in r or
             r['applicable_conditions']['slice_id']==slice_id]
    seen.update(r['candidate_id'] for r in history)
    choices=[c for c in candidates if c['id'] not in seen and c['id']!='baseline']
    if policy=='forgekernel_like_single_layer':
        layer='program_kernel' if any(c['layer']=='program_kernel' for c in candidates) else 'backend_algo'
        choices=[c for c in choices if c['layer']==layer]
    if not choices:
        return None,'budget frontier exhausted'
    if policy=='vanilla_reactive':
        # Follow the most promising measured layer, using raw profile for cold starts.
        scores={}
        for r in history:
            val=r.get('score',r.get('observation',{}).get('metric'))
            if val is not None:
                scores[r['layer']]=min(scores.get(r['layer'],float('inf')),val)
        valid=[c for c in choices if c['layer'] in scores]
        return (min(valid,key=lambda c:scores[c['layer']]) if valid else choices[0]),'reactive: best measured layer / source order'
    prior={r.get('patch_sha') for r in history}
    candidates_left=[]
    eliminated=[]
    for c in choices:
        if digest(c['payload']) in prior:
            eliminated.append(c['id']+'=same patch')
            continue
        failed=any(r.get('layer')==c['layer'] and r.get('mechanism_tag')==c['mechanism_tag'] and
                   r.get('applicable_conditions',{}).get('slice_id')==slice_id and
                   r.get('outcome_class') in ('regression','counter_unchanged','not_wired','local_gain_no_e2e')
                   and not changed_conditions(c,r) for r in history)
        if failed:
            eliminated.append(c['id']+'=conditioned negative')
            continue
        h=c['hypothesis']
        projected=h['f']*(1-1/h['local_speedup'])
        evidence=profile.get(h['expected_counter'])
        if isinstance(evidence,(int,float)) and evidence==0:
            projected=0
        cost=max(.001,c.get('next_cost_s',1))
        candidates_left.append((projected/cost,c))
    if not candidates_left:
        return None,'no remaining mechanism; '+', '.join(eliminated)
    # If hypotheses for different layers are tied, a registered diagnostic can
    # usefully precede another code change.
    ordered=sorted(candidates_left,key=lambda x:x[0],reverse=True)
    probe=next((c for _,c in ordered if c['layer']=='probe'),None)
    if probe and len({c['layer'] for _,c in ordered if c['layer']!='probe'})>1:
        return probe,'discriminating probe for competing layers'
    return ordered[0][1], 'profile and conditional evidence; skipped '+(', '.join(eliminated) or 'none')


def select_level(*, correct, wired, target_complete, credible_gain, remaining_s,next_cost_s):
    if target_complete:
        return 'STOP_COMPLETE'
    if not correct:
        return 'REPAIR_OR_REJECT'
    if not wired:
        return 'PROBE_INTEGRATION'
    if credible_gain and remaining_s>=next_cost_s:
        return 'PROMOTE'
    return 'SEARCH' if remaining_s>0 else 'STOP_BUDGET'


def next_experiment(rows, proposal, taskcard, remaining_s, *, audit_fraction=.125, probe_done=False):
    """Plan a single action using L1 evidence only; terminal holdouts stay sealed."""
    cost={k:float(v['estimated_host_s']) for k,v in taskcard['fidelity_rungs'].items()}
    # Keep search from consuming a campaign's audit reserve. A campaign with
    # two physical high-fidelity slots reports its actual discrete allocation separately.
    reserve=remaining_s*audit_fraction
    spendable=remaining_s-reserve
    low=[r for r in rows if r['fidelity']=='L1' and r['candidate_id']!='baseline']
    high={r['patch_sha'] for r in rows if r['fidelity']=='L2' and r['candidate_id']!='baseline'}
    positive=sorted((r for r in low if r['outcome_class']=='verified_gain' and r.get('speedup')),
                    key=lambda r:r['speedup'],reverse=True)[:2]
    # Use one of two high-fidelity seats for a blind alternative in PA2. Its
    # choice depends on the predeclared seed and L1 eligibility, never L2 times.
    if taskcard['task_id']=='pa2-contest' and len(high)==1 and audit_fraction and cost['L2']<=remaining_s:
        rejected=[r for r in low if r['observation']['correct'] and r['patch_sha'] not in high]
        if rejected:
            pick=min(rejected,key=lambda r:digest([26,r['patch_sha']]))
            return {'action':'AUDIT_L2','candidate_id':pick['candidate_id'],'reserved_audit_s':reserve,
                    'seat_fraction':.5,'selection':'seed 26 over remaining L1-eligible patches'}
    opportunities=[]
    for r in positive:
        if r['patch_sha'] in high or len(high)>=2 or cost['L2']>spendable:
            continue
        hypo=r['hypothesis']
        risk=r['observation'].get('details',{}).get('integration_risk_fraction',0)
        discount=max(0,hypo['f']*(1-1/r['speedup'])-risk)
        opportunities.append((discount/cost['L2'],'PROMOTE_L2',r['candidate_id']))
    if proposal is not None and cost['L0']+cost['L1']<=spendable:
        h=proposal['hypothesis']
        value=h['f']*(1-1/h['local_speedup'])/(cost['L0']+cost['L1'])
        competing=not probe_done and not low and 'sim_microarch' in taskcard['allowed_layers']
        opportunities.append((value,'PROBE_WITH_PATCH' if competing else 'SEARCH',proposal['id']))
    if not opportunities:
        return {'action':'STOP_BUDGET' if spendable<min(cost['L1'],cost['L2']) else 'FINISH_SEARCH',
                'reserved_audit_s':reserve}
    value,action,ident=max(opportunities,key=lambda item:item[0])
    return {'action':action,'candidate_id':ident,'projected_target_fraction_per_second':value,
            'reserved_audit_s':reserve,'profile_scope':'local support; coverage and risk are estimates'}
