"""Open-ended JSON proposals via an external model, or source-derived offline transforms."""
import time
from fnmatch import fnmatchcase

from . import providers
from .planner import choose
from .schemas import Hypothesis, card, name


def backend_name():
    return providers.role('coder')


class SynthesisAgentBackend:
    def propose(self,task,profile,context,policy,*,slice_id=None,layers=None):
        if task=='pa1-contest':
            from .adapters.pa1_contest import proposals
            candidates=proposals(profile)
        elif task=='pa2-contest':
            from .adapters.pa2_contest import candidates as pool
            candidates=pool()
        else:
            raise ValueError('basic task uses host contract or course reproduction')
        if layers is not None:
            candidates=[c for c in candidates if c['layer'] in layers]
        return choose(candidates,profile,context,policy,slice_id=slice_id)


def generate(task,profile,context,policy,sources,timeout=30,slice_id=None,layers=None):
    taskcard=card(task)
    layers=list(taskcard['allowed_layers'] if layers is None else layers)
    planner,coder=providers.role('planner'),providers.role('coder')
    edit_paths=taskcard['mutable_files_allowlist']
    access={'permitted_edit_paths':edit_paths,
            'read_only_context_paths':[path for path in sources if not any(fnmatchcase(path,pattern) for pattern in edit_paths)],
            'frozen_invariants':taskcard['frozen_invariants_check']}
    if policy=='forgekernel_like_single_layer':
        layers=[k for k in layers if k==('program_kernel' if task=='pa1-contest' else 'backend_algo')]
    deadline=time.monotonic()+timeout
    plan={}
    traces=[]
    if planner not in ('synthesis','command'):
        plan,meta=providers.invoke(planner,{'task':task,'allowed_layers':layers,'source_access':access,'profile':profile,'history':context,
             'instruction':'Return JSON with layer and one concise public rationale citing observations. Choose an intervention realizable in the permitted edit paths or approved knobs. Measurement and validation code stays frozen.'},timeout)
        if plan.get('layer') not in layers: raise ValueError('planner selected an unavailable layer')
        layers=[plan['layer']]
        traces.append({**meta,'role':'planner','layer':plan['layer'],'rationale':str(plan.get('rationale',''))[:500]})
    if coder=='synthesis':
        candidate,why=SynthesisAgentBackend().propose(task,profile,context,policy,slice_id=slice_id,layers=layers)
        if candidate and traces:candidate={**candidate,'provider_decisions':traces}
        return candidate,plan.get('rationale',why)
    if planner=='synthesis' and coder!='command':
        recommended,_=SynthesisAgentBackend().propose(task,profile,context,policy,slice_id=slice_id,layers=layers)
        if recommended:
            layers=[recommended['layer']]
            plan={'layer':recommended['layer'],'hypothesis':recommended['hypothesis']}
    req={'action':'choose_layer_and_generate_source_patch','task':task,'allowed_layers':layers,'planner_decision':plan,
         'policy':policy,'profile':profile,'visible_history':context,'sources':sources,'source_access':access,
         'constraints':taskcard['frozen_invariants_check'],'allowed_knobs':taskcard.get('knob_domain',{}),
         'return_json':{'id':'new unique name','layer':'allowed layer','mechanism_tag':'testable mechanism',
         'hypothesis':{'bottleneck':'description','f':0.1,'local_speedup':1.5,'expected_counter':'name','falsification_rule':'predicate'},
         'payload':{'region_replace':[{'path':'an allowed source file','old':'exact unique anchor','new':'replacement'}]}},
         'instructions':'Return one JSON object. Payload may use unified_diff, region_replace, or knobs. '
                        'Only edit files matching permitted_edit_paths. Read-only files document the interface and timing harness. '
                        'Compiled .ntas source is hex; use region_replace with encoding=hex and equal-length '
                        'whole 8-byte instructions for a binary edit. Preserve correctness.'}
    proposal,meta=providers.invoke(coder,req,max(.05,deadline-time.monotonic()))
    name(proposal['id'])
    if proposal['layer'] not in layers or not proposal['mechanism_tag'] or not isinstance(proposal['payload'],dict):
        raise ValueError('invalid model proposal')
    if policy=='forgekernel_like_single_layer' and proposal['layer']!=('program_kernel' if task=='pa1-contest' else 'backend_algo'):
        raise ValueError('single-layer policy violation')
    Hypothesis(**proposal['hypothesis'])
    proposal={k:proposal[k] for k in ('id','layer','mechanism_tag','hypothesis','payload')}
    proposal['provider_decisions']=[*traces,{**meta,'role':'coder','rationale':str(proposal['hypothesis']['bottleneck'])[:500]}]
    return proposal, str(plan.get('rationale') or proposal['hypothesis']['bottleneck'])[:600]

