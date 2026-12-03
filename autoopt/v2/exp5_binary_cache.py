"""Cross-study native execution cache v2. Source-level claims remain immutable in two frozen studies."""
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import json
import math
import struct
import sys
import time

from .adapters import sim_suite as sim
from .schemas import RUNS,digest,save

CACHE=RUNS/'.sim-suite-native-v2'
FROZEN={'paper-exp5-open','paper-exp5-live-open-evolution'}


@lru_cache(maxsize=192)
def compile_identity(source):
    sys.path[:0]=[p for p in (str(sim.pa.legacy.MODS),str(sim.pa.legacy.TOOLCHAIN)) if p not in sys.path]
    from ntcc_ext import Compiler
    binary,meta=Compiler().compile(source,Path('kernel.ntcu'))
    return {'bytecode_sha':hashlib.sha256(binary).hexdigest(),'registers':meta['registers'],'abi':meta['parameters'],
            'parameter_size':meta['parameter_size'],'isa':meta['isa']}


@lru_cache(maxsize=32)
def inputs(w,seed,level):
    params,reference,labels=sim.fixture(w,seed,level)
    fields={k:hashlib.sha256(v).hexdigest() if isinstance(v,bytes) else v for k,v in params.items()}
    refs={k:hashlib.sha256(struct.pack('<'+str(len(v))+'d',*v)).hexdigest() for k,v in reference.items()}
    return digest([fields,refs,labels])


@lru_cache(maxsize=1)
def runtime():
    return {'simulator':sim.pa.legacy.sha(sim.binary()),'oracle_launcher':sim.pa.legacy.sha(Path(sim.__file__)),
            'ntcc':sim.pa.legacy.sha(sim.pa.legacy.MODS/'ntcc_ext.py')}


def identity(w,seed,level,state):
    code=compile_identity(state['source']);layout=seed if w=='c2_cnn' else 0
    return digest(['suite-execution-v2',runtime(),w,layout,level,sim.SHAPES[w][level],inputs(w,layout,level),
                   code,state['knobs'],state['block'],16,64]),code


def run_once(key,run,*,origin,store=CACHE):
    lock=store/'claims'/key;lock.parent.mkdir(parents=True,exist_ok=True)
    result=store/'records'/(key+'.json')
    with lock.open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        if result.exists():return json.loads(result.read_text()),True
        dispatch=lock.with_suffix('.dispatched')
        if dispatch.exists():raise RuntimeError('unresolved native execution claim; no retry')
        dispatch.touch()
        record={'origin':origin,'observation':run(),'execution_key':key}
        save(result,record)
        return record,False


def wrap(w,seed,level,state,origin,run):
    start=time.monotonic()
    try:key,code=identity(w,seed,level,state)
    except Exception as exc:
        return {'correct':False,'compiled':False,'static_pass':True,'error':sim.clean(str(exc)),
                'cache_hit':False,'cache_revision':2,'eval_s':time.monotonic()-start}
    def checked_run():
        obs=run()
        if obs.get('executable_sha') and obs['executable_sha']!=code['bytecode_sha']:
            raise ValueError('precompiled and actually loaded kernel differ')
        return obs
    item,reused=run_once(key,checked_run,origin=origin)
    result={**item['observation'],'execution_key':key,'cache_hit':reused,'cache_revision':2}
    if reused:
        study=item['origin']['study'];artifact=item['origin']['artifact']
        historical=RUNS/'paper-exp5-transport-v1'/artifact
        if study=='paper-exp5-live-open-evolution' and historical.is_file() and not (RUNS/study/artifact).is_file():study='paper-exp5-transport-v1'
        result.update(source_study=study,source_artifact=artifact)
    return result


def index_archive(directory,store=CACHE):
    """Compile snapshots, verify archived bytecode, and reuse checked observations without executing a kernel."""
    protocol=json.loads((directory/'protocol.json').read_text());saved=protocol['trusted_source_sha']
    now=runtime()
    if (saved['adapter'],saved['sim_binary'],saved['compiler'])!=(now['oracle_launcher'],now['simulator'],now['ntcc']):
        raise ValueError('frozen native toolchain or evaluator changed')
    if (saved['c2_logits'],saved['c2_images'])!=(sim.pa.legacy.sha(sim.pa.legacy.MODEL/'c2_reference_logits.f32'),
                                                  sim.pa.legacy.sha(sim.pa.legacy.DATA/'test_images.u8')):
        raise ValueError('archived model or inputs differ')
    statistics={'raw_rows':0,'indexed':0,'already_indexed':0,'no_matching_bytecode':0}
    for path in sorted((directory/'measurements').glob('*.json')):
        obs=json.loads(path.read_text());statistics['raw_rows']+=1
        if not obs.get('executable_sha'):
            statistics['no_matching_bytecode']+=1;continue
        w,level,state_sha=obs['workload'],obs['level'],obs['state_sha']
        state=json.loads((directory/'patches'/(state_sha+'.json')).read_text())
        layout=obs['input_layout'] if obs.get('input_layout') is not None else next(sid for sid in (0,1) if digest(['native-suite-v1',w,sid if w=='c2_cnn' else 0,level,state_sha,sim.SHAPES[w][level]])==obs['physical_key'])
        key,code=identity(w,layout,level,state)
        if digest(state)!=state_sha or code['bytecode_sha']!=obs['executable_sha'] or obs.get('counters',{}).get('registers',code['registers'])!=code['registers']:
            raise ValueError('archived state/bytecode differs')
        record,hit=run_once(key,lambda:obs,origin={'study':directory.name,'artifact':obs['artifact']},store=store)
        previous=record['observation']
        if (previous['correct'],previous.get('cycles'),previous.get('output_sha'))!=(obs['correct'],obs.get('cycles'),obs.get('output_sha')):
            raise ValueError('same post-compilation key has conflicting native evidence')
        statistics['already_indexed' if hit else 'indexed']+=1
    return statistics


def compare_archives(archives):
    """Count source-distinct executions that collapsed to one compiled key, including between cohorts."""
    groups={}; executed={}
    reports={}
    for directory in archives:
        local={};local_executed={};opaque=0
        for p in (directory/'measurements').glob('*.json'):
            o=json.loads(p.read_text());sk=o['physical_key']
            if not o.get('executable_sha'):
                opaque+=1;continue
            w,level,s=o['workload'],o['level'],o['state_sha']
            sid=o['input_layout'] if o.get('input_layout') is not None else next(i for i in (0,1) if digest(['native-suite-v1',w,i if w=='c2_cnn' else 0,level,s,sim.SHAPES[w][level]])==sk)
            patch=json.loads((directory/'patches'/(s+'.json')).read_text())
            key,code=identity(w,sid,level,patch)
            if code['bytecode_sha']!=o['executable_sha']:raise ValueError('archived bytecode mismatch')
            # The same physical origin may be linked twice, including once under its
            # source-key v1 and once under a v2 alias. Distinguish records from executions.
            local.setdefault(key,set()).add(s)
            groups.setdefault(key,set()).add(s)
            if not (directory/'imports'/(sk+'.json')).exists() and not o.get('cache_hit'):
                local_executed.setdefault(key,set()).add(sk)
                executed.setdefault(key,set()).add(sk)
        reports[directory.name]={'eligible_source_keys':sum(map(len,local.values())),'unverified_bytecode_rows':opaque,'distinct_execution_keys':len(local),
                                 'native_executions_with_bytecode':sum(map(len,local_executed.values())),
                                 'source_distinct_equivalent_reexecutions':sum(len(v)-1 for v in local_executed.values())}
    return {'by_study':reports,'union_eligible_source_keys':sum(map(len,groups.values())),'union_distinct_execution_keys':len(groups),
            'union_native_executions_with_bytecode':sum(map(len,executed.values())),
            'union_source_distinct_equivalent_reexecutions':sum(len(v)-1 for v in executed.values()),
            'examples':[{'execution_key':k,'source_measurement_keys':sorted(q)} for k,q in executed.items() if len(q)>1][:12]}


def verify_completed(root):
    from .exp5_prompt_audit import audit
    from .exp5_eval import PILOT
    rs=list((root/'sessions').glob('*/result.json'))
    if len(rs)!=(24 if root.name=='paper-exp5-transport-v1' else 32):raise ValueError('campaign has not finished')
    frozen=json.loads((root/'protocol.json').read_text())
    if frozen.get('version')!=2 or root.name not in ('paper-exp5-live-open-evolution','paper-exp5-transport-v1'):raise ValueError('not the frozen main cohort')
    archival=RUNS/'paper-exp5-transport-v1'
    archives=[PILOT]+([archival] if archival.is_dir() and root!=archival else [])+[root]
    indices={a.name:index_archive(a) for a in archives}
    report={'prompt_replay':audit(root),'native_cache_v2_indices':indices,'compiled_equivalence':compare_archives(archives),
            'all_input_oracle_fixture_digests':{w:{str(layout):{level:inputs(w,layout,level) for level in sim.SHAPES[w]} for layout in (range(2) if w=='c2_cnn' else range(1))} for w in sim.WORKLOADS},
            'verification_native_simulations':0,'verification_provider_requests':0}
    save(root/'final-integrity.json',report)
    return report
