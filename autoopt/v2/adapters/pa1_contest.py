"""Evaluate the c2 CNN using deterministic CycleSim on disjoint MNIST slices and sandboxed kernel sources."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import fcntl
import shutil
from functools import lru_cache

from ...pa1 import adapter as legacy
from ..schemas import ROOT, RUNS, Observation, digest

TASK = 'pa1-contest'
RANGES = {'L0': (0, 8), 'L1': (120, 320), 'L2': (320, 920), 'L3': (2000, 4000)}
SLICE = {'L0':'smoke_0_8','L1':'search_120_320','L2':'val_320_920','L3':'holdout_2000_4000'}
SOURCES = {'c2f.ntcu':legacy.EVIDENCE/'c2f.ntcu', 'c2f.ntas':legacy.EVIDENCE/'compiled/c2f.ntas'}
STANDARD = {'smem_kib':48, 'l1_assoc':4, 'scheduler':'rr', 'nsms':16, 'sram_kib':64}
CONDITIONS = {'working_set_desc':'c2 persistent 416-thread CTA, 55 baseline registers/thread, 22032 bytes shared per CTA; cold L1 and one launch per <=2000 images','resource_neutral':True}
RESOURCE = '16NSM/64KiB-SRAM-per-NSM'
# Only change the preference order among already eligible warps. Every eligibility
# check, collector handoff and pipeline stage remains on the original execution path.
ISSUE_OLD = 'int w=(cyc.issue_cursor+i)%cfg.max_warps_per_core;'
ISSUE_NEW = 'int w=(cyc.issue_cursor+(reverse ? cfg.max_warps_per_core-i : i))%cfg.max_warps_per_core;'
CURSOR_OLD = 'cyc.issue_cursor=(w+1)%cfg.max_warps_per_core;'
CURSOR_NEW = 'cyc.issue_cursor=(w+(reverse ? cfg.max_warps_per_core-1 : 1))%cfg.max_warps_per_core;'


def knobs(payload):
    params = payload.get('knobs', {})
    if not isinstance(params,dict) or set(params)-set(STANDARD):
        raise ValueError('unknown CycleSim microarchitecture knob')
    options = {**STANDARD,**params}
    for k, values in {'smem_kib':{32,44,48,56},'l1_assoc':{2,4,8},'nsms':{16,32},'sram_kib':{64,96}}.items():
        if type(options[k]) is not int or options[k] not in values:
            raise ValueError('unsupported resource or cache geometry: '+k)
    if options['scheduler'] not in ('rr','reverse_rr'):
        raise ValueError('unsupported issue policy')
    return options


def resource_budget(options):
    return f"{options['nsms']}NSM/{options['sram_kib']}KiB-SRAM-per-NSM"


def replace_once(text, old, new):
    if text.count(old)!=1:
        raise ValueError('reference runtime source no longer matches the instrumentation anchor')
    return text.replace(old,new)


@lru_cache(maxsize=1)
def provenance():
    return {'baseline':legacy.provenance(),'v2_adapter_sha':legacy.sha(Path(__file__)),
            'rung_slices':RANGES,'runtime_env_defaults':STANDARD}


def build(options):
    # Both arbitration policies in one binary. Separate host processes select at launch.
    transport = legacy.TRANSPORT.read_text()
    if resource_budget(options)!=RESOURCE:
        total=options['sram_kib']*1024
        transport=replace_once(transport,'int l1=65536-sm;',f'int l1={total}-sm;')
        transport=replace_once(transport,'s.cfg=cycle->cfg;',
                               f'cycle->cfg.n_clusters={options["nsms"]//4};\n        s.cfg=cycle->cfg;')
    anchor = 's.cfg=cycle->cfg;'
    transport=replace_once(transport,anchor,'cycle->cfg.l1d_assoc=std::stoi(std::getenv("AUTOOPT_L1_ASSOC"));\n        '+anchor)
    anchor = 'std::string reason=error==ERR_DEADLOCK?"budget":"completed";'
    transport=replace_once(transport,anchor,anchor+'\n                        if(!error) cycle->output_stats_json("stats.json");')
    source=(legacy.SIM/'timing/cycle_sim.cpp').read_text()
    anchor='void CycleSim::issue_tick(NSMState& sm,NSMCycState& cyc){'
    source=replace_once(source,anchor,anchor+'\n    static const bool reverse=std::getenv("AUTOOPT_REVERSE_RR") != nullptr;')
    source=replace_once(replace_once(source,ISSUE_OLD,ISSUE_NEW),CURSOR_OLD,CURSOR_NEW)
    from ..guards import verify_rr
    built='#include <cstdlib>\n'+source
    verify_rr((legacy.SIM/'timing/cycle_sim.cpp').read_text(),built)
    compiler=legacy.compiler_identity()
    cache=Path('/tmp/course-autoopt-cache')/('pa1-'+digest([source,transport,provenance()['baseline']['files_sha256'],compiler])[:24])
    cache.mkdir(parents=True,exist_ok=True)
    binary=cache/'ntsim'
    with (cache/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not binary.exists():
            (cache/'transport.cpp').write_text(transport)
            (cache/'cycle_sim.cpp').write_text(built)
            subprocess.run([compiler['path'],*legacy.FLAGS,'-I',str(legacy.SIM),'-I',str(legacy.SIM/'timing'),
                            str(cache/'transport.cpp'),str(cache/'cycle_sim.cpp'),str(legacy.SIM/'func/func_sim.cpp'),
                            '-o',str(cache/'ntsim.part')],check=True)
            (cache/'ntsim.part').replace(binary)
    return binary


def emit(lines):
    return '\n'.join('        "'+line+';"' for line in lines)


def edit(old,new,n=1):
    return {'path':'c2f.ntcu','old':old,'new':new,'count':n}


def make(ident,layer,tag,payload,counter,rule,f=0.06,s=2):
    return {'id':ident,'layer':layer,'mechanism_tag':tag,'payload':payload,
            'hypothesis':{'bottleneck':tag,'f':f,'local_speedup':s,'expected_counter':counter,
                          'falsification_rule':rule}}


def baseline():
    return make('baseline','probe','control',{},'cycles','same source and resource budget')


def proposals(profile):
    """Synthesize replacements against the current frozen program and measured instruction mix."""
    src=SOURCES['c2f.ntcu'].read_text()
    opts=[]
    if profile.get('issued_idiv',0)>0:
        # A nearby overwrite of %1 makes substitution of its constant local to this FC pair.
        a=emit(['MOV32I %1, 16, 0','IDIV %12, %2, %1, 0, 0'])+'\n        "MOV32I'
        b=a.replace('%1, 16,','%1, 4,').replace('IDIV','SHR')
        opts.append(make('fc_shift','program_kernel','fc_division',
                         {'region_replace':[edit(a,b,2)]},'issued_idiv','IDIV count must fall and cycles/image improve'))
        old=emit(['MOV32I %1, 16, 0','IDIV %12, %2, %1, 0, 0','IREM %10, %2, %1, 0, 0',
                  'MOV32I %1, 4, 0','IREM %11, %10, %1, 0, 0','IDIV %10, %10, %1, 0, 0'])
        # Third conv uses 16 positions/channel and four columns. Coordinates are unsigned
        # and bounded. Reconstruct each remainder using q*d and subtraction.
        new=emit(['MOV32I %1, 4, 0','SHR %12, %2, %1, 0, 0','SHL %10, %12, %1, 0, 0','ISUB %10, %2, %10, 0, 0',
                  'MOV32I %1, 2, 0','SHR %11, %10, %1, 0, 0','SHL %3, %11, %1, 0, 0',
                  'ISUB %3, %10, %3, 0, 0','MOV %10, %11, RZ, 0, 0','MOV %11, %3, RZ, 0, 0'])
        opts.append(make('conv_coords','program_kernel','conv_division',{'region_replace':[edit(old,new)]},
                         'issued_irem','IREM count must fall and cycles/image improve'))
    if profile.get('sb_wait',0)>0:
        # Reverse independent weights/activation loads in the first convolution tile.
        # Both shared loads use existing addresses and have distinct destinations.
        old=emit(['LD %19, [%4+0], 57, 0','LD %21, [%3+12752], 57, 0'])
        new=emit(['LD %21, [%3+12752], 57, 0','LD %19, [%4+0], 57, 0'])
        opts.append(make('reorder_load','program_kernel','independent_load_schedule',
                         {'region_replace':[edit(old,new,src.count(old))]},
                         'sb_wait','scoreboard waits and cycles/image should fall'))
        # The label stays at the same control-flow target. The inserted arithmetic has
        # no consumer because the next MOV overwrites %1; this is a negative control.
        a=emit(['NOPF: MOV32I %1, 0, 0','MOV32I %1, 287, 0'])
        b=emit(['NOPF: MOV32I %1, 0, 0','IADD %1, %1, RZ, 0, 0','MOV32I %1, 287, 0'])
        opts.append(make('redundant_move','program_kernel','redundant_integer_negative_control',
                         {'region_replace':[edit(a,b)]},'instructions','extra dynamic instructions should give no speedup'))
    if profile.get('l1_miss_sectors',0)>0:
        opts.extend([make('split44','sim_microarch','l1_capacity',{'knobs':{'smem_kib':44}},
                          'l1_miss_sectors','if L1 miss sectors are unchanged, stop capacity sweeps on this working set'),
                     make('assoc8','sim_microarch','l1_associativity',{'knobs':{'l1_assoc':8}},
                          'l1_miss_sectors','doubling associativity at fixed capacity must reduce conflict misses'),
                     make('reverse_rr','sim_microarch','warp_issue_order',{'knobs':{'scheduler':'reverse_rr'}},
                          'sb_wait','changing arbitration should reduce stalls and cycles/image')])
    for candidate in opts:
        for r in candidate['payload'].get('region_replace',[]):
            if r['count']<1 or src.count(r['old'])!=r['count']:
                raise ValueError(f'proposal anchor drift in {candidate["id"]}')
    return opts


def joint(a,b):
    return make('joint_'+a['id']+'_'+b['id'],'joint_2x2','program_and_architecture',
                {**a['payload'],**b['payload']},'cycles','joint must improve on the unmodified parent')


def load_range(path,offset,length):
    with path.open('rb') as f:
        f.seek(offset)
        data=f.read(length)
        if len(data)!=length:
            raise ValueError(f'short data slice: {path.name}')
        return data


def worker(spec):
    # Process isolation also isolates the transport's environment and per-launch stats.
    sys.path[:0]=[str(legacy.MODS),str(legacy.TOOLCHAIN)]
    from ntcc_ext import compile_file
    from ntsession_ext import ExtSession
    class Session(ExtSession):
        def _receive(self):
            reply=super()._receive()
            if 'n_nsm' in reply:
                self.hardware=reply
            return reply
    work=Path.cwd()
    root=Path(spec['sandbox'])
    module=compile_file(root/'c2f.ntcu',work/'c2f')
    meta=json.loads(module.read_text())
    compiled=work/'c2f.ntas'
    if (root/'c2f.ntas').read_bytes()!=SOURCES['c2f.ntas'].read_bytes():
        if (root/'c2f.ntcu').read_bytes()!=SOURCES['c2f.ntcu'].read_bytes():
            raise ValueError('ambiguous simultaneous source and binary edits')
        shutil.copyfile(root/'c2f.ntas',compiled)
    options=knobs(spec['payload'])
    os.environ['NTSIM_C_SMEM']=str(options['smem_kib']*1024)
    os.environ['AUTOOPT_L1_ASSOC']=str(options['l1_assoc'])
    os.environ.pop('AUTOOPT_REVERSE_RR',None)
    if options['scheduler']=='reverse_rr':
        os.environ['AUTOOPT_REVERSE_RR']='1'
    first,end=spec['bounds']
    n=end-first
    weights=legacy.packed_weights()
    table=struct.pack('<256f',*(i/255 for i in range(256)))
    correct,predictions,outputs=0,[],bytearray()
    resident=min(16,64//13,65536//(416*meta['registers']),options['smem_kib']*1024//legacy.SMEM_PER_CTA)
    if resident<1:
        raise ValueError('kernel exceeds hardware resources')
    stats_per_batch=[]
    for offset in range(first,end,legacy.BATCH):
        count=min(legacy.BATCH,end-offset)
        per_cta=(count+29)//30
        grid=(count+per_cta-1)//per_cta
        with Session(spec['binary'],'cycle',module) as s:
            hw=s.hardware
            actual=(hw['n_nsm'],hw['smem_size'],hw['l1d_size'])
            expected=(options['nsms'],options['smem_kib']*1024,(options['sram_kib']-options['smem_kib'])*1024)
            if actual!=expected:
                raise ValueError(f'simulated hardware differs from trial budget: {actual} vs {expected}')
            w=s.upload(weights); l=s.malloc(count*40); p=s.malloc(count*4); t=s.upload(table)
            x=s.upload(load_range(legacy.DATA/'test_images.u8',offset*784,count*784))
            s.launch(0,grid,legacy.THREADS,dict(input=x,weight=w,logits=l,pred=p,batch=per_cta,total=count,table=t),smem=legacy.SMEM_PER_CTA)
            ev=s.run()
            outputs+=s.download(l,count*40)
            predictions.extend(struct.unpack(f'<{count}i',s.download(p,count*4)))
        stats=json.loads((work/'stats.json').read_text())
        (work/'stats.json').replace(work/f'stats_{offset}.json')
        if stats['cycles']!=ev['cycles'] or ev['cycles']<=0 or stats['unsupported_timing_ops']!=0:
            raise ValueError('cycle statistics mismatch or unsupported timing operation')
        stats_per_batch.append(stats)
    reference=load_range(legacy.MODEL/'c2_reference_predictions.u8',first,n)
    labels=load_range(legacy.DATA/'test_labels.u8',first,n)
    ref=struct.unpack(f'<{n*10}f',load_range(legacy.MODEL/'c2_reference_logits.f32',first*40,n*40))
    vals=struct.unpack(f'<{n*10}f',outputs)
    correct=sum(p==label for p,label in zip(predictions,labels))
    checks={'exact_reference_predictions':predictions==list(reference),
            'own_argmax':all(p==max(range(10),key=lambda col:vals[10*i+col]) for i,p in enumerate(predictions)),
            'reference_logits':all(abs(x-y)<=1e-4+1e-4*abs(y) for x,y in zip(vals,ref))}
    if spec['fidelity']=='L3':
        checks['accuracy_96pct']=correct/n>=0.96
    (work/'logits.f32').write_bytes(outputs)
    if all(0<=p<=255 for p in predictions):
        (work/'predictions.u8').write_bytes(bytes(predictions))
    keys=['cycles','instructions','l1_hits','l1_miss_sectors','dram_reads','dram_writes','smem_accesses','memory_sectors','serial_dependency_stalls']
    counters={k:sum(row[k] for row in stats_per_batch) for k in keys}
    counters['inst_issued']={op:sum(r['inst_issued'].get(op,0) for r in stats_per_batch)
                             for op in sorted(set().union(*(r['inst_issued'].keys() for r in stats_per_batch)))}
    for op in ('IDIV','IREM','SHR','IMAD','LD','ST'):
        counters['issued_'+op.lower()]=counters['inst_issued'].get(op,0)
    counters.update(sb_wait=sum(r['stall_breakdown']['sb_wait'] for r in stats_per_batch),
                    resident_cta_limit=resident)
    return Observation(all(checks.values()),counters['cycles']/n,'cycles/image',spec['slice'],counters,
                       {'checks':checks,'accuracy':correct/n,'count':n,'correct_labels':correct,'bounds':[first,end],
                        'max_abs_logit_error':max(abs(x-y) for x,y in zip(vals,ref)), 'knobs':options,
                        'binary_sha':legacy.sha(compiled),'registers':meta['registers'],'resource_neutral':resource_budget(options)==RESOURCE,
                        'resource_budget':resource_budget(options),'measured_hardware':dict(nsm=hw['n_nsm'],smem_bytes=hw['smem_size'],l1_bytes=hw['l1d_size']),
                        'artifacts':str(work.relative_to(ROOT))}).data()


def evaluate(study,candidate,fidelity,full_10k=False):
    from ..sandbox import materialize
    if full_10k and fidelity!='L3':
        raise ValueError('--full-10k is limited to L3')
    options=knobs(candidate['payload'])
    if fidelity=='L3':
        seal_path=RUNS/study/'holdout-seal.json'
        if not seal_path.exists():
            raise ValueError('holdout must be sealed after validation, before measuring')
        locked=json.loads(seal_path.read_text())
        valid={(locked['baseline'],locked['baseline_patch_sha']),
               (locked['selected'],locked['selected_patch_sha'])}
        valid.update((x['id'],x['patch_sha']) for x in locked.get('selected_by_policy',{}).values())
        sl='full_10k' if full_10k else SLICE['L3']
        if (candidate['id'],digest(candidate['payload'])) not in valid or locked['slice']!=sl:
            raise ValueError('holdout seal excludes this patch or slice')
    card=json.loads((ROOT/'tasks'/'pa1-contest.json').read_text())
    root=materialize(study,candidate,SOURCES,card)
    bounds=(0,10000) if full_10k else RANGES[fidelity]
    work=root/(fidelity+('_full' if full_10k else ''))
    work.mkdir(parents=True,exist_ok=True)
    spec={'sandbox':str(root.resolve()),'bounds':bounds,'fidelity':fidelity,'slice':'full_10k' if full_10k else SLICE[fidelity],
          'binary':str(build(options)),'payload':candidate['payload']}
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(ROOT.parent)}
    proc=subprocess.run([sys.executable,'-B','-m','autoopt.v2.adapters.pa1_contest',json.dumps(spec)],
                        cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=15 if fidelity=='L0' else 900)
    (work/'stderr.log').write_text(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2400:])
    result=json.loads(proc.stdout)
    (work/'observation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__=='__main__':
    print(json.dumps(worker(json.loads(sys.argv[1])),ensure_ascii=False))
