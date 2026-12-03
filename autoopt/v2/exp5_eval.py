"""Deterministic measurements and hash-addressed source snapshots for the open study."""
from pathlib import Path
from threading import BoundedSemaphore
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from .adapters import sim_suite as sim
from .schemas import digest,folder,save
from .exp5_binary_cache import FROZEN,wrap,runtime,inputs
STUDY=os.getenv('AUTOOPT_EXP5_STUDY','paper-exp5-live-open-evolution')
PILOT=folder('paper-exp5-open')
OUT=folder(STUDY)
HOSTS=BoundedSemaphore(3)


def read(path):
    return json.loads(path.read_text())


def snapshot(state):
    key=digest(state)
    path=OUT/'patches'/(key+'.json')
    if not path.is_file():save(path,state)
    return key


def native_run(w,seed,level,state):
    with HOSTS,tempfile.TemporaryDirectory() as work:
        t=time.monotonic()
        env={'PATH':os.environ['PATH'],'PYTHONPATH':str(sim.pa.ROOT.parent),'PYTHONDONTWRITEBYTECODE':'1',
             'HOME':work,'TMPDIR':tempfile.gettempdir(),'LC_ALL':'C'}
        proc=subprocess.Popen([sys.executable,'-B','-m','autoopt.v2.adapters.sim_suite'],
            cwd=work,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            start_new_session=True,text=True)
        try:
            stdout,_=proc.communicate(json.dumps({'state':state,'workload':w,'seed':seed,'level':level}),timeout=115)
            if proc.returncode!=0:raise ValueError('native worker exited '+str(proc.returncode))
            obs=json.loads(stdout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            obs={'correct':False,'compiled':None,'error':'native worker timeout'}
        except (ValueError,KeyError):
            obs={'correct':False,'compiled':None,'error':'native worker failed before observation'}
    obs["eval_s"]=time.monotonic()-t
    return obs


def measure(w,seed,level,state):
    state_sha=snapshot(state)
    # The warm kernel layout differs between c2 sessions. Other kernels share initial
    # state, deterministic input and hardware across the two independent search sessions.
    key=digest(['native-suite-v1',w,seed if w=='c2_cnn' else 0,level,state_sha,sim.SHAPES[w][level]])
    if STUDY not in FROZEN:key=digest(['native-suite-source-index-v2',runtime(),inputs(w,seed if w=='c2_cnn' else 0,level),key])
    lock=OUT/'claims'/key
    lock.parent.mkdir(parents=True,exist_ok=True)
    dest=OUT/'measurements'/(key+'.json')
    with lock.open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if dest.exists():
            obs=read(dest)
            return {**obs,'cache_hit':True}
        origin=PILOT/'measurements'/dest.name
        if STUDY in FROZEN and origin.is_file():
            previous=read(origin)
            if previous.get('physical_key')!=key or previous.get('state_sha')!=state_sha or previous.get('level')!=level:
                raise ValueError('invalid pilot measurement identity')
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.link(origin,dest)
            save(OUT/'imports'/(key+'.json'),{'origin_study':PILOT.name,'origin':previous['artifact'],'physical_key':key})
            return {**previous,'cache_hit':True,'source_study':PILOT.name}
        dispatch=lock.with_suffix('.dispatch')
        if dispatch.exists():
            raise ValueError('incomplete exact physical measurement; no repeat')
        dispatch.touch()
        if STUDY in FROZEN:
            obs=native_run(w,seed,level,state)
        else:
            obs=wrap(w,seed,level,state,{'study':STUDY,'artifact':'measurements/'+dest.name},lambda:native_run(w,seed,level,state))
        obs.update(physical_key=key,state_sha=state_sha,workload=w,resource='16 NSM, 64 KiB SRAM per NSM',
                   level=level,artifact='measurements/'+dest.name)
        if STUDY not in FROZEN:obs['input_layout']=seed if w=='c2_cnn' else 0
        obs.setdefault('cache_hit',False)
        save(dest,obs)
        return obs


if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    seeds=[(w,s) for w in sim.WORKLOADS for s in (range(2) if w=='c2_cnn' else range(1))]
    def baseline(q):
        w,s=q
        for level in ('L0','L1','L2'):
            result=measure(w,s,level,sim.seed(w,s))
            print(w,s,level,result.get('cycles'),result.get('error'),flush=True)
            if not result['correct']:break
    with ThreadPoolExecutor(5) as pool:list(pool.map(baseline,seeds))
