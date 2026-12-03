"""Run the frozen CUDA tile control on an explicitly requested, leased course device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import statistics
from . import remote_h20
from .schemas import ROOT,RUNS,save

FILES=('common.h','host.cpp','kernel.cu','judge.py')
DEST=RUNS/'paper-exp9-generic-attention'


def stage():
    local=ROOT.parent/'examples'/'flash_tile_demo'/'project'
    hashes={f:hashlib.sha256((local/f).read_bytes()).hexdigest() for f in FILES}
    revision=hashlib.sha256(b''.join((local/f).read_bytes() for f in FILES)).hexdigest()[:18]
    return local,hashes,str(remote_h20.WORK)+'/exp9-flash-tile-'+revision


def prepare():
    source,hashes,dest=stage()
    remote_h20.run('mkdir -p '+shlex.quote(dest),timeout=15)
    with ThreadPoolExecutor(4) as ex:list(ex.map(lambda f:remote_h20.push(source/f,dest+'/'+f),FILES))
    raw=remote_h20.run('cd '+shlex.quote(dest)+' && /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 host.cpp kernel.cu -o attention && sha256sum attention && /usr/local/cuda/bin/nvcc --version | tail -2',timeout=60)
    save(DEST/'cuda-build.json',{'source_hashes':hashes,'compiled':True,'binary_sha256':raw.split()[0],
         'cuda_toolkit':raw.splitlines()[-1],'target':'H20 sm_90','tile_sizes':[8,16],'shape_gate':'independent FP64 oracle',
         'phase':'compile; device timings are recorded separately'})


def measure():
    _,hashes,dest=stage()
    build=json.loads((DEST/'cuda-build.json').read_text());assert build['source_hashes']==hashes
    prefix='cd '+shlex.quote(dest)+' && '
    with remote_h20.lease(0,'exp9-sdpa-tile-control',ttl=150):
        actual=remote_h20.run(prefix+'sha256sum attention',timeout=10).split()[0]
        if actual!=build['binary_sha256']:raise ValueError('device binary differs from staged build')
        def one(level,tile):
            text=remote_h20.run(prefix+f'CUDA_VISIBLE_DEVICES=0 python3 -I judge.py {level} {tile}',timeout=65)
            return {'tile':tile,**json.loads(text)}
        smoke=[one('L0',v) for v in (8,16)]
        save(DEST/'cuda-L0.json',smoke)
        if not all(q['correct'] for q in smoke):raise ValueError('CUDA independent L0 oracle failed')
        obs=[one('L3',v) for v in (8,16,16,8)]
    same=len({r['input_sha256'] for r in obs})==1
    correct=same and all(r['correct'] for r in obs)
    rs=[obs[0]['metric']/obs[1]['metric'],obs[3]['metric']/obs[2]['metric']] if correct else []
    result={'device':'NVIDIA H20, one virtual device allocation','measured':True,'correct':correct,
            'binary_sha256':actual,'resource':'exclusive remote lease for the complete sequence',
            'order':[8,16,16,8],'L0':smoke,'L3':obs,'paired_ratios':rs,
            'paired_speedup':statistics.geometric_mean(rs) if rs else None,'both_pairs_faster':bool(rs) and min(rs)>1,
            'scope':'fixed CUDA FP32 kernel, tile width only. Fresh process includes allocations, host transfers, tiled computation, output and device synchronization for repeated calls. Separate from CPU model edits.'}
    save(DEST/'cuda-control.json',result)
    from .generic_evidence import publish
    publish();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['prepare','measure']);a=ap.parse_args()
    if a.mode=='prepare':prepare()
    else:
        out=measure();print(json.dumps({k:out[k] for k in ('correct','paired_ratios','paired_speedup')}))
