"""Four kernels evaluated by NutShellGPU's native functional and cycle backends."""
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

from . import pa1_contest as pa
from .. import exp4
from ..schemas import digest

WORKLOADS=('c2_cnn','gemm_tiled','layernorm_affine','stencil_conv2d')
DOMAIN={'smem_kib':[32,48,56],'l1_assoc':[2,4,8],'line_bytes':[64,128,256],
        'sector_bytes':[16,32,64],'scheduler':['rr','reverse_rr']}
DEFAULT={'smem_kib':48,'l1_assoc':4,'line_bytes':128,'sector_bytes':32,'scheduler':'rr'}
SHAPES={'c2_cnn':{'L0':(4000,4008),'L1':(4050,4082),'L2':(4200,4296),'L3':(5000,5160)},
        'gemm_tiled':dict(L0=(4,5,6),L1=(12,17,13),L2=(29,35,25),L3=(47,53,33)),
        'layernorm_affine':dict(L0=(3,7),L1=(12,19),L2=(33,37),L3=(57,51)),
        'stencil_conv2d':dict(L0=(5,7),L1=(15,19),L2=(35,39),L3=(57,61))}
GEMM="""__global__ void gemm(float* a, float* b, float* y, int m, int n, int k) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int t = 0; t < k; ++t) {
            sum += a[row*k+t] * b[t*n+col];
        }
        y[row*n+col] = sum;
    }
}
"""
LN="""__global__ void layernorm(float* x, float* gamma, float* beta, float* y, int m, int n, float inv_n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) { sum += x[row*n+i]; }
        float mean = sum * inv_n;
        float square_sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            float v = x[row*n+j] - mean;
            square_sum += v*v;
        }
        y[row*n+col] = (x[row*n+col]-mean)*rsqrtf(square_sum*inv_n+0.00001f)*gamma[col]+beta[col];
    }
}
"""
STENCIL="""__global__ void stencil(float* x, float* w, float* y, int m, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int dy = 0; dy < 3; ++dy) {
            int iy = row + dy - 1;
            for (int dx = 0; dx < 3; ++dx) {
                int ix = col + dx - 1;
                if (iy >= 0 && iy < m && ix >= 0 && ix < n) {
                    sum += x[iy*n+ix]*w[dy*3+dx];
                }
            }
        }
        y[row*n+col]=sum;
    }
}
"""
SPECS={'gemm_tiled':'row-major FP32 C[m,n]=A[m,k]B[k,n]; grid covers output over x and y',
       'layernorm_affine':'row-wise FP32 population variance, epsilon 1e-5, per-column gamma and beta; grid x columns/y rows',
       'stencil_conv2d':'FP32 3x3 cross-correlation, same size, zero padded; grid x columns/y rows',
       'c2_cnn':'fixed c2 handwritten CNN with FP32 logits and INT32 argmax, one persistent CTA of 416 threads per tile; host/main/weights frozen'}


def seed(workload,session):
    code={'gemm_tiled':GEMM,'layernorm_affine':LN,'stencil_conv2d':STENCIL}.get(workload)
    if code is None:
        path=(exp4.SOURCES if session==0 else pa.SOURCES)['c2f.ntcu']
        code=re.sub(r'^//[^\n]*\n','',path.read_text(),flags=re.M)
    return {'source':code,'knobs':{**DEFAULT,'smem_kib':32 if workload=='c2_cnn' and session==0 else 48},
            'block':[416,1] if workload=='c2_cnn' else [8,4]}


def validate_config(state,w):
    if set(state)!= {'source','knobs','block'}:raise ValueError('unsupported state')
    a=state['knobs']
    if set(a)!=set(DOMAIN) or any(not any(type(a[k]) is type(v) and a[k]==v for v in DOMAIN[k]) for k in a):
        raise ValueError('invalid equal-capacity cache or scheduling setting')
    if a['sector_bytes']>a['line_bytes']:raise ValueError('sectors must fit a cache line')
    block=state['block']
    if not isinstance(block,list) or len(block)!=2 or any(type(v) is not int or not 1<=v<=256 for v in block) or math.prod(block)>256:
        if not (w=='c2_cnn' and block==[416,1]):raise ValueError('invalid two-dimensional thread block')
    if w=='c2_cnn' and block!=[416,1]:raise ValueError('c2 uses a fixed persistent block')
    if not isinstance(state['source'],str) or len(state['source'])>120000:raise ValueError('invalid NTCC source')
    if '#' in state['source'] or re.search(r'\b(?:system|include|fopen|extern|import)\b',state['source']):
        raise ValueError('only the standalone NTCC kernel is mutable')
    if re.search(r'(?:/Users/|/home/|s[k][-][A-Za-z0-9]{12,}|Bearer\s+[a-zA-Z0-9])',state['source']):
        raise ValueError('non-kernel identifying text')
    return state


def patch(parent,proposal,w,policy):
    allowed={'edits','knobs','block','source','hypothesis','mechanism','expected_counter','direction'}
    if not isinstance(proposal,dict) or set(proposal)-allowed:raise ValueError('unexpected response fields')
    source=proposal.get('source',parent['source'])
    if 'source' in proposal and proposal.get('edits'):raise ValueError('choose source or anchor edits')
    edits=proposal.get('edits',[])
    if not isinstance(edits,list) or len(edits)>12:raise ValueError('invalid edit list')
    for edit in edits:
        if set(edit)-{'old','new','count'} or not edit.get('old') or not isinstance(edit.get('new'),str):
            raise ValueError('invalid exact replacement')
        if type(edit.get('count',1)) is not int or not 1<=edit.get('count',1)<=128 or source.count(edit['old'])!=edit.get('count',1):
            raise ValueError('replace anchor count mismatch')
        source=source.replace(edit['old'],edit['new'])
    if source.split('{',1)[0].split()!=parent['source'].split('{',1)[0].split():
        raise ValueError('entry point ABI changed')
    opts=proposal.get('knobs',{})
    if not isinstance(opts,dict):raise ValueError('knobs must be an object')
    if policy=='single_layer' and any(parent['knobs'].get(k)!=v for k,v in opts.items()):
        raise ValueError('single-layer arm has frozen hardware')
    result=validate_config({'source':source,'knobs':{**parent['knobs'],**opts},'block':proposal.get('block',parent['block'])},w)
    if result==parent:raise ValueError('no material edit')
    return result


@lru_cache
def binary():
    previous=pa.build(pa.STANDARD)
    transport=(previous.parent/'transport.cpp').read_text()
    transport=pa.replace_once(transport,'s.cfg=cycle->cfg;',
      'cycle->cfg.l1d_line=std::stoi(std::getenv("SUITE_LINE"));\n'
      'cycle->cfg.l1d_sector=std::stoi(std::getenv("SUITE_SECTOR"));\n'
      'cycle->cfg.l2_sector=cycle->cfg.l1d_sector;\n        s.cfg=cycle->cfg;')
    identity=digest([transport,pa.legacy.sha(previous),pa.legacy.compiler_identity()])
    out=previous.parent.parent/('sim-suite-'+identity[:20]);out.mkdir(exist_ok=True)
    with (out/'lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not (out/'ntsim').exists():
            (out/'transport.cpp').write_text(transport)
            sim=pa.legacy.SIM
            subprocess.run([pa.legacy.compiler_identity()['path'],*pa.legacy.FLAGS,'-I',str(sim),'-I',str(sim/'timing'),
                str(out/'transport.cpp'),str(previous.parent/'cycle_sim.cpp'),str(sim/'func/func_sim.cpp'),'-o',str(out/'ntsim.part')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            (out/'ntsim.part').replace(out/'ntsim')
    return out/'ntsim'


def pack(values):
    return struct.pack('<'+str(len(values))+'f',*values)


def floats(data):
    return [v for v, in struct.iter_unpack('<f',data)]


def fixture(w,session,level):
    dims=SHAPES[w][level]
    if w=='c2_cnn':
        a,b=dims;n=b-a
        data=pa.legacy.DATA;model=pa.legacy.MODEL
        params={'input':pa.load_range(data/'test_images.u8',a*784,n*784),'weight':pa.legacy.INPUTS[0].read_bytes() if session==0 else pa.legacy.packed_weights(),
                'table':pack([i/255 for i in range(256)]),'batch':math.ceil(n/30),'total':n}
        return params,{'logits':floats(pa.load_range(model/'c2_reference_logits.f32',a*40,n*40)),'pred':list(pa.load_range(model/'c2_reference_predictions.u8',a,n))},list(pa.load_range(data/'test_labels.u8',a,n))
    rng=random.Random(int(digest([w,level,'fixed-v1'])[:16],16))
    def arr(n):return [rng.randint(-64,64)/32 for _ in range(n)]
    m,n=dims[:2]
    if w=='gemm_tiled':
        k=dims[2];a,b=arr(m*k),arr(k*n)
        y=[math.fsum(a[i*k+t]*b[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]
        args={'a':pack(a),'b':pack(b),'m':m,'n':n,'k':k}
    elif w=='layernorm_affine':
        x,g,b=arr(m*n),arr(n),arr(n);y=[]
        for i in range(m):
            row=x[i*n:(i+1)*n];mean=math.fsum(row)/n
            scale=1/math.sqrt(math.fsum((v-mean)**2 for v in row)/n+1e-5)
            y.extend((v-mean)*scale*ga+be for v,ga,be in zip(row,g,b))
        args={'x':pack(x),'gamma':pack(g),'beta':pack(b),'m':m,'n':n,'inv_n':1/n}
    else:
        x,k=arr(m*n),arr(9)
        y=[math.fsum(x[(i+dy-1)*n+j+dx-1]*k[dy*3+dx] for dy in range(3) for dx in range(3)
              if 0<=i+dy-1<m and 0<=j+dx-1<n) for i in range(m) for j in range(n)]
        args={'x':pack(x),'w':pack(k),'m':m,'n':n}
    return args,{'y':y},None


def worker(req):
    from ntcc_ext import compile_file
    from ntsession_ext import ExtSession
    state=req['state'];w=req['workload'];sid=req['seed'];level=req['level']
    opts=state['knobs'];os.environ.update(NTSIM_C_SMEM=str(opts['smem_kib']*1024),AUTOOPT_L1_ASSOC=str(opts['l1_assoc']),
                                          SUITE_LINE=str(opts['line_bytes']),SUITE_SECTOR=str(opts['sector_bytes']))
    if opts['scheduler']=='reverse_rr':os.environ['AUTOOPT_REVERSE_RR']='1'
    else:os.environ.pop('AUTOOPT_REVERSE_RR',None)
    tmp=Path.cwd();source=tmp/'kernel.ntcu';source.write_text(state['source'])
    out={'correct':False,'compiled':False,'static_pass':True,'error':None}
    try:
        m=compile_file(source,tmp/'kernel');out['compiled']=True
    except Exception as exc:
        out['error']=clean(str(exc));return out
    out['executable_sha']=pa.legacy.sha(tmp/'kernel.ntas')
    params,expected,labels=fixture(w,sid,level)
    binary_name=binary()
    previous=None
    class Session(ExtSession):
        def _receive(self):
            v=super()._receive()
            if 'n_nsm' in v:self.hardware=v
            return v
    try:
        for mode in ('func','cycle'):
            with Session(binary_name,mode,m) as simulator:
                hw=simulator.hardware
                if (hw['n_nsm'],hw['smem_size'],hw['l1d_size'])!=(16,opts['smem_kib']*1024,(64-opts['smem_kib'])*1024):raise ValueError('observed resource mismatch')
                args={k:simulator.upload(v) if isinstance(v,bytes) else v for k,v in params.items()}
                guard=b'\x5c'*16
                for k,ys in expected.items():
                    addr=simulator.upload(guard+b'\xff'*(len(ys)*4)+guard);args[k]=addr+16
                if w=='c2_cnn':
                    grid=math.ceil(params['total']/params['batch']);sm=17040 if sid==0 else pa.legacy.SMEM_PER_CTA
                else:
                    grid=[math.ceil(params['n']/state['block'][0]),math.ceil(params['m']/state['block'][1])];sm=0
                simulator.launch(0,grid,state['block'],args,smem=sm)
                ev=simulator.run(slice_=4000000,limit=40000000)
                raw={}
                for k,ys in expected.items():
                    data=simulator.download(args[k]-16,len(ys)*4+32)
                    if data[:16]!=guard or data[-16:]!=guard:raise ValueError('output range guard')
                    raw[k]=data[16:-16]
                    vals=list(struct.unpack('<'+str(len(ys))+'i',raw[k])) if k=='pred' else floats(raw[k])
                    if k=='pred':
                        if vals!=ys:raise ValueError('INT32 prediction mismatch')
                        acc=sum(a==b for a,b in zip(vals,labels))/len(vals)
                        out['accuracy']=acc
                        if level=='L3' and acc<.96:raise ValueError('holdout accuracy below .96')
                    else:
                        if not all(math.isfinite(x) and abs(x-y)<=1e-4+1e-4*abs(y) for x,y in zip(vals,ys)):raise ValueError('FP32 oracle mismatch')
                        out['max_abs_error']=max(abs(x-y) for x,y in zip(vals,ys))
                if any(simulator.download(args[k],len(v))!=v for k,v in params.items() if isinstance(v,bytes)):raise ValueError('immutable input changed')
                if previous is not None and raw!=previous:raise ValueError('functional/cycle output disagreement')
                previous=raw
        st=json.loads((tmp/'stats.json').read_text())
        if st['cycles']!=ev['cycles'] or st['unsupported_timing_ops']:raise ValueError('invalid timing evidence')
        reg=json.loads(m.read_text())['registers']
        counters={k:st[k] for k in ('cycles','instructions','l1_hits','l1_miss_sectors','memory_sectors','dram_reads','smem_accesses')}
        counters.update(sb_wait=st['stall_breakdown']['sb_wait'],registers=reg)
        out.update(correct=True,cycles=st['cycles'],counters=counters,equivalence=True,shape=SHAPES[w][level],
                   output_sha=digest({k:hashlib.sha256(v).hexdigest() for k,v in raw.items()}))
    except Exception as exc:out['error']=clean(str(exc))
    return out


def clean(msg):
    s=re.sub(r'(?:[A-Za-z]:)?/(?:[^\s:;]+/)*[^\s:;]+','[path]',msg)
    s=re.sub(r'(?i)(?:s[k][-][\w-]{8,}|bearer\s+[^\s]+)','[redacted]',s)
    return s[:360]


if __name__=='__main__':
    sys.path[:0]=[str(pa.legacy.MODS),str(pa.legacy.TOOLCHAIN)]
    inp=json.load(sys.stdin)
    print(json.dumps(worker(inp),allow_nan=False))
