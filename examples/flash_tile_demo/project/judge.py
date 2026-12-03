"""Trusted driver. Each fresh process receives binary data and returns only FP32 outputs."""
from array import array
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
from time import perf_counter_ns

# Odd sizes exercise partial pages and tiles. The final seed and shape are
# used only after candidate selection. Search and held-out inputs are disjoint.
SLICES = {"L0":(1,3,9,7,1,5431), "L1":(3,23,127,32,32,6381),
          "L2":(3,37,161,40,24,7057), "L3":(4,41,193,48,16,9103)}


def evaluate(level, tile):
    h, rows, cols, d, repeat, seed=SLICES[level]
    rng=random.Random(seed); pages=(cols+3)//4
    def floats(size, amplitude):
        return array('f',(rng.uniform(-amplitude,amplitude) for _ in range(size)))
    q=floats(h*rows*d,3.0); k=floats(h*pages*4*d,3.0); v=floats(len(k),1.5)
    index=array('i')
    for _ in range(h):
        page=list(range(pages)); rng.shuffle(page); index.extend(page)
    reference=[]
    for head in range(h):
        addr=[((head*pages+index[head*pages+j//4])*4+j%4)*d for j in range(cols)]
        for row in range(rows):
            qr=q[(head*rows+row)*d:(head*rows+row+1)*d]
            scores=[sum(qr[i]*k[off+i] for i in range(d))/math.sqrt(d) for off in addr]
            peak=max(scores); weights=[math.exp(s-peak) for s in scores]; denom=sum(weights)
            reference.extend(sum(w*v[off+i] for w,off in zip(weights,addr))/denom for i in range(d))
    packed=struct.pack('=4i',h,rows,cols,d)+b''.join(a.tobytes() for a in (index,q,k,v))
    start=perf_counter_ns()
    proc=subprocess.run([str(Path.cwd()/'attention'),str(repeat),str(tile)],input=packed,
                        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=45)
    elapsed=(perf_counter_ns()-start)/1e6
    measured=array('f')
    if proc.returncode==0 and len(proc.stdout)==len(reference)*4:measured.frombytes(proc.stdout)
    errors=[abs(x-y) for x,y in zip(measured,reference)]
    correct=(len(measured)==len(reference) and all(math.isfinite(x) and abs(x-y)<=2e-4+2e-4*abs(y)
                for x,y in zip(measured,reference)))
    return {"correct":correct,"metric":elapsed,"unit":"ms","counters":{"heads":h,"queries":rows,"keys":cols,
            "head_dim":d,"repeats":repeat,"verified_values":len(reference),"max_abs_error":max(errors,default=None)},
            "input_sha256":sha256(packed).hexdigest(),"scope":"fresh process, input and output pipes, fixed repeated forward passes"}
if __name__=='__main__':
    print(json.dumps(evaluate(sys.argv[1],int(sys.argv[2])),allow_nan=False,sort_keys=True))
