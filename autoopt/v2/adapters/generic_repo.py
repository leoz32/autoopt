"""A trusted JSON manifest supplies commands; a model supplies region text and knob values."""
import ast
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import statistics
import string
import sys
import tempfile
import time

from .. import providers
from ..boards import lease
from ..privacy import clean
from ..sandbox import relative, check_knobs
from ..schemas import RUNS, digest, folder, name, save
from .generic_isolation import run

LEVELS={"L0":"l0_oracle_cmd","L1":"l1_screen_cmd","L2":"l2_confirm_cmd","L3":"l3_holdout_cmd"}
FIELDS={"id","workspace_dir","description","editable_files","frozen_files","knobs_domain","default_knobs","build_cmd",
        *LEVELS.values(),"deterministic","timeout_s","result","resource"}
BLOCKED=re.compile(r"(?:^\s*#|\\|__\w+__|\b(?:asm|__asm__?|syscall|system|popen|fopen|freopen|read|write|open|exec\w*|fork|exit|abort|printf|fprintf|cout|cerr|cin|filesystem|fstream|ifstream|ofstream|main|getattr|setattr|delattr|vars|dir|type|super|object|kill|raise|alarm|ptrace|extern|operator|namespace|using|atexit|getenv|socket|dlsym|dlopen|import|eval|compile|globals|locals|breakpoint|ctypes|subprocess|os|sys|signal|volatile|reinterpret_cast)\b)",re.M)
FORBIDDEN_PY=(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef,ast.FunctionDef,
              ast.AsyncFunctionDef,ast.With,ast.AsyncWith,ast.Try,ast.Delete)
EMPTY={"edits":[],"knobs":{}}



@contextmanager
def locked(path, deadline):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f:
        while True:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if time.monotonic()>=deadline:raise TimeoutError("concurrent study/cache owner exceeded budget")
                time.sleep(.05)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


class Deadline:
    def __init__(self, stop): self.stop=stop
    def is_set(self):return time.monotonic()>=self.stop
    def wait(self,n):
        time.sleep(min(n,max(0,self.stop-time.monotonic())))
        return self.is_set()


def checked_body(path,body):
    if not isinstance(body,str) or not 1<=len(body)<=24000 or not body.isascii():
        raise ValueError("invalid numerical source body size or encoding")
    if BLOCKED.search(body):raise ValueError("non-numerical operation in an editable body")
    if path.endswith(".py"):
        import textwrap
        tree=ast.parse(textwrap.dedent(body))
        for item in ast.walk(tree):
            if isinstance(item,ast.Constant) and isinstance(item.value,str) and item.value not in ("float16","float32","float64","int32","int64","C","F"):
                raise ValueError("string outside allowed numerical dtype/layout names")
            if isinstance(item,FORBIDDEN_PY) or (isinstance(item,ast.Attribute) and item.attr.startswith("_")):
                raise ValueError("operation outside numerical Python scope")
    else:
        raw=re.sub(r"//[^\n]*|/\*.*?\*/","",body,flags=re.S)
        if any(c in raw for c in ['"',"'","\x00","%:","??"]) or "/*" in raw or "*/" in raw:
            raise ValueError("literals or unterminated comments outside numeric C/C++ scope")
        depth=0
        for token in re.findall(r"[{}]",raw):
            depth+=1 if token=="{" else -1
            if depth<0:raise ValueError("edit escapes the selected body")
        if depth:raise ValueError("unbalanced body")
    return body.rstrip()+"\n"


class GenericRepoAdapter:
    def __init__(self,path):
        self.path=Path(path).resolve(strict=True)
        if self.path.stat().st_size>128000:raise ValueError("manifest exceeds size limit")
        text=self.path.read_text()
        if self.path.suffix.lower() in ('.yaml','.yml'):
            try:import yaml
            except ImportError:raise ValueError("Use JSON or install PyYAML to load a YAML task manifest.") from None
            self.spec=yaml.safe_load(text)
        else:self.spec=json.loads(text)
        s=self.spec
        if not isinstance(s,dict):raise ValueError("task manifest must be an object")
        if (set(s)-{"source_pins"})!=FIELDS: raise ValueError("missing or unknown manifest fields: "+str(sorted((set(s)-{"source_pins"})^FIELDS)))
        self.id=name(s['id'])
        self.workspace=(self.path.parent/s['workspace_dir']).resolve(strict=True)
        if not self.workspace.is_dir():raise ValueError("workspace_dir must be a directory")
        if type(s['deterministic']) is not bool or s['resource'] not in ('cpu','cuda'):
            raise ValueError("deterministic/resource invalid")
        if type(s['timeout_s']) not in (int,float) or not 0<s['timeout_s']<=300:raise ValueError("command timeout must be within 300 seconds")
        self.domain=s['knobs_domain'];default=s['default_knobs']
        if set(self.domain)!=set(default) or len(default)>24:raise ValueError("incomplete knobs")
        for k,vals in self.domain.items():
            if not re.fullmatch(r'[A-Za-z_]\w*',k) or not isinstance(vals,list) or not 1<=len(vals)<=128:
                raise ValueError("invalid knob domain")
            if not all(type(v) in (int,float,bool,str) and len(str(v))<=80 and (not isinstance(v,float) or math.isfinite(v)) for v in vals):raise ValueError("invalid knob value")
        check_knobs(default,{'knob_domain':self.domain})
        self.regions={};self.files={}
        mutable=s['editable_files'];frozen=s['frozen_files']
        if not isinstance(mutable,dict) or not isinstance(frozen,list) or set(frozen)&set(mutable) or len(mutable)+len(frozen)>80:
            raise ValueError("invalid declared source inventory")
        for f in [*mutable,*frozen]:
            path=self.workspace/relative(f)
            if path.resolve()!=path or not path.is_file() or path.stat().st_size>2_000_000:raise ValueError("invalid declared source file")
            self.files[f]=path.read_bytes()
        if "source_pins" in s:
            expected=s["source_pins"]
            actual={f:hashlib.sha256(data).hexdigest() for f,data in self.files.items()}
            if not isinstance(expected,dict) or expected!=actual:raise ValueError("registered source revision changed; preview a new task card")
        for f,regions in mutable.items():
            if not f.endswith(('.cpp','.cc','.c','.cu','.cuh','.h','.hpp','.py')) or not regions:raise ValueError("numeric source languages required")
            text=self.files[f].decode()
            spans=[]
            for region,pattern in regions.items():
                name(region);rx=re.compile(pattern)
                matches=list(rx.finditer(text))
                if 'body' not in rx.groupindex or len(matches)!=1:raise ValueError("region must uniquely match named body")
                bounds=matches[0].span('body')
                if not (0<=bounds[0]<bounds[1]<=len(text)) or any(a<bounds[1] and bounds[0]<b for a,b in spans):raise ValueError("overlapping source regions")
                self.regions[(f,region)]=bounds;spans.append(bounds)
        for cmd in ['build_cmd',*LEVELS.values()]:
            args=s[cmd]
            if not isinstance(args,list) or (cmd!='build_cmd' and not args) or len(args)>80:raise ValueError("commands must be argv arrays")
            for arg in args:
                if not isinstance(arg,str) or not arg or '\x00' in arg or len(arg)>2048:raise ValueError("invalid command argument")
                for _,key,fmt,conv in string.Formatter().parse(arg):
                    if key is not None and (key not in self.domain or fmt or conv):raise ValueError("unregistered knob placeholder")
        parser=s['result']
        if parser.get('format') not in ('json','regex') or parser.get('direction') not in ('min','max') or not parser.get('unit'):
            raise ValueError("invalid metric parser")
        if parser['format']=='regex' and not {'metric','correct'}<=re.compile(parser['pattern']).groupindex.keys():raise ValueError("regex requires named metric and correct fields")
        executables={}
        for key in ['build_cmd',*LEVELS.values()]:
            if s[key]:
                prog=shutil.which(s[key][0])
                if prog:
                    st=Path(prog).stat();executables[s[key][0]]=[st.st_size,st.st_mtime_ns]
        self.identity=digest({'manifest':s,'sources':{k:hashlib.sha256(v).hexdigest() for k,v in self.files.items()},
                     'adapter_version':3,'platform':list(platform.uname()[:1])+[platform.machine(),platform.release()],
                     'python':list(sys.version_info[:3]),'tools':executables})
    def preview(self):
        return {"id":self.id,"description":self.spec["description"],
                "surrounding_sources":{f:self.files[f].decode()[:32000] for f in self.spec["editable_files"]},"editable":[
                {"path":f,"region":n,"body":self.files[f].decode()[a:b]} for (f,n),(a,b) in self.regions.items()],
                "knobs_domain":self.domain,"default_knobs":self.spec['default_knobs']}
    def state(self,patch):
        if not isinstance(patch,dict) or set(patch)!={'edits','knobs'} or not isinstance(patch['knobs'],dict) or not isinstance(patch['edits'],list):
            raise ValueError("proposal may contain only edits and knob values")
        check_knobs(patch['knobs'],{'knob_domain':self.domain})
        if len(patch['edits'])>len(self.regions):raise ValueError("too many edits")
        seen=set();pending={}
        for e in patch['edits']:
            if not isinstance(e,dict) or set(e)!={'path','region','body'}:raise ValueError("edit requires path, region and body")
            key=(e['path'],e['region'])
            if key not in self.regions or key in seen:raise ValueError("frozen, unknown or repeated region")
            seen.add(key);a,b=self.regions[key]
            pending.setdefault(key[0],[]).append((a,b,checked_body(key[0],e['body'])))
        blobs=dict(self.files)
        for p,edits in pending.items():
            text=blobs[p].decode()
            for a,b,new in sorted(edits,reverse=True):text=text[:a]+new+text[b:]
            blobs[p]=text.encode()
        knobs={**self.spec['default_knobs'],**patch['knobs']}
        key=digest({'task':self.identity,'knobs':knobs,'sources':{k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}})
        return key,knobs,blobs
    def build(self,patch,parent,deadline):
        key,knobs,blobs=self.state(patch)
        work=parent/key
        if not work.is_dir():
            work.mkdir()
            for f,data in blobs.items():
                out=work/f;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(data);out.chmod(0o444)
            args=self.spec['build_cmd']
            if args:
                with lease('host_wall_timer',self.id,'compile isolated source',cancel_event=Deadline(deadline)):
                    self.command(args,work,knobs,deadline,True)
            self.verify(work,blobs)
        artifacts={}
        for out in sorted(work.rglob('*')):
            if out.is_symlink():raise ValueError("build produced unsupported symbolic output")
            if out.is_file() and str(out.relative_to(work)) not in blobs:
                with out.open("rb") as stream:
                    artifacts[str(out.relative_to(work))]=hashlib.file_digest(stream,"sha256").hexdigest()
        execution=digest({"source":key,"artifacts":artifacts})
        return key,knobs,blobs,work,execution
    @staticmethod
    def verify(work,blobs):
        if any((work/p).is_symlink() or (work/p).read_bytes()!=v for p,v in blobs.items()):
            raise ValueError("declared source changed during isolated evaluation")
    def command(self,argv,work,knobs,deadline,build=False):
        return run([a.format_map(knobs) for a in argv],work,timeout=min(self.spec['timeout_s'],deadline-time.monotonic()),
                   build=build,gpu=self.spec['resource']=='cuda',sources=self.files)
    def measure(self,ctx,level,deadline):
        key,knobs,blobs,work,execution=ctx
        parser=self.spec['result'];cache=RUNS/'.generic-cache'/self.identity/execution/(level+'.json')
        with locked(cache.with_suffix('.lock'),deadline):
            if self.spec['deterministic'] and cache.exists():
                return {**json.loads(cache.read_text()),'cache_hit':True}
            start=time.monotonic()
            raw=self.command(self.spec[LEVELS[level]],work,knobs,deadline)
            self.verify(work,blobs)
            if parser['format']=='regex':
                matches=list(re.finditer(parser['pattern'],raw,re.M))
                if len(matches)!=1:raise ValueError("expected exactly one trusted result")
                values=matches[0].groupdict()
                if values['correct'].lower() not in ('true','false','0','1'):raise ValueError("invalid regex oracle")
                obj={'correct':values.pop('correct').lower() in ('1','true'),'metric':float(values.pop('metric')),
                     'counters':{k:float(v) for k,v in values.items() if v is not None}}
            else:
                obj=json.loads(raw);obj={'correct':obj[parser.get('correct','correct')],'metric':obj[parser.get('metric','metric')],
                                        'counters':obj.get(parser.get('counters','counters'),{}),'input_sha256':obj.get('input_sha256')}
            val=obj['metric']
            if type(obj['correct']) is not bool or type(val) not in (int,float) or not math.isfinite(val) or val<=0 or not isinstance(obj['counters'],dict):
                raise ValueError("invalid trusted result")
            obs={**obj,'unit':parser['unit'],'candidate':key,'fidelity':level,
                 'execution_sha256':execution,'evaluation_wall_s':round(time.monotonic()-start,6),'cache_hit':False}
            if self.spec['deterministic']:save(cache,obs)
            return obs
    def pair(self,base,candidate,level,deadline):
        timer='host_wall_timer' if self.spec['resource']=='cpu' else 'custom_cuda_wall_timer'
        with lease(timer,self.id,level+' paired measurements',cancel_event=Deadline(deadline)):
            if self.spec['deterministic']:
                a,b=self.measure(base,level,deadline),self.measure(candidate,level,deadline);order=[a,b];numden=[(a,b)]
            elif base[0]==candidate[0]:
                a=self.measure(base,level,deadline);order=[a];numden=[]
            else:
                order=[self.measure(c,level,deadline) for c in (base,candidate,candidate,base)]
                numden=[(order[0],order[1]),(order[3],order[2])]
        if self.spec['result']['direction']=='max':numden=[(y,x) for x,y in numden]
        if any(a.get('input_sha256')!=b.get('input_sha256') for a,b in numden):raise ValueError("paired measurements received different inputs")
        ratios=[a['metric']/b['metric'] for a,b in numden] if all(o['correct'] for o in order) else []
        return {'level':level,'observations':order,'paired_ratios':ratios,'correct':all(o['correct'] for o in order),
                'speedup':statistics.geometric_mean(ratios) if ratios else (1. if not numden and order[0]['correct'] else None),
                'boundary':'fixed candidate plus oracle; '+('deterministic score' if self.spec['deterministic'] else 'independent fresh process')}


def propose(adapter,planner,coder,slot,baseline,history,deadline,record):
    context={"workload":adapter.preview(),"baseline":baseline,"previous_attempts":history,
             "instruction":"Return JSON {hypothesis, expected_counter, predicted_direction}. Propose one numerical source edit or domain knob change for faster end-to-end latency. Assume no new inputs, APIs or host edits. Describe a concrete algorithm and the measurable condition that might falsify it."}
    def ask(role,provider,prompt):
        began=time.monotonic()
        try:
            answer,meta=providers.invoke(provider,prompt,timeout=min(90,max(.01,deadline-began)))
            record["calls"].append({"role":role,"provider":provider,"received":True,"elapsed_s":time.monotonic()-began,
                    "model":meta.get("model"),"transport":meta.get("transport"),"response":answer})
            return answer
        except Exception as exc:
            record["calls"].append({"role":role,"provider":provider,"received":False,"elapsed_s":time.monotonic()-began,
                                    "error_type":type(exc).__name__})
            raise
    if planner=="synthesis":
        plan={"hypothesis":"change one supported knob to test its effect on the complete request",
              "expected_counter":"metric","predicted_direction":"down"}
    else:plan=ask("planner",planner,context)
    if not isinstance(plan,dict) or not isinstance(plan.get("hypothesis"),str):raise ValueError("planner did not supply a public hypothesis")
    plan={k:v for k,v in plan.items() if k in ('hypothesis','expected_counter','predicted_direction')}
    record['hypothesis']=plan
    if coder=="synthesis":
        menu=[{k:v} for k,dom in adapter.domain.items() for v in dom if v!=adapter.spec['default_knobs'][k]]
        if not menu:raise ValueError("offline proposer has no nonbaseline knob; configure a model provider")
        return {"edits":[],"knobs":menu[slot%len(menu)]}
    request={"workload":adapter.preview(),"plan":plan,
             "instruction":"Return only a JSON object with exactly edits (array of {path, region, body}) and knobs (object). body is a complete replacement of the listed region, without its function signature, outer braces or markers. Use the variables and headers shown in surrounding_sources. No include/import, host calls, commands, IO or printing. Numerical correctness and memory bounds are mandatory. Edits may be empty for a knob-only change."}
    return ask("coder",coder,request)


def campaign(task,study,planner='synthesis',coder='synthesis',budget=180,steps=1,session='cli'):
    adapter=GenericRepoAdapter(task);dest=folder(study);dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();deadline=start+float(budget)
    if not 0<budget<=86400 or type(steps)!=int or not 1<=steps<=32:raise ValueError("invalid generic study budget")
    protocol={"task":adapter.id,"contract_sha256":adapter.identity,"planner":planner,"coder":coder,
              "proposal_slots":steps,"budget_s":budget,"deterministic":adapter.spec['deterministic'],
              "promotion":"L0 correct then L1 paired; up to two fastest correct alternatives to L2. Select against own reference, using both positive pairs. Seal before L3.",
              "resource":adapter.spec["resource"]}
    with locked(dest/"generic.lock",deadline):
        if (dest/'protocol.json').exists() and json.loads((dest/'protocol.json').read_text())!=protocol:
            raise ValueError("study name already has a different frozen contract")
        if (dest/'summary.json').exists():return json.loads((dest/'summary.json').read_text())
        if any(dest.glob('slot-*/record.json')):raise ValueError("incomplete study has prior charged slots; choose a fresh name")
        save(dest/'protocol.json',protocol)
        return _run(adapter,dest,study,planner,coder,steps,session,deadline,start)


def _run(adapter,dest,study,planner,coder,steps,session,deadline,start):
    slots=[];screen=[];validation=[];winner='baseline';sealed=None;holdout=None
    with tempfile.TemporaryDirectory(prefix='autoopt-custom-') as tmp:
        root=Path(tmp).resolve()
        base=adapter.build(EMPTY,root,deadline)
        baseline=adapter.pair(base,base,"L0",deadline)
        if not baseline['correct']:raise ValueError("baseline failed the independent smoke oracle")
        reference=adapter.pair(base,base,"L1",deadline)
        if not reference['correct']:raise ValueError("baseline failed the screening oracle")
        save(dest/'baseline.json',{'L0':baseline,'L1':reference,'source':base[0]})
        options={};seen={base[0]};reason=None
        with providers.conversation(name(study)[:70]+'-'+name(session)[:30]):
            for i in range(steps):
                if time.monotonic()>=deadline:break
                slot={"slot":i+1,"calls":[],"status":"requested"};path=dest/f"slot-{i+1}"
                try:
                    history=[{"hypothesis":s.get("hypothesis"),"status":s["status"],"speedup":s.get("L1_speedup")} for s in slots]
                    patch=propose(adapter,planner,coder,i,reference["observations"][0],history,deadline,slot)
                    key,knobs,_=adapter.state(patch);slot['candidate']=key
                    save(path/'patch.json',patch)
                    if key in seen:raise ValueError("identical physical candidate")
                    seen.add(key);ctx=adapter.build(patch,root,deadline)
                    low=adapter.pair(base,ctx,'L0',deadline);save(path/'L0.json',low)
                    if not low['correct']:raise ValueError("candidate L0 oracle failed")
                    obs=adapter.pair(base,ctx,'L1',deadline);save(path/'L1.json',obs)
                    slot['status']='screened' if obs['correct'] else 'incorrect'
                    if obs['correct']:
                        slot['L1_speedup']=obs['speedup'];screen.append((obs['speedup'],key));options[key]=(ctx,path)
                except (OSError,ValueError,RuntimeError,TimeoutError,InterruptedError) as exc:
                    slot['status']='rejected';slot['reason']=type(exc).__name__+': '+str(exc)[:1000]
                except Exception as exc:
                    slot['status']='provider_or_execution_failed';slot['reason']=type(exc).__name__
                slots.append(slot);save(path/'record.json',slot)
        try:
            for _,key in sorted(screen,reverse=True)[:2]:
                ctx,path=options[key];obs=adapter.pair(base,ctx,'L2',deadline)
                save(path/'L2.json',obs);validation.append({'candidate':key,**obs})
            eligible=[o for o in validation if o['correct'] and o['paired_ratios'] and min(o['paired_ratios'])>1.]
            if eligible:winner=max(eligible,key=lambda o:o['speedup'])['candidate']
            sealed={'candidate':winner,'L2_candidates':[x['candidate'] for x in validation],'baseline':base[0]}
            save(dest/'seal.json',sealed)
            holdout=adapter.pair(base,base if winner=='baseline' else options[winner][0],'L3',deadline)
            save(dest/'holdout.json',holdout)
        except (OSError,ValueError,RuntimeError,TimeoutError,InterruptedError) as exc:
            reason=type(exc).__name__+': '+str(exc)[:1000]
        outcome={'study':study,'task':adapter.id,'action':'STOP_COMPLETE' if holdout and holdout['correct'] else 'STOP_INCOMPLETE',
                 'contract_sha256':adapter.identity,'candidate':winner,'sealed_before_holdout':bool(sealed),
                 'planner':planner,'coder':coder,'slots':len(slots),'screened':len(screen),'calls':sum(len(s['calls']) for s in slots),
                 'provider_proposal_received':any(c['role']=='coder' and c['received'] for s in slots for c in s['calls']),
                 'L2':validation,'L3':holdout,'elapsed_s':round(time.monotonic()-start,5),'failure':reason,
                 'scope':'isolated '+adapter.spec['resource']+' process timing; own declared source, protocol and oracle'}
        outcome['board_rows']=[{'task_id':adapter.id,'candidate_id':winner,'fidelity':'L3',
                               'correct':bool(holdout and holdout['correct']),'speedup':holdout['speedup'] if holdout else None}]
        save(dest/'summary.json',outcome);return outcome
