"""Operator-authored task cards for directories registered before the local server starts."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from .adapters.generic_repo import EMPTY, LEVELS, GenericRepoAdapter
from .sandbox import relative
from .schemas import ROOT, digest, name

COMMANDS=("build_cmd",*LEVELS.values())


def workspaces():
    records=json.loads(os.environ.get("AUTOOPT_TRUSTED_WORKSPACES","{}"))
    if not isinstance(records,dict):raise ValueError("workspace registry must map IDs to absolute directories")
    roots={}
    for key,text in records.items():
        p=Path(text).expanduser()
        if not p.is_absolute() or not p.is_dir() or p.is_symlink():raise ValueError("registered workspace is unavailable")
        roots[name(key)]=p.resolve()
    return roots


def stored():
    return ROOT/".local_custom_tasks"/"from-workspace"


def registered_cards():
    allowed=set(workspaces().values())
    if not allowed:return {}
    result={}
    for f in sorted(stored().glob("*.json")):
        if f.is_symlink():continue
        spec=json.loads(f.read_bytes())
        if (f.parent/spec["workspace_dir"]).resolve() in allowed:
            result[name(spec["id"])]=f
    return result


def body_regions(rows,workspace):
    """The operator supplies inclusive, one-based lines covering each function body."""
    if not isinstance(rows,list) or len(rows)>80:raise ValueError("supply a list of at most 80 editable functions")
    regions={}
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"file","function","first","last"}:raise ValueError("each function needs a file, name, first and last line")
        file=relative(row["file"]);symbol=name(row["function"]);a,b=row["first"],row["last"]
        p=workspace/file
        if p.resolve()!=p or not p.is_file() or p.stat().st_size>2_000_000:raise ValueError("invalid function source file")
        if type(a) is not int or type(b) is not int or not 1<=a<=b<=len(p.read_text().splitlines()):raise ValueError("function lines are outside source")
        group=regions.setdefault(file,{})
        if symbol in group:raise ValueError("duplicate function")
        group[symbol]=rf"\A(?:[^\n]*\n){{{a-1}}}(?P<body>[^\n]*(?:\n[^\n]*){{{b-a}}}(?:\n|\Z))"
    return regions


def prepare(data,write=False):
    from .policy_studio import custom_registry
    expected={"workspace","id","description","functions","frozen_files","knobs_domain","default_knobs","deterministic","resource","timeout_s","result",*COMMANDS}
    if set(data)!=expected|({"preview_sha256"} if write else set()):raise ValueError("missing or unrecognized workspace task fields")
    workspace=workspaces().get(name(data["workspace"]))
    if workspace is None:raise ValueError("select an operator-registered workspace")
    ident=name(data["id"])
    if ident in custom_registry():raise ValueError("task ID already exists")
    if not isinstance(data["description"],str) or not 1<=len(data["description"])<=1500:raise ValueError("objective must contain 1 to 1500 characters")
    filemap=body_regions(data["functions"],workspace)
    if not filemap and not data["knobs_domain"]:raise ValueError("declare at least one editable function or architecture knob")
    spec={k:v for k,v in data.items() if k not in ("workspace","functions","preview_sha256")}
    spec.update(workspace_dir=".",editable_files=filemap)
    for field in COMMANDS:
        args=spec[field]
        if not isinstance(args,list) or not all(isinstance(t,str) for t in args):raise ValueError("each command must be a JSON argv")
        if args:
            exe=args[0]
            if exe.startswith("./"):
                relative(exe[2:])
            elif not re.fullmatch(r"[A-Za-z0-9_+.-]+",exe):
                raise ValueError("use a command on the isolated toolchain PATH or a ./workspace executable")
    submitted={**spec,"workspace_dir":str(workspace)}
    with tempfile.TemporaryDirectory(prefix="autoopt-preview-") as tmp:
        taskfile=Path(tmp)/"task.json";taskfile.write_text(json.dumps(submitted))
        adapter=GenericRepoAdapter(taskfile)
        hashes={key:hashlib.sha256(b).hexdigest() for key,b in adapter.files.items()}
        previews=[]
        for item in data["functions"]:
            f,n=item["file"],item["function"];a,b=adapter.regions[f,n]
            body=adapter.files[f].decode()[a:b]
            previews.append({**item,"source":body[:2000],"truncated":len(body)>2000,"body_sha256":hashlib.sha256(body.encode()).hexdigest()})
    spec["source_pins"]=hashes
    signature=digest({"workspace":data["workspace"],"task":spec})
    result={"id":ident,"workspace":data["workspace"],"manifest":spec,"editable_previews":previews,"sources_sha256":hashes,"preview_sha256":signature,"saved":False}
    if not write:return result
    if data["preview_sha256"]!=signature:raise ValueError("the draft or workspace changed; preview again")
    directory=stored();directory.mkdir(parents=True,mode=0o700,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=directory,suffix=".tmp",delete=False) as f:
        json.dump({**spec,"workspace_dir":os.path.relpath(workspace,directory)},f,indent=2,ensure_ascii=False);f.write("\n");tmp=Path(f.name)
    try:
        try:os.link(tmp,directory/(ident+".json"))
        except FileExistsError:raise ValueError("task ID already exists") from None
    finally:tmp.unlink()
    result["saved"]=True
    return result


def baseline_l0(data):
    from .policy_studio import custom_registry
    if set(data)!={"id"}:raise ValueError("L0 accepts only a saved task ID")
    p=custom_registry().get(name(data["id"]))
    if not p:raise ValueError("unknown or no longer authorized task")
    adapter=GenericRepoAdapter(p)
    deadline=time.monotonic()+min(300.,2*adapter.spec["timeout_s"]+5)
    with tempfile.TemporaryDirectory(prefix="autoopt-baseline-") as tmp:
        candidate=adapter.build(EMPTY,Path(tmp),deadline)
        result=adapter.pair(candidate,candidate,"L0",deadline)
    return {"id":adapter.id,"level":"L0","observation":result["observations"][0]}
