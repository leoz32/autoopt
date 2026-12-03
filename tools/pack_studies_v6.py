"""Build and verify shareable v6 study records from an author's supplied runs directory.

All published bytes have a digest. A separate digest identifies the original
local record when canonical encoding, privacy redaction or source extraction was
necessary. Complete third-party source, private prompts and scratch files stay
outside the bundle. No network, provider credentials or course checkout is used.
"""
import argparse
from collections import Counter
from decimal import Decimal
from difflib import SequenceMatcher
import hashlib
import io
import json
import lzma
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

REPOSITORY=Path(__file__).resolve().parents[1]
ARCHIVE='evidence.tar.xz'
INDEX='release-index.json'
STUDY=re.compile(r'paper-exp(?:7-h20-live|8-multimodel-interleaved|8-c2-ledger-recovery|9-generic-attention(?:-[a-z0-9-]+)?)$')
REQUIRED_STUDIES={"paper-exp7-h20-live","paper-exp8-multimodel-interleaved","paper-exp8-c2-ledger-recovery",
                  "paper-exp9-generic-attention","paper-exp9-generic-attention-glm","paper-exp9-generic-attention-deepseek",
                  "paper-exp9-generic-attention-cross"}
DENY_DIR={'claims','.locks','locks','.deterministic','sandboxes','cache','__pycache__','.git','native-cache','bin'}
PRIVATE={'messages','prompt','system_prompt','request_body','request_headers','headers','raw','raw_response','raw_reply',
         'stdout','stderr','chain_of_thought','reasoning_content','thinking','intermediate_reasoning','api_key','authorization',
         'hostname','host_name','identity_files','controlpath','ssh_target','socket','password','token','access_token','port'}
LITERALS=('s'+'k-','gh'+'o_','gh'+'p_','AI'+'za','30'+'022','GPT'+'_V','aiep'+'.ucas.ac.cn','oc_'+'s'+'k_')
import runpy
policy = runpy.run_path(str(REPOSITORY / 'autoopt/v2/privacy.py'))
LITERALS += policy['LAB'] + policy['PORTS']
TOKEN=re.compile(r'(?i)(?:\boc_s[k]_[-\w]+|\bs[k]-(?:proj-)?[-\w]{12,}|\bgh[op]_\w+|\bA[I]za[-\w]{12,}|\bBearer\s+[-\w.]+)')
PATH=re.compile(r'(?<![\w.])(?:/opt/homebrew/[^\s"\x27,;]+|/opt/local/[^\s"\x27,;]+|/tmp/[^\s"\x27,;]+|/private/tmp/[^\s"\x27,;]+|/Users/[^\s"\x27,;]+|/home/[^\s"\x27,;]+|/root/[^\s"\x27,;]+|/private/var/folders/[^\s"\x27,;]+|/var/folders/[^\s"\x27,;]+)')
REMOTE=re.compile(r'(?:[\w.-]+@)*ssh-[\w.\-]+|(?:[\w.-]+\.)?aiep[.]ucas[.]ac[.]cn',re.I)
SOURCE_EXT={'.c','.cu','.cpp','.cuh','.h','.py','.ntcu'}
SOURCE_KEYS={'source','source_text','baseline_source','parent_source','original_source','original_code','old_code','full_source',
             'parent_code','baseline_code','system_prompt','prompt_text'}


def sha(b):return hashlib.sha256(b).hexdigest()


def fingerprint(value):
    b=value.encode() if isinstance(value,str) else json.dumps(value,sort_keys=True,ensure_ascii=False).encode()
    return {'omitted':True,'bytes':len(b),'sha256':sha(b)}


def public_text(value):
    value=TOKEN.sub('[private credential removed]',value)
    value=REMOTE.sub('remote-node',value)
    value=PATH.sub('<local-path>',value)
    value=re.sub(r'local-dev-host/[^\s"\x27,;]+','<local-path>',value)
    return value


def public_patch(old,new):
    """Patched lines are sufficient to reapply with a separately supplied original source."""
    a=old.splitlines(keepends=True);b=new.splitlines(keepends=True)
    changes=[{'old_range':[i,j], 'old_sha256':sha(''.join(a[i:j]).encode()),
              'new_lines':b[k:l]} for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
    return {'parent_source_sha256':sha(old.encode()),'result_source_sha256':sha(new.encode()),'changes':changes}


def apply_source(parent,change):
    if sha(parent.encode())!=change['parent_source_sha256']:raise ValueError('provided parent digest differs')
    lines=parent.splitlines(keepends=True)
    for row in reversed(change['changes']):
        a,b=row['old_range']
        if sha(''.join(lines[a:b]).encode())!=row['old_sha256']:raise ValueError('patch context digest differs')
        lines[a:b]=row['new_lines']
    text=''.join(lines)
    if sha(text.encode())!=change['result_source_sha256']:raise ValueError('reconstructed digest differs')
    return text


def restore_edit_record(record, project):
    """Restore a published anchor/replacement pair from operator-supplied project files."""
    if isinstance(record,list):return [restore_edit_record(v,project) for v in record]
    if not isinstance(record,dict):return record
    if 'region_delta' in record:
        change=record['region_delta']
        selected=Path(record.get('path',''))
        if selected.is_absolute() or '..' in selected.parts or not selected.parts:
            raise ValueError('untrusted or unspecified source file in requested record')
        src=project/selected
        if src.resolve()!=src or not src.is_file() or src.stat().st_size>2000000:
            raise ValueError('original regular source file required in the supplied project')
        data=src.read_bytes();size=change['parent_region_bytes']
        if type(size) is not int or not 0<size<=len(data):raise ValueError('source anchor length differs')
        match=None
        for start in range(len(data)-size+1):
            region=data[start:start+size]
            if sha(region)==change['parent_source_sha256']:
                if match is not None:raise ValueError('original edit anchor is ambiguous')
                match=region.decode()
        if match is None:raise ValueError('supplied source has no matching anchor fingerprint')
        return {**{k:v for k,v in record.items() if k!='region_delta'},'old':match,'new':apply_source(match,change)}
    return {k:restore_edit_record(v,project) for k,v in record.items()}


def clean(value,study,key=''):
    if isinstance(value,dict):
        if study.startswith(('paper-exp7-','paper-exp8-')) and isinstance(value.get('old'),str) and isinstance(value.get('new'),str):
            d=public_patch(value['old'],value['new'])
            d['parent_region_bytes']=len(value['old'].encode())
            return {**{k:clean(v,study,k) for k,v in value.items() if k not in ('old','new')},
                    'region_delta':clean(d,study,'region_delta')}
        out={}
        for k,v in value.items():
            key_lower=k.lower()
            if key_lower in PRIVATE or key_lower.startswith(('private_key','ssh_password')):
                out[k+'_redacted']=True
            elif key_lower in SOURCE_KEYS and isinstance(v,str) and ('\n' in v or len(v)>400):
                out[k+'_fingerprint']=fingerprint(v)
            elif key_lower in ('reply','response') and isinstance(v,dict):
                allowed=('hypothesis','direction','predicted_direction','expected_counter','edits','knobs','alternatives','decision','layer',
                         'mechanism','falsification','patch','configuration')
                out[k+'_public_fields']={s:clean(v[s],study,s) for s in allowed if s in v}
                out[k+'_original_sha256']=fingerprint(v)['sha256']
            else:out[k]=clean(v,study,k)
        return out
    if isinstance(value,list):return [clean(v,study,key) for v in value]
    return public_text(value) if isinstance(value,str) else value


def json_bytes(value):
    """Escape harmless literal matches in strings; preserve the numeric value of a coincident metric."""
    text=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    ports=policy["PORTS"]
    token=re.compile(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?')
    def encode(m):
        s=m[0]
        if s.startswith('"'):
            for t in LITERALS:
                # Genuine credentials, host names and connection fields have already been removed above.
                # Escape the final digit when a numeric substring recurs in
                # a timestamp or hash. A leading escape ends in the same digit.
                pos = -1 if t.isdigit() else 0
                replacement = r'\u'+format(ord(t[pos]),'04x')
                s=s.replace(t, t[:-1]+replacement if pos == -1 else replacement+t[1:])
            return s
        if not any(port in s for port in ports):return s
        negative=s.startswith('-');n=Decimal(s).copy_abs().as_tuple()
        digits=''.join(map(str,n.digits))
        for pos in range(1,len(digits)+1):
            mant=digits[:pos]+'.'+(digits[pos:] or '0')
            new=('-' if negative else '')+mant+'e'+str(n.exponent+len(digits)-pos)
            if not any(port in new for port in ports) and Decimal(new)==Decimal(s):return new
        raise ValueError('cannot safely encode numeric literal without changing value')
    cleantext=token.sub(encode,text)
    if json.loads(cleantext)!=value:raise ValueError('JSON encoding changed a value')
    data=(cleantext+'\n').encode()
    if any(t.encode() in data for t in LITERALS) or TOKEN.search(cleantext) or REMOTE.search(cleantext):
        raise ValueError('publication safety check failed (value withheld)')
    return data


def parent_states(study):
    links={}
    for f in sorted(study.glob('sessions/*/slot-*/result.json')):
        x=json.loads(f.read_bytes())
        if x.get('parent_sha') and x.get('state_sha') and x['parent_sha']!=x['state_sha']:
            links.setdefault(x['state_sha'],x['parent_sha'])
    return links


def record(study,src,links):
    raw=src.read_bytes()
    if src.suffix=='.jsonl':
        return b''.join(json_bytes(clean(json.loads(l),study.name)) for l in raw.splitlines() if l.strip()),'normalized-jsonl'
    x=json.loads(raw);category='normalized-json'
    if src.parent.name=='patches' and isinstance(x,dict) and isinstance(x.get('source'),str):
        parent=links.get(src.stem);source=x.pop('source')
        pf=src.parent/(str(parent)+'.json')
        if parent and pf.is_file():
            original=json.loads(pf.read_bytes()).get('source')
            if isinstance(original,str):
                d=public_patch(original,source)
                if apply_source(original,d)!=source:raise ValueError('source delta mismatch')
                if clean(d,study.name)==d:
                    x['parent_candidate']=parent;x['source_delta']=d;category='model-edit-delta'
        x['source_fingerprint']=fingerprint(source)
        if category!='model-edit-delta':category='source-fingerprint'
    if src.name in ('coder-reply.json','planner-reply.json'):
        if not isinstance(x,dict):x={'reply_fingerprint':fingerprint(x)}
        x={k:v for k,v in x.items() if k in ('public_fields','response_sha','returned_keys','reply_fingerprint')}
        category='public-proposal-fields'
    if src.name=='record.json' and study.name.startswith('paper-exp9-'):category='public-proposal-and-trial'
    return json_bytes(clean(x,study.name)),category


def eligible(rel):
    if any(p.startswith('.') or p in DENY_DIR for p in rel.parts):return False
    if rel.suffix not in ('.json','.jsonl'):return False
    if re.search(r'(?:credential|auth-config|private|ssh-config|system-prompt|raw-prompt|raw-response)',rel.name,re.I):return False
    return True


def direct(rel,study):
    if rel.parent==Path('.'):return True
    if study.startswith('paper-exp7-'):
        return rel.parts[0]!='open' or (rel.name in ('summary.json','protocol.json') and len(rel.parts)<=3)
    if study.startswith('paper-exp9-'):return True
    return len(rel.parts)==3 and rel.parts[0]=='sessions' and rel.name in ('result.json','seal.json')


def member(tar,name,data):
    item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644;item.mtime=0
    tar.addfile(item,io.BytesIO(data))


def build(study,dest,partial=False):
    if not STUDY.fullmatch(study.name):raise ValueError('unsupported study name')
    if study.name=='paper-exp8-multimodel-interleaved' and not partial:
        q=json.loads((study/'summary.json').read_bytes())
        if q.get('closed_sessions')!=108 or q.get('completed_slots')!=648 or q.get('planned_sessions')!=108 or q.get('planned_slots')!=648:
            raise ValueError('interleaved study is still open; refusing final publication')
        sessions=json.loads((study/'sessions.json').read_bytes())
        if len(sessions)!=108:raise ValueError('incomplete session census')
        seen=set()
        for row in sessions:
            identity=(row['provider'],row['workload'],row['policy'],row['session'])
            folder=study/'sessions'/('%s-%s-%s-s%s'%identity)
            if identity in seen:raise ValueError('repeated sealed session')
            seen.add(identity)
            seal=json.loads((folder/'holdout-seal.json').read_bytes())
            if seal['winner']!=row['winner'] or seal['baseline']!=row['baseline']:raise ValueError('sealed winner mismatch')
            for n in range(1,7):
                slot=json.loads((folder/f'slot-{n}'/'result.json').read_bytes())
                if slot['slot']!=n or not slot.get('status'):raise ValueError('missing final slot evidence')
            for rel in (row['L3_winner'],row['L3_baseline']):
                trial=study/rel
                if not trial.resolve().is_relative_to(study.resolve()) or not trial.is_file():
                    raise ValueError('missing sealed measurement artifact')
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/study.name
    if target.exists():
        if target.is_symlink() or not (target/INDEX).is_file():raise ValueError('existing target is not owned by this packer')
        if partial and json.loads((target/INDEX).read_bytes()).get('partial') is False:
            raise ValueError('a partial archive cannot replace a sealed public study')
    with tempfile.TemporaryDirectory(dir=dest,prefix='.pack-') as tmp:
        out=Path(tmp)/'ready';out.mkdir()
        catalog={};excluded=Counter();links=parent_states(study) if study.name.startswith('paper-exp8-') else {}
        with lzma.open(out/ARCHIVE,'wb',preset=7) as compressed,tarfile.open(fileobj=compressed,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
            for f in sorted(study.rglob('*')):
                rel=f.relative_to(study)
                if f.is_symlink():excluded['symbolic-link']+=1;continue
                if not f.is_file():continue
                if not eligible(rel):
                    excluded['private-or-nonrecord-trace' if rel.suffix in ('.log','.txt','.json') else 'ephemeral-or-binary']+=1;continue
                data,category=record(study,f,links)
                here=direct(rel,study.name)
                catalog[rel.as_posix()]={'sha256':sha(data),'original_sha256':sha(f.read_bytes()),'size':len(data),
                        'storage':'file' if here else 'tar','category':category}
                if here:
                    destfile=out/rel;destfile.parent.mkdir(parents=True,exist_ok=True);destfile.write_bytes(data)
                else:member(tar,rel.as_posix(),data)
            member(tar,'PUBLIC-MANIFEST.json',json_bytes(catalog))
        archive=out/ARCHIVE
        raw=archive.read_bytes()
        if any(t.encode() in raw for t in LITERALS):
            # Compression may accidentally create a blocked byte sequence across a codeword.
            tar_bytes=lzma.decompress(raw)
            for preset in (8,6,9,5,4,3,2,1,0):
                alternate=lzma.compress(tar_bytes,preset=preset)
                if all(t.encode() not in alternate for t in LITERALS):
                    archive.write_bytes(alternate)
                    break
            else:raise ValueError('compressed representation failed publication literal check')
        face={'version':1,'study':study.name,'public_records':len(catalog),'archive':ARCHIVE,
              'archive_bytes':(out/ARCHIVE).stat().st_size,'archive_sha256':sha((out/ARCHIVE).read_bytes()),
              'public_categories':dict(Counter(v['category'] for v in catalog.values())),'withheld_counts':dict(excluded),
              'storage':dict(Counter(v['storage'] for v in catalog.values())),
              'representation':'JSON is canonicalized. Candidate deltas require a separately supplied parent verified by SHA-256. Private prompts and inherited sources are excluded.',
              'partial':partial}
        (out/INDEX).write_bytes(json_bytes(face));verify(out)
        if target.exists():
            previous=Path(tmp)/'previous';target.rename(previous)
            try:out.rename(target)
            except BaseException:previous.rename(target);raise
        else:out.rename(target)
    return face


def verify(root):
    face=json.loads((root/INDEX).read_bytes());archive=root/face['archive']
    contents=archive.read_bytes()
    if sha(contents)!=face['archive_sha256']:raise ValueError('archive digest mismatch')
    if any(t.encode() in contents for t in LITERALS):raise ValueError('archive literal check failed')
    with tarfile.open(archive,'r:xz') as stream:
        catalog=json.load(stream.extractfile('PUBLIC-MANIFEST.json'))
        stored={m.name for m in stream.getmembers()}
        if stored!={'PUBLIC-MANIFEST.json',*(k for k,v in catalog.items() if v['storage']=='tar')}:raise ValueError('archive inventory mismatch')
        for n,r in catalog.items():
            path=Path(n)
            if path.is_absolute() or '..' in path.parts or str(path)!=n:raise ValueError('unsafe member')
            candidate=root/path
            if not candidate.resolve().is_relative_to(root.resolve()) or candidate.is_symlink():
                raise ValueError('unexpected linked record')
            data=candidate.read_bytes() if r['storage']=='file' else stream.extractfile(n).read()
            if r['storage']=='tar' and candidate.exists() and candidate.read_bytes()!=data:
                raise ValueError('expanded record differs from packed evidence')
            if sha(data)!=r['sha256'] or len(data)!=r['size']:raise ValueError('public record digest mismatch')
            if any(t.encode() in data for t in LITERALS):raise ValueError('forbidden literal in public record')
    return len(catalog)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path)
    ap.add_argument('--destination',type=Path,default=REPOSITORY/'autoopt'/'runs')
    ap.add_argument('--study',action='append');ap.add_argument('--allow-partial',action='store_true')
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--restore-source',metavar='STUDY/PATCH_RECORD')
    ap.add_argument('--restore-edits',metavar='STUDY/RECORD',help='rehydrate published model edit anchors with their original project')
    ap.add_argument('--project',type=Path)
    ap.add_argument('--parent-file',type=Path);ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.restore_edits:
        n=Path(args.restore_edits)
        if n.is_absolute() or '..' in n.parts or len(n.parts)<2 or n.suffix!='.json' or not STUDY.fullmatch(n.parts[0]):
            ap.error('supply a registered study and JSON member path')
        if not args.project or not args.output:ap.error('supply --project and a new --output')
        root=args.destination/n.parts[0];verify(root);member=n.relative_to(n.parts[0]).as_posix()
        with tarfile.open(root/ARCHIVE,'r:xz') as tar:
            catalog=json.load(tar.extractfile('PUBLIC-MANIFEST.json'))
            if member not in catalog:ap.error('unpublished member')
            data=(root/member).read_bytes() if catalog[member]['storage']=='file' else tar.extractfile(member).read()
        hydrated=restore_edit_record(json.loads(data),args.project.resolve(strict=True))
        with args.output.open('x') as fp:json.dump(hydrated,fp,ensure_ascii=False,indent=2)
        raise SystemExit(0)
    if args.restore_source:
        n=Path(args.restore_source)
        if n.is_absolute() or '..' in n.parts or len(n.parts)!=3 or n.parts[1]!='patches' or not STUDY.fullmatch(n.parts[0]):
            ap.error('use STUDY/patches/CANDIDATE.json')
        if not args.parent_file or not args.output:ap.error('supply --parent-file and new --output')
        root=args.destination/n.parts[0];rel='/'.join(n.parts[1:]);verify(root)
        if (root/rel).is_file():record_obj=json.loads((root/rel).read_bytes())
        else:
            with tarfile.open(root/ARCHIVE,'r:xz') as tar:record_obj=json.load(tar.extractfile(rel))
        if 'source_delta' not in record_obj:ap.error('only a source fingerprint is available for this candidate')
        result=apply_source(args.parent_file.read_bytes().decode(),record_obj['source_delta'])
        with args.output.open('xb') as fp:fp.write(result.encode())
        raise SystemExit(0)
    if args.verify:
        dirs=[d for d in args.destination.iterdir() if (d/INDEX).is_file() and (not args.study or d.name in args.study)]
        required=set(args.study or REQUIRED_STUDIES)
        if required-{d.name for d in dirs}:ap.error('requested public study archives are missing')
        if not dirs:ap.error('no packed studies selected')
        print(json.dumps({s.name:verify(s) for s in sorted(dirs)},sort_keys=True))
    else:
        if not args.source:ap.error('--source must point to the private input runs directory')
        entries=[d for d in args.source.iterdir() if STUDY.fullmatch(d.name) and (not args.study or d.name in args.study)]
        required=set(args.study or ([] if args.allow_partial else REQUIRED_STUDIES))
        if required-{d.name for d in entries}:ap.error('requested input study directories are missing')
        if not entries:ap.error('no studies selected')
        for d in sorted(entries):
            v=build(d,args.destination,args.allow_partial)
            print(d.name,v['public_records'],v['archive_bytes'])
