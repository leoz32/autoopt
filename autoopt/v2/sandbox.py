"""Construct course patch workspaces with immutable reference inputs."""
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

from .guards import verify_sources
from .schemas import digest, folder, name, save

CACHE = Path('/tmp/course-autoopt-cache')


def relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts or str(path) != value:
        raise ValueError(f'invalid sandbox path {value!r}')
    return str(path)


def check_path(path, card):
    path = relative(path)
    if not any(fnmatch.fnmatchcase(path, pattern) for pattern in card['mutable_files_allowlist']):
        raise ValueError(f'frozen or unregistered file: {path}')
    return path


def check_knobs(knobs, card):
    domain = card.get('knob_domain', {})
    for key, val in knobs.items():
        if key not in domain or not any(type(v) is type(val) and v == val for v in domain[key]):
            raise ValueError(f'knob out of domain: {key}={val!r}')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(study, candidate, sources, card):
    ident = name(candidate['id'])
    if candidate['layer'] not in card['allowed_layers']:
        raise ValueError(f"layer {candidate['layer']} outside {card['task_id']}")
    payload = candidate['payload']
    if set(payload) - {'knobs', 'unified_diff', 'region_replace'}:
        raise ValueError('unknown patch format')
    check_knobs(payload.get('knobs', {}), card)
    source_paths = {relative(k): Path(v) for k, v in sources.items()}
    base = folder(study) / 'sandboxes'
    base.mkdir(parents=True, exist_ok=True)
    dest = base / ident
    stamp = digest([payload, {k:file_hash(v) for k,v in source_paths.items()},card['task_id']])
    with (base / ('.' + ident + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            if (dest / '.identity').read_text() != stamp:
                raise ValueError(f'candidate id already bound to different sources: {ident}')
            manifest = dest / '.contents'
            if manifest.is_file():
                contents = json.loads(manifest.read_text())
                if set(contents) != set(source_paths):
                    raise ValueError('cached sandbox source inventory changed')
                for key, expected in contents.items():
                    staged = dest / key
                    if staged.is_symlink() or not staged.is_file() or file_hash(staged) != expected:
                        raise ValueError(f'cached sandbox source changed: {key}')
                verify_sources(card['task_id'], source_paths, dest)
                return dest
            # Sandboxes from the first protocol lack a manifest. Recreate the
            # declared patch once, then compare the existing files before reuse.
        temp = Path(tempfile.mkdtemp(prefix='.build-', dir=base))
        try:
            for k, path in source_paths.items():
                dst = temp / k
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)
            edits = payload.get('region_replace', [])
            if isinstance(edits, dict):
                edits = [edits]
            changed = set()
            for edit in edits:
                key = check_path(edit['path'], card)
                path = temp / key
                old, new = edit['old'], edit['new']
                is_binary = key.endswith('.ntas')
                if is_binary:
                    if edit.get('encoding') != 'hex':
                        raise ValueError('compiled NTAS anchors use encoding=hex')
                    old, new = bytes.fromhex(old), bytes.fromhex(new)
                    if len(old) != len(new) or not len(old) or len(old) % 8:
                        raise ValueError('compiled NTAS edits must preserve 64-bit instruction slots')
                    src = path.read_bytes()
                    if any(i % 8 for i in range(len(src)-len(old)+1) if src.startswith(old, i)):
                        raise ValueError('unaligned compiled NTAS anchor')
                else:
                    src = path.read_text()
                if not old or src.count(old) != edit.get('count', 1):
                    raise ValueError(f'non-unique or missing anchor in {key}')
                if is_binary:
                    path.write_bytes(src.replace(old, new))
                else:
                    path.write_text(src.replace(old, new))
                changed.add(key)
            patch = payload.get('unified_diff', '')
            if patch:
                for line in patch.splitlines():
                    if line.startswith(('--- ', '+++ ')):
                        target = line[4:].split('\t')[0]
                        if target.startswith(('a/', 'b/')):
                            target = target[2:]
                        changed.add(check_path(target, card))
                    if line.startswith(('rename ', 'copy ', 'new file mode', 'deleted file mode', 'old mode', 'new mode', 'GIT binary patch')):
                        raise ValueError('only ordinary source modifications are supported')
                subprocess.run(['git','-c','apply.whitespace=nowarn','apply','--no-index','--whitespace=nowarn','-'],
                               cwd=temp, input=patch, text=True, capture_output=True, check=True, timeout=5)
            actual = {p.relative_to(temp).as_posix() for p in temp.rglob('*') if p.is_file() or p.is_symlink()}
            if actual != set(source_paths) or any((temp/k).is_symlink() for k in actual):
                raise ValueError('patch changed source inventory or introduced a symlink')
            for k in actual:
                if file_hash(temp/k) != file_hash(source_paths[k]):
                    check_path(k, card)
                    changed.add(k)
            for k in changed:
                if card['task_id'].startswith('pa2') and re.search(
                       r'(?:#\s*(?:define|undef)|(?:setenv|putenv)\s*\().*?(?:RTL_|CORE_UTIL|KEEP_HIER|SKIP_VALIDATE|DRT_END_ITER)', (temp/k).read_text()):
                    raise ValueError('frozen course design/environment modified in source')
            verify_sources(card['task_id'],source_paths,temp)
            contents={k:file_hash(temp/k) for k in actual}
            if dest.exists():
                if any((dest/k).is_symlink() or file_hash(dest/k)!=v for k,v in contents.items()):
                    raise ValueError('previous sandbox differs from its declared patch')
                verify_sources(card['task_id'],source_paths,dest)
                save(dest/'.contents',contents)
                return dest
            save(temp/'.contents',contents)
            (temp / '.identity').write_text(stamp)
            save(temp / 'patch.json', payload)
            temp.rename(dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    return dest


def cached_build(key, build):
    """Publish an executable only after a successful, content-keyed build."""
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / digest(key)
    with target.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=CACHE) as temp:
                output = Path(temp) / 'binary'
                build(output)
                os.replace(output, target)
    return target
