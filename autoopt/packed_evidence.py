"""Read the public archive without expanding small model-call records on disk."""
import argparse
from functools import lru_cache
import json
import hashlib
import tarfile
import os
from pathlib import Path, PurePosixPath
import zipfile

from .v2.schemas import ROOT, RUNS

BUNDLE = 'model-records.zip'
PACKED_NAMES = frozenset(('planner.json', 'coder.json', 'plan.json', 'ranked-plans.json',
                          'planner-reply.json', 'coder-reply.json', 'progress.json', 'dispatched.json'))


@lru_cache(maxsize=1)
def release_links():
    path = ROOT / 'release-links.json'
    return json.loads(path.read_text()) if path.is_file() and not path.is_symlink() else {}


def published_link(path):
    if not path.is_relative_to(RUNS):
        return False
    registered = release_links().get(path.relative_to(RUNS).as_posix())
    return (registered is not None and os.readlink(path) == registered
            and path.resolve().is_relative_to(RUNS.resolve()) and path.resolve().is_file())


def study_member(name):
    member = PurePosixPath(name)
    if member.is_absolute() or '..' in member.parts or not member.parts:
        return False
    if member.parts[0] in ('measurements', 'imports') and len(member.parts) == 2:
        return (member.suffix == '.json' and len(member.stem) == 64
                and all(c in '0123456789abcdef' for c in member.stem))
    return member.name in PACKED_NAMES and member.parts[0] in ('sessions', 'pre-split')


@lru_cache(maxsize=10)
def members(bundle, modified, length):
    with zipfile.ZipFile(bundle) as archive:
        return {m.filename: archive.read(m) for m in archive.infolist() if study_member(m.filename)}


V6_ARCHIVE = "evidence.tar.xz"


@lru_cache(maxsize=4)
def study_bundle(archive, modified, size):
    root=archive.parent
    index_path=root/"release-index.json"
    if not index_path.is_file() or index_path.is_symlink():raise ValueError("missing public evidence index")
    publication=json.loads(index_path.read_bytes())
    if size>20_000_000 or hashlib.sha256(archive.read_bytes()).hexdigest()!=publication["archive_sha256"]:
        raise ValueError("public evidence bundle has changed")
    records={};total=0;catalog=None
    with tarfile.open(archive,"r|xz") as stream:
        for member in stream:
            path=PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts or str(path)!=member.name
                    or member.name in records or member.size>8_000_000):
                raise ValueError("unsafe bundled evidence record")
            total+=member.size
            if total>128_000_000:raise ValueError("public evidence expansion exceeds limit")
            raw=stream.extractfile(member).read()
            if member.name=="PUBLIC-MANIFEST.json":
                if catalog is not None:raise ValueError("repeated public manifest")
                catalog=json.loads(raw)
            elif path.suffix in (".json",".jsonl"):
                records[member.name]=raw
            else:raise ValueError("unknown public evidence kind")
    if catalog is None or {k for k,v in catalog.items() if v['storage']=='tar'} != set(records):
        raise ValueError("public evidence inventory mismatch")
    for name,raw in records.items():
        if hashlib.sha256(raw).hexdigest()!=catalog[name]["sha256"]:raise ValueError("invalid bundled record digest")
    return records,catalog


def v6_inventory(bundle):
    stat=bundle.stat()
    return study_bundle(bundle, stat.st_mtime_ns, stat.st_size)


def v6_members(bundle):
    return v6_inventory(bundle)[0]


def public_v6_json(root,path,default):
    loose,manifest=v6_inventory(root/V6_ARCHIVE)
    key=path.relative_to(root).as_posix()
    record=manifest.get(key)
    if record is None:
        if key=="release-index.json" and path.is_file() and not path.is_symlink():
            return json.loads(path.read_bytes())
        return default
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("unexpected public record link")
    if record["storage"]=="tar":
        raw=loose[key]
        if path.is_file() and path.read_bytes()!=raw:
            raise ValueError("expanded record differs from published evidence")
    else:
        if not path.is_file():raise ValueError("missing public evidence record")
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record["sha256"]:raise ValueError("altered public evidence record")
    return json.loads(raw)


def restore(root, member, data):
    destination=root/member
    if not destination.resolve().is_relative_to(root.resolve()) or destination.is_symlink():
        raise ValueError("unsafe evidence destination")
    if destination.exists():
        if destination.read_bytes()!=data:raise ValueError("existing evidence differs from packed bytes")
        return 0
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("xb") as file:file.write(data)
    return 1


def read_json(path, default=None):
    path = Path(path)
    if path.is_relative_to(RUNS):
        relative=path.relative_to(RUNS)
        if len(relative.parts)>=2 and relative.parts[0].startswith("paper-"):
            root=RUNS/relative.parts[0];bundle=root/V6_ARCHIVE
            if not root.is_symlink() and bundle.is_file() and not bundle.is_symlink():
                return public_v6_json(root,path,default)
    if path.is_symlink():
        return json.loads(path.read_bytes()) if published_link(path) else default
    if path.is_file():
        return json.loads(path.read_bytes())
    if not path.is_relative_to(RUNS):
        return default
    rel = path.relative_to(RUNS)
    if len(rel.parts) < 2 or not rel.parts[0].startswith('paper-'):
        return default
    root = RUNS / rel.parts[0]
    member = path.relative_to(root).as_posix()
    archive = root / BUNDLE
    if not study_member(member) or not archive.is_file() or archive.is_symlink() or root.is_symlink():
        return default
    stats = archive.stat()
    data = members(archive, stats.st_mtime_ns, stats.st_size).get(member)
    return default if data is None else json.loads(data)


def unpack():
    total = 0
    for archive in sorted(RUNS.glob('paper-*/' + BUNDLE)):
        if archive.is_symlink() or archive.parent.is_symlink():
            raise ValueError('Unexpected linked archive')
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if not study_member(member.filename):
                    raise ValueError('Unknown evidence record')
                dest = archive.parent / member.filename
                if not dest.resolve().is_relative_to(archive.parent.resolve()) or dest.is_symlink():
                    raise ValueError('Unexpected evidence destination')
                data = zipped.read(member)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    if dest.read_bytes() != data:
                        raise ValueError('Existing evidence differs from the packed record')
                else:
                    with dest.open('xb') as fp:
                        fp.write(data)
                    total += 1
    for bundle in sorted(RUNS.glob("paper-*/"+V6_ARCHIVE)):
        if bundle.is_symlink() or bundle.parent.is_symlink():raise ValueError("linked evidence bundle")
        for member,data in v6_members(bundle).items():total+=restore(bundle.parent,member,data)
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack', required=True, action='store_true',
                        help='expand every packed JSON at its original path for external analysis')
    parser.parse_args()
    print(f'Expanded {unpack()} JSON records')
