"""Bounded noninteractive transport to a privately configured research node."""
from contextlib import contextmanager
import re
import hashlib
import os
import tempfile
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import threading
import time
import uuid
from .privacy import clean
from .schemas import ROOT, name

WORK="/root/autoopt_h20_work"
CONFIG=ROOT/".local_remote.json"
LABEL="h20-node-0"


class RemoteUnavailable(RuntimeError):
    pass


def connection(scp=False):
    """Inherit the host SSH config and its ControlMaster/ControlPath settings."""
    if not CONFIG.is_file():
        raise RemoteUnavailable("unconfigured")
    c=json.loads(CONFIG.read_text())
    if CONFIG.stat().st_mode & 0o077:raise RemoteUnavailable("private config permissions must be 0600")
    opts=["scp" if scp else "ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","StrictHostKeyChecking=accept-new",
          "-o","HashKnownHosts=yes","-o","ServerAliveInterval=5","-o","ServerAliveCountMax=2"]
    if c.get("identity_files"):
        opts+=["-o","IdentitiesOnly=yes"]
        for f in c["identity_files"]:opts+=["-i",str(Path.home()/".ssh"/name(f))]
    opts+=["-P" if scp else "-p",str(int(c["port"]))]
    return opts,c["target"]


def bounded(args,timeout):
    try:
        r=subprocess.run(args,capture_output=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RemoteUnavailable("process timeout") from None
    if r.returncode:
        message=r.stderr.decode(errors="replace")
        if r.returncode==255 or "Permission denied" in message:
            reason=next((s for s in ("Permission denied","Connection refused","Connection timed out","Host key verification failed","Could not resolve hostname","Connection closed") if s.lower() in message.lower()),"SSH transport failure")
            raise RemoteUnavailable(reason)
        raise RuntimeError(f"remote process exited {r.returncode}: "+clean(message[-360:]))
    return clean(r.stdout.decode(errors="replace"))


_active = {}
_active_guard = threading.Lock()
_binding = re.compile(r"""(?<![A-Za-z0-9_])CUDA_VISIBLE_DEVICES=(?:'([^']*)'|"([^"]*)"|([^\s;&|]*))""")


def run(command,timeout=25):
    """Legacy adapters can dispatch GPU commands only within the new shared lease."""
    values = [next(part for part in match.groups() if part is not None)
              for match in _binding.finditer(command)]
    bindings = {value for value in values if value}
    if not bindings:
        opts,target=connection()
        return bounded([*opts,target,"export CUDA_VISIBLE_DEVICES=''; "+command],timeout)
    if len(bindings)!=1 or len(values)!=1 or not next(iter(bindings)).isdigit():
        raise RemoteUnavailable("expected one leased GPU ordinal")
    index=int(next(iter(bindings)))
    with _active_guard:
        active=_active.get(index)
    if active is None:
        raise RemoteUnavailable("GPU dispatch requires a current cluster lease")
    link,deadline,guard=active
    with guard:
        remaining=deadline-time.monotonic()
        if remaining<=0:raise RemoteUnavailable("GPU lease expired")
        # The lock owner sets the verified physical UUID, even when CUDA's
        # default enumeration order disagrees with the requested SMI index.
        cmd=_binding.sub('CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"',command)
        seconds=min(float(timeout),remaining)
        return clean(link.call("legacy_h20",command=cmd,seconds=seconds,timeout=seconds+18))


def work_path(value):
    p=PurePosixPath(value)
    if not p.is_relative_to(WORK) or ".." in p.parts or str(p)==WORK:raise ValueError("destination must be in the isolated work directory")
    return str(p)


def push(local,remote,timeout=50):
    """Use the existing SSH channel even on nodes without an SFTP subsystem."""
    target_file=shlex.quote(work_path(remote))
    tmp=shlex.quote(work_path(remote)+".part-"+uuid.uuid4().hex)
    with Path(local).open("rb") as stream:
        expected=hashlib.file_digest(stream,"sha256").hexdigest()
        stream.seek(0)
        cmd=(f"set -eu; umask 077; part={tmp}; "
             """trap 'rm -f -- "$part"' EXIT; cat > "$part"; """
             f"""test "$(sha256sum < "$part" | cut -d ' ' -f 1)" = {expected}; """
             f"""mv -f -- "$part" {target_file}""")
        opts,host=connection()
        job=subprocess.run([*opts,host,cmd],stdin=stream,stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE,timeout=timeout)
    if job.returncode:
        raise RemoteUnavailable("SSH upload failed, exit "+str(job.returncode))
    return ""


def pull(remote,local,timeout=50):
    remote_file=shlex.quote(work_path(remote))
    path=Path(local)
    path.parent.mkdir(parents=True,exist_ok=True)
    opts,host=connection()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp=Path(out.name)
    try:
        with tmp.open("wb") as out:
            job=subprocess.run([*opts,host,"cat "+remote_file],stdout=out,stderr=subprocess.PIPE,timeout=timeout)
        if job.returncode:
            raise RemoteUnavailable("SSH download failed, exit "+str(job.returncode))
        expected=run("sha256sum "+remote_file,timeout=timeout).split()[0]
        with tmp.open("rb") as data:
            if hashlib.file_digest(data,"sha256").hexdigest()!=expected:
                raise RemoteUnavailable("SSH download checksum mismatch")
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return ""


def status():
    """Use the same non-CUDA inventory for the legacy CLI and Studio."""
    from . import remote_cluster as cluster
    if not CONFIG.is_file():
        return dict(node=LABEL,available=False,gpus=[],leases=[],idle=[],reason="unconfigured",time=time.time())
    return {**cluster.get_public("h20"),"node":LABEL}


@contextmanager
def lease(gpu,session,ttl=540):
    """Retain the legacy integer API and share the cluster admission and flock."""
    from . import remote_cluster as cluster
    index=int(gpu)
    if ttl<=0:raise ValueError("invalid lease duration")
    try:
        with cluster.lease("h20",index,session) as link:
            with _active_guard:
                _active[index]=(link,time.monotonic()+ttl,threading.Lock())
            try:yield index
            finally:
                with _active_guard:_active.pop(index,None)
    except cluster.Unavailable as exc:
        raise RemoteUnavailable(str(exc)) from exc
