"""Execute a trusted argv in an isolated copied workspace, with no model credentials."""
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile


def sandbox_command(argv, work, scratch, write, gpu, frozen):
    system=platform.system()
    if system=="Darwin":
        import json
        def path_rule(mode,path):
            return f"({mode} {json.dumps(str(path))})"
        reads=[Path(p) for p in ("/System","/usr","/bin","/sbin","/Library/Developer",
                 "/Applications/Xcode.app","/opt/homebrew","/private/etc","/dev","/Library/Apple")]
        reads.extend([work,scratch,Path(sys.base_prefix).resolve()])
        for entry in argv[:1]:
            prog=shutil.which(entry)
            if prog: reads.append(Path(prog).resolve())
        profile=["(version 1)","(deny default)","(allow process-exec process-fork sysctl-read mach-lookup) (allow signal (target same-sandbox))",
                 '(allow file-read* (literal "/"))',"(allow file-read-metadata)","(allow file-read* "+" ".join(path_rule("subpath",p) for p in reads)+")",
                 "(allow file-write* "+path_rule("subpath",scratch)+' (literal "/dev/null"))']
        if write:
            profile.append("(allow file-write* "+path_rule("subpath",work)+")")
            profile.extend("(deny file-write* "+path_rule("literal",work/p)+")" for p in frozen)
        return ["/usr/bin/sandbox-exec","-p","\n".join(profile),*argv]
    if system!="Linux":
        raise RuntimeError("Generic compiled tasks require macOS Seatbelt or Linux Bubblewrap.")
    bwrap=shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Install bubblewrap and enable unprivileged user namespaces to run a custom task on Linux.")
    cmd=[bwrap,"--die-with-parent","--new-session","--unshare-all","--proc","/proc","--dev","/dev",
         "--tmpfs","/tmp","--ro-bind","/usr","/usr"]
    for item in ("/bin","/lib","/lib64","/sbin"):
        path=Path(item)
        if path.is_symlink():cmd.extend(["--symlink",os.readlink(path),item])
        elif path.exists():cmd.extend(["--ro-bind",item,item])
    for item in ("/etc/ld.so.cache","/etc/alternatives","/opt/cuda","/usr/local/cuda",sys.base_prefix):
        path=Path(item).resolve()
        if path.exists() and not path.is_relative_to('/usr') and path!=Path('/'):
            cmd.extend(["--ro-bind",str(path),str(path)])
    if gpu:
        for dev in Path("/dev").glob("nvidia*"):
            cmd.extend(["--dev-bind",str(dev),str(dev)])
    cmd+=["--bind" if write else "--ro-bind",str(work),str(work),"--bind",str(scratch),str(scratch)]
    if write:
        for name in frozen:
            p=str(work/name);cmd+=["--ro-bind",p,p]
    return [*cmd,"--chdir",str(work),"--",*argv]


def run(argv, work, *, timeout, build=False, gpu=False, sources=()):
    if timeout<=0: raise TimeoutError("task budget exhausted")
    work=work.resolve()
    with tempfile.TemporaryDirectory(prefix="autoopt-cmd-") as tmp:
        scratch=Path(tmp).resolve()
        env={"PATH":os.pathsep.join(dict.fromkeys([str(Path(sys.executable).parent),
                  "/usr/local/cuda/bin","/usr/local/bin","/opt/homebrew/bin","/usr/bin","/bin"])),
             "HOME":str(scratch),"TMPDIR":str(scratch),"LC_ALL":"C","PYTHONDONTWRITEBYTECODE":"1",
             "CFFIXED_USER_HOME":str(scratch),"CLANG_MODULE_CACHE_PATH":str(scratch/"modules")}
        if gpu and "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"]=os.environ["CUDA_VISIBLE_DEVICES"]
        command=sandbox_command(argv,work,scratch,build,gpu,sources)
        def limits():
            resource.setrlimit(resource.RLIMIT_CORE,(0,0))
            resource.setrlimit(resource.RLIMIT_FSIZE,(128<<20,128<<20))
            resource.setrlimit(resource.RLIMIT_CPU,(max(1,int(timeout)+1),max(2,int(timeout)+2)))
        with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
            proc=subprocess.Popen(command,cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                                  start_new_session=True,preexec_fn=limits)
            try:proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise TimeoutError("isolated command exceeded its wall deadline") from None
            out.seek(0);err.seek(0)
            if proc.returncode:
                message=err.read(2048).decode(errors="replace").replace(str(work),"<workspace>").replace(str(scratch),"<temp>")
                raise RuntimeError(f"isolated command exited {proc.returncode}: {message.strip()}")
            data=out.read(131073)
            if len(data)>131072:raise ValueError("command output exceeds 128 KiB")
            return data.decode("utf-8")
