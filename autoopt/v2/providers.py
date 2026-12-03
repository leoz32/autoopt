"""Local provider registry, public status and JSON-only inference transports."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import email.utils
import datetime
import math
import uuid
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from .schemas import ROOT, save

CONFIG = ROOT / ".local_providers.json"
GO_URL = "https://opencode.ai/zen/go/v1"
FLAGSHIPS = {
    "codex_luna": ("", "gpt-6-luna", "OPENAI_API_KEY"),
    "codex_sol": ("", "gpt-6.2-sol", "OPENAI_API_KEY"),
    "opencode_glm5": (GO_URL, "glm-5.3", "OPENCODE_API_KEY"),
    "opencode_qwen_max": (GO_URL, "qwen4-max", "OPENCODE_API_KEY"),
}
DEFAULTS = {
    **FLAGSHIPS,
    "codex_cli": ("", "", "OPENAI_API_KEY"),
    "claude_code": ("", "", "ANTHROPIC_API_KEY"),
    "deepseek_r1": ("https://api.deepseek.com/v1", "deepseek-reasoner", "DEEPSEEK_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "opencode_glm": ("https://opencode.ai/zen/go/v1", "glm-5.3-flash", "OPENCODE_API_KEY"),
    "opencode_deepseek": ("https://opencode.ai/zen/go/v1", "deepseek-v4.1-flash", "OPENCODE_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-4.1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash", "GEMINI_API_KEY"),
    "openai_compatible": ("http://127.0.0.1:11434/v1", "", "AUTOOPT_COMPATIBLE_KEY"),
}
CODEX = {"codex_cli", "codex_luna", "codex_sol"}
CLIS = CODEX | {"claude_code"}
ROLES = ("planner", "coder")


_conversation = ContextVar("autoopt_conversation", default=None)
OPENCODE = {name for name in DEFAULTS if name.startswith("opencode_")}


@contextmanager
def conversation(session_id):
    """Bind every role/slot in one experiment session to a stable opaque service ID."""
    token = _conversation.set(str(session_id))
    try:
        yield
    finally:
        _conversation.reset(token)


def read_config():
    return json.loads(CONFIG.read_text()) if CONFIG.exists() else {"providers": {}, "roles": {}}


def executable(ident):
    if ident in CODEX:
        return shutil.which("codex")
    if ident == "claude_code":
        path = shutil.which("claude")
        if path:
            return path
        alias = shutil.which("cc")
        if alias:
            try:
                version = subprocess.run([alias, "--version"], capture_output=True, text=True, timeout=2)
                if "claude" in version.stdout.lower():
                    return alias
            except (OSError, subprocess.TimeoutExpired):
                pass
    return None


def blocked_route(ident,model,url):
    host=(urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    go=ident in OPENCODE or host=="opencode.ai" or host.endswith(".opencode.ai")
    normalized=model.strip().rstrip("/").split("/")[-1].strip().casefold()
    return go and normalized in {"deepseek-v4-pro","kimi-k3.1-pro","gpt-6-luna"}


def config(ident):
    url, model, env = DEFAULTS[ident]
    profiles=read_config().get("providers",{})
    stored=profiles.get(ident,{})
    model=os.environ.get({"openai":"AUTOOPT_OPENAI_MODEL","gemini":"AUTOOPT_GEMINI_MODEL"}.get(ident,"AUTOOPT_"+ident.upper()+"_MODEL"),model)
    item = {"base_url": url, "model": model, "timeout_s": 90 if ident in ("codex_cli","deepseek_r1") else (45 if ident=="deepseek" else 60), "temperature": 0.2,
            "reasoning": "", "args_template": "", **({"transport": "auto"} if ident in OPENCODE else {}), **stored}
    if ident in FLAGSHIPS:
        if stored.get("base_url",url).rstrip("/")!=url:
            item.pop("api_key",None)
        item.update(base_url=url, model=DEFAULTS[ident][1], args_template="")
        item["timeout_s"] = stored.get("timeout_s",120)
        if ident in OPENCODE:
            item["transport"] = "http"
            for source in ("opencode_glm", "opencode_deepseek"):
                previous = profiles.get(source,{})
                if not item.get("api_key") and previous.get("base_url", GO_URL).rstrip("/") == GO_URL:
                    item["api_key"] = previous.get("api_key", "")
    if ident=="codex_cli" and not item["model"]:
        item["model"]=os.getenv("AUTOOPT_CODEX_MODEL","")
    if ident in CODEX:
        item["reasoning"] = "medium" if item.get("reasoning") == "medium" else "low"
        item["args_template"] = ""
    # A key associated with one service never follows a change of host.
    same_host=urllib.parse.urlsplit(item["base_url"]).netloc==urllib.parse.urlsplit(url).netloc
    item["api_key"] = item.get("api_key") or (os.environ.get(env, "") if same_host else "")
    return item


def status(ident):
    cfg = config(ident)
    has_key = bool(cfg.pop("api_key"))
    path = executable(ident) if ident in CLIS else None
    marker = False
    if ident in CODEX:
        marker = (Path(os.environ.get("CODEX_HOME", Path.home()/".codex"))/"auth.json").is_file()
    if ident == "claude_code":
        marker = (Path.home()/".claude/.credentials.json").is_file() or bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN"))
        if path and not marker and not has_key:
            try:
                proc = subprocess.run([path, "auth", "status", "--json"], capture_output=True, timeout=2)
                marker = proc.returncode == 0 and json.loads(proc.stdout).get("loggedIn") is True
            except (ValueError, OSError, subprocess.TimeoutExpired):
                pass
    ready = bool(path and (has_key or marker)) if ident in CLIS else bool(cfg["model"] and (has_key or ident=="openai_compatible"))
    if blocked_route(ident,cfg["model"],cfg["base_url"]):ready=False
    return {**cfg,"id":ident,"available":ready,"executable":path,"has_key":has_key,
            "credential_status":("credential_detected" if marker or has_key else "not_detected"),
            "login_command":("codex login" if ident in CODEX else "claude auth login" if ident=="claude_code" else None)}


def update(ident=None, values=None, *, roles=None):
    lock = ROOT/"runs/.locks/providers-config.guard"
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        data = read_config()
        if roles is not None:
            if set(roles)-set(ROLES) or any(v not in (*DEFAULTS,"synthesis") for v in roles.values()):
                raise ValueError("invalid role binding")
            data["roles"].update(roles)
        else:
            if ident not in DEFAULTS:
                raise ValueError("unknown provider")
            allowed = {"base_url","model","api_key","temperature","reasoning","timeout_s","args_template"}
            if ident in OPENCODE:
                allowed.add("transport")
                if "transport" in values and values["transport"] not in {"auto", "http", "cli"}:
                    raise ValueError("invalid OpenCode transport")
            if set(values)-allowed:
                raise ValueError("unknown provider option")
            cfg = dict(data["providers"].get(ident,{}))
            for k,v in values.items():
                if k=="api_key" and not v:
                    continue
                if k not in ("timeout_s","temperature") and (not isinstance(v,str) or len(v)>4096):
                    raise ValueError("invalid provider option")
                cfg[k]=v
            timeout=float(cfg.get("timeout_s",60)); temp=float(cfg.get("temperature",.2))
            if not 0<timeout<=3600 or not 0<=temp<=2:
                raise ValueError("invalid timeout or temperature")
            url=cfg.get("base_url")
            if url:
                parts=urllib.parse.urlsplit(url)
                if parts.scheme not in ("https","http") or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
                    raise ValueError("expected provider base URL without embedded credentials")
                if parts.scheme=="http" and parts.hostname not in ("localhost","127.0.0.1","::1"):
                    raise ValueError("remote providers require HTTPS")
                old_url=data["providers"].get(ident,{}).get("base_url",DEFAULTS[ident][0])
                if parts.netloc!=urllib.parse.urlsplit(old_url).netloc and not values.get("api_key"):
                    cfg.pop("api_key",None)
            if cfg.get("reasoning","") not in ("","minimal","low","medium","high","xhigh"):
                raise ValueError("unsupported reasoning level")
            if ident in FLAGSHIPS:
                url, model, _ = FLAGSHIPS[ident]
                if cfg.get("model",model)!=model or cfg.get("base_url",url).rstrip("/")!=url or cfg.get("transport","http")!="http":
                    raise ValueError("Flagship model and endpoint are fixed")
            if ident in CODEX and (cfg.get("args_template") or cfg.get("reasoning","") not in ("","low","medium")):
                raise ValueError("Codex uses the isolated low or medium preset")
            if blocked_route(ident,cfg.get("model",DEFAULTS[ident][1]),cfg.get("base_url",DEFAULTS[ident][0])):
                raise ValueError("Model disabled on this route")
            data["providers"][ident]=cfg
        save(CONFIG,data)  # save() atomically replaces using a 0600 NamedTemporaryFile.
        CONFIG.chmod(0o600)


def binding(which):
    if which not in ROLES:raise ValueError("unknown provider role")
    bound=os.getenv("AUTOOPT_"+which.upper()+"_PROVIDER") or read_config().get("roles",{}).get(which)
    if bound and bound not in (*DEFAULTS,"synthesis","command"):
        raise ValueError("unknown provider")
    return bound


def role(which):
    bound=binding(which)
    if bound:return bound
    if os.getenv("AUTOOPT_LLM_CMD"):
        return "command"
    for ident in ("openai","gemini","deepseek"):
        if os.getenv(DEFAULTS[ident][2]):
            return ident
    return "synthesis"


class ResponseFormatError(ValueError):
    def __init__(self,answer):
        super().__init__("provider final response is not a JSON object")
        self.answer=answer


def extract(value):
    if isinstance(value,dict):
        if isinstance(value.get("result"),str) and value["result"].lstrip().startswith(("{","```")):
            return extract(value["result"])
        return value
    if not isinstance(value,str):raise ResponseFormatError("")
    content=value.strip()
    match=re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}",content,re.S|re.I)
    text=match[1] if match else content
    try:
        data=json.loads(text)
    except json.JSONDecodeError:
        # A single bounded formatting repair: extract a complete JSON object
        # with a decoder (braces inside quoted source strings stay intact).
        begin=text.find("{")
        if begin<0:raise ResponseFormatError(text) from None
        try:data,_=json.JSONDecoder().raw_decode(text,begin)
        except json.JSONDecodeError:raise ResponseFormatError(text) from None
    if not isinstance(data,dict):
        raise ResponseFormatError(content)
    return extract(data)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("provider endpoint redirected")


def _post_json(url, headers, body, timeout):
    # urllib's timeout limits socket inactivity. Bound the complete response,
    # including a provider that keeps an otherwise stalled request alive.
    params = {"url": url, "headers": headers, "body": body, "timeout": timeout}
    if _glm_cuda(params):
        # Local pacing happens outside the per-attempt HTTP deadline.
        _go_window()
        params["paced"] = True
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "autoopt.v2.providers", "--http"],
        cwd=ROOT.parent, input=json.dumps(params), capture_output=True,
        text=True, timeout=timeout, check=True,
    )
    result = json.loads(proc.stdout)
    if "status" in result:
        raise urllib.error.HTTPError(url, result["status"], "provider request failed", {}, None)
    if result.get("failure") == "TimeoutError":
        raise TimeoutError("provider request timed out")
    if "failure" in result:
        raise RuntimeError("provider transport failed: " + result["failure"])
    return result["data"]


def _glm_cuda(params):
    if (
        params["url"] != GO_URL + "/chat/completions"
        or params["body"].get("model") != "glm-5.3"
    ):
        return False
    try:
        prompt = json.loads(params["body"]["messages"][0]["content"])
        return (
            prompt["task"]["task"] in ("cuda_spmv_csr", "cuda_flash_attention")
            and "device_arch" in prompt
        )
    except (KeyError, IndexError, ValueError, TypeError):
        return False


def _reset_delay(value, now):
    text = str(value).strip()
    if re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", text):
        n = float(text)
        if n >= 1e12:
            n /= 1000
        return max(0, n - now if n >= 1e9 else n)
    if re.fullmatch(r"(?:[0-9]+(?:[.][0-9]+)?[hms])+", text):
        return sum(
            float(n) * {"h": 3600, "m": 60, "s": 1}[unit]
            for n, unit in re.findall(r"([0-9.]+)([hms])", text)
        )
    try:
        reset = email.utils.parsedate_to_datetime(text)
    except (ValueError, OverflowError, TypeError):
        try:
            reset = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if reset.tzinfo is None:
        reset = reset.replace(tzinfo=datetime.timezone.utc)
    return max(0, reset.timestamp() - now)


def _rate_delay(exc):
    now = time.time()
    delays = [(45, "local cooldown")]
    for key in (
        "Retry-After",
        "RateLimit-Reset",
        "X-RateLimit-Reset",
        "X-RateLimit-Reset-Requests",
        "X-RateLimit-Reset-Tokens",
    ):
        delay = _reset_delay(exc.headers.get(key, ""), now)
        if delay is not None:
            delays.append((math.ceil(delay), key))
    try:
        data = json.loads(exc.read(65536))
    except (OSError, ValueError):
        data = {}

    def collect(value):
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            if key.lower().replace("_", "") in (
                "retryafter",
                "retryafterseconds",
                "resetat",
                "resettime",
                "resetsat",
            ):
                delay = _reset_delay(child, now)
                if delay is not None:
                    delays.append((math.ceil(delay), "provider reset"))
            elif isinstance(child, dict):
                collect(child)

    collect(data)
    seconds, reason = max(delays)
    return seconds, reason, len(delays) > 1


def _go_window(backoff=None, reason=None, supplied=False):
    """Space GLM requests across local workers. Keep only a next-start time."""
    path = ROOT / "runs/.locks/glm-cadence.guard"
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with path.open("a+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            next_start = float(stream.read() or 0)
            now = time.time()
            if backoff is not None or next_start <= now:
                stream.seek(0)
                stream.truncate()
                until = max(next_start, now + (backoff if backoff is not None else 12))
                stream.write(str(until))
                if backoff is not None:
                    # Keep numeric pacing evidence only. Do not log response bodies or headers.
                    with (path.parent / "glm-throttle.jsonl").open("a") as events:
                        print(
                            json.dumps(
                                dict(
                                    status=429,
                                    observed_at=now,
                                    resume_at=until,
                                    reason=reason,
                                    provider_hint=supplied,
                                )
                            ),
                            file=events,
                        )
                return
        time.sleep(min(2, next_start - now))


def _http_worker():
    params = json.load(sys.stdin)
    glm = _glm_cuda(params)
    if glm and not params.get("paced"):
        _go_window()
    req = urllib.request.Request(
        params["url"],
        headers=params["headers"],
        data=json.dumps(
            params["body"], ensure_ascii=False, separators=(",", ":")
        ).encode(),
    )
    try:
        with urllib.request.build_opener(NoRedirect()).open(
            req, timeout=params["timeout"]
        ) as response:
            data = json.load(response)
        if isinstance(data, dict):
            for choice in data.get("choices", []):
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    choice["message"].pop("reasoning_content", None)
        result = {"data": data}
    except urllib.error.HTTPError as exc:
        if glm and exc.code == 429:
            _go_window(*_rate_delay(exc))
        result = {"status": exc.code}
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        result = {"failure": type(reason).__name__}
    json.dump(result, sys.stdout)


def command_args():
    """Keep legacy command wrappers consistent with the registered CLI routes."""
    args=shlex.split(os.environ["AUTOOPT_LLM_CMD"])
    if not args:raise ValueError("empty provider command")
    program=Path(args[0]).name
    if program=="opencode":
        for i,word in enumerate(args):
            model=(args[i+1] if word in ("-m","--model") and i+1<len(args) else
                   word.partition("=")[2] if word.startswith(("--model=","-m=")) else "")
            if blocked_route("opencode_glm5",model,GO_URL):
                raise ValueError("Model disabled on this route")
    elif program=="codex":
        position=args.index("exec")+1 if "exec" in args else 1
        if "--ignore-user-config" not in args:args.insert(position,"--ignore-user-config")
        if not any("model_reasoning_effort=" in part for part in args):
            args[position:position]=["-c",'model_reasoning_effort="low"']
    return args


def _opencode_cli(model, prompt, key, timeout):
    """One text-only model turn in a separate location and standalone server."""
    if blocked_route("opencode_glm5",model,GO_URL):raise ValueError("Model disabled on this route")
    binary = shutil.which("opencode")
    if not binary or not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("OpenCode binary or Go model ID unavailable")
    with tempfile.TemporaryDirectory(prefix="autoopt-json-") as temp:
        root = Path(temp)
        policy = {"mode": "primary", "description": "Produce one JSON proposal",
                  "prompt": "Return exactly the requested JSON object. Work from the supplied context.",
                  "steps": 1, "permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}
        (root/"opencode.json").write_text(json.dumps({"agents": {"proposal": policy}}))
        env = {k: os.environ[k] for k in ("PATH", "LANG", "HOME", "TMPDIR", "TZ") if k in os.environ}
        for scope in ("CONFIG", "CACHE", "STATE", "DATA"):
            env["XDG_"+scope+"_HOME"] = str(root/scope.lower())
        env.update(OPENCODE_API_KEY=key, OPENCODE_GO_API_KEY=key)
        args = [binary, "run", "--archived", "--standalone", "--format", "json",
                "--agent", "proposal", "-m", "opencode-go/"+model]
        proc = subprocess.run(args, input=prompt, cwd=root, capture_output=True, text=True,
                              env=env, timeout=timeout)
        if proc.returncode:
            raise RuntimeError("OpenCode proposal process failed")
        fragments = []
        completed = 0
        for line in proc.stdout.splitlines():
            event = json.loads(line)
            kind = event.get("type")
            if kind in {"error", "tool_use", "tool_call"}:
                raise RuntimeError("OpenCode did not complete a text-only proposal")
            if kind == "text":
                fragments.append(event["part"]["text"])
            if kind == "step_finish":
                completed += 1
        if completed != 1:
            raise RuntimeError("Expected one completed OpenCode proposal step")
        return extract("".join(fragments))


def _invoke(ident, request, timeout):
    """Return only final structured output and transport metadata, never private reasoning."""
    t=time.monotonic()
    cfg=config(ident) if ident!="command" else {"model":"","timeout_s":timeout}
    timeout=max(.05,min(float(timeout),float(cfg["timeout_s"])))
    from .privacy import clean
    safe_request=clean(request)
    if isinstance(safe_request,dict) and ident=='deepseek_r1':
        safe_request={**safe_request,'public_explanation':'Include a short public rationale citing a counter and a falsifiable prediction, alongside the requested JSON fields.'}
    prompt=json.dumps(safe_request,ensure_ascii=False,separators=(",",":"))
    model=cfg["model"] or (os.getenv("AUTOOPT_CODEX_MODEL","") if ident=="codex_cli" else "")
    if blocked_route(ident,model,cfg.get("base_url","")):
        raise ValueError("Model disabled on this route")
    transport = None
    if ident in OPENCODE and cfg.get("transport") == "cli":
        if cfg["base_url"].rstrip("/") != DEFAULTS[ident][0]:
            raise ValueError("CLI route requires the registered OpenCode Go service")
        obj = _opencode_cli(model, prompt, cfg["api_key"], timeout)
        transport = "cli"
    elif ident in CLIS or ident=="command":
        with tempfile.TemporaryDirectory(prefix="autoopt-provider-") as d:
            result=Path(d)/"reply"
            template=cfg.get("args_template")
            binary=executable(ident)
            if ident=="command":
                cmd=command_args()
            elif not binary:
                raise ValueError("CLI unavailable")
            elif template:
                cmd=[binary,*[v.replace("{model}",model).replace("{output}",str(result)).replace("{reasoning}",cfg["reasoning"]) for v in shlex.split(template)]]
            elif ident in CODEX:
                cmd=[binary,"exec","--ignore-user-config","-c",
                     "model_reasoning_effort="+json.dumps(cfg["reasoning"]),
                     "--ephemeral","--skip-git-repo-check","--sandbox","read-only","-o",str(result)]
                if model:
                    cmd+=["--model",model]
                cmd+=["-"]
            else:
                cmd=[binary,"-p","--output-format","json","--tools",""]
                if model:cmd+=["--model",model]
            with tempfile.TemporaryFile() as err:
                proc=subprocess.run(cmd,input=prompt,text=True,capture_output=False,stdout=subprocess.PIPE,
                                    stderr=err,cwd=d,timeout=timeout)
            if proc.returncode:
                raise RuntimeError(f"{ident} exited {proc.returncode}")
            obj=extract(result.read_text() if result.exists() else proc.stdout)
    else:
        base=cfg["base_url"].rstrip("/"); key=cfg["api_key"]
        headers={"Content-Type":"application/json"}
        if ident in OPENCODE:
            session = _conversation.get()
            headers.update({"User-Agent": "AutoOpt/1.0", "x-opencode-session":
                            "autoopt-" + hashlib.sha256(str(session).encode()).hexdigest()[:32]})
        if ident=="gemini":
            url=base+"/models/"+urllib.parse.quote(model,safe="")+":generateContent"
            body={"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"responseMimeType":"application/json","temperature":cfg["temperature"]}}
            headers["x-goog-api-key"]=key
        else:
            url=base if base.endswith("/chat/completions") else base+"/chat/completions"
            body={"model":model,"messages":[{"role":"user","content":prompt}]}
            if model!="deepseek-reasoner":
                body.update(response_format={"type":"json_object"},temperature=cfg["temperature"])
            if key:headers["Authorization"]="Bearer "+key
        try:
            raw=_post_json(url,headers,body,max(.01,timeout-(time.monotonic()-t)))
            transport = "http"
        except urllib.error.HTTPError as exc:
            fallback = (ident in OPENCODE and cfg.get("transport") == "auto"
                        and base == DEFAULTS[ident][0] and exc.code in {404,405,501})
            if not fallback:
                raise
            remaining = timeout - (time.monotonic()-t)
            if remaining <= 0:
                raise TimeoutError("OpenCode proposal deadline reached") from None
            obj = _opencode_cli(model, prompt, key, remaining)
            transport = "cli"
        if transport == "cli":
            pass
        elif ident=="gemini":
            obj=extract("".join(part.get("text","") for part in raw["candidates"][0]["content"]["parts"] if not part.get("thought")))
        else:
            returned_model=raw.get("model",model)
            if ident in FLAGSHIPS and returned_model!=model:
                raise ValueError("flagship response model differs from the selected provider")
            model=returned_model
            obj=extract(raw["choices"][0]["message"]["content"])
    for forbidden in ("reasoning_content","thinking","chain_of_thought"):
        obj.pop(forbidden,None)
    meta={"provider":ident,"requested_model":cfg["model"] or model or "CLI default","model":model or "CLI default","latency_ms":round((time.monotonic()-t)*1000,1)}
    if ident in OPENCODE:
        meta["transport"] = transport
    if ident=="deepseek_r1" or model=="deepseek-reasoner":
        h=obj.get('hypothesis','')
        final_reason=obj.get('rationale') or (h.get('bottleneck','') if isinstance(h,dict) else h)
        if not final_reason and isinstance(obj.get("alternatives"),list):
            final_reason=" / ".join(str(v.get("hypothesis","")) for v in obj["alternatives"]
                                    if isinstance(v,dict) and v.get("hypothesis"))
        meta["reasoning_summary"]=str(final_reason or obj.get("decision",""))[:400]
        meta["summary_source"]="public final decision"
    return clean(obj),clean(meta)


def invoke(ident, request, timeout=60):
    if ident in OPENCODE and _conversation.get() is None:
        with conversation(uuid.uuid4().hex):
            return _bounded_invoke(ident, request, timeout)
    return _bounded_invoke(ident, request, timeout)


def _bounded_invoke(ident, request, timeout):
    start=time.monotonic()
    limit=min(timeout,45 if ident=="deepseek" else 90 if ident in ("deepseek_r1","codex_cli") else timeout)
    try:
        return _invoke(ident,request,limit)
    except ResponseFormatError as exc:
        if ident in FLAGSHIPS and ident in OPENCODE:
            raise
        left=limit-(time.monotonic()-start)
        if left<1:raise
        obj,meta=_invoke(ident,{"instruction":"Repair the final answer into exactly one valid JSON object. Preserve the source edit and its meaning. Omit commentary.","final_answer":exc.answer[:40000]},left)
        meta.update(format_retry=1,latency_ms=round((time.monotonic()-start)*1000,1))
        return obj,meta


def test_provider(ident, timeout=None):
    if timeout is None:
        timeout=min(float(config(ident)['timeout_s']),90)
    start=time.monotonic()
    try:
        answer,meta=invoke(ident,{"instruction":'Return JSON only: {"status":"ok"}'},timeout)
        return {**meta,"connected":True,"json_ok":answer.get("status")=="ok"}
    except Exception as exc:
        return {"provider":ident,"connected":False,"json_ok":False,"latency_ms":round((time.monotonic()-start)*1000,1),"error":type(exc).__name__,"http_status":getattr(exc,"code",None)}


def public():
    return {"providers":[status(p) for p in DEFAULTS],"roles":{r:role(r) for r in ROLES}}


def login(ident):
    if ident not in CLIS:
        raise ValueError("configure API credentials in the local provider hub")
    return {"provider":ident,"terminal_command":status(ident)["login_command"],"status":status(ident)["credential_status"]}


if __name__ == "__main__" and sys.argv[1:] == ["--http"]:
    _http_worker()

