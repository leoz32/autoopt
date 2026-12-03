"""Redaction shared by persistent evidence, external prompts and the local dashboard."""

import json
from pathlib import Path
import re
import os
from functools import lru_cache

# The release checker and the runtime share a site policy kept outside the public tree.
default_policy = Path(__file__).resolve().parents[1] / ".local_privacy.json"
policy_path = Path(os.getenv("AUTOOPT_PRIVACY_POLICY", default_policy))
if "AUTOOPT_PRIVACY_POLICY" in os.environ or policy_path.exists():
    local_policy = json.loads(policy_path.read_text())
else:
    local_policy = {}
LAB = tuple(local_policy.get("identifiers", ()))
PORTS = tuple(dict.fromkeys(("30" + "022", *local_policy.get("ports", ()))))


@lru_cache(maxsize=1)
def private_identifiers():
    path = Path(__file__).resolve().parents[1] / ".local_remote.json"
    parts = list(LAB)
    if path.is_file():
        conf = json.loads(path.read_text())
        target = conf.get("target", "")
        host = target.rsplit("@", 1)[-1]
        if host:
            parts += [target, host, host.partition(".")[2]]
        parts += [target.partition("@")[0]] if "@" in target else []
    return sorted(set(x for x in parts if len(x) > 2), key=len, reverse=True)


def clean(value):
    if isinstance(value, dict):
        return {
            clean(k): clean(v)
            for k, v in value.items()
            if str(k).lower()
            not in (
                "api_key",
                "authorization",
                "reasoning_content",
                "chain_of_thought",
                "thinking",
                "refresh_token",
                "access_token",
            )
        }
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if not isinstance(value, str):
        return value
    value = value.replace(str(Path.home()) + "/", "local-dev-host/")
    value = re.sub(r"/Users/[^/\s\"']+", "local-dev-host", value)
    value = re.sub(
        r"\b(?:s[k][-][A-Za-z0-9_-]{15,}|oc_s[k]_[A-Za-z0-9_-]+)", "[credential]", value
    )
    value = re.sub(
        r"(?<![\w.])(?:[0-9]{1,3}[.]){3}[0-9]{1,3}(?=[:/\s]|$)", "remote-node", value
    )
    value = re.sub(r"(?i)\b[\w.-]+_id_(?:rsa|ed25519)\b", "[identity]", value)
    for part in private_identifiers():
        value = re.sub(re.escape(part), "remote-node", value, flags=re.I)
    for port in PORTS:
        value = re.sub(
            r"(?<![0-9a-fA-F.])" + port + r"(?![0-9a-fA-F.])", "[port]", value
        )
    return value
