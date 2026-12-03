"""Check which DRT implementation actually executed, independently of its label."""
import re


def counters(log, prefix):
    line = next((line for line in reversed(log.splitlines()) if line.startswith(prefix + " ")), "")
    return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}


def route_mechanism(log, mode, variant):
    drt = counters(log, "PA2_DRT")
    bundle = counters(log, "PA2_BUNDLE")
    if mode == "cpu":
        valid = (drt.get("accepted", 0) == 0 and drt.get("proposed", 0) == 0
                 and drt.get("api_errors", 0) == 0 and bundle.get("groups", 0) == 0)
    else:
        valid = drt.get("accepted", 0) > 0 and drt.get("api_errors") == 0
        if variant == "packed":
            valid = valid and bundle.get("groups", 0) > 0 and bundle.get("failures") == 0
        else:
            valid = valid and bundle.get("groups", 0) == 0
    return drt, bundle, valid
