"""Exercise the fifth study and its published code changes without dispatching a model."""
import json
from urllib.parse import urlencode
from urllib.request import urlopen

from .check_http import live_server
from .evolution import INTERLEAVED, STUDIES


def check(base):
    def get(endpoint, **query):
        url = base + endpoint + ("?" + urlencode(query) if query else "")
        with urlopen(url, timeout=45) as response:
            assert response.status == 200
            return json.load(response)

    default = get("/api/evolution")
    assert default["study"] == next(iter(STUDIES)) and set(STUDIES) <= set(default["studies"])
    data = get("/api/evolution", study=INTERLEAVED)
    assert len(data["sessions"]) == 108 and data["planned_slots"] == 6
    sessions = data["sessions"]
    sealed = 0
    observed = 0
    for session in sessions:
        points = session["points"]
        assert [p["slot"] for p in points] == list(range(1, len(points) + 1))
        assert len(points) <= 6
        for field in ("eval_s", "elapsed_s"):
            values = [p[field] for p in points]
            assert all(v >= 0 for v in values) and values == sorted(values)
        if session["finished"]:
            assert len(points) == 6 and session["sealed"] and session["winner_sha"]
            assert session["holdout_evidence"] and session["holdout_ref"]
            sealed += 1
        observed += len(points)
    coverage = data["coverage"]
    if coverage["closed_sessions"] == coverage["planned_sessions"]:
        assert sealed == coverage["planned_sessions"] and observed == coverage["planned_slots"]
    source = None
    for session in sessions:
        for p in session["points"]:
            if not p["candidate_sha"] or not p["parent_sha"]:
                continue
            d = get("/api/evolution/patch", study=INTERLEAVED, session=session["id"], slot=p["slot"])
            assert d["available"] and (d["parent_sha"], d["candidate_sha"]) == (p["parent_sha"], p["candidate_sha"])
            assert d["source_visibility"] in ("full", "delta", "fingerprint")
            q = {k: session[k] for k in ("provider","workload","policy","session")}
            selected = get("/api/evolution", study=INTERLEAVED, **q)
            assert [r["id"] for r in selected["sessions"]] == [session["id"]]
            if d["source_diff"]:
                source = (session["id"], p["slot"], d["source_visibility"])
                break
        if source:
            break
    assert source, "expected at least one published source change"
    from collections import Counter
    statuses = Counter(p["status"] for s in sessions for p in s["points"])
    assert any("failed" in k for k in statuses) and observed
    return {"registered_sessions": len(sessions), "observed_slots": observed, "slot_status": dict(statuses),
            "sealed_sessions_verified": sealed, "source_diff_checked": source, "studies": len(data["studies"])}


if __name__ == "__main__":
    with live_server() as address:
        print(json.dumps(check(address), ensure_ascii=False))
