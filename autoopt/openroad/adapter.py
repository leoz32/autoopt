"""Local CPU OpenROAD DRT worker experiment for the shared optimizer."""
import hashlib
import os
from pathlib import Path

from . import replay

def propose(params):
    if not isinstance(params, dict) or set(params) != {"tcache_count"}:
        raise ValueError("expected tcache_count, null for default or an allowed integer")
    count = params["tcache_count"]
    if count is None:
        return {"id": "baseline", "hypothesis": "Replay the native routing worker with the reference allocator.",
                "changes": {"tcache_count": None}, "parents": []}
    if type(count) is not int or count not in replay.TCACHE_COUNTS:
        raise ValueError(f"tcache_count must be null or one of {replay.TCACHE_COUNTS}")
    return {"id": f"tcache{count}", "hypothesis": f"Set the glibc per-thread cache to {count} objects per size class and measure worker time.",
            "changes": {"tcache_count": count}, "parents": ["baseline"]}

def candidates():
    return [propose({"tcache_count": count}) for count in (None, 32)]

def provenance():
    replay.validate_inputs()
    return dict(scope=replay.SCOPE, docker_context=os.environ.get("AUTOOPT_DOCKER_CONTEXT", "colima"),
                image_tag=replay.IMAGE, required_image_id=replay.IMAGE_ID, openroad=replay.OPENROAD,
                worker_archive_sha256=replay.ARCHIVE_SHA, reference_markers_sha256=replay.SHA,
                driver_sha256=hashlib.sha256(replay.DRIVER.read_bytes()).hexdigest(),
                launcher_sha256=hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest(),
                threads=2, docker_cpu_quota=2, docker_memory="2g", platform="linux/amd64")

def evaluate(candidate, workdir: Path):
    spec = propose(candidate["changes"])
    if candidate["id"] != spec["id"]:
        raise ValueError("worker candidate ID differs from its allocator setting")
    return replay.run_worker(Path(workdir), spec["changes"]["tcache_count"],
                             os.environ.get("AUTOOPT_DOCKER_CONTEXT", "colima"))
