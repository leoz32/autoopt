"""CUDA CNN full-request archive audit, source contract checks and native host smoke."""
from __future__ import annotations
import csv
import hashlib
import re
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import tempfile

from ...paths import course_root, require_assets

COURSE = course_root()
SYNC = COURSE / "gpu_course_sync_20261122"
PA1 = SYNC / "wsl_home/gpu_course/pa1"
UNIFIED = SYNC / "windows_HP/pa1_submit_build/submission_unified_updated_extracted"
BASE = PA1 / "part1_cuda/results/guide-confirm-h20-20261022/final_t2_eq6_spin_thp"
STAGES = ("file_io", "preprocess", "h2d", "kernel", "d2h", "stream_sync")

def phase_times(path: Path, count: int) -> dict:
    """Align optional per-request phase observations without adding overlapping work."""
    stages = {k: {} for k in STAGES}
    if path.is_file():
        with path.open(newline="") as src:
            for row in csv.DictReader(src):
                k, i, v = row["stage"], int(row["request"]), float(row["ms"])
                if k not in stages or not 0 <= i < count or not math.isfinite(v) or v < 0 or i in stages[k]:
                    raise ValueError("invalid or duplicate phase observation")
                stages[k][i] = v
    return {k: {"observed_requests": len(data), "median_ms": statistics.median(data.values()) if data else None,
                "status": "complete" if len(data) == count else ("partial" if data else "unmeasured")}
            for k,data in stages.items()}

def host_smoke(unified: Path = UNIFIED) -> dict:
    """Compile original argument, data and model handling; stop before cudaGetDeviceCount."""
    source = (unified/"main.cu").read_text()
    cmake = (unified/"CMakeLists.txt").read_text()
    contract = all(f"add_executable({mode} main.cu)" in cmake and f"PRIVATE COURSE_{mode.upper()}=1" in cmake for mode in ("train","infer"))
    if not contract or "std::cout << static_cast<int>(pred[" not in source:
        raise ValueError("unified train/infer contract changed")
    # Keep original train and infer host paths. Remove CUDA-only includes/helper from the
    # local projection, then exit infer immediately before its first device query.
    src = source.replace('#include "fused_h2.cuh"', '#include <cmath>').replace('#include <cuda_runtime.h>', '')
    start,end=src.index("void cuda_check("),src.index("long long parse_i64(")
    src=src[:start]+src[end:]
    train_start=src.index("bool roundtrip_cuda(")
    train_end=src.index("\n}", train_start)+2
    src=src[:train_start]+"bool roundtrip_cuda(std::vector<float>&) { return false; }"+src[train_end:]
    start,end=src.index("    int devices = 0;"),src.index("    } catch (const std::exception& ex)", src.index("    int devices = 0;"))
    src=src[:start]+'    return 0;\n'+src[end:]
    compiler=shutil.which("c++")
    if not compiler:
        raise RuntimeError("C++17 host compiler is required")
    with tempfile.TemporaryDirectory(prefix="pa1-host-") as name:
        tmp=Path(name)
        (tmp/"main.cpp").write_text(src)
        for mode in ("train","infer"):
            subprocess.run([compiler,"-std=c++17",f"-DCOURSE_{mode.upper()}=1","-I",str(unified),
                            str(tmp/"main.cpp"),"-o",str(tmp/mode)],check=True,capture_output=True,timeout=12)
        image, label, model = tmp/"input.f32",tmp/"labels.i32",tmp/"work"
        image.write_bytes(bytes(784*4)); label.write_bytes(struct.pack("<i",2))
        shape=["1","1","28","28","10"]
        train=subprocess.run([tmp/"train",image,label,*shape,model],capture_output=True,timeout=2)
        import os
        env={**os.environ,"COURSE_MODEL_DIR":str(model)}
        infer=subprocess.run([tmp/"infer",image,*shape],env=env,capture_output=True,timeout=2)
        image.write_bytes(b"invalid")
        invalid=subprocess.run([tmp/"infer",image,*shape],env=env,capture_output=True,timeout=2)
        checksum=re.search(r'SHA-256:\s*([0-9a-f]{64})',(unified/"c2_weights.h").read_text())[1]
        produced=hashlib.sha256((model/"model.f32").read_bytes()).hexdigest() if (model/"model.f32").is_file() else None
        guide=json.loads((BASE/"summary.json").read_text())["config"]["weights_sha256"]
        ok=train.returncode==0 and infer.returncode==0 and invalid.returncode!=0 and produced==checksum
    return dict(correct=ok, scope="native C++17 train/checkpoint and infer host validation before the GPU query",
                invalid_shape_bytes_rejected=invalid.returncode!=0, gpu_inference_executed=False,
                produced_weights_sha256=produced, declared_weights_sha256=checksum, guide_weights_sha256=guide,
                matches_guide_weights=produced==guide, host_train_exit=train.returncode, host_infer_exit=infer.returncode,
                train_behavior="installs archived weights; the smoke does not train a new model")

def static_guide(source: Path):
    import re
    code=re.sub(r'/\*.*?\*/|//[^\n]*', '',source.read_text(),flags=re.S)
    tokens=("pread_full", "std::chrono::steady_clock::now()", "request();", "std::memcmp", "cudaStreamSynchronize", "std::sort")
    return {key:key in code for key in tokens}

def smoke():
    require_assets("pa1-basic")
    config=json.loads((BASE/"summary.json").read_text())
    stats,cfg=config["stats"],config["config"]
    with (BASE/"times.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    times=[float(r["ms"]) for r in rows]
    n=len(times)
    if not n or any(int(r["request"])!=i or not math.isfinite(t) or t<=0 for i,(r,t) in enumerate(zip(rows,times))):
        raise ValueError("incomplete request timings")
    image=PA1/"data/processed/t10k-images-idx3-ubyte"
    with image.open("rb") as f: header=struct.unpack(">4I",f.read(16))
    raw=(PA1/"data/processed/t10k-labels-idx1-ubyte").read_bytes()
    pred=(BASE/"predictions.u8").read_bytes()
    matches=sum(i==j for i,j in zip(pred,raw[8:]))
    host=host_smoke()
    source=static_guide(PA1/"part1_cuda/src/guide_bench.cu")
    score=statistics.mean(sorted(times)[:1000])
    ok=(host["correct"] and host["matches_guide_weights"] and all(source.values()) and header==(2051,10000,28,28) and image.stat().st_size==7840016
        and struct.unpack(">2I",raw[:8])==(2049,10000) and len(raw)==10008 and len(pred)==10000 and max(pred)<10
        and matches>=9600 and cfg["accuracy"]==f"{matches}/10000" and cfg["valid"]=="yes" and
        int(cfg["requests_with_wrong_predictions"])==0 and (int(cfg["warmup_requests"]),int(cfg["timed_requests"]),
        int(cfg["fastest_k"]),n)==(100,10000,1000,10000) and abs(score-stats["score_ms_per_10k_fastest_mean"])<=0.00000051)
    return dict(correct=ok, metric=score, unit="ms/10000 images", scope="archived H20 full-request score plus local host-contract smoke",
                counters={"timed_requests":n,"correct_images":matches,"median_ms":statistics.median(times)},
                details={"evidence":"archived H20 timings; fresh native CPU interface checks","cuda_measured_here":False,
                         "host":host,"unified_to_guide_promotion":host["matches_guide_weights"],"static_guide_checks":source,"timer_scope":cfg["timer"],
                         "phase_times":phase_times(BASE/"phases.csv",n),"source":str(BASE.relative_to(COURSE)),
                         "h20_command":"python3 h20_server_pack/run.py pa1 --execute"})

audit = smoke
