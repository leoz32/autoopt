"""Materialize the fixed-c2 unified ABI candidate, keeping its W8pc source intact."""
import hashlib
import json
from pathlib import Path
import shutil
import struct

ID = "unified-c2-canonical-fp16"
PIN = json.loads(Path(__file__).with_name("canonical-source.json").read_text())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def create(base, pa1, destination):
    guide = pa1 / "part1_cuda/src"
    for path, group in ((base,"base"), (guide,"guide")):
        for name, digest in PIN[group].items():
            if sha((path/name).read_bytes()) != digest:
                raise ValueError(f"unrecognized {group} source {name}; this is a pinned candidate")
    weights=(pa1/"models/artifacts/mnist_c2.f32").read_bytes()
    if len(weights)!=2930*4 or sha(weights)!=PIN["weight_sha256"]:
        raise ValueError("candidate requires the canonical 2930 float32 weights")
    destination.mkdir(parents=True,exist_ok=False)
    for name in PIN["base"]:
        if name!="c2_weights.h":
            shutil.copyfile(base/name,destination/name)
    words=[f"0x{v:08x}u" for (v,) in struct.iter_unpack("<I",weights)]
    header = ["#pragma once","#include <cstdint>",f"// SHA-256: {sha(weights)}",
              f'inline constexpr char kC2WeightsSha256[] = "{sha(weights)}";',
              "inline constexpr int kC2ParamCount = 2930;",
              "static const std::uint32_t kC2WeightBits[kC2ParamCount] = {"]
    header += ["    "+", ".join(words[i:i+8])+"," for i in range(0,len(words),8)]
    (destination/"c2_weights.h").write_text("\n".join([*header,"};",""]))
    sources={n:sha((destination/n).read_bytes()) for n in sorted(PIN["base"])}
    fingerprint=sha(json.dumps(sources,sort_keys=True,separators=(",",":")).encode())
    if fingerprint!=PIN["expected_candidate_sha256"]:
        raise ValueError("generated candidate differs from the host-verified implementation")
    return {"candidate_id":ID,"source_sha256":sources,"weights_sha256":sha(weights),
            "candidate_sha256":fingerprint}
