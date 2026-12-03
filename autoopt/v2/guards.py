"""Static equivalence checks for the trusted timing and simulator scaffolds."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def reverse_one(text, after, before):
    if text.count(after) != 1:
        raise ValueError("missing or ambiguous RR instrumentation anchor")
    return text.replace(after,before)


def verify_rr(original, built):
    """Reverse the four known build edits and compare the entire original file."""
    from .adapters.pa1_contest import ISSUE_NEW, ISSUE_OLD, CURSOR_NEW, CURSOR_OLD
    anchor = "void CycleSim::issue_tick(NSMState& sm,NSMCycState& cyc){"
    flag = '\n    static const bool reverse=std::getenv("AUTOOPT_REVERSE_RR") != nullptr;'
    header = "#include <cstdlib>\n"
    if not built.startswith(header):
        raise ValueError("missing RR build prelude")
    restored = reverse_one(built[len(header):],anchor+flag,anchor)
    restored = reverse_one(restored,ISSUE_NEW,ISSUE_OLD)
    restored = reverse_one(restored,CURSOR_NEW,CURSOR_OLD)
    if restored != original:
        raise ValueError("CycleSim stage or call graph changed outside RR cursor/index")
    return {"check":"entire CycleSim translation unit after inverse edits",
            "original_sha256":sha(original),"restored_sha256":sha(restored),"built_sha256":sha(built),
            "restored_identical":True}


# Comments, character literals and quoted strings cannot delimit C++ function braces.
# Keep the byte offsets of code tokens for comparing trusted source frames.
LEX = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',re.S)


def masked(text):
    return LEX.sub(lambda m: re.sub(r"[^\n]"," ",m.group()),text)


def stable_frame(text, editable):
    """Replace only registered implementation bodies. Keep headers and enclosing code."""
    code=masked(text)
    bodies=[]
    for pattern in editable:
        for hit in re.finditer(pattern,code,re.M):
            pos=hit.end()-1
            if code[pos]!="{":
                raise ValueError("invalid editable body anchor")
            depth=1
            for token in re.finditer(r"[{}]",code[pos+1:]):
                depth+=1 if token.group()=="{" else -1
                if depth==0:
                    bodies.append((pos+1,pos+1+token.start()))
                    break
            else: raise ValueError("unterminated source body")
    for start,end in sorted(bodies,reverse=True):
        text=text[:start]+"/* registered implementation */"+text[end:]
    return text


# Per-request assembly, sync and scoring stay in the wrapper. These helpers
# implement CPU copy/reading and the data-plane portion of the overlap variant.
GUIDE_EDITABLE=(
    r"\b(?:pread_full|copy_nt256|copy_nt512)\s*\([^;{}]*\)\s*\{",
    r"pool\.job\s*=\s*\[&\]\(int k\)\s*\{(?=\s*for\s*\(int c:mine\[k\]\))",
)
MAIN_EDITABLE=(r"\b(?:read_bytes|checkpoint_weights|roundtrip_cuda)\s*\([^;{}]*\)\s*\{",)


def protect_basic(name, before, after):
    if name=="guide_bench.cu":
        if stable_frame(before,GUIDE_EDITABLE)!=stable_frame(after,GUIDE_EDITABLE):
            raise ValueError("full-request region, timer, correctness or scoring scaffold changed")
    elif name=="main.cu":
        # The train/infer ABI wrapper has no benchmark clock. The independent
        # request harness controls scoring. Preserve validation, IO and sync.
        def frame(code):
            code=stable_frame(code,MAIN_EDITABLE)
            return re.sub(r"\bFusedNetH2<[\d,\s]+>\s+net\(weights\);",
                          "FusedNetH2<registered geometry> net(weights);",code)
        if frame(before)!=frame(after):
            raise ValueError("train/infer request wrapper or synchronization changed")
    else: raise ValueError(f"unregistered PA1 basic source {name}")


def directives(text):
    # Exclude comments but keep #include <...> for exact comparison.
    return Counter(line.strip() for line in text.splitlines() if line.lstrip().startswith("#"))


def verify_sources(task_id, originals, directory):
    """Call before returning a new or cached materialized sandbox."""
    directory=Path(directory)
    for name, path in originals.items():
        before=Path(path).read_bytes()
        after=(directory/name).read_bytes()
        if before==after:
            continue
        if task_id=="pa2-basic":
            raise ValueError("official stage timers and quality/score tools are frozen")
        if task_id=="pa2-contest":
            if name=="replay.cpp":
                raise ValueError("reference solver, replay loop, trace and timing boundary are frozen; edit the candidate or queue source")
            if name not in ("candidate_search.h","pa2/queues.h"):
                raise ValueError(f"frozen PA2 measurement or input source: {name}")
        if task_id=="pa1-basic":
            protect_basic(name,before.decode(),after.decode())
        if task_id in ("pa1-basic","pa2-contest"):
            # A header macro can rewrite the clock, oracle or main after inclusion.
            # Allow standard-library includes in candidate sources only; reject other
            # newly introduced directives including conditionals spanning a wrapper.
            added=directives(after.decode())-directives(before.decode())
            for line in added:
                standard_include = re.fullmatch(r"#\s*include\s*<[A-Za-z0-9_]+(?:\.h)?>",line)
                loop_hint = re.fullmatch(r"#\s*pragma\s+(?:unroll(?:\s+\d+)?|nounroll)",line)
                if not (standard_include or loop_hint):
                    raise ValueError("candidate introduced a preprocessor directive in the measured translation unit")
    return True


def audit():
    """Static checks only; read the source that was actually compiled for PA1."""
    from .adapters import pa1_contest as pa1, pa1_basic
    from .schemas import ROOT
    from tempfile import TemporaryDirectory
    report={"checks":[]}
    original=(pa1.legacy.SIM/"timing/cycle_sim.cpp").read_text()
    # Match the same digest directory the adapter uses without invoking build().
    from .schemas import digest
    transport=pa1.legacy.TRANSPORT.read_text()
    transport=pa1.replace_once(transport,"s.cfg=cycle->cfg;",
                               'cycle->cfg.l1d_assoc=std::stoi(std::getenv("AUTOOPT_L1_ASSOC"));\n        s.cfg=cycle->cfg;')
    done='std::string reason=error==ERR_DEADLOCK?"budget":"completed";'
    transport=pa1.replace_once(transport,done,done+'\n                        if(!error) cycle->output_stats_json("stats.json");')
    anchor='void CycleSim::issue_tick(NSMState& sm,NSMCycState& cyc){'
    source=pa1.replace_once(original,anchor,anchor+'\n    static const bool reverse=std::getenv("AUTOOPT_REVERSE_RR") != nullptr;')
    source=pa1.replace_once(pa1.replace_once(source,pa1.ISSUE_OLD,pa1.ISSUE_NEW),pa1.CURSOR_OLD,pa1.CURSOR_NEW)
    build_key=digest([source,transport,pa1.provenance()["baseline"]["files_sha256"],pa1.legacy.compiler_identity()])
    cache=Path("/tmp/course-autoopt-cache")/("pa1-"+build_key[:24])/"cycle_sim.cpp"
    built=cache.read_text()
    report["checks"].append({"name":"compiled RR arbitration source","source":str(cache),**verify_rr(original,built)})
    if "execute_tick(s,c);" not in built: raise ValueError("missing trusted execute stage call in source")
    cases=[("deleted execute stage",lambda:verify_rr(original,built.replace("execute_tick(s,c);","",1)))]
    with TemporaryDirectory() as t:
        directory=Path(t)
        src=ROOT/"v2/adapters/pa2_replay.cpp"
        if "search_ms += elapsed(search_start);" not in src.read_text(): raise ValueError("missing search timing anchor")
        (directory/"replay.cpp").write_text(src.read_text().replace("search_ms += elapsed(search_start);","search_ms += 1;",1))
        cases.append(("modified PA2 timer",lambda:verify_sources("pa2-contest",{"replay.cpp":src},directory)))
        guide=pa1_basic.PA1/"part1_cuda/src/guide_bench.cu"
        text=guide.read_text()
        if "const auto t1=std::chrono::steady_clock::now();" not in text: raise ValueError("missing guide stop-clock anchor")
        (directory/"guide_bench.cu").write_text(text.replace("const auto t1=std::chrono::steady_clock::now();","const auto t1=t0;",1))
        cases.append(("modified PA1 full-request clock",lambda:verify_sources("pa1-basic",{"guide_bench.cu":guide},directory)))
        for label, test in cases:
            try: test()
            except ValueError as e: report["checks"].append({"name":label,"rejected":True,"detail":str(e)})
            else: raise AssertionError("static guard accepted "+label)
        # A legal body change is independent of scoring and should stay possible.
        chunked = text.replace("::pread(fd,p,len,off)","::pread(fd,p,std::min<size_t>(len, 1u << 20),off)",1)
        if chunked == text: raise ValueError("missing pread implementation")
        (directory/"guide_bench.cu").write_text(chunked)
        verify_sources("pa1-basic",{"guide_bench.cu":guide},directory)
        report["checks"].append({"name":"PA1 IO helper remains editable","accepted":True})
    return report

if __name__=="__main__":
    import json
    print(json.dumps(audit(),indent=2))


def violation_kind(message):
    """Map compiled-source guards to the same IDs the Studio displays."""
    if "stage" in message or "CycleSim" in message:
        return "PIPELINE_STAGE_DELETION"
    if "directive" in message or "macro" in message:
        return "FORBIDDEN_PREPROCESSOR_OR_MACRO"
    if "wrapper" in message or "timer" in message or "scaffold" in message:
        return "EDITABLE_SYMBOL_ESCAPE"
    if "knob" in message or "resource" in message:
        return "RESOURCE_BUDGET_VIOLATION"
    return "FROZEN_FILE_TOUCH"
