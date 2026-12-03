"""Run the fused c2 MNIST model with the NutShellGPU cycle simulator."""
import argparse
import fcntl
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
if not __package__ or __package__ == "pa1":
    sys.path.insert(0, str(HERE.parents[1]))
from autoopt.paths import course_path, require_assets

SYNC = course_path('gpu_course_sync_20261122')
ROOT = SYNC / 'wsl_home/gpu_course'
SIM = ROOT / 'nutshellgpu/NutShellGPU_sim'
MODS = ROOT / 'pa1/part2_nutshellgpu/sim_mods'
TOOLCHAIN = ROOT / 'nutshellgpu/toolchain'
MODEL = ROOT / 'pa1/models/artifacts'
DATA = ROOT / 'pa1/data/processed'
EVIDENCE = SYNC / 'box_evidence/phase2_evidence_final/runs/control_original_full10k'
MANIFEST = SYNC / 'windows_HP/agent-tools/pa1_fixed_budget_evidence_20261111/manifest.json'
FLAGS = ['-std=c++17', '-O2', '-frounding-math', '-ffp-contract=off', '-fno-strict-aliasing']
INPUTS = (MODEL / 'mnist_c2.f32', MODEL / 'c2_reference_predictions.u8',
          MODEL / 'c2_reference_logits.f32', DATA / 'test_images.u8', DATA / 'test_labels.u8')
CORE_FILES = sorted(p for p in SIM.rglob('*.hpp') if p.parent.name in {'isa','func','timing'})
CORE_FILES.extend([SIM / 'func/func_sim.cpp', SIM / 'timing/cycle_sim.cpp'])
TRANSPORT = MODS / 'ntsim_c.cpp'
# Same launch ABI as the archived 16-NSM baseline. Only the sampler's batch length differs.
BATCH = 2000
THREADS = 416
SMEM_PER_CTA = 22032


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_count():
    n = int(os.environ.get('PA1_SAMPLES', '120'))
    if not 1 <= n <= 10000:
        raise ValueError('PA1_SAMPLES must be in [1, 10000]')
    return n


def propose(params):
    if not isinstance(params, dict) or set(params) - {'fc_shift', 'smem_kib'}:
        raise ValueError('supported CycleSim parameters are fc_shift and smem_kib')
    shift, shared = params.get('fc_shift', False), params.get('smem_kib', 48)
    if type(shift) is not bool or type(shared) is not int or shared not in {24, 32, 40, 44, 48, 56}:
        raise ValueError('fc_shift must be boolean; smem_kib must be one of 24,32,40,44,48,56')
    parts, hypotheses = [], []
    if shift:
        parts.append('fc_shift')
        hypotheses.append('Replace division by 16 in both fully connected coordinate calculations with logical shifts to reduce stalls.')
    if shared != 48:
        parts.append(f'smem{shared}')
        hypotheses.append(f'Allocate {shared} KiB of the 64 KiB budget to shared memory and measure L1 capacity and CTA residency.')
    return {'id': '_'.join(parts) or 'baseline', 'parents': parts if len(parts) == 2 else (['baseline'] if parts else []),
            'changes': {'fc_shift': shift, 'smem_kib': shared},
            'hypothesis': ' '.join(hypotheses) or 'Archived fused c2 with 16 SMs, 48 KiB shared memory and 16 KiB L1.'}


def candidates():
    return [propose({'fc_shift': shift, 'smem_kib': kib})
            for kib in (48, 44) for shift in (False, True)]


def compiler_identity():
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if compiler is None:
        raise RuntimeError('C++17 compiler not found; set CXX')
    version = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
    return {'path': compiler, 'version': version, 'flags': FLAGS, 'host_arch': platform.machine()}


def provenance():
    files = [*CORE_FILES, TRANSPORT, MODS / 'ntsession_ext.py', MODS / 'ntcc_ext.py', TOOLCHAIN / 'ntasm.py',
             EVIDENCE / 'c2f.ntcu', EVIDENCE / 'compiled/c2f.ntas', MANIFEST, *INPUTS]
    require_assets("pa1-contest", files)
    hashes = {str(p.relative_to(SYNC)): sha(p) for p in files}
    locked = json.loads(MANIFEST.read_text())['files']
    for p in (*INPUTS, *CORE_FILES):
        if hashes[str(p.relative_to(SYNC))] != locked[str(p.relative_to(ROOT))]:
            raise ValueError(f'reference baseline digest mismatch: {p.name}')
    return {'files_sha256': hashes, 'adapter_sha256': sha(Path(__file__)), 'compiler': compiler_identity(),
            'samples': sample_count(), 'offset': 0, 'max_batch': BATCH, 'grid_target': 30,
            'threads_per_cta': THREADS, 'smem_per_cta': SMEM_PER_CTA, 'nsms': 16,
            'l1_plus_smem_bytes_per_nsm': 65536, 'oracle': 'reference logits atol=rtol=1e-4 and exact predictions'}


def build_simulator():
    # The appended call serializes existing counters after a completed launch.
    # The functional, timing and ISA source files are compiled verbatim.
    anchor = 'std::string reason=error==ERR_DEADLOCK?"budget":"completed";'
    source = TRANSPORT.read_text()
    if source.count(anchor) != 1:
        raise ValueError('unrecognized simulator transport')
    source = source.replace(anchor, anchor + '\n                        if(!error) cycle->output_stats_json("stats.json");')
    compiler = compiler_identity()
    material = [source, *(sha(p) for p in CORE_FILES), compiler]
    digest = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / f'course-autoopt-pa1-{os.getuid()}' / digest
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / 'ntsim'
    with (cache / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            instrumented = cache / 'transport.cpp'
            instrumented.write_text(source)
            temp = cache / 'ntsim.part'
            subprocess.run([compiler['path'], *FLAGS, '-I', str(SIM), str(instrumented),
                            str(SIM / 'func/func_sim.cpp'), str(SIM / 'timing/cycle_sim.cpp'),
                            '-o', str(temp)], check=True)
            temp.replace(binary)
    return binary


def prepare_kernel(shift, work):
    from ntcc_ext import compile_file

    source = (EVIDENCE / 'c2f.ntcu').read_text()
    if shift:
        # In the two FC blocks, %2 is the nonnegative, clamped thread index.
        # The immediately following MOV32I kills %1, so replacing the divisor is local.
        pattern = '"MOV32I %1, 16, 0;"\n        "IDIV %12, %2, %1, 0, 0;"\n        "MOV32I'
        if source.count(pattern) != 2:
            raise ValueError('unexpected FC coordinate instruction pattern')
        source = source.replace(pattern, pattern.replace('16, 0;', '4, 0;').replace('IDIV', 'SHR'))
    source_path = work / 'c2f.ntcu'
    source_path.write_text(source)
    module = compile_file(source_path, work / 'c2f')
    if not shift and sha(work / 'c2f.ntas') != sha(EVIDENCE / 'compiled/c2f.ntas'):
        raise ValueError('compiled baseline differs from archived instructions')
    return module


def packed_weights():
    # The fused program uses FC weights in [s,p,j] order, with training weights
    # stored as [j,p,s]. Permute raw 4-byte words without float conversion.
    raw = (MODEL / 'mnist_c2.f32').read_bytes()
    words = [raw[i:i+4] for i in range(0, len(raw), 4)]
    if len(words) != 2930:
        raise ValueError('unexpected c2 model dimensions')
    offset = 2*25 + 2 + 4*2*9 + 4 + 8*4*9 + 8
    for inputs, outputs, partials in [(128, 16, 16), (16, 16, 4), (16, 10, 4)]:
        steps = inputs // partials
        count = inputs * outputs
        words[offset:offset+count] = [words[offset + j*inputs + p*steps + s]
                                     for s in range(steps) for p in range(partials) for j in range(outputs)]
        offset += count + outputs
    return b''.join(words)


def run_worker(params, work):
    # All path and environment changes below are isolated in the worker process.
    sys.path[:0] = [str(MODS), str(TOOLCHAIN)]
    from ntsession_ext import ExtSession

    class MeasuredSession(ExtSession):
        def _receive(self):
            response = super()._receive()
            if 'n_nsm' in response:
                self.hardware = response
            return response

    n = sample_count()
    module = prepare_kernel(params['fc_shift'], work)
    binary = build_simulator()
    kib = params['smem_kib']
    os.environ['NTSIM_C_SMEM'] = str(kib * 1024)
    labels = (DATA / 'test_labels.u8').read_bytes()[:n]
    images = (DATA / 'test_images.u8').read_bytes()[:n * 784]
    reference = (MODEL / 'c2_reference_predictions.u8').read_bytes()[:n]
    ref_logits = struct.unpack(f'<{n*10}f', (MODEL / 'c2_reference_logits.f32').read_bytes()[:n*40])
    table = struct.pack('<256f', *(i/255 for i in range(256)))
    weights = packed_weights()
    predicted = []
    logit_bytes = bytearray()
    cycles, instructions = [], []
    batches = []
    for offset in range(0, n, BATCH):
        count = min(n-offset, BATCH)
        per_cta = (count + 29) // 30
        grid = (count + per_cta - 1) // per_cta
        with MeasuredSession(binary, 'cycle', module) as session:
            hw = session.hardware
            if (hw['n_nsm'], hw['smem_size'], hw['l1d_size']) != (16, kib*1024, (64-kib)*1024):
                raise ValueError(f'configuration mismatch: {hw}')
            gw = session.upload(weights)
            gl = session.malloc(count*40)
            gp = session.malloc(count*4)
            gt = session.upload(table)
            gx = session.upload(images[offset*784:(offset+count)*784])
            session.launch(0, grid, THREADS,
                           dict(input=gx, weight=gw, logits=gl, pred=gp, batch=per_cta, total=count, table=gt),
                           smem=SMEM_PER_CTA)
            event = session.run()
            logit_bytes.extend(session.download(gl, count*40))
            predicted.extend(struct.unpack(f'<{count}i', session.download(gp, count*4)))
        stats_path = work / f'stats_{offset}.json'
        (work / 'stats.json').replace(stats_path)
        stats = json.loads(stats_path.read_text())
        if stats['cycles'] != event['cycles'] or event['cycles'] <= 0 or stats['instructions'] <= 0:
            raise ValueError('invalid simulation counters')
        cycles.append(stats['cycles'])
        instructions.append(stats['instructions'])
        batches.append({'offset': offset, 'count': count, 'grid': grid, 'images_per_cta': per_cta,
                        'stats_file': stats_path.name, 'l1_hits': stats['l1_hits'], 'l1_miss_sectors': stats['l1_miss_sectors'],
                        'issued_idiv': stats['inst_issued'].get('IDIV', 0)})
    logits = struct.unpack(f'<{10*n}f', logit_bytes)
    correct_labels = sum(p == y for p, y in zip(predicted, labels))
    checks = {'exact_reference_predictions': predicted == list(reference),
              'own_argmax': all(p == max(range(10), key=lambda c: logits[i*10+c]) for i,p in enumerate(predicted)),
              'logits_close': all(abs(x-y) <= 1e-4 + 1e-4*abs(y) for x,y in zip(logits, ref_logits))}
    if n == 10000:
        checks['course_accuracy'] = correct_labels >= 9600
    (work / 'logits.f32').write_bytes(logit_bytes)
    if all(0 <= p <= 255 for p in predicted):
        (work / 'predictions.u8').write_bytes(bytes(predicted))
    scope = f'c2/MNIST-test[0:{n}]/cold-cycle-sim/16NSM/maxbatch2000/grid30'
    return {'correct': all(checks.values()), 'metric': sum(cycles)/n, 'unit': 'cycles/image', 'scope': scope,
            'details': {'sample_count': n, 'correct_labels': correct_labels, 'accuracy': correct_labels/n, 'checks': checks,
                        'max_abs_logit_error': max(abs(x-y) for x,y in zip(logits,ref_logits)),
                        'batch_cycles': cycles, 'instructions': sum(instructions), 'batches': batches,
                        'shared_kib': kib, 'l1_kib': 64-kib, 'kernel_sha256': sha(work/'c2f.ntas'),
                        'sim_binary_sha256': sha(binary), 'simulator_nsms': hw['n_nsm'],
                        'resident_ctas_shared_memory_limit': (kib*1024)//SMEM_PER_CTA}}


def evaluate(candidate, workdir):
    provenance()
    canonical = propose(candidate['changes'])
    if canonical['id'] != candidate['id']:
        raise ValueError('candidate id and parameters disagree')
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                             json.dumps(canonical['changes'])], cwd=work, check=True, text=True,
                            stdout=subprocess.PIPE, timeout=3600)
    return json.loads(result.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--candidate', default='baseline')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.worker:
        result = run_worker(propose(json.loads(args.worker))['changes'], Path.cwd())
    else:
        if args.out is None:
            parser.error('--out is required')
        candidate = next((x for x in candidates() if x['id'] == args.candidate), None)
        if candidate is None:
            parser.error('unknown candidate')
        result = evaluate(candidate, args.out)
    print(json.dumps(result, ensure_ascii=False))
