"""Resource leases and scope-specific experiment views."""
from contextlib import contextmanager
import fcntl
import json
import os
import socket
import time
import threading
import uuid

from .schemas import RUNS, folder, save
from .ledger import Ledger, lines


def live(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def registry():
    base = RUNS / '.locks'
    base.mkdir(parents=True, exist_ok=True)
    dest = base / 'resource_leases.json'
    with (base / 'leases.guard').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        rows = json.loads(dest.read_text()) if dest.exists() else []
        now = time.time()
        active = [r for r in rows if r.get('renewed_at',r['acquired_at'])+r['ttl_s']>now and
                  (r['host']!=socket.gethostname() or live(r['pid']))]
        yield active
        save(dest, active)


@contextmanager
def lease(resource_id, session_id, purpose, ttl_s=1800, cancel_event=None):
    token = uuid.uuid4().hex
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("resource reservation cancelled")
        with registry() as rows:
            samehost = [r for r in rows if r['host']==socket.gethostname()]
            sims = sum(r['resource_id']=='cyclesim' for r in samehost)
            timer = any(r['resource_id']=='host_wall_timer' for r in samehost)
            capacity = max(1,int(os.getenv('AUTOOPT_SIM_JOBS','2')))
            available = (not timer and sims < capacity) if resource_id=='cyclesim' else (
                        not timer and not sims if resource_id=='host_wall_timer' else
                        all(r['resource_id']!=resource_id for r in samehost))
            if available:
                rows.append(dict(resource_id=resource_id,session_id=session_id,pid=os.getpid(),purpose=purpose,
                                 acquired_at=time.time(),ttl_s=ttl_s,token=token,host=socket.gethostname()))
        if available:
            break
        if cancel_event is None:
            time.sleep(.15)
        else:
            cancel_event.wait(.15)
    stopped=threading.Event()
    def renew():
        while not stopped.wait(max(.1,ttl_s/3)):
            with registry() as active:
                for item in active:
                    if item['token']==token:
                        item['renewed_at']=time.time()
                        break
    heartbeat=threading.Thread(target=renew,daemon=True)
    heartbeat.start()
    try:
        yield
    finally:
        stopped.set()
        heartbeat.join()
        with registry() as rows:
            rows[:] = [r for r in rows if r['token']!=token]


def component_reports(study):
    if study != "paper-exp6-h20-closed-loop":
        return {}
    from ..packed_evidence import read_json
    directory = folder(study)
    reports = {}
    for relative in ("h20-summary.json", "pa2/summary.json"):
        path = directory / relative
        if path.parent.is_symlink():
            continue
        value = read_json(path, None)
        if value is not None:
            reports[relative] = value
    return reports


def interleaved_board(study, session, slot):
    from ..packed_evidence import read_json
    from ..web.evolution import SESSION, evolution, patch
    if slot is not None and not session:raise ValueError("--slot requires --session")
    if not session:
        data=read_json(RUNS/study/"summary.json",{})
        if not data:raise ValueError("study summary unavailable")
        print(f"{data['completed_slots']}/{data['planned_slots']} slots, {data['closed_sessions']}/{data['planned_sessions']} completed sessions")
        print("provider | policy | closed | measured L3 | eligible | L3 geomean | direction hit/tested | automatic measured/triggered")
        for r in data["group_statistics"]:
            if r.get("workload") is not None:continue
            gm=None if r["unestimable"] else r["holdout_speedup"]["geomean"]
            print(r["provider"],r["policy"],r["sessions"],r["completed_holdouts"],r["evaluable_sessions"],
                  "—" if gm is None else f"{gm:.5f}×",f"{r['model_direction_hits']}/{r['model_direction_tested']}",
                  f"{r['automatic_joint_measured']}/{r['automatic_triggered']}",sep=" | ")
        print("Session IDs: <provider>-<workload>-<policy>-s<index>; use --session ID and optional --slot 1..6.")
        return
    match=SESSION.fullmatch(session)
    if not match:raise ValueError("invalid session")
    q={"study":[study],**{key:[value] for key,value in zip(("provider","workload","policy","session"),match.groups())}}
    rows=evolution(read_json,q)["sessions"]
    if len(rows)!=1:raise ValueError("unknown registered session")
    r=rows[0]
    print(r["id"],"seal:",r["seal_artifact"],"winner:",r["winner_sha"],"L3:",r["holdout_speedup"])
    if r["holdout_evidence"]:print("L3 candidate:",r["holdout_evidence"],"L3 reference:",r["holdout_ref"])
    print("slot | status | origin | best L1 | charged eval s | active wall s | trial")
    for p in r["points"]:
        print(*(p[k] for k in ("slot","status","origin","best_l1_speedup","eval_s","elapsed_s","artifact")),sep=" | ")
    if slot is not None:
        detail=patch(read_json,{"study":[study],"session":[session],"slot":[str(slot)]})
        print(json.dumps(detail,ensure_ascii=False,indent=2))


def board(study,session=None,slot=None):
    from ..web.evolution import INTERLEAVED
    if study==INTERLEAVED:return interleaved_board(study,session,slot)
    if session is not None or slot is not None:raise ValueError("slot selection requires the interleaved open-evolution study")
    from collections import defaultdict, Counter
    groups = defaultdict(list)
    ledger = Ledger(study)
    for r in ledger.records():
        cond = r['applicable_conditions']
        groups[(r['task_id'],cond['slice_id'],r['fidelity'],str(cond['resource_budget']),
                r['observation'].get('scope'),r['observation'].get('unit'))].append(r)
    for key, rows in groups.items():
        print(' | '.join(map(str,key)))
        for r in sorted(rows,key=lambda r:(not r['observation']['correct'],r['observation'].get('metric') is None,r['observation'].get('metric') or 0)):
            print('  ',r['candidate_id'],r['observation'].get('metric'),r['outcome_class'],r['speedup'])
        passed = [r for r in rows if r['observation']['correct'] and r['observation'].get('metric') is not None]
        if passed:
            print('  best:',min(passed,key=lambda r:r['observation']['metric'])['candidate_id'])
    print('decision events:', dict(Counter(r.get('action') or r.get('step') or r.get('status') or 'recorded' for r in lines(ledger.events))))
    summary = folder(study)/'summary.json'
    if summary.exists():
        data=json.loads(summary.read_text())
        report_rows = data.get('board_rows', [])
        if isinstance(data.get('holdout'),dict) and 'matrix' in data:
            display(report_rows, [
                ('L1, 200 images', 'rung', 'L1', ('candidate', 'state', 'cycles/image', 'issued_idiv', 'l1_miss_sectors')),
                ('L2, 2×2 validation', 'rung', 'L2', ('cell', 'candidate', 'cycles/image')),
                ('Policy handoff', '', '', ('policy', 'slots', 'duplicate_slots', 'best_L1', 'cold_s_to_shared_best')),
                ('L3, sealed holdout', 'rung', 'L3', ('candidate', 'cycles/image', 'accuracy')),
            ])
            print('L2 interaction savings (cycles/image):', data['matrix']['interaction_savings_cycles_per_image'])
            h = data['holdout']
            print(f"L3 winner {h['winner']}, savings {h['savings_percent']:.3f}%, "
                  f"speedup {h['speedup']:.4f}×, distinct baseline and winner: {h['distinct_AB']}")
        elif 'policies' in data and 'rankings' in data and 'docker_ready' in data:
            display(report_rows, [
                ('L1 snapshot and L2 process replay (ms)', '', '', ('candidate', 'pure_search_ms', 'with_prep_ms', 'pure_search_ms_rank', 'with_prep_ms_rank', 'L2_process_ms')),
                ('High-fidelity verification policies', '', '', ('strategy', 'promoted', 'false_promotion_rate', 'population_false_rejection_rate_bounds', 'best_paired_process_speedup', 'evaluation_wall_s')),
            ])
            print('Native worker available:', data['docker_ready'], 'Stage 06 measured:', data['stage06_measured'])
        else:
            for row in report_rows:
                print(json.dumps(row,ensure_ascii=False))
        if not report_rows:
            for key in ('scope', 'coverage', 'aggregate', 'steps'):
                if key in data:
                    print(key, json.dumps(data[key],ensure_ascii=False))
        print('summary:',summary)
    for source, report in component_reports(study).items():
        print(source, json.dumps(report,ensure_ascii=False))
    with registry() as rows:
        print('resource leases:',json.dumps(rows, ensure_ascii=False))


def display(rows, sections):
    def format_value(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return f'{value:.4f}'
        if isinstance(value, list):
            return ', '.join(format_value(item) for item in value)
        return str(value)

    for title, key, match, fields in sections:
        print(title)
        print('  ' + ' | '.join(fields))
        for row in rows:
            if fields[0] in row and (not key or row.get(key) == match):
                print('  ' + ' | '.join(format_value(row.get(field)) for field in fields))
