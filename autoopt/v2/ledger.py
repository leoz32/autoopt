"""Append-only observations and a separate session decision history."""
import fcntl
import json
import os
from pathlib import Path
import time

from .schemas import folder, digest


def append(path, obj):
    from .privacy import clean
    obj=clean(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        fp.flush()
        os.fsync(fp.fileno())


def lines(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as fp:
        fcntl.flock(fp, fcntl.LOCK_SH)
        return [json.loads(s) for s in fp if s.strip()]


class Ledger:
    def __init__(self, study):
        self.path = folder(study) / 'ledger.jsonl'
        self.events = folder(study) / 'decisions.jsonl'

    def records(self):
        return lines(self.path)

    def event(self, action, **kwargs):
        append(self.events, {'action': action, 'time': time.time(), **kwargs})

    def exact(self, physical_key):
        return next((r for r in self.records() if r['physical_key'] == physical_key), None)

    def retrieve_context(self, task_id, current_slice, profile_summary, mode='full'):
        if mode not in ('score_only','full'):
            raise ValueError('unsupported memory mode')
        rows = [r for r in self.records() if r['task_id']==task_id and r['fidelity']!='L3']
        def rank(r):
            c = r['applicable_conditions']
            return (c['slice_id']==current_slice,
                    sum(c.get(k)==v for k,v in profile_summary.items()),r['time'])
        rows.sort(key=rank, reverse=True)
        if mode == 'score_only':
            # Mixed-fidelity rankings would disclose different workloads as if comparable.
            rows=[r for r in rows if r['applicable_conditions']['slice_id']==current_slice and
                  all(r['applicable_conditions'].get(k)==v for k,v in profile_summary.items()
                      if k in ('resource_budget','working_set_desc','fidelity'))]
            return [{'candidate_id':r['candidate_id'], 'layer':r['layer'],
                     'score':r['observation'].get('metric') if r['observation'].get('correct') else None} for r in rows]
        unresolved = [e for e in lines(self.events) if e['action']=='proposal' and e.get('task_id')==task_id
                      and not any(r['candidate_id']==e.get('candidate_id') for r in rows)]
        return {'records':rows,'open_hypotheses':unresolved}

    def repeated_mechanism(self, task, layer, tag, slice_id, conditions):
        return next((r for r in reversed(self.records()) if r['task_id']==task and
                     r['layer']==layer and r['mechanism_tag']==tag and
                     r['applicable_conditions']['slice_id']==slice_id and
                     all(r['applicable_conditions'].get(k)==v for k,v in conditions.items())),None)


def retrieve_context(task_id, current_slice, profile_summary, mode='full', *, study):
    return Ledger(study).retrieve_context(task_id,current_slice,profile_summary,mode)
