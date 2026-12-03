"""Data shared by patch generation, planning and measurement."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass
class Observation:
    correct: bool
    metric: float | None
    unit: str
    scope: str
    counters: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def data(self):
        return asdict(self)

import math
import os
import re
import tempfile


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,119}', value):
        raise ValueError(f'invalid identifier {value!r}')
    return value


def folder(study):
    return RUNS / name(study)


def card(task):
    return json.loads((ROOT / 'tasks' / (name(task) + '.json')).read_text())


def save(path, data):
    if path.is_relative_to(RUNS):
        from .privacy import clean
        data=clean(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            json.dump(data, fp, ensure_ascii=False, allow_nan=False, indent=2)
            fp.write('\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


@dataclass
class Hypothesis:
    bottleneck: str
    f: float
    local_speedup: float
    expected_counter: str
    falsification_rule: str

    def __post_init__(self):
        if not 0 <= self.f <= 1 or not math.isfinite(self.local_speedup) or self.local_speedup <= 0:
            raise ValueError('invalid coverage fraction or speedup')
        if not self.bottleneck or not self.falsification_rule:
            raise ValueError('missing bottleneck or falsification rule')

    @property
    def amdahl_saving_fraction(self):
        return self.f * (1 - 1 / self.local_speedup)


@dataclass
class TrialRecord:
    task_id: str
    study: str
    session: str
    candidate_id: str
    parent_sha: str
    patch_sha: str
    layer: str
    mechanism_tag: str
    hypothesis: dict
    falsification_rule: str
    applicable_conditions: dict
    fidelity: str
    observation: dict
    speedup: float | None
    outcome_class: str
    wall_cost_s: float
    time: float
    physical_key: str
    reference_key: str | None

@dataclass(frozen=True)
class ProfileOverlay:
    """A named projection over a course task and its permitted measurements."""
    name: str
    task: str
    metric: str
    direction: str
    gates: dict
    layers: list
    resource_scaled: bool
    slices: dict
    budget_s: float
    max_steps: int
    audit_fraction: float
    rules: list
