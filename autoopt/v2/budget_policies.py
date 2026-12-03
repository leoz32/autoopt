"""Budgeted policies use only evidence available before the next rung."""
import math
import random

POLICIES=('vanilla_reactive','forgekernel_like_single_layer','autoopt_full')


def expected_return(row):
    pure_gain=row['base_pure_ms']/row['pure_ms']
    local_fraction=row.get('f',1.0)*(1-1/pure_gain)
    # Charge the extra setup time relative to the unchanged baseline. Never
    # add time shared by both candidates as an incremental penalty.
    base=row['base_total_ms']
    extra=((row['total_ms']-row['pure_ms'])-(base-row['base_pure_ms']))/base
    return (local_fraction-extra-row.get('risk',0))/max(.000001,row.get('next_cost',1))


def allocate(rows,slots,strategy,seed=26,audit_fraction=.125):
    if not 0<=audit_fraction<=1 or slots<0:
        raise ValueError('invalid allocation')
    rows=list(rows)
    slots=min(slots,len(rows))
    if not slots:
        return []
    if strategy in ('greedy','forgekernel_like_single_layer'):
        ranked=sorted(rows,key=lambda r:r['pure_ms'])
    elif strategy in ('halving','successive_halving'):
        survivors=sorted(rows,key=lambda r:r.get('screen_ms',r['pure_ms']))[:max(slots,math.ceil(len(rows)/2))]
        ranked=sorted(survivors,key=lambda r:r['total_ms'])
    elif strategy in ('autoopt','autoopt_full'):
        ranked=sorted(rows,key=expected_return,reverse=True)
        n=min(slots-1,max(1,round(slots*audit_fraction))) if audit_fraction and len(rows)>slots else 0
        chosen=ranked[:slots-n]
        return [r['id'] for r in chosen+random.Random(seed).sample(ranked[slots-n:],n)]
    elif strategy=='vanilla_reactive':
        ranked=sorted(rows,key=lambda r:r['total_ms'])
    else:
        raise ValueError(f'unknown policy {strategy}')
    return [r['id'] for r in ranked[:slots]]


def interaction(p,a,b,ab):
    return {'P':p,'A':a,'B':b,'AB':ab,'delta_A':p-a,'delta_B':p-b,'delta_AB':p-ab,
            'interaction':(p-ab)-(p-a)-(p-b)}
