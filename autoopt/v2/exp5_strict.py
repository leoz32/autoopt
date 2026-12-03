"""Run all 24 independent primary-policy sessions under absolute HTTP deadlines. No Codex dispatch."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from . import exp5
from .exp5_binary_cache import index_archive
from .exp5_eval import OUT,PILOT,STUDY,read
from .schemas import folder,save
STRICT='paper-exp5-harddeadline-deepseek'
MAIN='paper-exp5-live-open-evolution'


def run():
    if STUDY!=STRICT:raise ValueError('invoke under the separately registered strict study name')
    exp5.protocol()
    prereg={'replace':'all 24 primary-provider sessions, independent of outcome or observed latency',
            'reuse':'retain all eight Codex sessions; the strict primary runner never dispatches Codex',
            'candidates':'same frozen alternatives, scores, conditional falsification, six slots, two L2 seats, shapes and oracle',
            'transport':'absolute complete-response wall limit, 45s chat/90s planner; 0.4s local cleanup reserve; discard any answer arriving after nominal limit',
            'cache':'compiled executable/ABI/input/runtime/launch/hardware keyed native measurement reuse',
            'planned_sessions':24,'planned_slots':144}
    target=OUT/'primary-transport-protocol.json'
    if target.exists() and read(target)!=prereg:raise ValueError('transport replacement contract drift')
    if not target.exists():save(target,prereg)
    indexes={q.name:index_archive(q) for q in (PILOT,folder(MAIN))}
    save(OUT/'initial-native-index.json',indexes)
    jobs=[(exp5.DEEP,w,p,s) for s in (0,1) for p in exp5.POLICIES for w in exp5.sim.WORKLOADS]
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures={pool.submit(exp5.session,*j):j for j in jobs}
        for f in as_completed(futures):
            try:f.result()
            except Exception as err:print('session error',futures[f],exp5.sim.clean(str(err)),flush=True)
    print('primary sessions complete',len(list(OUT.glob('sessions/*/result.json'))),flush=True)

if __name__=='__main__':run()
