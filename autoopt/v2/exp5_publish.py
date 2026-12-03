"""Assemble the two predeclared primary/comparison cohorts without re-running providers or native trials."""
from pathlib import Path
import os
import shutil
from .exp5_eval import read
from .schemas import RUNS,save
MAIN=RUNS/'paper-exp5-live-open-evolution'
STRICT=RUNS/'paper-exp5-harddeadline-deepseek'
ARCHIVE=RUNS/'paper-exp5-transport-v1'


def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():os.link(src,dst)


def tree(src,dst):
    for f in src.rglob('*'):
        if f.is_file():link(f,dst/f.relative_to(src))


def publish():
    if (MAIN/'composition.json').is_file():return
    if ARCHIVE.exists():raise ValueError('archive already exists; refusing to overwrite source evidence')
    strict=list((STRICT/'sessions').glob('deepseek_pair-*/result.json'))
    codex=list((MAIN/'sessions').glob('codex_pair-*/result.json'))
    if (len(strict),len(codex),len(list((MAIN/'sessions').glob('*/result.json'))))!=(24,8,32):
        raise ValueError('cohorts incomplete')
    stage=RUNS/'.exp5-publish-stage';stage.mkdir(exist_ok=True)
    for src in (MAIN/'provider-health.json',MAIN/'protocol.json',MAIN/'implementation.json',MAIN/'native-cache-v2-qa.json',
                STRICT/'primary-transport-protocol.json',STRICT/'transport-health.json'):
        link(src,stage/src.name)
    tree(MAIN/'frozen-code',stage/'frozen-code')
    for source,files in ((STRICT,strict),(MAIN,codex)):
        for session in files:
            d=session.parent;r=read(session);tree(d,stage/'sessions'/d.name)
            obs=[r['baseline_L1'],r['holdout_base'],r['holdout_winner'],*r['validated_L2'].values(),*r['factorial'].get('cells',{}).values()]
            state_ids={r['baseline'],r['winner']}
            for x in r['slots']:
                if x.get('state_sha'):state_ids.add(x['state_sha'])
                obs.extend(x['observations'])
            for o in obs:
                sk=o['physical_key'];state_ids.add(o['state_sha'])
                link(source/o['artifact'],stage/o['artifact'])
                for suffix in ('','.dispatch'):
                    path=source/'claims'/(sk+suffix)
                    if path.exists():link(path,stage/'claims'/path.name)
                imported=source/'imports'/(sk+'.json')
                if imported.exists():link(imported,stage/'imports'/imported.name)
                elif o.get('cache_revision')==2 and o.get('cache_hit'):
                    provenance=o.get('source_study')
                    if provenance==MAIN.name:provenance=ARCHIVE.name
                    save(stage/'imports'/(sk+'.json'),{'physical_key':sk,'origin_study':provenance,'origin':o.get('source_artifact'),'execution_key':o.get('execution_key')})
            for key in state_ids:link(source/'patches'/(key+'.json'),stage/'patches'/(key+'.json'))
    composition={'study':MAIN.name,'primary':{'source_study':STRICT.name,'sessions':24,'provider':'deepseek_pair','transport':'absolute wall 45s/90s','selection':'all 24 sessions prospectively repeated for hard transport, regardless of first-cohort outcomes'},
                 'comparison':{'source_study':'original formal cohort, moved to '+ARCHIVE.name,'sessions':8,'provider':'codex_pair','selection':'all eight original full-policy Codex sessions; hard links preserve original bytes'},
                 'sensitivity':{'study':ARCHIVE.name,'sessions':24,'provider':'deepseek_pair','reason':'15 successful planner responses exceeded the 90-second setting by more than 1s'},
                 'primary_availability':'144/144 planner HTTPError; no coder call or patch. Numeric status was not stored per call. Two independent post-campaign probes returned HTTP 402.',
                 'native_source_alias':'Historic source_study naming the original formal directory refers to the preserved pre-replacement archive when an origin artifact is absent from this mixed directory. See imports/ for the resolved study.',
                 'cross_cohort_pooling':False}
    save(stage/'composition.json',composition)
    os.rename(MAIN,ARCHIVE)
    try:os.rename(stage,MAIN)
    except BaseException:
        os.rename(ARCHIVE,MAIN);raise
    pre=ARCHIVE/'pre-split';pre.mkdir(exist_ok=True)
    for f in ('summary.json','curves.json','session-costs.json','deadline-audit.json','final-integrity.json'):
        if (ARCHIVE/f).exists():(ARCHIVE/f).rename(pre/f)
    for d in (ARCHIVE/'sessions').glob('codex_pair-*'):
        dest=pre/'codex-sessions'/d.name;dest.parent.mkdir(exist_ok=True);d.rename(dest)
    save(ARCHIVE/'cohort.json',{'study':ARCHIVE.name,'source_original_study':MAIN.name,'scope':'all 24 transport-v1 primary DeepSeek sessions','never_merged_with_strict_effectiveness':True,
          'eight_unchanged_codex_sessions':'preserved in the main comparison; the pre-split forensic copies here are not counted in this cohort'})
    save(MAIN/'publication.json',{'status':'published','session_hardlinks':32,'evaluation_relaunches':0,'model_calls':0})


if __name__=='__main__':publish()
