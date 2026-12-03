"""Independent, non-networked acceptance checks for the generic adapter."""
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from .adapters import generic_repo
from .adapters.generic_repo import EMPTY,GenericRepoAdapter
from .adapters.generic_isolation import run
from .schemas import ROOT


def verify():
    checks={}
    with tempfile.TemporaryDirectory(prefix='autoopt-custom-check-') as tmp:
        base=Path(tmp).resolve();work=base/'project';work.mkdir();cache=base/'cache'
        deadline=time.monotonic()+110
        with patch.object(generic_repo,'RUNS',cache):
            adapter=GenericRepoAdapter(ROOT.parent/'examples/flash_tile_demo/task.json')
            for tag,proposed in {
                'cannot_change_command':{**EMPTY,'build_cmd':['true']},
                'reject_untrusted_file':{'knobs':{},'edits':[{'path':'judge.py','region':'cpu_attention','body':'return;'}]},
                'reject_escape':{'knobs':{},'edits':[{'path':'kernel.cpp','region':'cpu_attention','body':'}'}]},
                'reject_out_of_domain':{'edits':[],'knobs':{'kv_tile':2048}},
            }.items():
                try:adapter.state(proposed)
                except ValueError:checks[tag]=True
                else:checks[tag]=False
            ctx=adapter.build(EMPTY,base,deadline);a=adapter.measure(ctx,'L0',deadline)
            checks['compiled_cpp_fp64_oracle']=a['correct'] and a['counters']['verified_values']==21
            bad=adapter.build({'edits':[{'path':'kernel.cpp','region':'cpu_attention','body':'    return;'}],'knobs':{}},base,deadline)
            checks['incorrect_numerics_rejected']=not adapter.measure(bad,'L0',deadline)['correct']
            # Independent fixture for the Python/regular-expression backend and deterministic cache.
            source='def value():\n    # BEGIN body\n    return 6 * 7\n    # END body\n'
            (work/'project.py').write_text(source)
            (work/'judge.py').write_text("from project import value\nprint('ok='+str(int(value()==42))+' cycles=123 ops=7')\n")
            spec={**adapter.spec,'id':'python-deterministic-control','workspace_dir':'project',
                  'description':'integer arithmetic smoke','editable_files':{'project.py':{'numeric':r'(?ms)^    # BEGIN body\n(?P<body>.*?)^    # END body$'}},
                  'frozen_files':['judge.py'],'build_cmd':[],'default_knobs':{},'knobs_domain':{},
                  'result':{'format':'regex','pattern':r'(?m)^ok=(?P<correct>[01]) cycles=(?P<metric>\d+) ops=(?P<ops>\d+)$','unit':'cycles','direction':'min'},
                  'deterministic':True,**{k:['python3','judge.py'] for k in generic_repo.LEVELS.values()}}
            card=base/'task.json';card.write_text(json.dumps(spec));det=GenericRepoAdapter(card)
            c=det.build(EMPTY,base,deadline);one=det.measure(c,'L0',deadline);two=det.measure(c,'L0',deadline)
            checks['python_regex_counter']=one['correct'] and one['metric']==123 and one['counters']=={'ops':7}
            checks['deterministic_reuse']=not one['cache_hit'] and two['cache_hit'] and one['execution_sha256']==two['execution_sha256']
            state_key=det.state({'edits':[{'path':'project.py','region':'numeric','body':'    return 42'}],'knobs':{}})[0]
            checks['edits_change_identity']=state_key!=c[0]
        sentinel=base/'outside_workspace';sentinel.write_text('test datum')
        probe="import os, pathlib,sys\ntry: pathlib.Path(sys.argv[1]).read_bytes(); allowed=True\nexcept OSError: allowed=False\nprint(int(allowed),int('AUTOOPT_TEST_SENTINEL' in os.environ))"
        with patch.dict(os.environ,{'AUTOOPT_TEST_SENTINEL':'present-only-in-parent'}):
            output=run(['python3','-I','-c',probe,str(sentinel)],work,timeout=8)
        checks['sandbox_separates_host_and_environment']=output.strip()=='0 0'
    if not all(checks.values()):raise RuntimeError('generic controls failed: '+str([k for k,v in checks.items() if not v]))
    return checks


if __name__=='__main__':print(json.dumps(verify(),sort_keys=True))
