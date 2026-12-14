// Chrome DevTools Protocol check. Invoked by python -m autoopt.web.check_ui.
import assert from 'node:assert/strict';

const backend=process.env.QA_BASE_URL;
const targets=await (await fetch(process.env.QA_CHROME_URL+'/json/list')).json();
const page=targets.find(t=>t.type==='page'&&t.url==='about:blank');
const ws=new WebSocket(page.webSocketDebuggerUrl);
await new Promise(resolve=>ws.addEventListener('open',resolve,{once:true}));
const pending=new Map(),errors=[];
let counter=0;
ws.addEventListener('message',e=>{
  const m=JSON.parse(e.data);
  if(m.id){const cb=pending.get(m.id);if(cb){pending.delete(m.id);m.error?cb.reject(Error(m.error.message)):cb.resolve(m.result)}}
  else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text);
});
function send(method,params={}){
  const id=++counter;
  const response=new Promise((resolve,reject)=>pending.set(id,{resolve,reject}));
  ws.send(JSON.stringify({id,method,params}));return response;
}
await send('Runtime.enable');await send('Page.enable');
async function evaluate(expression){
  const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}
async function wait(expression){
  for(let i=0;i<120;i++){if(await evaluate(expression))return;await new Promise(r=>setTimeout(r,100))}
  throw Error('Browser condition not reached: '+expression);
}
const find=s=>'document.querySelector('+JSON.stringify(s)+')';
const click=s=>evaluate(find(s)+'.click()');
const set=(s,value)=>evaluate('(()=>{const e='+find(s)+';e.value='+JSON.stringify(value)+';e.dispatchEvent(new Event("change",{bubbles:true}));})()');
async function switchStudy(id,text){
  await set('#e-study',id);
  await wait(find('.cardhead .pill')+'?.innerText.includes('+JSON.stringify(text)+')');
}
async function scoped(p){
  await set('#e-work',p.workload);await set('#e-policy',p.policy);await set('#e-session',String(p.session));
}
async function checkNewProject(){
  const form=JSON.parse(process.env.QA_PROJECT_CARD);
  await send('Page.navigate',{url:backend+'/#run'});await wait(find('#wc-form'));
  await set('#wc-workspace',form.workspace);await set('#wc-id',form.id);await set('#wc-desc',form.description);
  const mapped={functions:'functions',frozen:'frozen_files',knobs:'default_knobs',domain:'knobs_domain',result:'result'};
  for(const name of ['build_cmd','l0_oracle_cmd','l1_screen_cmd','l2_confirm_cmd','l3_holdout_cmd'])mapped[name]=name;
  for(const [control,field] of Object.entries(mapped))await set('#wc-'+control,JSON.stringify(form[field]));
  await set('#wc-det',String(form.deterministic));
  assert(await evaluate(find('#wc-save')+'.disabled'));
  await click('#wc-form button[type="submit"]');await wait('!'+find('#wc-save')+'.disabled');
  assert((await evaluate(find('#wc-output')+'.innerText')).includes(form.id));
  await click('#wc-save');await wait('!'+find('#wc-l0')+'.disabled');await click('#wc-l0');
  await wait(find('#wc-output')+'.innerText.includes("fidelity")');
  const result=JSON.parse(await evaluate(find('#wc-output')+'.innerText'));
  assert.equal(result.observation.correct,true);assert.equal(result.observation.fidelity,'L0');assert.equal(result.observation.metric,7);
  await click('#wc-select');await wait(find('#custom-template')+'?.value==='+JSON.stringify(form.id));assert.deepEqual(errors,[]);
  console.log('Chrome created a first workspace card, verified the baseline and selected the saved card for a separate optimization');
}
async function checkPublishedPlatforms(){
  await send('Page.navigate',{url:backend+'/#platforms'});await wait(find('#v7-task'));
  assert.equal(await evaluate("document.querySelectorAll('.cluster-node').length"),5);
  const labels=await evaluate(find('.gpu-selector')+'.innerText');
  for(const name of ['Volta','Turing','Ampere','Ada Lovelace','Hopper','Blackwell','sm_70','sm_120','Local NVIDIA GPU']){
    assert(labels.includes(name));
  }
  await click('#ssh-config');await wait(find('#drawer')+'.open');
  assert((await evaluate(find('#drawer-body')+'.textContent')).includes('AUTOOPT_TARGETS_FILE'));
  await click('#close');
  const timed=await evaluate("S.platformData.sessions.find(r=>r.devices?.change)||S.platformData.sessions.find(r=>r.suite==='cuda'&&r.source==='v7_1_live')");
  if(timed){
    await set('#v7-platform',timed.platform);await set('#v7-task',timed.task);await set('#v7-source',timed.source);
    assert(await evaluate("document.querySelectorAll('.v7-curve circle').length>=6"));
    await click('button[data-evidence="'+timed.id+'"]');await wait(find('#drawer')+'.open');
    const text=await evaluate(find('#drawer-body')+'.textContent');
    assert(text.includes('Decision 1')&&text.includes('Decision 6'));
    if(timed.speedup!=null)assert(text.includes('ABBA'));
    if(timed.baab_speedup!=null)assert(text.includes('BAAB'));
    await click('#close');await click('#v7-reset');
  }
  const move=await evaluate("S.platformData.transfers.find(t=>t.complete&&t.replacement_digest)||S.platformData.transfers.find(t=>t.complete&&t.cold_retimed)||S.platformData.transfers.find(t=>t.complete)");
  if(move){
    await click('[data-transfer="'+move.id+'"]');await wait(find('#drawer')+'.open');
    assert.equal(await evaluate("document.querySelectorAll('#drawer-body .v7-curve circle').length"),12);
    const replay=await evaluate(find('#drawer-body')+'.textContent');
    for(const text of ['Direct Replay','Cold Search','Conditioned Transfer'])assert(replay.includes(text),text);
    if(move.replacement_digest)assert(replay.includes('Interruption record')&&replay.includes(move.replacement_digest));
  }
  assert.deepEqual(errors,[]);
  console.log('Chrome checked recorded platform cards. CUDA curve opened = '+Boolean(timed)+', transfer opened = '+Boolean(move));
}
async function checkPlatforms(){
  await send('Page.navigate',{url:backend+'/#platforms'});await wait(find('#v7-task'));
  assert(await evaluate("document.querySelectorAll('#v7-task option').length>=12"));
  const extra=await evaluate(find('#view')+'.innerText');
  for(const text of ['Additional controls','stencil positive control','Recovery with adjusted timeout','Paired ablations'])assert(extra.includes(text),text);
  assert.equal(await evaluate("document.querySelectorAll('.cluster-node').length"),5);
  for(const name of ['Ampere GDDR6X','Ampere HBM2','Hopper HBM3','CycleSim','OpenROAD DRT','CSR SpMV · fixed candidates','Cross-architecture transfer'])assert(extra.includes(name));
  await set('#v7-platform','ampere-a100-40g');await set('#v7-task','cuda_flash_attention');
  assert.equal(await evaluate("document.querySelectorAll('[data-transfer]').length"),1);
  const scores=await evaluate("Array.from(document.querySelectorAll('.v7-transfer strong'),e=>e.innerText)");
  assert.deepEqual(scores,['0.92×','1.25×','1.3×']);
  await click('[data-transfer]');await wait(find('#drawer')+'.open');
  assert.equal(await evaluate("document.querySelectorAll('#drawer-body .v7-curve circle').length"),12);
  const replay=await evaluate(find('#drawer-body')+'.textContent');
  for(const text of ['fixture-source','fixture-cold','fixture-seeded','ABBA','BAAB','Cold Search retimed','Original search board L3','1.25×','1.2×','Interruption record','Original board L3 timings excluded','7.5×','CUDA initialization failed after admission','reused the previous '])assert(replay.includes(text),text);
  await click('#close');await set('#v7-source','v7_1_live');await click('.v7-item');await wait(find('#drawer')+'.open');
  assert((await evaluate(find('#drawer-body')+'.textContent')).includes('fixture-cold'));
  assert.equal(await evaluate("document.querySelectorAll('.v7-group .v7-curve circle').length"),12);
  await click('#close');await set('#v7-policy','single_layer');await click('.v7-item');await wait(find('#drawer')+'.open');
  const resumed=await evaluate(find('#drawer-body')+'.textContent');
  for(const value of ['Resumed on matching hardware','fixture-checkpoint','aaaaaaaa','bbbbbbbb','L2 validation'])assert(resumed.includes(value),value);
  await set('#v7-policy','');
  await click('#close');await set('#v7-source','portability');
  assert.equal(await evaluate("document.querySelectorAll('[data-transfer]').length"),0);
  await click('#v7-reset');
  await click('.v7-paper summary');
  await wait("Array.from(document.querySelectorAll('.v7-paper img')).every(img=>img.complete&&img.naturalWidth>0)");
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.v7-paper img'),img=>img.getAttribute('src'))"),
                   Array.from({length:12},(_,i)=>'/figures/f'+(i+1)+'.svg'));
  await click('.v7-paper summary');
  await set('#v7-platform','ampere-rtx3090');await set('#v7-task','cuda_flash_attention');
  await set('#v7-policy','compile_only');await wait(find('.v7-item'));
  const id=await evaluate("Array.from(document.querySelectorAll('.v7-item'),x=>x.dataset.evidence)");
  for(const key of id){
    await click('button[data-evidence="'+key+'"]');await wait(find('#drawer')+'.open');
    if(await evaluate(find('#drawer-body')+'.innerText.includes("@@")'))break;
    await click('#close');
  }
  assert(await evaluate(find('#drawer')+'.open'));await click('#close');
  await click('#v7-reset');await set('#v7-platform','cyclesim-16nsm');
  await wait(find('.v7-curve svg'));assert(await evaluate("document.querySelectorAll('.v7-item').length>1"));
  const frozen=await evaluate("S.platformData.sessions.filter(r=>r.suite==='sim'&&!r.eligible&&r.speedup===1)");
  assert(frozen.length>0);
  for(const r of frozen){
    assert(r.retained);
    const score=await evaluate(find('button[data-evidence="'+r.id+'"]')+'.innerText');
    assert(score.includes('1×')&&score.includes('no eligible model edit'));
  }
  await click('button[data-evidence="'+frozen[0].id+'"]');await wait(find('#drawer')+'.open');
  assert((await evaluate(find('#drawer-body')+'.innerText')).includes('edit effect is unavailable'));await click('#close');
  const n=await evaluate("Array.from(document.querySelectorAll('tr')).find(r=>r.innerText.includes('Remove cross-layer composition'))?.cells[2].innerText");
  assert.equal(n,'4');
  await set('#v7-policy','autoopt_full');await click('.v7-item');await wait(find('#drawer')+'.open');
  assert(await evaluate(find('#drawer-body')+'.innerText.includes("winner")'));await click('#close');
  const widths=async()=>await evaluate('document.documentElement.scrollWidth<=innerWidth');
  assert(await widths());
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  assert(await widths());await click('#v7-reset');assert(await widths());await set('#v7-task','eda_openroad_drt');
  await wait(find('.v7-item'));await click('.v7-item');await wait(find('#drawer')+'.open');
  assert((await evaluate(find('#drawer-body')+'.innerText')).includes("trace_sha256"));await click('#close');
  assert((await evaluate(find('#view')+'.innerText')).includes("107"));
  await click('a[href="#resources"]');await wait(find('.cluster-node'));
  assert.equal(await evaluate("document.querySelectorAll('.cluster-node').length"),5);
  await wait("document.querySelector('#gpu-status')?.textContent.includes('Leased by AutoOpt')");
  for(const state of ['Idle','Leased by AutoOpt','External workload protected','Incomplete telemetry']){
    assert((await evaluate(find('#gpu-status')+'.innerText')).includes(state));
  }
  await set('#gpu-target','compute-west');await click('#gpu-probe');
  await wait("document.querySelector('#gpu-status')?.textContent.includes('ptx-jit')");
  await set('#gpu-index','0');
  assert((await evaluate(find('#gpu-command')+'.textContent')).includes('--measure compute-west --output /tmp/autoopt-csr --gpu 0'));
  await set('#gpu-target','offline');await click('#gpu-probe');
  await wait("document.querySelector('#gpu-status')?.textContent.includes('No live GPU telemetry')");
  await click('#remote-state details summary');
  const saved=await evaluate(find('#remote-state')+'.innerText');
  assert(saved.includes('Only the allocated slice is visible')&&saved.includes('Snapshot · Idle'));
  assert(await widths());await click('a[href="#providers"]');await wait(find('[data-provider="codex_luna"]'));
  for(const id of ['codex_luna','codex_sol','opencode_glm5','opencode_qwen_max']){
    await click('[data-provider="'+id+'"]');await wait(find('#drawer')+'.open');
    assert(await evaluate(find('#p-model')+'.readOnly'));
    if(id.startsWith('codex')){
      assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('#p-reason option'),o=>o.value)"),['low','medium']);
      assert(await evaluate("!document.querySelector('#p-args')"));
    }else assert(await evaluate(find('#p-url')+'.readOnly'));
    await click('#close');
  }
  assert.deepEqual(errors,[]);
  console.log('Chrome verified filters, diffs, curves, all resource states and desktop/narrow layout.');
}
async function captureDemo(directory){
  const {mkdir,writeFile}=await import('node:fs/promises');
  const {join}=await import('node:path');
  await mkdir(directory,{recursive:true});
  await send('Emulation.setDeviceMetricsOverride',{width:1440,height:980,deviceScaleFactor:2,mobile:false});
  async function capture(name){
    await evaluate('document.fonts.ready.then(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))');
    assert(await evaluate('document.documentElement.scrollWidth<=innerWidth'));
    const {data}=await send('Page.captureScreenshot',{format:'png',fromSurface:true});
    await writeFile(join(directory,'studio-'+name+'.png'),Buffer.from(data,'base64'));
  }
  await send('Page.navigate',{url:backend+'/#platforms'});
  await wait(find('#v7-task'));
  await wait("document.querySelector('#gpu-status')?.textContent && !document.querySelector('#gpu-status').textContent.includes('Reading GPU')");
  await capture('platforms');
  await set('#v7-platform','ampere-rtx3090');
  await set('#v7-task','cuda_softmax_xent');
  const transfer=await evaluate("S.platformData.transfers.find(t=>t.task==='cuda_softmax_xent'&&t.origin==='ampere-a100-40g'&&t.platform==='ampere-rtx3090')");
  await click('[data-transfer="'+transfer.id+'"]');
  await wait(find('#transfer-diff pre'));
  await set('#diff-arm','1');
  await capture('transfer');
  await click('#close');
  await click('a[href="#evolution"]');await wait(find('#e-study'));
  await switchStudy('paper-exp8-multimodel-interleaved','Interleaved');
  await set('#e-work','stencil_conv2d');await set('#e-provider','codex_cli');
  await set('#e-session','0');await set('#e-policy','');
  await wait("document.querySelectorAll('.chart .e-open').length===18");
  await capture('evolution');
  await click('a[href="#studio"]');await wait(find('#self-test'));await click('#self-test');
  await wait(find('#self-result')+'.textContent.includes("Blocked 7/7 violation fixtures · Legal control passed")');
  await capture('guardrails');
  assert.deepEqual(errors,[]);
}


try{
  if(process.env.QA_PUBLISHED_PLATFORMS){await checkPublishedPlatforms()}else if(process.env.QA_PLATFORM_CHECK){await checkPlatforms()}else if(process.env.QA_PROJECT_CARD){await checkNewProject()}else{
  await send('Page.navigate',{url:backend+'/#overview'});await wait(find('#gpu-target'));
  assert.equal(await evaluate('document.documentElement.lang'),'en');
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('#navigation a'),a=>a.textContent)"),
   ['Overview','GPU Targets & Matrix','Search Trajectories','Device Leases','Model Providers','Contracts & Guards','Run Console']);
  await click('a[href="#studio"]');await wait(find('#self-test'));await click('#self-test');
  await wait(find('#self-result')+'.textContent.includes("Blocked 7/7 violation fixtures · Legal control passed")');
  await send('Page.navigate',{url:backend+'/#evolution'});await wait(find('#e-study'));
  const choices=await evaluate('Array.from(document.querySelector("#e-study").options).map(o=>o.text)');
  assert(choices.length===4||choices.length===5);assert(choices.some(v=>v.includes('later window')));
  await set('#e-provider','deepseek_pair');await set('#e-work','c2_cnn');await set('#e-policy','autoopt_full');
  await wait(find('.scope-note')+'.innerText.includes("144")');
  assert.equal(await evaluate('document.querySelectorAll(".chart g.e-open").length'),0);
  const strict=await evaluate(find('#view')+'.innerText');
  assert(strict.includes('Unavailable')&&strict.includes('402')&&!strict.includes('1×'));
  await click('button.e-open');await wait(find('#drawer')+'.open');
  assert((await evaluate(find('#drawer-body')+'.innerText')).includes('HTTPError'));await click('#close');

  await switchStudy('paper-exp5-transport-v1','sensitivity');const sens=JSON.parse(process.env.QA_SENSITIVITY);
  await scoped(sens);await click('button.e-open[data-session="'+sens.id+'"][data-slot="'+sens.slot+'"]');
  await wait(find('#evo-patch pre'));const detail=await evaluate(find('#drawer-body')+'.innerText');
  for(const term of [sens.sha,'Published hypothesis',sens.direction,'candidate/kernel.ntcu'])assert(detail.includes(term));
  await click('#close');
  await switchStudy('paper-exp5-open','Pilot');
  await switchStudy('paper-exp5-live-open-evolution','Primary');await set('#e-provider','codex_pair');await wait(find('.chart g.e-open'));

  await switchStudy('paper-exp5-codex-policy-controls','later window');
  const provenance=await evaluate(find('.scope-note')+'.innerText');
  assert(provenance.includes('paper-exp5-live-open-evolution')&&provenance.includes('8 sessions'));
  const policies=await evaluate('Array.from(document.querySelector("#e-policy").options,o=>o.value).filter(Boolean).sort()');
  assert.deepEqual(policies,['single_layer','vanilla_reactive']);
  for(const pick of JSON.parse(process.env.QA_SUPPLEMENT)){
    await scoped(pick);
    const button='button.e-open[data-session="'+pick.id+'"][data-slot="'+pick.slot+'"]';
    await wait(find('.chart g.e-open'));await click(button);
    await wait(find('#evo-patch')+'?.innerText.includes('+JSON.stringify(pick.sha)+')');
    assert((await evaluate(find('#drawer-body')+'.innerText')).includes('Published hypothesis'));
    await click('#close');
  }
  if(choices.some(v=>v.includes('Interleaved'))){
    await switchStudy('paper-exp8-multimodel-interleaved','Interleaved');
    const item=await evaluate(`(async()=>{
      const d=await fetch('/api/evolution?study=paper-exp8-multimodel-interleaved').then(r=>r.json());
      for(const s of d.sessions){
        for(const p of s.points){
          if(!p.candidate_sha||p.layer==='architecture')continue;
          const qp=new URLSearchParams({study:d.study,session:s.id,slot:String(p.slot)});
          const diff=await fetch('/api/evolution/patch?'+qp).then(r=>r.json());
          if(diff.source_diff)return {id:s.id,provider:s.provider,policy:s.policy,workload:s.workload,session:s.session,slot:p.slot,sha:p.candidate_sha};
        }
      }
    })()`);
    assert(item);
    await set('#e-provider',item.provider);await scoped(item);
    await click('button.e-open[data-session="'+item.id+'"][data-slot="'+item.slot+'"]');
    await wait(find('#evo-patch')+'?.innerText.includes('+JSON.stringify(item.sha)+')');
    assert((await evaluate(find('#evo-patch')+'.innerText')).includes('@@'));await click('#close');
    await set('#e-session','2');assert.equal(await evaluate(find('#e-session')+'.value'),'2');
  }
  await send('Page.navigate',{url:backend+'/#run'});await wait(find('#run-task'));
  await set('#run-task','pa1-basic');
  const externalOnly=await evaluate("fetch('/api/bootstrap').then(r=>r.json()).then(v=>!v.task_inputs['pa1-basic'].available)");
  if(externalOnly){
    await wait(find('#fixture-demo'));
    assert((await evaluate(find('#launch')+'.innerText')).includes('AUTOOPT_COURSE_ROOT'));
    assert.equal(await evaluate(find('#launch button.primary')+'.disabled'),true);
    await click('#fixture-demo');await wait(find('#run-task')+'.value==="pa2-contest"');
    assert.equal(await evaluate(find('#launch button.primary')+'.disabled'),false);
  }
  assert.deepEqual(errors,[]);
  console.log('Chrome verified the registered archive choices, provider failures, source diffs and both supplemental policies');
  }
  if(process.env.QA_CAPTURE_DIR)await captureDemo(process.env.QA_CAPTURE_DIR);
}finally{ws.close()}
