'use strict';
// This file loads before app.js. All DOM reads happen when the user opens a panel.
const v7Names={
 v7_1_live:'Measured CUDA',cold:'Cold Search',conditioned:'Conditioned Transfer',
 vanilla_reactive:'Reactive',single_layer:'One layer',forgekernel_like_single_layer:'One layer',autoopt_full:'AutoOpt Full',
 no_cross_layer:'Remove cross-layer composition',no_conditioned_ledger:'Remove conditional history',no_counter_falsification:'Remove counter checks',no_cost_aware:'Remove cost ranking',
 glm_recovery:'GLM Recovery control',common_parent:'Common-parent control',compile_only:'Build only',codex_luna:'GPT-6 Luna',codex_sol:'GPT-6.2 Sol',opencode_glm:'GLM Flash (archive)',
 opencode_glm5:'GLM 5.3',opencode_qwen_max:'Qwen4 Max',portability:'Cross-architecture builds',v6_archive:'Earlier study',
 v7_live:'Measured simulation',v7_live_typed_cpu:'CPU routing'
};
const v7Color={cold:'#927233',conditioned:'#197561',autoopt_full:'#197561',vanilla_reactive:'#927233',single_layer:'#445db3',no_cross_layer:'#ad4651',
 no_conditioned_ledger:'#83499a',no_counter_falsification:'#427f9d',no_cost_aware:'#775546'};
function v7Name(v){return tierInfo[v]?.[0]||v7Names[v]||v||'Unlabeled'}
function taskLabel(key){return (S.platformData.tasks[key]||key).replace(/^\d+ · /,'')}
function v7Ratio(v){return Number.isFinite(v)?pretty(v)+'×':'—'}
function v7State(g,recorded){
 const map={idle:['Idle',''],leased:['Leased by AutoOpt',''],external_busy:['External workload protected','warm'],
  reserved:['Reserved','neutral'],telemetry_missing:['Incomplete telemetry','neutral']};
 const [name,style]=map[g.state]||map.telemetry_missing;
 return pill((recorded?'Snapshot · ':'')+name,recorded?'neutral':style)+
  (g.state==='external_busy'?'<small>Busy or over the memory limit. Admission paused.</small>':'')+
  (g.sessions.length?'<small>Session '+esc(g.sessions.join(' · '))+'</small>':'');
}
function v7Device(id){return id?'<span class="mono" title="'+esc(id)+'">'+esc(id.slice(0,8))+'</span>':'—'}
function v7Devices(ids){return ids?.length?ids.map(v7Device).join(' / '):'—'}
function v7Provenance(r,label='Search board'){
 const d=r.devices;if(!d?.start)return '';
 const c=d.change;
 const stages=['L0','L1','L2'];
 const rows=[['Reference',r.baseline_devices],...(r.slot_details||[]).map(s=>['Decision '+s.slot,s.devices])];
 const history=r.baseline_devices?'<div class="tblbox"><table><thead><tr><th>Observed</th><th>L0 check</th><th>L1 screen</th><th>L2 validation</th></tr></thead><tbody>'+
  rows.map(([name,ids])=>'<tr><th>'+esc(name)+'</th>'+stages.map(k=>'<td>'+v7Devices(ids?.[k])+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>':'';
 return '<p class="meta">'+esc(label)+' · '+v7Device(d.start)+(c?' → '+v7Device(d.execution)+' · Resumed on matching hardware':'')+'</p>'+
  (c?'<p class="scope-note">The original device completed '+esc(Array.isArray(c.completed_slots)?c.completed_slots.length:c.completed_slots)+' decisions. The archive keeps these observations.'+(r.retained_seal?' The L2 choice stayed fixed.':'')+' The replacement ran the holdout.</p>':'')+
  (r.interrupted_holdouts?.length?'<p class="meta">The original holdout was interrupted. See the sealed record.</p>':'')+
  '<details><summary>Device identity and L2 seal</summary><small>Devices use eight-character fingerprints. A dash marks missing observations. Full device fingerprints and decision seals appear below.</small>'+
  history+pre({devices:d,seal:r.seal,interrupted_holdouts:r.interrupted_holdouts})+'</details>';
}
function v7Cards(n,recorded){
 return '<p class="meta">'+(recorded?'Recorded at':'Live sample')+' · '+esc(byDate(n.time))+
  (Number.isFinite(n.lease_limit)?' · Lease limit '+n.lease_limit+' ':'')+'</p>'+
  (n.gpus.map(g=>'<div class="cluster-card"><b>GPU '+esc(g.index)+'</b><div>'+v7State(g,recorded)+
   (g.device?'<small>Device fingerprint '+v7Device(g.device)+'</small>':'')+
   (g.physical_visibility===false?'<small>Only the allocated slice is visible.</small>':'')+
   '<small>Memory '+pretty(g.used_mib)+' / '+pretty(g.capacity_mib)+' MiB · SM '+pretty(g.sm_utilization)+'%</small>'+
   '<small>Compute contexts '+pretty(g.compute_processes)+' · Graphics contexts '+pretty(g.graphics_processes)+'</small></div></div>').join('')||empty('No verified device records.'));
}
const tierInfo={
 'ampere-rtx3090':['Ampere GDDR6X','sm_86 · PCIe'],
 'ampere-a100-40g':['Ampere HBM2','sm_80 · 40 MB L2'],
 'hopper-h20':['Hopper HBM3','sm_90 · vGPU slice'],
 'cyclesim-16nsm':['CycleSim','16 NSM · 64 KiB SRAM'],
 'openroad-host':['OpenROAD DRT','CPU host']
};

function targetSelector(){
 const registry=S.registry;
 if(!registry)return '';
 const selected=registry.targets.find(t=>t.id===S.target)||registry.targets[0];
 S.target=selected?.id;
 const options=registry.targets.map(t=>opt(t.id,t.mode==='local'?
  (t.id==='local'?'Local NVIDIA GPU · Auto-detect':'Local · '+t.id):'SSH · '+t.id,S.target)).join('');
 const families=registry.architectures.map(row=>
  '<div class="family"><b>'+esc(row.family)+'</b><code>'+esc(row.architectures.join(' / '))+'</code>'+
  '<small>'+esc(row.examples.join(' · '))+'</small></div>').join('');
 return '<section class="card gpu-selector"><div class="cardhead"><h2>Universal NVIDIA GPU Target Selector</h2>'+
  pill('Auto-detection · sm_70–sm_120')+'</div>'+
  '<div class="family-grid">'+families+'</div>'+
  (registry.error?empty(registry.error):'')+
  '<div class="target-actions"><label>Execution target<select id="gpu-target">'+options+'</select></label>'+
  '<button class="primary" id="gpu-probe" '+(!selected?'disabled':'')+'>Detect GPUs</button>'+
  '<button id="ssh-config">Custom SSH Target</button>'+
  '<a class="view-link" href="'+(S.view==='platforms'?'#resources':'#platforms')+'">'+
  (S.view==='platforms'?'Device leases':'Reference results')+' ↗</a></div>'+
  '<div id="gpu-status" role="status"></div></section>';
}

function sshInstructions(){
 const example={targets:{workstation:{mode:'ssh',host:'my-gpu-alias',nvcc:'nvcc',work_dir:'~/autoopt',max_idle_mib:300,max_leased_gpus:1}}};
 showDrawer('Custom SSH Target',
  '<p>Add a target to <code>~/.config/autoopt/targets.json</code> or the file selected by <code>AUTOOPT_TARGETS_FILE</code>. Use a host alias from your SSH configuration.</p>'+
  pre(example)+'<p>Reload the registry, select the alias and choose Detect GPUs. SSH credentials stay in your local SSH client.</p>'+
  '<div class="actions"><button id="reload-targets" class="primary">Reload targets</button></div>');
 bind('#reload-targets','click',async()=>{
  S.registry=await api('/api/gpu-targets');
  S.target=S.registry.targets.find(t=>t.mode==='ssh')?.id||'local';
  $('#drawer').close();
  await navigate();
 });
}

function probeResult(node){
 if(!node?.available)return '<p class="meta">No live GPU telemetry for this target. Recorded experiments are available offline.</p>';
 if(!node.gpus.length)return empty('No visible NVIDIA devices.');
 const memory=n=>Number.isFinite(n)?pretty(n/1024)+' KiB':'—';
 const rows=node.gpus.map(g=>'<tr><td>'+esc(g.index)+' · '+esc(g.name||g.family||'NVIDIA GPU')+
  '<small>'+esc(g.arch||'Unknown architecture')+' · '+esc(g.scope||'Unknown allocation')+'</small></td>'+
  '<td>'+v7State(g,false)+'</td><td>'+pretty(g.used_mib)+' / '+pretty(g.capacity_mib)+'</td>'+
  '<td>'+pretty(g.sm_utilization)+'%</td><td>'+pretty(g.compute_processes)+' / '+pretty(g.graphics_processes)+'</td>'+
  '<td>'+memory(g.l2_bytes)+'<small>'+memory(g.shared_memory_per_block_bytes)+' shared per block</small></td>'+
  '<td title="'+esc((g.compiler?.flags||[]).join(' '))+'">'+esc(g.compiler?.mode||'Unknown')+
  '<small>'+esc(g.compiler?.virtual_arch||'')+'</small></td></tr>').join('');
 const available=node.gpus.filter(g=>g.state==='idle'&&g.selected!==false&&g.arch&&g.compiler?.mode!=='unavailable');
 return '<div class="tblbox"><table><thead><tr><th>GPU</th><th>Lease state</th><th>Used / total MiB</th><th>SM</th>'+
  '<th>Compute / graphics</th><th>L2 cache</th><th>Compiler</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+
  '<p class="meta">Admission is checked again under lock. Last sample '+esc(byDate(node.time))+'.</p>'+
  (available.length?'<details><summary>Run the fixed SpMV benchmark without a model</summary>'+
  selectField('Device','gpu-index',opt('','Next idle GPU')+available.map(g=>opt(String(g.index),'GPU '+g.index+' · '+g.name)).join(''))+
  '<pre id="gpu-command"></pre></details>':'');
}
function renderProbe(){
 const el=$('#gpu-status');
 if(!el)return;
 const data=S.readings?.get(S.target);
 if(!data){
  el.innerHTML='<p class="meta">Select Detect GPUs to read live availability and compiler targets.</p>';
  return;
 }
 const selected=$('#gpu-index')?.value;
 el.innerHTML=probeResult(data);
 const index=$('#gpu-index');
 if(!index)return;
 if([...index.options].some(o=>o.value===selected))index.value=selected;
 const command=()=>{
  $('#gpu-command').textContent='python3 -B -m autoopt.v2.exp10_spmv --measure '+S.target+
   ' --output /tmp/autoopt-csr'+(index.value?' --gpu '+index.value:'');
 };
 index.addEventListener('change',command);
 command();
}

async function detectTarget(){
 const target=S.target;
 if(!target)return;
 const el=$('#gpu-status');
 if(el)el.innerHTML='<p class="meta">Reading GPU telemetry…</p>';
 try{
  const data=await api(jp('/api/clusters',{target}));
  S.readings??=new Map();
  S.readings.set(target,data.nodes[0]);
 }catch(error){
  S.readings?.delete(target);
  throw error;
 }finally{
  if(target===S.target)renderProbe();
 }
}
function bindTarget(){
 bind('#ssh-config','click',sshInstructions);
 bind('#gpu-target','change',e=>{S.target=e.target.value;renderProbe()});
 bind('#gpu-probe','click',detectTarget);
 renderProbe();
 const selected=S.registry?.targets.find(t=>t.id===S.target);
 if(selected?.mode==='local'&&!S.readings?.has(S.target))catchUI(detectTarget)();
}

function v7Snapshot(n){
 const open=S.openSnapshots?.has(n.node)?' open':'';
 return '<details data-snapshot="'+esc(n.node)+'"'+open+'><summary>Recorded snapshot</summary>'+v7Cards(n,true)+'</details>';
}
document.addEventListener('toggle',e=>{
 const key=e.target.dataset?.snapshot;if(!key)return;
 S.openSnapshots??=new Set();
 if(e.target.open)S.openSnapshots.add(key);else S.openSnapshots.delete(key);
},true);

function tierOf(row){
 return row.suite==='eda'?'openroad-host':row.platform;
}
function v7Fleet(d){
 const panels=Object.entries(tierInfo).map(([key,[label,spec]])=>{
  const rows=d.sessions.filter(r=>tierOf(r)===key&&r.policy!=='compile_only');
  const count=rows.filter(r=>Number.isFinite(r.speedup)).length;
  const sample=d.recorded.find(n=>n.node===key);
  const idle=sample?.gpus.filter(g=>g.state==='idle').length;
  const detail=sample?.time?pill(idle+' / '+sample.gpus.length+' idle at capture','neutral')+v7Snapshot(sample):
   pill(key==='openroad-host'?'Snapshot replay':'Cycle model','neutral');
  return '<article class="cluster-node"><h3>'+esc(label)+'</h3><small>'+esc(spec)+'</small>'+
   '<p class="tier-result"><b>'+count+'</b> / '+rows.length+' scored</p>'+detail+'</article>';
 }).join('');
 return block('Recorded Reference Tiers','<div class="cluster-grid">'+panels+'</div>',
  '<span class="meta">Archived measurements and lease snapshots</span>');
}

function v7Chart(rows,caption=true){
 const values=rows.flatMap(r=>r.curve||[]).filter(Number.isFinite);
 if(!values.length)return '';
 const lo=Math.min(1,...values)*.97,hi=Math.max(1.04,...values)*1.02;
 const legend=rows.filter(r=>r.curve?.length).map(r=>'<span><svg width="18" height="8" aria-hidden="true">'+
  svgLine(0,4,18,4,'stroke="'+(v7Color[r.policy]||'#555')+'" stroke-width="3"')+'</svg>'+esc(v7Name(r.policy))+'</span>').join('');
 const x=i=>46+i*54,y=v=>134-(v-lo)/(hi-lo)*113;
 let svg='<svg viewBox="0 0 398 163" role="img" aria-label="Best per decision, by policy L1 speedup, starting at parity">'+
  svgLine(46,y(1),370,y(1),'stroke="#809789" stroke-dasharray="4 3"')+
  svgText(40,y(1)+4,'1×','text-anchor="end"')+svgText(40,22,v7Ratio(hi),'text-anchor="end"');
 for(let i=0;i<=6;i++)svg+=svgText(x(i),153,i||'Start','text-anchor="middle"');
 for(const r of rows){
  const color=v7Color[r.policy]||'#555';
  let prev=1;
  (r.curve||[]).forEach((v,j)=>{
   if(Number.isFinite(v)){
    if(Number.isFinite(prev))svg+=svgLine(x(j),y(prev),x(j+1),y(v),'stroke="'+color+'" stroke-width="2"');
    svg+='<circle cx="'+x(j+1)+'" cy="'+y(v)+'" r="3" fill="'+color+'"><title>'+esc(v7Name(r.policy)+' · '+(j+1)+' · '+v7Ratio(v))+'</title></circle>';
   }
   prev=v;
  });
 }
 return '<div class="v7-curve">'+(caption?'<small>Best L1 speedup by decision</small>':'')+svg+'</svg><div class="v7-key">'+legend+'</div></div>';
}
function v7PolicyRows(rows){
 const max=Math.max(1.05,...rows.map(r=>Number.isFinite(r.speedup)?r.speedup:0));
 return rows.map(r=>{
  const val=Number.isFinite(r.speedup)?r.speedup:null;
  const color=v7Color[r.policy]||'#596760';
  const score=r.policy==='compile_only'?(r.compile_pass?'Built':'Build failed'):val==null?'Unavailable':v7Ratio(val);
  const retained=r.retained&&val!=null?'Reference retained'+(r.eligible?'':', no eligible model edit')+' · ':'';
  const counts=r.measured_candidates!=null?'Screened '+pretty(r.measured_candidates)+' / '+pretty(r.slots)+' · BAAB '+v7Ratio(r.baab_speedup):
   'Compile '+pretty(r.compile_pass)+' / '+pretty(r.compile_tested);
  const bar='<svg viewBox="0 0 180 14" aria-hidden="true"><rect x="0" width="180" height="14" fill="#edf1ed"/>'+
   (val!=null?'<rect x="0" width="'+(180*val/max)+'" height="14" fill="'+color+'"/>':'')+
   svgLine(180/max,0,180/max,14,'stroke="#243931"')+'</svg>';
  return '<button class="v7-item" data-evidence="'+esc(r.id)+'"><span>'+esc(v7Name(r.policy))+'</span>'+
   (r.policy==='compile_only'?'<span></span>':bar)+'<b>'+score+'</b><small>'+retained+counts+
   (r.devices?.change?' · Resumed on matching hardware':'')+
   (r.auto_triggered!=null?' · Eligible combinations '+pretty(Number(r.auto_valid))+' / '+pretty(Number(r.auto_triggered)):'')+' · Inspect edit ↗</small></button>';
 }).join('');
}
function v7Group(rows){
 const r=rows[0],pair=v7Name(r.planner)+(r.coder!==r.planner?' → '+v7Name(r.coder):'');
 const title=taskLabel(r.task);
 return '<section class="card v7-group"><h3>'+esc(title)+'</h3><div class="meta">'+esc(v7Name(tierOf(r)))+' · '+esc(pair)+' · '+esc(v7Name(r.source))+
  (r.seed!=null?' · seed '+esc(r.seed):'')+'</div>'+v7Chart(rows)+
  (r.policy==='compile_only'?'':'<small>L3 holdout'+(r.suite==='cuda'?' · Synchronized request, ABBA with BAAB retest':'')+' · Line marks 1×</small>')+v7PolicyRows(rows)+'</section>';
}
function v7Slots(r){
 return (r.slot_details||[]).map(s=>'<details><summary>Decision '+esc(s.slot)+' · '+esc(s.status||'')+
  (Number.isFinite(s.l1)?' · L1 '+v7Ratio(s.l1):'')+'</summary>'+(s.diff?diffBlock(s.diff):'')+
  pre(Object.fromEntries(Object.entries(s).filter(([k])=>k!=='diff')))+'</details>').join('');
}
function v7Timing(r){
 return ['holdout','holdout_baab'].map(k=>{
  const b=r[k];if(!b?.paired_speedups)return '';
  const rows=b.records.map((x,i)=>'<tr><th>'+esc(b.order?.[i])+'</th>'+
   ['request_ms','kernel_event_ms','transfer_event_ms','prep_ms','restore_ms'].map(key=>'<td>'+pretty(x[key])+'</td>').join('')+'</tr>');
  return '<details><summary>L3 '+esc(b.order)+(b.physical_visibility===false?' · Visible allocation only':'')+
   ' · '+v7Devices(b.devices)+' · Request pairs '+b.paired_speedups.map(v7Ratio).join(' / ')+'</summary>'+
   '<p class="meta">A is the reference and B is the selected configuration. Rows follow execution order. Timings are in ms and may overlap. </p>'+
   '<div class="tblbox"><table><thead><tr><th>Configuration</th><th>Request</th><th>Kernel</th><th>Transfer</th><th>Preparation</th><th>Restore</th></tr></thead><tbody>'+rows.join('')+'</tbody></table></div>'+
   '<details><summary>Full precision and kernel pairs</summary>'+pre(b)+'</details></details>';
 }).join('');
}
async function v7Open(id){
 const r=await api(jp('/api/platforms/detail',{id}));
 const title=taskLabel(r.task)+' · '+v7Name(r.policy);
 const info=['source','platform','scope','baseline','winner','baseline_cycles','winner_cycles','curve','speedup','baab_speedup','attribution','holdout_failure','holdout_baab_failure','status_counts','factorial','auto_L1','compositions'];
 if(!r.task.startsWith('cuda_'))info.push('holdout');
 const details=Object.fromEntries(info.filter(k=>r[k]!=null).map(k=>[k,k==='platform'?v7Name(tierOf(r)):r[k]]));
 const template=r.template?'<details><summary>Shared CUDA Implementation · cuda_suite_kernels.cuh</summary>'+pre(r.template_sha256)+pre(r.template)+'</details>':'';
 showDrawer(title,'<p>'+esc(r.note)+'</p>'+v7Provenance(r)+(r.diff?diffBlock(r.diff):'')+ (r.task.startsWith('cuda_')?v7Timing(r):'')+v7Slots(r)+template+pre(details));
}
function v7Worker(w){
 if(!Object.keys(w.arms||{}).length)return '';
 const lines=Object.values(w.arms).map(a=>'<tr><td>'+esc(a.source+' · '+a.allocator)+'</td><td>'+a.paired_speedups.map(v7Ratio).join(' / ')+
  '</td><td>'+v7Ratio(a.speedup)+'</td><td>'+v7Ratio(a.worker_speedup)+'</td><td>'+(a.correct?esc(w.markers)+' matching markers':'Threshold failed')+'</td></tr>');
 return block('OpenROAD · Native worker replay','<p class="meta">Independent engineering control. Four process pairs use the same input in ABBA and BAAB order.</p>'+
  '<div class="tblbox"><table><thead><tr><th>Source edit · Allocator</th><th>Process pairs</th><th>Geometric mean</th><th>Within-command mean</th><th>Geometry</th></tr></thead><tbody>'+lines.join('')+'</tbody></table></div>'+
  (w.arms.source?.diff?'<details><summary>Native worker patch</summary>'+diffBlock(w.arms.source.diff)+'</details>':'')+
  '<details><summary>Earlier GPU trials and alternate implementations</summary>'+pre(w.history)+'</details>');
}
function v7Spmv(data,f){
 if((f.task&&f.task!=='cuda_spmv_csr')||f.policy||f.source||f.planner||f.coder)return '';
 const rows=data.filter(t=>!f.platform||f.platform===t.platform);
 if(!rows.length)return '';
 const policy={pure:'Kernel',halving:'Full request',cost:'Gain per unit cost'};
 const ratios=a=>(a||[]).map(v7Ratio).join(' / ')||'—';
 return block('CSR SpMV · fixed candidates','<p class="meta">Each tier ranks the same candidates under three rules. L2 retains the reference when a candidate misses the threshold. Expand a tier to compare row sorting on the same kernel at L3.</p>'+
  '<div class="tblbox"><table><thead><tr><th>Platform</th><th>Rank by</th><th>L2 Nominee</th><th>Deployment</th><th>L3 Request</th></tr></thead><tbody>'+
  rows.map(r=>Object.entries(r.policies).map(([k,a])=>'<tr><td>'+esc(v7Name(r.platform))+' · '+v7Device(r.device)+(r.physical_visibility===false?' · Allocation':'')+'</td><td>'+esc(policy[k]||k)+'</td><td>'+esc(a.nominee)+'</td><td>'+esc(a.selected)+'</td><td>'+v7Ratio(a.delivered_speedup)+'</td></tr>').join('')).join('')+
  '</tbody></table></div>'+rows.map(r=>'<details><summary>'+esc(v7Name(r.platform))+' · Sorted kernel '+ratios(r.matched.kernel_ratios)+', full request '+ratios(r.matched.request_ratios)+'</summary>'+
  '<small>Original and sorted request, kernel, transfer, preparation and restoration times in ms.</small>'+pre(r.matched)+'</details>').join(''));
}
function v7Transfer(data,f){
 const rows=data.filter(t=>['task','platform','planner','coder','source','policy'].every(k=>!f[k]||f[k]===t[k]));
 if(!rows.length)return !Object.values(f).some(Boolean)?block('Cross-architecture transfer',empty('No transfer comparisons recorded.')):'';
 const score=(a,b,retimed=false)=>'<td><strong>'+v7Ratio(a)+'</strong><small>'+v7Ratio(b)+'</small>'+(retimed?pill('Retimed','neutral'):'')+'</td>';
 return block('Cross-architecture transfer','<p class="meta">Each cell compares the selected implementation with the target reference at L3. The first value uses ABBA order and the second uses BAAB. Filter by destination tier.</p>'+
  '<div class="tblbox"><table class="v7-transfer"><thead><tr><th>Source → Target</th><th>Task</th><th>Direct Replay</th><th>Cold Search</th><th>Conditioned Transfer</th><th>Evidence</th></tr></thead><tbody>'+
  rows.map(t=>'<tr><td>'+esc(v7Name(t.origin))+' → '+esc(v7Name(t.platform))+'<small>'+esc(v7Name(t.planner))+'</small>'+(t.replacement_digest?pill('Transfer replacement','neutral'):'')+'</td><td>'+esc(taskLabel(t.task))+'</td>'+
   (t.complete?score(t.blind_speedup,t.blind_baab_speedup)+score(t.cold,t.cold_baab,t.cold_retimed)+score(t.conditioned,t.conditioned_baab)+
    '<td><button class="small" data-transfer="'+esc(t.id)+'">Compare ↗</button></td>':'<td colspan="4">Pending</td>')+'</tr>').join('')+'</tbody></table></div>');
}
function v7Replacement(t){
 const p=t.previous;if(!p)return '';
 const action=p.resumed?'The search reused the original reference and '+p.completed_slots+' completed decisions.':
  'The search restarted because the original reference was incomplete.';
 const labels={conditioned:'Conditioned Transfer',blind:'Direct Replay',cold:'Cold Search'};
 const previous=Object.entries(p.earlier_l3).map(([arm,blocks])=>'<h4>'+esc(labels[arm])+' · Original device</h4>'+v7Timing(blocks)).join('');
 return '<p class="scope-note">CUDA initialization failed after admission on '+v7Device(t.previous_device)+'. '+action+
  (p.previous_seal?' The search reused the previous L2 choice.':'')+
  ' All three arms ran in both orders on '+v7Device(t.target_device)+'.</p>'+
  '<details><summary>Interruption record · '+(previous?'Original board L3 timings excluded':'No previous L3 timings')+'</summary>'+
  '<p class="meta">Interrupted conditioned search · '+(p.previous_probe?'L0 complete':'L0 pending')+' · '+(p.previous_seal?'L2 sealed':'L2 pending')+'</p>'+
  pre({previous_device:t.previous_device,replacement_device:t.target_device,checkpoint_digest:t.replacement_digest,previous_seal:p.previous_seal})+previous+'</details>';
}
async function v7OpenTransfer(id){
 const t=await api(jp('/api/platforms/transfer',{id}));
 const title=v7Name(t.origin)+' → '+v7Name(t.platform)+' · '+taskLabel(t.task);
 const arms=[['Direct Replay',t.blind,t.blind_speedup,t.blind_baab_speedup],['Cold Search',t.target,t.cold,t.cold_baab],['Conditioned Transfer',t.seeded,t.conditioned,t.conditioned_baab]];
 const retimed=t.cold_retimed?'<p class="scope-note">Cold Search retimed on '+v7Device(t.target_device)+'. The search curve and L2 choice come from '+v7Device(t.cold_search_device)+'.</p>':'';
 const metrics=arms.map(([name,r,a,b])=>'<div class="arm-score"><h3>'+name+'</h3><b>'+v7Ratio(a)+'</b> ABBA<small>'+v7Ratio(b)+' BAAB</small></div>').join('');
 const curve=v7Chart([{policy:'cold',curve:t.cold_curve},{policy:'conditioned',curve:t.conditioned_curve}],false);
 const settings=['kernel','threads','unroll','streams','pinned','sort'];
 const specs=settings.filter(key=>arms.some(([,r])=>r.winner?.[key]!=null));
 const mapping=specs.length?'<div class="tblbox transfer-specs"><table><thead><tr><th>Selected configuration</th>'+
  arms.map(([name])=>'<th>'+name+'</th>').join('')+'</tr></thead><tbody>'+
  specs.map(key=>'<tr><td>'+esc(({kernel:'Kernel variant',threads:'Threads per block',unroll:'Unroll factor',streams:'CUDA streams',pinned:'Pinned staging',sort:'Sort rows'})[key])+'</td>'+
   arms.map(([,r])=>'<td>'+esc(r.winner?.[key]??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>':'';
 const preview=arms.filter(([,r])=>r.diff);
 showDrawer(title,'<p class="meta">L3 request speedup · Target device '+v7Device(t.target_device)+'</p>'+
  '<div class="arm-grid">'+metrics+'</div>'+v7Replacement(t)+retimed+
  '<div class="transfer-grid"><div><h3>Best L1 speedup by decision</h3>'+curve+'</div>'+
  '<div><h3>Kernel and host diff</h3>'+
  (preview.length?'<select id="diff-arm" aria-label="Implementation compared with reference">'+
   preview.map(([name],index)=>opt(String(index),name)).join('')+'</select><div id="transfer-diff"></div>':empty('No patch available.'))+
  '</div></div>'+mapping+'<h3>Measurements and provenance</h3>'+
  arms.map(([name,r,a,b])=>'<details class="arm-detail"><summary>'+name+'</summary>'+
   v7Provenance(r,name==='Direct Replay'?'Source search board':'Search board')+
   (r.original_l3&&!r.holdout?empty('Retiming is missing or inconsistent with the sealed record.'):'')+v7Timing(r)+(r.original_l3?'<details><summary>Original search board L3 · Provenance only</summary><p>ABBA '+v7Ratio(r.original_l3.speedup)+' · BAAB '+v7Ratio(r.original_l3.baab_speedup)+'</p>'+v7Timing(r.original_l3)+'</details>':'')+
   (r.diff?diffBlock(r.diff):r.winner&&Object.keys(r.winner).every(k=>r.winner[k]===r.baseline?.[k])?empty('Reference retained'):empty('No patch available.'))+v7Slots(r)+
   (r.holdout_failure||r.blind_failure?empty('Primary timing failed verification.'):'')+
   (r.holdout_baab_failure||r.blind_baab_failure?empty('Retest failed verification.'):'')+'</details>').join(''));
 if(preview.length){
  const show=()=>{$('#transfer-diff').innerHTML=diffBlock(preview[Number($('#diff-arm').value)][1].diff)};
  bind('#diff-arm','change',show);
  show();
 }
}

function v7Ablation(groups){
 const byPair=new Map();
 for(const group of groups){
  const usable=group.filter(r=>Number.isFinite(r.speedup)&&r.speedup>0);
  const full=usable.filter(r=>r.policy==='autoopt_full');
  if(full.length!==1)continue;
  for(const alt of usable.filter(r=>r.policy.startsWith('no_')||r.policy==='common_parent')){
   const key=json([alt.platform,alt.planner,alt.coder,alt.source,alt.policy]);
   if(!byPair.has(key))byPair.set(key,{alt,ratios:[]});
   byPair.get(key).ratios.push(full[0].speedup/alt.speedup);
  }
 }
 if(!byPair.size)return '';
 const rows=Array.from(byPair.values(),({alt,ratios})=>({alt,n:ratios.length,mean:Math.exp(ratios.reduce((s,x)=>s+Math.log(x),0)/ratios.length)}));
 const scale=Math.max(1.05,...rows.map(r=>r.mean));
 return block('Paired ablations · L3 speedup of Full over each control','<p class="meta">Matched on platform, workload, both model roles, provenance and seed. Both sessions require L3 scores. A retained baseline scores 1×. Bars show geometric means and the line marks parity. </p>'+
  '<div class="tblbox"><table><thead><tr><th>Platform and model</th><th>Control</th><th>Pairs</th><th>Full / Control</th></tr></thead><tbody>'+
  rows.map(({alt,n,mean})=>'<tr><td>'+esc(v7Name(tierOf(alt)))+' · '+esc(v7Name(alt.planner))+(alt.planner===alt.coder?'':' → '+esc(v7Name(alt.coder)))+
   '</td><td>'+esc(v7Name(alt.policy))+'</td><td>'+n+'</td><td><svg width="150" height="12" aria-hidden="true"><rect width="'+(148*mean/scale)+'" height="12" fill="'+(mean>=1?'#197561':'#ad6936')+'"/>'+
   svgLine(148/scale,0,148/scale,12,'stroke="#20362c"')+'</svg> '+v7Ratio(mean)+'</td></tr>').join('')+'</tbody></table></div>');
}
function v7Controls(data,filters,recovered){
 if(filters.platform&&filters.platform!=='cyclesim-16nsm')return '';
 const p=data.positive_control;
 let controls='';
 if(p&&(!filters.task||filters.task===p.task)&&(!filters.planner||filters.planner==='codex_sol')&&(!filters.coder||filters.coder==='codex_sol')&&(!filters.source||filters.source==='v6_archive')){
  const cells=Object.entries(p.levels).map(([level,t])=>'<tr><th>'+esc(level)+'</th>'+['00','10','01','11'].map(k=>'<td>'+pretty(t.cycles[k])+'</td>').join('')+
   '<td>'+v7Ratio(t.gain)+'</td><td>'+pretty(t.interaction)+'</td><td>'+(t.correct?'All passed':'Review needed')+'</td></tr>').join('');
  controls+='<h3>Sol · stencil positive control</h3><p class="meta">Two edits were selected after inspecting earlier holdouts. Decision '+esc(p.slot)+' replays the combination. Additional model calls · '+esc(p.calls)+'. L3 speedup over the starting point · '+v7Ratio(p.speedup)+'. This control tests the combination mechanism.</p>'+
   '<div class="tblbox"><table><thead><tr><th> cycles</th><th>Start</th><th>Program</th><th>Architecture</th><th>Joint</th><th>Relative to best axis</th><th>Interaction cycles</th><th>Verify</th></tr></thead><tbody>'+cells+'</tbody></table></div>'+
   (p.diff?'<details><summary>Control source and configuration</summary>'+diffBlock(p.diff)+'</details>':'');
 }
 const calls=data.glm_recovery_calls||{};
 if(recovered.length||Object.keys(calls).length&&(!filters.source||filters.source==='glm_recovery')&&(!filters.planner||filters.planner==='opencode_glm5')){
  controls+='<h3>GLM · Recovery with adjusted timeout</h3>'+
   (recovered.length?'<div class="v7-grid">'+recovered.map(r=>v7Group([r])).join('')+'</div>':empty('No sealed recovery sessions match.'))+
   '<details><summary>Recovery attempts and failures</summary>'+pre(calls)+'</details>';
 }
 return controls?block('Additional controls · Reported separately',controls):'';
}
function v10Section(v){
 if(!v||!Object.keys(v).length)return '';
 const cs=v.cyclesim||{},gm=cs.geomean_across_workloads||{};
 const labels={program_only:'Program-Only (single-layer)',naive_ai:'Naive AI Coding',autoopt_evolve:'AutoOpt-Evolve (cold)',autoopt_evolve_kb:'AutoOpt-KB (leave-1-out)',autoopt_evolve_kbd:'AutoOpt-KBD (adaptive decay)'};
 const simRows=Object.entries(gm).map(([m,s])=>{
  const trig=m==='autoopt_evolve'?cs.online_auto_2x2_triggers_autoopt:Object.values(cs.workloads||{}).reduce((a,w)=>a+(w[m]?.auto_2x2_triggers||0),0);
  return '<tr><td>'+esc(labels[m]||m)+'</td><td>'+v7Ratio(s.B6?.median)+'</td><td>'+v7Ratio(s.B12?.median)+'</td><td><strong>'+v7Ratio(s.B18?.median)+'</strong></td><td>'+v7Ratio(s.B18?.min)+'..'+v7Ratio(s.B18?.max)+'</td><td>'+pretty(trig)+'</td></tr>';
 }).join('');
 const pa2=v.pa2_gpu?.by_host||{};
 const paRows=Object.entries(pa2).flatMap(([h,hm])=>Object.entries(hm).map(([m,s])=>'<tr><td>'+esc(h==='rtx3090'?'Ampere sm_86':h)+' · '+esc(labels[m]||m)+'</td><td><strong>'+v7Ratio(s.vs_cpu?.median)+'</strong></td><td>'+v7Ratio(s.vs_serial_gpu?.median)+'</td><td>'+(s.exact_match_all?pill('Bit-exact 12/12'):pill('Failed','warm'))+'</td></tr>')).join('');
 const vendors=v.open_cuda?.vendors||{},ot=v.open_cuda?.opentuner||{};
 const vRows=Object.entries(vendors).flatMap(([h,hv])=>[['cublas_pageable','cuBLAS GEMM+SiLU (pageable)'],['cublas_pinned','cuBLAS GEMM+SiLU (pinned)'],['cusparse_pageable','cuSPARSE SpMV (pageable)'],['cusparse_pinned','cuSPARSE SpMV (pinned)']].filter(([k])=>hv[k]).map(([k,lbl])=>{
  const r=hv[k],hostPct=r.request_ms>0?Math.max(0,100*(r.request_ms-r.kernel_ms)/r.request_ms):0;
  return '<tr><td>'+esc(hv.arch||h)+' · '+esc(lbl)+'</td><td>'+pretty(r.request_ms)+' ms</td><td>'+pretty(r.kernel_ms)+' ms</td><td>'+pretty(hostPct)+'% host</td></tr>';
 })).join('');
 const otLine=Object.entries(ot).map(([h,ov])=>{const s=ov.summary_geomean_3seed;return s?esc(ov.tier||h)+' OpenTuner (3-seed): B6 '+v7Ratio(s.B6?.median)+' → B12 '+v7Ratio(s.B12?.median)+' → B18 '+v7Ratio(s.B18?.median):'';}).filter(Boolean).join(' · ');
 const cards=cs.distilled_cards_autoopt||{};
 return block('V10 Self-Evolving Closed Loop · Multi-Generation & External Anchors',
  '<p class="meta">Three-seed closed-loop trajectories (B = 6 → 12 → 18), online zero-call 2×2 joins, real-GPU PA2 OpenROAD closure, OpenTuner, and native vendor ceilings.'+(cards.positive!=null?' Distilled cards: '+cards.positive+' positive, '+cards.refuted+' refuted.':'')+'</p>'+
  (simRows?'<h3>CycleSim Multi-Generation Self-Evolution (3 seeds)</h3><div class="tblbox"><table><thead><tr><th>Method</th><th>B6</th><th>B12</th><th>B18</th><th>B18 Spread</th><th>Online 2×2</th></tr></thead><tbody>'+simRows+'</tbody></table></div>':'')+
  (paRows?'<h3>OpenROAD PA2 Multi-Tile GPU Closure (12 unseen L3 tiles)</h3><div class="tblbox"><table><thead><tr><th>Target · Method</th><th>vs CPU Dijkstra</th><th>vs Serial GPU</th><th>Oracle</th></tr></thead><tbody>'+paRows+'</tbody></table></div>':'')+
  (vRows?'<h3>Native Vendor Ceilings (cuBLAS / cuSPARSE) & OpenTuner</h3>'+(otLine?'<p class="meta">'+otLine+'</p>':'')+'<div class="tblbox"><table><thead><tr><th>Library · Arch</th><th>Synchronized Request</th><th>Kernel Event</th><th>Host/Transfer Share</th></tr></thead><tbody>'+vRows+'</tbody></table></div>':''));
}

function drawPlatforms(){
 const d=S.platformData,f=S.platformFilters;
 const keys={platform:'Platform',task:'Task',planner:'Planner',coder:'Coder',policy:'Policies and ablations',source:'Provenance'};
 const filters=Object.entries(keys).map(([key,label])=>{
  const values=new Set([...d.sessions,...d.glm_recovery].map(r=>key==='platform'?tierOf(r):r[key]).filter(Boolean));
  if(key==='task')Object.keys(d.tasks).forEach(k=>values.add(k));
  const sorted=key==='task'?[...values].sort((a,b)=>parseInt(d.tasks[a])-parseInt(d.tasks[b])):[...values].sort();
  return selectField(label,'v7-'+key,opt('','All',f[key])+sorted.map(v=>opt(v,key==='task'?taskLabel(v):v7Name(v),f[key])).join(''));
 }).join('');
 const matches=r=>Object.keys(keys).every(k=>!f[k]||f[k]===(k==='platform'?tierOf(r):r[k]));
 const rows=d.sessions.filter(matches),recovered=d.glm_recovery.filter(matches);
 const groups=new Map();
 for(const r of rows){
  const key=json([r.task,r.platform,r.planner,r.coder,r.source,r.seed]);
  if(!groups.has(key))groups.set(key,[]);
  groups.get(key).push(r);
 }
 const trials=rows.filter(r=>r.policy!=='compile_only'),scored=trials.filter(r=>Number.isFinite(r.speedup)),fallback=scored.filter(r=>r.retained&&!r.eligible);
 const figures=d.figures.map(i=>'<figure><a href="/figures/f'+i+'.svg" target="_blank" rel="noopener"><img src="/figures/f'+i+'.svg" alt="Figure '+i+'"></a><figcaption>Figure '+i+'</figcaption></figure>').join('');
 const plots=[...groups.values()].sort((a,b)=>Number(a[0].policy==='compile_only')-Number(b[0].policy==='compile_only'));
 $('#view').innerHTML=targetSelector()+v7Fleet(d)+'<div class="controls v7-filters">'+filters+'<button id="v7-reset">Reset filters</button></div>'+
  '<p class="meta matrix-count">'+scored.length+' of '+trials.length+' sessions have L3 scores. '+fallback.length+' retained the reference without an eligible edit. '+(rows.length-trials.length)+' separate compilation checks.</p>'+
  v7Transfer(d.transfers||[],f)+v7Spmv(d.spmv||[],f)+
  (figures?'<details class="v7-paper card"><summary>Benchmark figures · '+d.figures.length+' </summary><div class="v7-grid">'+figures+'</div></details>':'')+
  ((!f.task||f.task==='eda_openroad_drt')&&(!f.platform||f.platform==='openroad-host')?v7Worker(d.worker):'')+
  v10Section(d.v10)+
  v7Controls(d,f,recovered)+v7Ablation(plots)+(plots.length?'<div class="v7-grid">'+plots.map(v7Group).join('')+'</div>':empty('No matching results.'));
 for(const k of Object.keys(keys))bind('#v7-'+k,'change',e=>{f[k]=e.target.value;drawPlatforms();$('#v7-'+k).focus()});
 bind('#v7-reset','click',()=>{S.platformFilters={};drawPlatforms()});
 bindTarget();
 $$('[data-transfer]').forEach(el=>el.addEventListener('click',catchUI(()=>v7OpenTransfer(el.dataset.transfer))));
 $$('.v7-item').forEach(el=>el.addEventListener('click',catchUI(()=>v7Open(el.dataset.evidence))));
}
async function platformView(){
 const data=await api('/api/platforms');
 if(S.view!=='platforms')return;
 S.platformUpdated=Date.now();S.platformFilters??={};
 if($('#v7-task')&&JSON.stringify(S.platformData)===JSON.stringify(data))return;
 S.platformData=data;drawPlatforms();
}
