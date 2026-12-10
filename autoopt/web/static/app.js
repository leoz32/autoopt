'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const S={view:'overview',study:'paper-exp2b-pa2-trap-aware',task:'',bucket:null,look:0,draft:null,logStudy:'',studioTask:'pa1-contest',runTask:'pa1-contest'};
const panels={
 overview:['Overview','M3 19h18M5 16V9m5 7V5m5 11v-5m5 5V7'],
 platforms:['GPU Targets & Matrix','M3 4h18v16H3zM8 4v16m6-16v16M3 10h18'],
 evolution:['Search Trajectories','M3 18h18M4 15l5-4 4 2 6-8M15 5h4v4'],
 resources:['Device Leases','M6 6h12v12H6zM9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4'],
 providers:['Model Providers','M3 6h18M3 12h18M3 18h18M8 3v6m8 0v6M6 15v6'],
 studio:['Contracts & Guards','M4 4h16v15H4zM8 8h8M8 12h3m2 2 2 2 4-5'],
 run:['Run Console','M3 5h18v14H3zM6 9l3 3-3 3m5 0h4']
};
const en={codex_luna:'Codex · GPT-6 Luna',codex_sol:'Codex · GPT-6.2 Sol',opencode_glm5:'OpenCode · GLM 5.3',opencode_qwen_max:'OpenCode · Qwen4 Max',codex_cli:'Codex CLI',claude_code:'Claude Code',opencode_glm:'OpenCode · GLM',opencode_deepseek:'OpenCode · DeepSeek',deepseek_r1:'DeepSeek Reasoner',deepseek:'DeepSeek',openai:'OpenAI',gemini:'Gemini',openai_compatible:'OpenAI Compatible',synthesis:'Local composer'};
const taskNames={'pa1-contest':'CycleSim CNN','pa1-basic':'CUDA CNN','pa2-basic':'OpenROAD implementation','pa2-contest':'OpenROAD detailed routing',
 c2_cnn:'Fused CNN',gemm_tiled:'Tiled GEMM',stencil_conv2d:'Stencil convolution',layernorm_affine:'Affine LayerNorm'};
const layerNames={probe:'Probe',program_kernel:'Kernel code',sim_microarch:'Microarchitecture',joint_2x2:'Joint experiment'};
function displayId(id){
 if(id.endsWith('-default'))return displayId(id.slice(0,-8))+' · Default';
 return String(id).replace(/^paper-exp(\d+[a-z]?)-/,'Study $1 · ').replace(/pa[12]-(?:basic|contest)/g,v=>taskNames[v]).replace(/\bpa1\b/gi,'CycleSim').replace(/\bpa2\b/gi,'Routing');
}
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const json=v=>JSON.stringify(v,null,2), pretty=n=>typeof n==='number'&&Number.isFinite(n)?n.toLocaleString('en-US',{maximumFractionDigits:3}):'—';
const empty=s=>'<p class="empty">'+esc(s)+'</p>';
const pill=(s,cls='')=>'<span class="pill '+cls+'">'+esc(s)+'</span>';
const opt=(v,label,sel)=>'<option value="'+esc(v)+'"'+(v===sel?' selected':'')+'>'+esc(label)+'</option>';
const named=(items,sel)=>items.map(id=>opt(id,en[id]||taskNames[id]||layerNames[id]||id,sel)).join('');
const pre=v=>'<pre>'+esc(typeof v==='string'?v:json(v))+'</pre>';
const cell=(label,value)=>'<dt>'+esc(label)+'</dt><dd>'+esc(value??'—')+'</dd>';
const block=(title,body,tags='')=>'<section class="card block"><div class="cardhead"><h2>'+esc(title)+'</h2>'+tags+'</div>'+body+'</section>';
const formField=(label,id,val,type='text',extra='')=>'<label>'+esc(label)+'<input id="'+id+'" type="'+type+'" value="'+esc(val)+'" '+extra+'></label>';
const selectField=(label,id,opts)=>'<label>'+esc(label)+'<select id="'+id+'">'+opts+'</select></label>';
const jp=(p,val)=>p+'?'+new URLSearchParams(val).toString();
async function api(path,body){
 const req=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-AutoOpt-CSRF':S.csrf},body:JSON.stringify(body)};
 const res=await fetch(path,req);const data=await res.json();if(!res.ok)throw new Error(data.error||('HTTP '+res.status));return data;
}
let toastTimer;
function notice(t){$('#notice').textContent=t;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('#notice').textContent='',5500)}
function catchUI(fn){return (...args)=>Promise.resolve().then(()=>fn(...args)).catch(e=>notice(e.message))}
function bind(id,event,fn){const el=$(id);if(!el)return;const handle=catchUI(fn);el.addEventListener(event,e=>{if(event==='submit')e.preventDefault();handle(e)})}
function showDrawer(title,html){$('#drawer-title').textContent=title;$('#drawer-body').innerHTML=html;if(!$('#drawer').open)$('#drawer').showModal();$('#drawer').scrollTop=0}
function rowIndex(r){return S.data.records.indexOf(r)}
function rowAttr(i){return ' data-row="'+i+'"'}
function linkrow(r){return '<button class="link"'+rowAttr(rowIndex(r))+'>'+esc(r.candidate_id)+'</button>'}
function bucket(r){const c=r.applicable_conditions||{},o=r.observation||{};return JSON.stringify([r.task_id,c.slice_id,r.fidelity,c.resource_budget,o.scope,o.unit])}
function counter(r){return r?.observation?.counters||{}}
function byDate(x){return Number.isFinite(x)?new Date(x*1000).toLocaleString():'—'}
function stat(label,value){return '<div class="stat"><small>'+esc(label)+'</small><b>'+esc(value)+'</b></div>'}
function outcomes(c){return pill(c||'Unclassified',/fail|regression|blocked/.test(c)?'warm':/gain/.test(c)?'':'neutral')}
function candidateRow(name,rung='L1'){const rows=S.data.records;return rows.find(x=>x.candidate_id===name&&x.fidelity===rung)||rows.find(x=>x.candidate_id===name)}
function svgLine(x1,y1,x2,y2,style){return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" '+style+'/>'}
function svgText(x,y,value,attrs=''){return '<text x="'+x+'" y="'+y+'" '+attrs+'>'+esc(value)+'</text>'}
function slope(rank){
 const a=rank.filter(r=>Number.isFinite(r.pure_search_ms_rank)&&Number.isFinite(r.with_prep_ms_rank));if(!a.length)return '';
 const y=n=>34+(n-1)*20,end=y(a.length)+14;
 let graph=svgText(185,15,'Query rank','text-anchor="end"')+svgText(359,15,'Inclusive rank');
 for(const r of a){
  const p=r.pure_search_ms_rank,t=r.with_prep_ms_rank,c=r.heavy_preparation?'#c26a19':'#1d4ed8',rec=candidateRow(r.candidate);
  graph+='<g'+(rec?rowAttr(rowIndex(rec))+' tabindex="0" role="button"':'')+'><title>'+esc(r.candidate)+' · '+pretty(r.pure_search_ms)+' → '+pretty(r.with_prep_ms)+' ms</title>'+svgLine(194,y(p)-3,349,y(t)-3,'stroke="'+c+'" stroke-width="2" opacity=".78"')+'<circle cx="194" cy="'+(y(p)-3)+'" r="3.4" fill="'+c+'"/><circle cx="349" cy="'+(y(t)-3)+'" r="3.4" fill="'+c+'"/>'+svgText(184,y(p),r.candidate+' '+p,'class="rtext" text-anchor="end"')+svgText(359,y(t),t+' '+r.candidate,'class="rtext"')+'</g>';
 }
 return '<div class="legend"><span>Queue or reference</span>'+(a.some(r=>r.heavy_preparation)?'<span class="heavy">Heavy preprocessing</span>':'')+'</div><svg class="chart" viewBox="0 0 540 '+end+'" role="img" aria-label="Query and inclusive rankings">'+graph+'</svg><figcaption>L1 rankings before and after charging preparation. Select a candidate to inspect its measurements.</figcaption>';
}
function funnel(rows){
 const groups=['L0','L1','L2','L3'],ns=groups.map(g=>new Set(rows.filter(r=>r.fidelity===g).map(r=>r.candidate_id)).size);
 const max=Math.max(...ns,1);let svg='';
 groups.forEach((g,i)=>{const y=8+i*40;svg+=svgText(0,y+14,g,'class="rtext"')+'<rect x="26" y="'+y+'" width="145" height="19" rx="3" fill="#edf0f5"/><rect x="26" y="'+y+'" width="'+145*ns[i]/max+'" height="19" rx="3" fill="'+['#94a3b8','#64748b','#3b82f6','#1d4ed8'][i]+'"/>'+svgText(180,y+14,ns[i],'class="rtext"');});
 return '<svg class="chart" viewBox="0 0 216 162" role="img" aria-label="Unique candidates by fidelity">'+svg+'</svg><figcaption>Distinct recorded candidates at each fidelity.</figcaption>';
}
function matrix(obj){
 const valid=obj?.validation||{},keys=['P','P+A','P+B','P+A+B'];if(!keys.every(k=>valid[k]))return '';
 return '<div class="matrix">'+keys.map(k=>{const c=valid[k],r=candidateRow(c.id,'L2');return '<button'+(r?rowAttr(rowIndex(r)):' disabled')+'>'+esc(k)+'<strong>'+pretty(c.cycles_per_image)+'</strong>'+esc(c.id)+'</button>'}).join('')+'</div><figcaption>L2 · cycles/image. A = '+esc(obj.A)+', B = '+esc(obj.B)+'. </figcaption>';
}
function lineage(rows){
 const bins=new Map();for(const r of rows){if(!r.parent_sha||!r.patch_sha)continue;if(!bins.has(r.parent_sha))bins.set(r.parent_sha,new Map());bins.get(r.parent_sha).set(r.patch_sha,r)}
 if(!bins.size)return empty('Parent fingerprint unavailable.');
 // A source parent's fingerprint is distinct from a paired timing reference key.
 let y=28,parts='';for(const [sha,byPatch] of bins){const arr=[...byPatch.values()],y0=y+((arr.length-1)*22)/2;
  parts+=svgText(4,y0,'Source '+sha.slice(0,10),'class="rtext"');
  for(const r of arr){parts+='<path d="M 115 '+(y0-4)+' C 180 '+(y0-4)+' 175 '+(y-4)+' 231 '+(y-4)+'" fill="none" stroke="#cbd3df"/><g'+rowAttr(rowIndex(r))+' role="button" tabindex="0"><circle cx="235" cy="'+(y-4)+'" r="3.5" fill="#1d4ed8"/>'+svgText(246,y,r.candidate_id+' · '+r.patch_sha.slice(0,8),'class="rtext"')+'</g>';y+=22;}y+=12;
 }
 return '<svg class="chart" viewBox="0 0 540 '+y+'" role="img" aria-label="Parent fingerprint and patch">'+parts+'</svg><figcaption>Each branch links one parent to the edits evaluated from it.</figcaption>';
}
function overview(){
 const d=S.data;if(!d)return;const rows=d.records.filter(r=>!S.task||r.task_id===S.task), buckets=new Map();
 for(const r of rows){const k=bucket(r);if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(r)}
 if(!buckets.has(S.bucket))S.bucket=[...buckets.keys()].find(k=>JSON.parse(k)[2]==='L1')||[...buckets.keys()][0]||null;
 const scoped=buckets.get(S.bucket)||[], filteredTask=[...new Set(rows.map(r=>r.task_id))], show2=filteredTask.includes('pa2-contest'), show1=filteredTask.includes('pa1-contest');
 const sorted=scoped.slice().sort((a,b)=>{
  const av=a.observation?.metric,bv=b.observation?.metric;
  return Number(!!b.observation?.correct)-Number(!!a.observation?.correct)||Number(Number.isFinite(bv))-Number(Number.isFinite(av))||((a.objective?.direction==='max'?-1:1)*(av-bv));
 });
 const selection='<div class="controls"><label class="fill">Study<select id="study">'+S.studies.map(r=>opt(r.id,displayId(r.id),S.study)).join('')+'</select></label>'+selectField('Task','filter',opt('','All tasks',S.task)+named(S.tasks,S.task))+(d.sealed?pill('Sealed'):'')+'<a class="view-link" href="#evolution">Search trajectories ↗</a></div>';
 const cards='<div class="kpis">'+stat('Distinct candidates',new Set(rows.map(r=>r.candidate_id)).size)+stat('Trials',rows.length)+stat('Correctness passed',rows.filter(r=>r.observation?.correct===true).length)+stat('Measured fidelity',new Set(rows.map(r=>r.fidelity)).size)+'</div>';
 const fig=(show2?slope(d.summary?.rankings||[]):'')||(show1?matrix(d.matrix):'');
 const feature='<div class="grid pair">'+block(fig?(show2?'Rank shift':'Program × architecture'):'Patch lineage',fig||lineage(rows))+block('Fidelity coverage',funnel(rows))+'</div>';
 const select='<select id="bucket" aria-label="Choose a comparison group">'+[...buckets.keys()].map((k,i)=>{const t=JSON.parse(k);return opt(String(i),[displayId(t[0]),t[2],t[1],t[3],t[5]].filter(Boolean).join(' · '),String([...buckets.keys()].indexOf(S.bucket)))}).join('')+'</select>';
 const table=sorted.length?'<p class="meta many">'+esc(scoped[0].observation?.scope||'')+'</p><div class="tblbox"><table><thead><tr><th>Rank</th><th>Patch</th><th>Target value</th><th>Paired speedup</th><th>Attribution</th></tr></thead><tbody>'+sorted.map((r,i)=>'<tr'+rowAttr(rowIndex(r))+'><td>'+String(i+1).padStart(2,'0')+'</td><td>'+linkrow(r)+'</td><td>'+pretty(r.observation?.metric)+' '+esc(r.observation?.unit)+'</td><td>'+(Number.isFinite(r.speedup)?pretty(r.speedup)+'×':'—')+'</td><td>'+outcomes(r.outcome_class)+'</td></tr>').join('')+'</tbody></table></div>':empty('No comparable measurements for this task and study.');
 const extra=fig?block('Patch lineage','<details><summary>Parent and patch</summary>'+lineage(rows)+'</details>'):'';
 const auditRows=(d.summary?.board_rows||[]).filter(x=>x.smoke_pass!==undefined&&(!S.task||x.task===S.task));
 const handoffs=auditRows.length?block('Task handoff',auditRows.map(r=>'<div class="rule"><div><b>'+esc(displayId(r.task))+'</b><div class="meta">'+esc(r.scope)+'</div></div>'+pill(r.decision,r.smoke_pass?'':'warm')+'</div>').join('')):'';
 const guards=d.guard_suite?.cases?block('Static guard checks','<p>'+esc(d.guard_suite.passed)+' / '+esc(d.guard_suite.total)+' violations blocked. </p>'+pre(d.guard_suite.cases)):'';
 const denied=(d.violations||[]).filter(v=>!S.task||v.task_id===S.task||(!v.task_id&&filteredTask.length===1&&filteredTask[0]===S.task));
 const blocked=denied.length?block('Blocked before compilation',auditHtml(denied)):'';
 const reports=Object.entries(d.archive_reports||{});
 if(!d.records.length&&Object.keys(d.summary||{}).length)reports.push(['summary.json',d.summary]);
 const archive=reports.length?block('Sealed study report',reports.map(([file,report])=>'<details><summary>'+esc(file)+'</summary>'+pre(report)+'</details>').join('')):'';
 $('#view').innerHTML=targetSelector()+selection+cards+handoffs+guards+archive+feature+'<div class="spacer"></div>'+block('Matched leaderboard',table,buckets.size?select:'')+extra+blocked;
 bindTarget();
 bind('#study','change',async e=>{S.study=e.target.value;S.bucket=null;await loadOverview()});bind('#filter','change',e=>{S.task=e.target.value;S.bucket=null;overview()});bind('#bucket','change',e=>{S.bucket=[...buckets.keys()][Number(e.target.value)];overview()});
}
async function loadOverview(){const mark=++S.look;const list=await api('/api/studies');S.studies=list.studies;if(!S.studies.some(s=>s.id===S.study))S.study=S.studies.find(x=>x.ledger)?.id||S.studies[0]?.id;
 if(!S.study){$('#view').innerHTML=targetSelector()+empty('No studies available.');bindTarget();return}const data=await api(jp('/api/study',{id:S.study}));if(mark!==S.look||S.view!=='overview')return;S.data=data;overview();}
function diffText(p){if(p.unified_diff)return p.unified_diff;const changes=Array.isArray(p.region_replace)?p.region_replace:p.region_replace?[p.region_replace]:[];
 return changes.map(r=>'--- a/'+r.path+'\n+++ b/'+r.path+'\n'+String(r.old).split('\n').map(v=>'-'+v).join('\n')+'\n'+String(r.new).split('\n').map(v=>'+'+v).join('\n')).join('\n')+(p.knobs?'\nConfiguration '+json(p.knobs):'');}
function diffBlock(text){return '<pre>'+text.split('\n').map(l=>'<span class="'+(l.startsWith('+')?'diff-plus':l.startsWith('-')?'diff-minus':'')+'">'+esc(l)+'</span>').join('\n')+'</pre>'}
async function inspect(i){const r=S.data.records[i];if(!r)return;const hyp=r.hypothesis||{},c=r.applicable_conditions||{},parent=S.data.records.find(p=>p.physical_key&&p.physical_key===r.reference_key),before=counter(parent),after=counter(r);
 const cols=Object.keys(after),h=Number(hyp.f),s=Number(hyp.local_speedup),bound=Number.isFinite(h)&&h>=0&&h<=1&&s>0?1/(1-h+h/s):null;
 const matched=S.data.decisions.filter(a=>a.candidate_id===r.candidate_id&&typeof (a.rationale||a.reason)==='string');
 const patch=await api(jp('/api/patch',{study:S.study,candidate:r.candidate_id}));const raw=diffText(patch.payload);
 const ctr=cols.length?'<div class="tblbox"><table><thead><tr><th>Counters</th><th>Reference</th><th>Candidate</th><th>Change</th></tr></thead><tbody>'+cols.map(k=>'<tr><td>'+esc(k)+'</td><td>'+pretty(before[k])+'</td><td>'+esc(typeof after[k]==='number'?pretty(after[k]):json(after[k]))+'</td><td>'+pretty(typeof before[k]==='number'&&typeof after[k]==='number'?after[k]-before[k]:null)+'</td></tr>').join('')+'</tbody></table></div>':empty('No counters recorded at this level.');
 showDrawer(r.candidate_id,'<div class="badge-row">'+pill(r.fidelity)+outcomes(r.outcome_class)+'</div><dl class="kv">'+cell('Task / slice',[displayId(r.task_id),c.slice_id].join(' / '))+cell('Scope',r.observation?.scope)+cell('Resource budget',typeof c.resource_budget==='object'?json(c.resource_budget):c.resource_budget)+cell('Amdahl Prediction',bound?pretty(bound)+'×':'—')+cell('Coverage bound',Number.isFinite(h)&&h>=0&&h<1?pretty(1/(1-h))+'×':'—')+cell('Measured speedup',r.speedup?pretty(r.speedup)+'×':'—')+cell('Evaluation time',typeof r.wall_cost_s==='number'?pretty(r.wall_cost_s)+' s':'—')+cell('Raw evidence',r.artifact)+'</dl><section><h3>Hypothesis and falsification test</h3>'+pre(hyp)+'</section><section><h3>Counter comparison</h3>'+ctr+'</section><section><h3>Decision summary</h3>'+(matched.length?pre(matched.map(x=>x.rationale||x.reason).join('\n')):empty('No public model summary is linked to this candidate.'))+'</section><section><h3>Source diff</h3>'+(raw?diffBlock(raw):empty('This record has no source patch.'))+'</section>');
}
async function resources(){
 const d=await api('/api/resources');if(S.view!=='resources')return;
 const mine=id=>d.leases.filter(r=>r.resource_id===id&&r.host===d.host);
 const sim=mine('cyclesim'),tm=mine('host_wall_timer'),slots=[];
 for(let i=0;i<d.cyclesim_slots;i++)slots.push('<div class="spread rule"><span>CycleSim #'+(i+1)+'</span>'+pill(sim[i]?.session_id||(tm.length?'Exclusive timing lock':'Idle'),sim[i]||tm.length?'warm':'')+'</div>');
 slots.push('<div class="spread rule"><span class="mono">host_wall_timer</span>'+pill(tm[0]?.session_id||(sim.length?'Waiting CycleSim':'Idle'),tm.length||sim.length?'warm':'')+'</div>');
 const leases=d.leases.length?'<div class="tblbox"><table><thead><tr><th>Resource / Purpose</th><th>Session</th><th>PID</th><th>Expires</th><th>Action</th></tr></thead><tbody>'+d.leases.map(r=>'<tr><td>'+esc(r.resource_id)+'<div class="meta">'+esc(r.purpose)+'</div></td><td>'+esc(r.session_id)+'</td><td>'+esc(r.pid)+'</td><td><progress value="'+Number(r.remaining_s)+'" max="'+Number(r.ttl_s)+'"></progress> '+Number(r.remaining_s)+' s</td><td><button class="small release" data-token="'+esc(r.token)+'">Release</button></td></tr>').join('')+'</tbody></table></div>':empty('No active leases.');
 $('#view').innerHTML=targetSelector()+
  block('Active leases',leases,'<button class="small" id="prune">Clear expired</button>')+
  '<div class="spacer"></div><div class="grid halves">'+block('CPU and simulator capacity',slots.join(''))+
  block('Environment','<dl class="kv">'+cell('Docker worker',d.docker)+cell('Worker bundle',d.h20_pack_ready?'Ready':'Missing inputs')+'</dl>')+'</div>'+
  '<div class="spacer"></div><div id="remote-state"></div>';
 bindTarget();
 if(S.readings?.has(S.target)&&!$('#gpu-target:focus')&&!$('#gpu-index:focus'))catchUI(detectTarget)();
 const archive=await api('/api/platforms');
 if(S.view!=='resources')return;
 $('#remote-state').innerHTML=v7Fleet(archive);
 bind('#prune','click',async()=>{await api('/api/resources/release',{});notice('Expired leases cleared');await resources()});
 $$('.release').forEach(b=>b.addEventListener('click',catchUI(async()=>{await api('/api/resources/release',{token:b.dataset.token});notice('Release request processed');await resources()})));
}
async function providersView(){
 const d=await api('/api/providers');if(S.view!=='providers')return;S.providers=d;const ids=['synthesis',...d.providers.map(r=>r.id)];
 const cards=d.providers.map(r=>'<article class="card"><div class="cardhead"><h2>'+esc(en[r.id])+'</h2>'+pill(r.available?'Available':'Setup needed',r.available?'':'neutral')+'</div><dl class="kv">'+cell('Model',r.model||'CLI Default')+cell(r.login_command?'Credentials':'API Key',r.login_command?(r.credential_status==='credential_detected'?'Detected ':'Unavailable'):(r.has_key?'********':'Empty'))+cell(r.login_command?'Execution path':'Endpoint',r.login_command?(r.executable||'Unavailable'):r.base_url)+'</dl><div class="actions"><button data-provider="'+esc(r.id)+'">Edit settings</button><button class="quiet ping" data-id="'+esc(r.id)+'">Test connection</button></div><div class="meta" id="ping-'+esc(r.id)+'" role="status"></div></article>').join('');
 $('#view').innerHTML=block('Model roles','<div class="form"><div class="formcols">'+selectField('Planner','planner-role',named(ids,d.bindings.planner))+selectField('Coder','coder-role',named(ids,d.bindings.coder))+'</div></div><p class="meta">Planner '+esc(en[d.roles.planner]||d.roles.planner)+' · Coder '+esc(en[d.roles.coder]||d.roles.coder)+'</p><div class="actions"><button class="primary" id="roles-save">Save roles</button></div>')+'<div class="spacer"></div><div class="grid tiles">'+cards+'</div>';
 bind('#roles-save','click',async()=>{await api('/api/providers/roles',{roles:{planner:$('#planner-role').value,coder:$('#coder-role').value}});notice('Roles saved');await providersView()});
 $$('[data-provider]').forEach(b=>b.addEventListener('click',()=>editProvider(d.providers.find(x=>x.id===b.dataset.provider))));
 $$('.ping').forEach(b=>b.addEventListener('click',catchUI(async()=>{b.disabled=true;try{const out=await api('/api/providers/test',{id:b.dataset.id});$('#ping-'+b.dataset.id).textContent=(out.connected&&out.json_ok?'Connection and JSON checks passed':'Connection test failed')+' · '+pretty(out.latency_ms)+' ms'+(out.error?' · '+out.error:'')}finally{b.disabled=false}})));
}
function editProvider(r){
 const isCli=!!r.login_command;
 const login=isCli?'<div><h3>Terminal login</h3><div class="actions"><code>'+esc(r.login_command)+'</code><button id="copy-login" type="button" class="small">Copy command</button></div></div>':'';
 const codex=['codex_cli','codex_luna','codex_sol'].includes(r.id);
 const fixed=['codex_luna','codex_sol','opencode_glm5','opencode_qwen_max'].includes(r.id);
 const lock=fixed?'readonly':'';
 const model=formField('Model name','p-model',r.model,'text',lock);
 const url=isCli?'':formField('Base URL','p-url',r.base_url,'url',lock);
 const key=formField('API Key','p-key','','password','autocomplete="new-password" placeholder="'+(r.has_key?'******** · Leave blank to keep':'Enter new credentials')+'"');
 const args=isCli&&!codex?'<label>Argument template<textarea id="p-args" rows="3">'+esc(r.args_template)+'</textarea></label>':'';
 const timer=formField('Request timeout (s)','p-time',r.timeout_s,'number','step="any" min="0.1" max="3600"');
 const temp=codex?'':formField('Temperature','p-temp',r.temperature,'number','min="0" max="2" step="any"');
 const reason=selectField('Reasoning effort','p-reason',codex?named(['low','medium'],r.reasoning):opt('','Default',r.reasoning)+named(['minimal','low','medium','high','xhigh'],r.reasoning));
 const body='<form id="provider-form" class="form">'+model+url+key+args+'<div class="formcols">'+timer+temp+'</div>'+reason+login+'<div class="actions"><button class="primary">Save settings</button></div></form>';
 showDrawer(en[r.id],body);bind('#copy-login','click',async()=>{await navigator.clipboard.writeText(r.login_command);notice('Login command copied')});
 $('#provider-form').addEventListener('submit',e=>{e.preventDefault();catchUI(async()=>{const v={model:$('#p-model').value,api_key:$('#p-key').value,timeout_s:Number($('#p-time').value),reasoning:$('#p-reason').value};if(!codex)v.temperature=Number($('#p-temp').value);if(isCli&&!codex)v.args_template=$('#p-args').value;if(!isCli)v.base_url=$('#p-url').value;
 await api('/api/providers/config',{id:r.id,values:v});$('#p-key').value='';$('#drawer').close();notice('Settings saved');await providersView()})()});
}
const ruleNames={FROZEN_FILE_TOUCH:'Frozen files and timers',EDITABLE_SYMBOL_ESCAPE:'Editable functions',PIPELINE_STAGE_DELETION:'Pipeline integrity',FORBIDDEN_PREPROCESSOR_OR_MACRO:'Blocked preprocessing and macros',FORBIDDEN_REGEX_OR_API:'Blocked patterns and external API',RESOURCE_BUDGET_VIOLATION:'Resource budget'};
const gateNames={accuracy:'Minimum accuracy',atol:'Absolute error',rtol:'Relative error',max_drv_delta:'Maximum DRV increase',max_drc_delta:'Maximum DRC increase',min_credible_speedup:'Minimum credible speedup'};
function collectProfile(){
 const d=structuredClone(S.draft);d.name=$('#pr-name').value;d.metric=$('#pr-metric').value;d.direction=$('#pr-dir').value;d.budget_s=Number($('#pr-budget').value);d.max_steps=Number($('#pr-steps').value);d.audit_fraction=Number($('#pr-audit').value);d.resource_scaled=$('#pr-resource').checked;
 d.layers=$$('.layer-check:checked').map(el=>el.value);for(const k of Object.keys(d.gates))d.gates[k]=Number($('#gate-'+k).value);
 for(const k of Object.keys(d.slices))d.slices[k]=[Number($('#lo-'+k).value),Number($('#hi-'+k).value)];
 d.rules.forEach((r,i)=>r.enabled=$('#rule-'+i).checked);return d;
}
function studioForm(){
 const d=S.draft,info=S.policyData;
 const obj='<div class="form">'+formField('Profile name','pr-name',d.name.endsWith('-default')?S.task_aliases[d.task]+'-custom':d.name)+formField('Metric or expression','pr-metric',d.metric,'text','list="metrics"')+'<datalist id="metrics">'+['cycles_per_image','pure_search_ms','with_prep_ms','process_wall_ms','stage_wall_s','full_flow_s','request_ms'].map(x=>'<option value="'+x+'">').join('')+'</datalist>'+selectField('Direction','pr-dir',opt('min','Minimize',d.direction)+opt('max','Maximize',d.direction))+'<div class="formcols">'+formField('Budget (s)','pr-budget',d.budget_s,'number','min=".1" max="86400" step="any"')+formField('Step limit','pr-steps',d.max_steps,'number','min="1" max="1000"')+formField('Blind audit rate','pr-audit',d.audit_fraction,'number','step=".001" min="0" max="1"')+'</div><label class="check"><input id="pr-resource" type="checkbox" '+(d.resource_scaled?'checked':'')+'>Allow resource expansion</label><fieldset><legend>Editable layers</legend>'+info.defaults.layers.map(k=>'<label class="check"><input class="layer-check" type="checkbox" value="'+esc(k)+'" '+(d.layers.includes(k)?'checked':'')+'>'+esc(layerNames[k]||k.replaceAll('_',' '))+'</label> ').join('')+'</fieldset><fieldset><legend>Quality threshold</legend><div class="formcols">'+Object.keys(d.gates).map(k=>formField(gateNames[k]||k,'gate-'+k,d.gates[k],'number','step="any"')).join('')+'</div></fieldset>'+(Object.keys(d.slices).length?'<fieldset><legend>Slice range [Start, End)</legend><div class="formcols">'+Object.entries(d.slices).map(([k,p])=>formField(k+' Start','lo-'+k,p[0],'number')+formField(k+' End','hi-'+k,p[1],'number')).join('')+'</div></fieldset>':'')+'<div><button id="save-profile" class="primary">Save profile</button></div></div>';
 const rules=d.rules.map((r,i)=>'<div class="rule"><div><label class="check"><input type="checkbox" id="rule-'+i+'" '+(r.enabled?'checked':'')+'>'+esc(ruleNames[r.kind]||r.kind)+'</label><br><code class="many">'+esc(r.id)+'</code>'+(r.pattern||r.paths?'<div class="meta many">'+esc(r.pattern||(r.paths||[]).join(', '))+'</div>':'')+'</div>'+(r.id===r.kind?'<button class="small self-rule" data-kind="'+esc(r.kind)+'">Self-test</button>':'')+'</div>').join('');
 const editor='<div class="guard-actions"><button class="primary" id="self-test">Run all guard checks</button><div id="self-result" role="status"></div></div>'+rules+'<details><summary>Add file or regex rule</summary><div class="form">'+formField('Identifier','rule-id','')+selectField('Rule type','rule-kind',opt('FROZEN_FILE_TOUCH','Frozen file paths')+opt('FORBIDDEN_REGEX_OR_API','Blocked code patterns'))+formField('File glob or regex','rule-value','')+'<button id="add-rule">Add to draft</button></div></details>';
 const audit=S.violations||[],hist=audit.length?audit.slice(-12).reverse().map(r=>'<details><summary>'+esc(r.candidate_id)+' · '+esc(byDate(r.time))+'</summary>'+pre(r.rules||r)+'</details>').join(''):empty('No blocked edits in this study.');
 const preflight='<div class="form">'+selectField('Edited layer','diff-layer',named(info.defaults.layers,d.layers[0]))+'<label>Unified diff<textarea rows="7" id="preview-diff" placeholder="--- a/Filename&#10;+++ b/Filename&#10;@@ …"></textarea></label></div><div class="actions"><button id="diff-test">Preview draft</button></div><div id="preflight-results"></div>';
 $('#view').innerHTML='<div class="controls">'+selectField('Task contract','studio-task',named(S.tasks,d.task))+selectField('Profile','switch-profile',info.profiles.filter(x=>x.task===d.task).map(x=>opt(x.name,displayId(x.name),S.loadedProfile)).join(''))+'</div><div class="spacer"></div><div class="grid halves">'+block('Objective',obj)+block('Static guardrails',editor)+'</div><div class="spacer"></div>'+block('Preview patch',preflight)+block('Rejection log','<div id="audit-status">'+hist+'</div>','<select id="audit-study" aria-label="Study for rejection log">'+S.studies.map(x=>opt(x.id,displayId(x.id),S.auditStudy||S.study)).join('')+'</select>');
 bind('#studio-task','change',async e=>{S.studioTask=e.target.value;S.loadedProfile=null;await studioView()});
 bind('#switch-profile','change',async e=>{S.loadedProfile=e.target.value;await studioView()});
 bind('#save-profile','click',async()=>{const d=collectProfile();await api('/api/profiles',{name:d.name,spec:d});S.loadedProfile=d.name;notice('Profile saved');await studioView()});
 bind('#audit-study','change',async e=>{S.draft=collectProfile();S.auditStudy=e.target.value;const s=await api(jp('/api/study',{id:S.auditStudy}));S.violations=s.violations;studioForm()});
 bind('#add-rule','click',()=>{const id=$('#rule-id').value.trim(),kind=$('#rule-kind').value,v=$('#rule-value').value.trim();if(!v||!/^[a-zA-Z0-9_-]+$/.test(id)||d.rules.some(r=>r.id===id))throw new Error('Enter a unique rule ID and a pattern.');S.draft=collectProfile();S.draft.rules.push({id,kind,enabled:true,...(kind==='FROZEN_FILE_TOUCH'?{paths:[v]}:{pattern:v})});studioForm()});
 async function self(kind){const res=await api(jp('/api/violations/self-test',kind?{task:d.task,rule_id:kind}:{}));if(!res.total){$('#self-result').innerHTML=empty('No fixtures for this task.');return}$('#self-result').innerHTML='<p class="guard-result '+(res.passed===res.total&&res.legal_control_passed?'ok':'failed')+'">Blocked '+res.passed+'/'+res.total+' violation fixtures · Legal control '+(res.legal_control_passed?'passed':'failed')+'</p><details><summary>Fixture details</summary>'+pre(res.cases)+'</details>';}
 bind('#self-test','click',()=>self());$$('.self-rule').forEach(b=>b.addEventListener('click',catchUI(()=>self(b.dataset.kind))));
 bind('#diff-test','click',async()=>{const raw=$('#preview-diff').value;if(!/^--- /m.test(raw)||!/^\+\+\+ /m.test(raw))throw new Error('Paste a unified diff with both file headers (--- and +++).');const res=await api('/api/violations/preflight',{task:d.task,profile:collectProfile(),candidate:{id:'preview',layer:$('#diff-layer').value,payload:{unified_diff:raw}}});$('#preflight-results').innerHTML='<div class="actions">'+pill(res.blocked?'Blocked':'Preview passed',res.blocked?'warm':'')+'</div>'+res.violations.map(v=>'<div>'+esc(v.rule_id)+' · '+esc(v.path)+diffBlock(v.diff)+'</div>').join('')});
}
async function studioView(){
 const list=await api('/api/studies');S.studies=list.studies;const info=await api(jp('/api/policies',{task:S.studioTask}));if(S.view!=='studio')return;
 S.policyData=info;S.loadedProfile=S.loadedProfile||info.defaults.name;S.draft=info.profiles.find(x=>x.name===S.loadedProfile)||info.defaults;const selected=S.studies.find(s=>s.id===(S.auditStudy||S.study));const data=selected?await api(jp('/api/study',{id:selected.id})):{violations:[]};if(S.view!=='studio')return;S.violations=data.violations;studioForm();
}
const commandFields=[['build_cmd','Build'],['l0_oracle_cmd','L0 Correctness'],['l1_screen_cmd','L1 Screen'],['l2_confirm_cmd','L2 Confirm'],['l3_holdout_cmd','L3 Holdout']];
function workspaceForm(roots){
 if(!roots.length)return block('Create a workspace task','<p>Before starting Studio, set AUTOOPT_TRUSTED_WORKSPACES to map project IDs to local directories. Registered projects can create their first task here.</p>');
 const area=(label,id,value)=>'<label>'+esc(label)+'<textarea id="wc-'+id+'" rows="2">'+esc(value)+'</textarea></label>';
 const fields=selectField('Trusted workspace','wc-workspace',named(roots,roots[0]))+
  formField('Task ID','wc-id','','text','required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*"')+
  formField('Objective','wc-desc','','text','required maxlength="1500"')+
  area('Editable functions (one-based, inclusive line numbers)','functions','[]')+
  '<small>Each entry needs file, function, first and last. Include only function body lines. Preserve the signature, boundaries and checks.</small>'+
  area('Frozen files (array of relative paths)','frozen','[]')+area('Knobs and allowed values','domain','{}')+area('Default knobs','knobs','{}')+
  commandFields.map(([key,label],i)=>area(label+' command (JSON argv)',key,i?'["python3","judge.py","L'+(i-1)+'"]':'[]')).join('')+
  '<div class="formcols">'+selectField('Evaluation board','wc-resource',named(['cpu','cuda'],'cpu'))+
  selectField('Execution mode','wc-det',opt('false','Separate processes, ABBA')+opt('true','Deterministic and reusable'))+
  formField('Command timeout (s)','wc-time',30,'number','required min="1" max="300"')+'</div>'+
  area('Metric parser (JSON fields or regex)','result','{"format":"json","metric":"metric","correct":"correct","counters":"counters","unit":"ms","direction":"min"}');
 return block('Create a workspace task','<form class="form" id="wc-form">'+fields+
  '<div><button class="primary" type="submit">Validate and preview</button> <button id="wc-save" type="button" disabled>Save previewed task</button> <button id="wc-download" type="button" disabled>Download task.json</button> <button id="wc-l0" type="button" disabled>Run saved baseline L0</button> <button id="wc-select" type="button" disabled>Use in search</button></div>'+
  '<div id="wc-output" role="status"></div></form>');
}
function bindWorkspaceForm(){
 if(!$('#wc-form'))return;
 let draft=null,saved=null;
 const value=k=>$('#wc-'+k).value;
 const parse=k=>{try{return JSON.parse(value(k))}catch{throw Error('Invalid JSON · '+k)}};
 const payload=()=>({workspace:value('workspace'),id:value('id'),description:value('desc'),functions:parse('functions'),frozen_files:parse('frozen'),
  knobs_domain:parse('domain'),default_knobs:parse('knobs'),deterministic:value('det')==='true',resource:value('resource'),timeout_s:Number(value('time')),
  result:parse('result'),...Object.fromEntries(commandFields.map(([k])=>[k,parse(k)]))});
 const show=r=>$('#wc-output').innerHTML=pre(r);
 const clear=()=>{draft=null;saved=null;$('#wc-save').disabled=true;$('#wc-download').disabled=true;$('#wc-l0').disabled=true;$('#wc-select').disabled=true;$('#wc-output').textContent=''};
 bind('#wc-form','input',clear);
 bind('#wc-form','submit',async e=>{e.preventDefault();clear();const body=payload(),result=await api('/api/custom-tasks/preview',body);
  if(json(body)!==json(payload()))return;draft=result;show({editable_functions:result.editable_previews,task:result.manifest});$('#wc-save').disabled=false;$('#wc-download').disabled=false});
 bind('#wc-save','click',async()=>{const p=draft;if(!p)return;const r=await api('/api/custom-tasks/create',{...payload(),preview_sha256:p.preview_sha256});
  if(draft!==p)return;saved=r.id;$('#wc-save').disabled=true;$('#wc-l0').disabled=false;$('#wc-select').disabled=false;show({saved:r.id,preview_sha256:r.preview_sha256});notice('Task saved')});
 bind('#wc-select','click',async()=>{const id=saved;if(!id)return;await runView();$('#custom-template').value=id;$('#custom-template').dispatchEvent(new Event('change'));$('#custom-study').focus()});
 bind('#wc-download','click',()=>{if(!draft)return;const a=document.createElement('a'),url=URL.createObjectURL(new Blob([json(draft.manifest)+'\n'],{type:'application/json'}));
  a.href=url;a.download='task.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
 bind('#wc-l0','click',async()=>{const id=saved;if(!id)return;$('#wc-l0').disabled=true;show('Building and measuring the reference in isolation…');
  try{const r=await api('/api/custom-tasks/l0',{id});if(saved===id)show(r)}finally{if(saved===id)$('#wc-l0').disabled=false}});
}
function customForms(tasks, providers) {
 if(!tasks.length)return '';
 const chooser=selectField('Trusted template','custom-template',tasks.map(t=>opt(t.id,t.id)).join(''));
 const providersList=['synthesis',...providers.providers.map(p=>p.id)];
 return block('External project', '<form class="form" id="custom-editor">'+chooser+'<div id="custom-fields"></div></form>'+
 '<form class="form" id="custom-launch"><div class="formcols">'+formField('Study name','custom-study','','text','required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*"')+
 selectField('Planner','custom-planner',named(providersList,providers.bindings.planner))+selectField('Coder','custom-coder',named(providersList,providers.bindings.coder))+
 formField('Time budget (s)','custom-budget',180,'number','min="1" max="86400" required')+formField('Decision','custom-steps',1,'number','min="1" max="32" required')+
 '</div><button class="primary">Run external task</button></form>');
}
function bindCustom(tasks) {
 const active=()=>tasks.find(t=>t.id===$('#custom-template').value);
 const populate=()=>{const t=active();if(!t)return;
   $('#custom-fields').innerHTML=formField('New task ID','custom-id','','text','pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" required')+
   '<label>Objective<textarea id="custom-objective" rows="3">'+esc(t.description)+'</textarea></label><div class="formcols">'+Object.entries(t.knobs_domain).map(([key,values],i)=>
    selectField(key,'custom-knob-'+i,values.map((v,j)=>opt(String(j),String(v),String(v===t.default_knobs[key]?j:-1))).join(''))).join('')+'</div>'+
   Object.entries(t.editable).flatMap(([f,rr])=>rr.map(n=>'<label><input type="checkbox" class="custom-region" checked value="'+esc(f+':'+n)+'">'+esc(f+' · '+n)+'</label>')).join('')+
   '<details><summary>Frozen files and commands</summary>'+pre({frozen:t.frozen,commands:t.commands,deterministic:t.deterministic})+'</details><button>Save as new task</button>';};
 if(!$('#custom-template'))return;populate();bind('#custom-template','change',populate);
 bind('#custom-editor','submit',async e=>{e.preventDefault();const t=active();const knobs=Object.fromEntries(Object.entries(t.knobs_domain).map(([k,v],i)=>[k,v[Number($('#custom-knob-'+i).value)]]));
  const out=await api('/api/custom-tasks',{id:$('#custom-id').value,base:t.id,description:$('#custom-objective').value,default_knobs:knobs,editable_regions:$$('.custom-region:checked').map(x=>x.value)});
  await runView();$('#custom-template').value=out.id;$('#custom-template').dispatchEvent(new Event('change'));notice('External task saved');});
 bind('#custom-launch','submit',async e=>{e.preventDefault();await api('/api/sessions',{task:'custom:'+active().id,study:$('#custom-study').value,planner:$('#custom-planner').value,coder:$('#custom-coder').value,
  budget_s:Number($('#custom-budget').value),max_steps:Number($('#custom-steps').value)});notice('External task started');await loadJobs();});
}
async function runView(){
 const [p,info,hw,custom]=await Promise.all([api('/api/providers'),api(jp('/api/policies',{task:S.runTask})),api('/api/resources'),api('/api/custom-tasks')]);if(S.view!=='run')return;
 const ids=['synthesis',...p.providers.map(v=>v.id)],defaults=info.defaults;
 const inputs=S.task_inputs?.[S.runTask];
 const unavailable=inputs?.available===false;
 const help=!unavailable?'':!inputs.requires_course?'<p role="status">'+esc(inputs.hint)+'</p>':'<p role="status">This task needs external inputs. Set <code>AUTOOPT_COURSE_ROOT</code> to the input directory and restart Studio, or use the <button type="button" id="fixture-demo" class="link">bundled routing fixture</button>.</p>';
 const form='<form id="launch" class="form"><div class="formcols">'+selectField('Task','run-task',named(S.tasks,S.runTask))+formField('New study name','run-id','','text','required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" placeholder="my-first-run"')+selectField('Profile','run-profile',opt('','Task default','')+info.profiles.filter(v=>v.task===S.runTask).map(v=>opt(v.name,displayId(v.name))).join(''))+selectField('Policy','run-policy',named(S.policies,'autoopt_full'))+selectField('Planner','run-planner',named(ids,p.bindings.planner))+selectField('Coder','run-coder',named(ids,p.bindings.coder))+formField('Budget (s)','run-budget',defaults.budget_s,'number','min=".1" max="86400" step="any" required')+formField('Step limit','run-steps',defaults.max_steps,'number','min="1" max="1000" required')+'</div>'+selectField('Local GPU','run-gpu',opt('','Default host capacity')+hw.gpus.map(g=>opt(g.uuid,'GPU '+g.index+' · '+g.name)).join(''))+help+'<div><button class="primary"'+(unavailable?' disabled':'')+'>Start session</button></div></form>';
 $('#view').innerHTML='<div class="grid halves">'+block('New session',form)+block('Background sessions','<div id="jobs">'+empty('Loading sessions…')+'</div>')+'</div><div class="spacer"></div>'+block('Console and ledger','<div id="job-log">'+empty('Select a session to inspect its log.')+'</div>','<span class="meta">Refreshes every 3 s</span>');
 bind('#fixture-demo','click',()=>{S.runTask='pa2-contest';return runView()});
 const validCards=custom.tasks.filter(t=>t.available!==false),invalidCards=custom.tasks.filter(t=>t.available===false);
 const stale=invalidCards.length?'<p class="scope-note">These tasks have stale source. Preview and save again. '+invalidCards.map(t=>esc(t.id)).join(', ')+'</p>':'';
 $('#view').insertAdjacentHTML('beforeend',stale+customForms(validCards,p)+workspaceForm(custom.workspaces||[]));bindCustom(validCards);bindWorkspaceForm();
 bind('#run-task','change',e=>{S.runTask=e.target.value;return runView()});
 bind('#run-profile','change',e=>{const pf=info.profiles.find(x=>x.name===e.target.value)||defaults;$('#run-budget').value=pf.budget_s;$('#run-steps').value=pf.max_steps});
 $('#launch').addEventListener('submit',e=>{e.preventDefault();const b=e.submitter;catchUI(async()=>{b.disabled=true;try{const d=await api('/api/sessions',{task:S.runTask,study:$('#run-id').value.trim(),policy:$('#run-policy').value,profile:$('#run-profile').value,planner:$('#run-planner').value,coder:$('#run-coder').value,budget_s:Number($('#run-budget').value),max_steps:Number($('#run-steps').value),gpu:$('#run-gpu').value});S.logStudy=d.study;notice('Session started');await loadJobs()}finally{b.disabled=false}})()});await loadJobs();
}
async function loadJobs(){const J=await api('/api/sessions');if(S.view!=='run'||!$('#jobs'))return;
 $('#jobs').innerHTML=J.sessions.length?J.sessions.map(x=>'<div class="rule"><div><button class="link select-job" data-id="'+esc(x.study)+'">'+esc(x.study)+'</button><div class="meta">'+esc(displayId(x.task))+' · '+esc(byDate(x.created))+'</div></div>'+pill(x.status,['failed','cancelled'].includes(x.status)?'warm':'neutral')+(['running','queued'].includes(x.status)?'<button class="small stop-job" data-id="'+esc(x.study)+'">Stop</button>':'')+'</div>').join(''):empty('No sessions started from this Studio.');
 $$('.select-job').forEach(b=>b.addEventListener('click',catchUI(async()=>{S.logStudy=b.dataset.id;await loadLog()})));
 $$('.stop-job').forEach(b=>b.addEventListener('click',catchUI(async()=>{await api('/api/sessions/stop',{study:b.dataset.id});notice('Stop requested');await loadJobs()})));
 if(!S.logStudy&&J.sessions.length)S.logStudy=J.sessions[0].study;if(S.logStudy)await loadLog();
}
async function loadLog(){const id=S.logStudy;const [log,s]=await Promise.all([api(jp('/api/log',{study:id})),api(jp('/api/study',{id}))]);if(S.view!=='run'||!$('#job-log')||S.logStudy!==id)return;
 $('#job-log').innerHTML='<div class="spread"><b>'+esc(id)+'</b>'+pill(s.records.length+' ledger entries')+'</div><pre class="terminal">'+esc(log.lines.join('\n')||'Waiting for output…')+'</pre>'+s.records.slice(-8).reverse().map(r=>'<div class="spread rule"><span class="mono">'+esc(r.candidate_id)+' · '+esc(r.fidelity)+'</span>'+outcomes(r.outcome_class)+'</div>').join('');}
const views={platforms:platformView,overview:loadOverview,evolution:evolutionView,resources,providers:providersView,studio:studioView,run:runView};
async function navigate(){
 const key=location.hash.slice(1);S.view=Object.hasOwn(views,key)?key:'overview';const p=panels[S.view];
 if($('#drawer').open)$('#drawer').close();$('#title').textContent=p[0];$('#location').textContent=p[0];document.title='AutoOpt · Cross-Layer GPU Optimization Studio';
 $$('#navigation a').forEach(a=>{const active=a.dataset.view===S.view;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
 $('#view').innerHTML=empty('Loading data…');
 try{await views[S.view]()}catch(e){$('#view').innerHTML=empty(e.message);notice(e.message)}
}
async function start(){
 $('#navigation').innerHTML=Object.entries(panels).map(([key,[title,path]])=>'<a data-view="'+key+'" href="#'+key+'"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+path+'"/></svg>'+esc(title)+'</a>').join('');
 $('#close').addEventListener('click',()=>$('#drawer').close());$('#drawer').addEventListener('click',e=>{if(e.target===$('#drawer')&&e.clientX<$('#drawer').getBoundingClientRect().left)$('#drawer').close()});
 document.addEventListener('click',e=>{const el=e.target.closest('[data-row]');if(el)catchUI(()=>inspect(Number(el.dataset.row)))()});
 document.addEventListener('keydown',e=>{if(['Enter',' '].includes(e.key)&&e.target.matches('svg [data-row]')){e.preventDefault();catchUI(()=>inspect(Number(e.target.dataset.row)))()}});
 const b=await api('/api/bootstrap');Object.assign(S,b);S.registry=await api('/api/gpu-targets');$('#connection').textContent='Connected';window.addEventListener('hashchange',navigate);$('#refresh').addEventListener('click',navigate);await navigate();
 let refresh=false,ts=0;setInterval(async()=>{if(document.hidden||refresh)return;refresh=true;try{if(S.view==='resources'&&!$('#drawer').open&&!$('#gpu-target:focus')&&!$('#gpu-index:focus')&&!$('#gpu-status details[open]')&&Date.now()-ts>9800){ts=Date.now();await resources()}else if(S.view==='platforms'&&!$('#drawer').open&&Date.now()-(S.platformUpdated||0)>14000)await platformView();else if(S.view==='run')await loadJobs();else if(S.view==='evolution'&&!$('#drawer').open&&Date.now()-(S.eUpdated||0)>9000){S.eUpdated=Date.now();await evolutionView();}
  else if(S.view==='studio'&&$('#audit-study')){const id=$('#audit-study').value;if(id){const x=await api(jp('/api/audit',{study:id}));if(S.view==='studio'&&$('#audit-status'))$('#audit-status').innerHTML=auditHtml(x.violations);}}
 }catch(e){notice(e.message)}finally{refresh=false}},3000);
}
function auditHtml(rows){return rows.length?rows.slice(-12).reverse().map(r=>'<details><summary>'+esc(r.candidate_id)+' · '+esc(byDate(r.time))+'</summary>'+pre(r.rules||r)+'</details>').join(''):empty('No blocked edits in this study.')}


const evoStudyLabels={'paper-exp8-multimodel-interleaved':'Interleaved model comparison','paper-exp5-live-open-evolution':'Primary','paper-exp5-transport-v1':'Transport sensitivity','paper-exp5-open':'Pilot','paper-exp5-codex-policy-controls':'Equal-budget controls (later window)'};
const evoPolicy={vanilla_reactive:'Reactive',single_layer:'Single-layer search',autoopt_full:'Cross-layer search'};
const evoColor={vanilla_reactive:'#c26a19',single_layer:'#64748b',autoopt_full:'#1d4ed8'};
const evoProvider={opencode_glm:'OpenCode Go · GLM',opencode_deepseek:'OpenCode Go · DeepSeek',codex_cli:'Codex CLI',codex_pair:'Codex CLI',deepseek_pair:'DeepSeek Reasoner / Chat'};
async function evolutionView(){
 const requested=S.eStudy;const d=await api(requested?jp('/api/evolution',{study:requested}):'/api/evolution');if(S.view!=='evolution'||requested!==S.eStudy)return;S.evolution=d;
 if(!d.study){$('#view').innerHTML=empty('No search traces available.');return}
 S.eWork=d.workloads.includes(S.eWork)?S.eWork:d.workloads[0];S.eProvider=d.providers.includes(S.eProvider)?S.eProvider:'';S.ePolicy=d.policies.includes(S.ePolicy)?S.ePolicy:'';S.eSession=S.eSession??'0';S.eAxis=S.eAxis||'elapsed_s';
 drawEvolution();
}
function drawEvolution(){
 const d=S.evolution, sessions=d.sessions.filter(r=>r.workload===S.eWork&&(!S.eProvider||r.provider===S.eProvider)&&(!S.ePolicy||r.policy===S.ePolicy)&&(S.eSession===''||String(r.session)===S.eSession));
 const control='<div class="controls">'+(d.studies.length>1?selectField('Study','e-study',d.studies.map(id=>opt(id,evoStudyLabels[id]||displayId(id),d.study)).join('')):'')+selectField('Workload','e-work',named(d.workloads,S.eWork))+selectField('Model family','e-provider',opt('','All',S.eProvider)+d.providers.map(v=>opt(v,evoProvider[v]||v,S.eProvider)).join(''))+selectField('Policy','e-policy',opt('','All',S.ePolicy)+d.policies.map(v=>opt(v,evoPolicy[v]||v,S.ePolicy)).join(''))+selectField('Session','e-session',opt('','All',S.eSession)+named([...new Set(d.sessions.filter(r=>r.workload===S.eWork).map(r=>String(r.session)))].sort(),S.eSession))+selectField('X-axis','e-axis',opt('elapsed_s','Elapsed wall time (s)',S.eAxis)+opt('eval_s','Evaluation cost (s)',S.eAxis))+'</div>';
 const points=sessions.flatMap(r=>r.points.filter(p=>Number.isFinite(p[S.eAxis])&&Number.isFinite(p.best_l1_speedup)));
 const maxX=Math.max(1,...points.map(p=>p[S.eAxis])),minY=Math.min(1,...points.map(p=>p.best_l1_speedup)),hi=Math.max(1.04,...points.map(p=>p.best_l1_speedup));
 const x=v=>58+580*v/maxX,y=v=>184-151*(v-minY)/(hi-minY);
 let curves='';
 for(let i=0;i<=4;i++){const xx=58+580*i/4,yy=184-151*i/4;curves+=svgLine(58,yy,638,yy,'class="guide"')+svgText(48,yy+4,pretty(minY+(hi-minY)*i/4)+'×','text-anchor="end"')+svgText(xx,204,pretty(maxX*i/4),'text-anchor="middle"');}
 for(const ses of sessions){
  const pts=ses.points.filter(p=>Number.isFinite(p[S.eAxis])&&Number.isFinite(p.best_l1_speedup));if(!pts.length)continue;
  const color=evoColor[ses.policy]||'#635a8d',dash=ses.session%2?'3 3':ses.provider==='codex_pair'?'7 3':'';
  const path='M '+x(0)+' '+y(1)+' '+pts.map(p=>'H '+x(p[S.eAxis])+' V '+y(p.best_l1_speedup)).join(' ');
  curves+='<path d="'+path+'" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+dash+'" fill="none"/>';
  curves+=pts.map(p=>'<g class="e-open" tabindex="0" role="button" data-session="'+esc(ses.id)+'" data-slot="'+p.slot+'"><title>'+esc(ses.id)+' · Step '+p.slot+' · '+pretty(p.best_l1_speedup)+'×</title><circle cx="'+x(p[S.eAxis])+'" cy="'+y(p.best_l1_speedup)+'" r="4.3" fill="'+color+'" stroke="white" stroke-width="1.2"/></g>').join('');
 }
 const unavailable=sessions.filter(r=>r.finished&&!r.estimable);
 const graph=points.length?'<div class="badge-row">'+[...new Set(sessions.map(s=>s.policy))].map(p=>'<span class="key-'+esc(p)+'">'+esc(evoPolicy[p]||p)+'</span>').join('')+'</div><svg class="chart" role="img" aria-label="Best screening speedup by session" viewBox="0 0 668 212">'+curves+'</svg><figcaption>Best L1 speedup by session. The horizontal axis shows '+(S.eAxis==='eval_s'?'cumulative evaluation cost at cold rates (s)':' elapsed wall time including model calls (s)')+'. Select a point to inspect the patch and counters.</figcaption>':empty(unavailable.length?'No model patch was recorded. Check individual calls below.':'No matching L1 measurements.');
 const table=sessions.length?'<div class="tblbox"><table><thead><tr><th>Model / Session</th><th>Policy</th><th>Steps</th><th>Estimate</th><th>L1 best</th><th>L3 holdout</th></tr></thead><tbody>'+sessions.map(r=>'<tr><td>'+esc(evoProvider[r.provider]||r.provider)+' / '+r.session+'</td><td>'+esc(evoPolicy[r.policy]||r.policy)+'</td><td>'+r.points.length+' / '+(d.planned_slots||'—')+'</td><td>'+pill(r.estimable?(r.sealed?'Sealed':'Candidate available'):r.finished?(d.phase==='interleaved_v6'?'Reference only':'Unavailable'):'Awaiting proposal',r.estimable?'':'warm')+'</td><td>'+(Number.isFinite(r.points.at(-1)?.best_l1_speedup)?pretty(r.points.at(-1).best_l1_speedup)+'×':'—')+'</td><td>'+(Number.isFinite(r.holdout_speedup)?pretty(r.holdout_speedup)+'×':r.finished&&!r.estimable?'Unavailable':'No measurements')+'</td></tr>').join('')+'</tbody></table></div>':empty('No sessions match these filters.');
 const seals=sessions.filter(r=>r.sealed).map(r=>'<details><summary>'+esc(r.id)+' · Inspect sealed evidence</summary>'+pre({winner:r.winner_sha,seal:r.seal_artifact,L3_candidate:r.holdout_evidence,L3_baseline:r.holdout_ref})+'</details>').join('');
 const all=sessions.flatMap(s=>s.points.map(p=>({s,p})));
 const steps=all.length?'<div class="tblbox"><table><thead><tr><th>Policy / Session</th><th>Step</th><th>Status</th><th>Model time</th><th>Published hypothesis</th></tr></thead><tbody>'+all.map(({s,p})=>'<tr><td>'+esc(evoPolicy[s.policy]||s.policy)+' / '+s.session+'</td><td>'+p.slot+'</td><td>'+outcomes(p.status)+'</td><td>'+pretty(p.model_s)+' s</td><td><button class="link e-open" data-session="'+esc(s.id)+'" data-slot="'+p.slot+'">Inspect trial</button></td></tr>').join('')+'</tbody></table></div>':empty('Completed steps appear here.');
 const dsFailures=d.sessions.filter(r=>r.provider==='deepseek_pair'&&r.finished&&!r.estimable);
 const errors=dsFailures.reduce((n,r)=>n+(r.error_counts.HTTPError||0),0);
 const diagnostics=d.phase==='formal'&&dsFailures.length?'<div class="scope-note"><b>DeepSeek primary cohort</b> '+dsFailures.length+' sessions yielded no candidate. Recorded '+errors+' HTTP errors. '+(d.postrun_transport_probes?.length?'Subsequent independent probes returned '+d.postrun_transport_probes.map(v=>esc(v.provider)+' HTTP '+esc(v.status)).join(', ')+'. ':'')+'</div>':'';
 const supplement=d.supplement?'<div class="scope-note"><b>Codex controls (later window)</b> Registered '+esc(d.supplement.registered_new_sessions)+' sessions and '+esc(d.supplement.slots)+' decisions. The curves show reactive and single-layer search. Full comes from an earlier study, '+esc(d.supplement.paired_full_study)+' ('+esc(d.supplement.previously_sealed_full_sessions)+' sessions). </div>':'';
 $('#view').innerHTML=control+diagnostics+supplement+'<div class="spacer"></div>'+block('Search convergence',graph,pill(evoStudyLabels[d.study]||displayId(d.study)))+block('Sessions and holdouts',table+seals)+block('Proposals and measurements',steps);
 bind('#e-study','change',async e=>{S.eStudy=e.target.value;await evolutionView()});
 for(const [id,k] of [['work','eWork'],['provider','eProvider'],['policy','ePolicy'],['session','eSession'],['axis','eAxis']])bind('#e-'+id,'change',e=>{S[k]=e.target.value;drawEvolution()});
 $$('.e-open').forEach(b=>{const open=catchUI(()=>openEvolution(b.dataset.session,Number(b.dataset.slot)));b.addEventListener('click',open);if(b.tagName.toLowerCase()==='g')b.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();open()}})});
}
async function openEvolution(id,slot){
 const s=S.evolution.sessions.find(r=>r.id===id),p=s?.points.find(r=>r.slot===slot);if(!p)return;
 const calls=Object.entries(p.calls).map(([r,m])=>'<div class="rule"><span>'+esc(r)+'</span><span>'+esc(m.actual_model||m.requested_alias||m.provider)+' · '+pretty(m.inference_s)+' s'+(m.ok?'':' · '+esc(m.error_class||'failed'))+'</span></div>').join('');
 const reason=p.reasoning_summary?'<p class="public-summary">'+esc(p.reasoning_summary)+'</p><p class="meta">Source · '+esc(p.summary_source)+' · Published hypothesis</p>':empty(p.origin==='automatic_composition'?'The controller combined earlier single-axis edits.':'The call provided no publishable hypothesis.');
 showDrawer((taskNames[s.workload]||s.workload)+' · Step '+slot,pill(p.status)+'<dl class="kv">'+cell('Session',s.id)+cell('Best L1 speedup',Number.isFinite(p.best_l1_speedup)?pretty(p.best_l1_speedup)+'×':'—')+(p.origin?cell('Proposal source',p.origin==='automatic_composition'?'Automatic combination':'Proposal'):'')+cell('Proposed layer',p.layer)+cell('Predicted counters',p.prediction.counter)+cell('Predicted direction',p.prediction.direction)+cell('Direction matched',p.direction_correct===true?'Yes':p.direction_correct===false?'No':'Unverified')+cell('Evidence',p.artifact)+'</dl>'+(p.composition&&Object.keys(p.composition).length?'<section><h3>Single-axis origins and common-parent replay</h3>'+pre(p.composition)+'</section>':'')+'<section><h3>Published decision summary</h3>'+reason+'</section><section><h3>Model calls</h3>'+(calls||empty('No archived calls.'))+'</section><section><h3>Measurements and counters</h3>'+(p.observations.length?pre(p.observations):empty('No measurements for this step.'))+'</section><section id="evo-patch"><h3>Patch</h3>'+empty(p.candidate_sha?'Checking patch identity…':'This step produced no patch.')+'</section>');
 const node=$('#evo-patch');if(!p.candidate_sha)return;
 const diff=await api(jp('/api/evolution/patch',{study:S.evolution.study,session:id,slot}));
 if($('#evo-patch')!==node||!$('#drawer').open)return;
 const sourceNote=diff.source_visibility==='fingerprint'?(diff.same_source?'The source fingerprints match. Only fingerprints are available.':'Only the source fingerprint was released.'):diff.source_visibility==='delta'?'The diff shows released changes. Fingerprints identify inherited code.':diff.same_source?'Kernel matches the parent.':'';
 node.innerHTML='<h3>Patch</h3>'+(diff.available?'<dl class="kv">'+cell('Parent',diff.parent_sha)+cell('Candidate fingerprint',diff.candidate_sha)+(diff.source_visibility==='fingerprint'?cell('Parent source SHA-256',diff.parent_source_sha256)+cell('Candidate source SHA-256',diff.source_sha256):'')+'</dl>'+(sourceNote?'<p class="meta">'+esc(sourceNote)+'</p>':'')+(diff.source_diff?diffBlock(diff.source_diff):'')+(Object.keys(diff.configuration_changes).length?'<h3>Launch or architecture changes</h3>'+pre(diff.configuration_changes):''):empty('No source snapshot matches this step.'));
}

start().catch(e=>{$('#connection').textContent='Connection failed';$('#view').innerHTML=empty(e.message)});
