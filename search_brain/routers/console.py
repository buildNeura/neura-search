"""
The console: company and operator pages that sit beside the search viewer (prefix /brain/console).

  GET /brain/console           opens the Skills page
  GET /brain/console/skills    list, read and write skills (company members)
  GET /brain/console/feed      the team feed: posts, comments, reactions (company members)
  GET /brain/console/forum     sections, threads, answers, accepted answers, votes
  GET /brain/console/sources   data sources: connect Gmail, pause, resume, disconnect
  GET /brain/console/admin     the operator's settings (the /brain/admin/* endpoints)

A page holds no data. Its script reads and writes through the existing JSON endpoints, which
decide who may see and change what; anonymous visitors are sent to the search page. Server values
reach the page only through textContent and createElement, never as HTML.

Each page is one raw string below; _page() adds the shared style, the top navigation and the
small script library (el, call, P) that every page uses.
"""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse

router = APIRouter(prefix="/brain/console", tags=["console"])

_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


# ---------------------------------------------------------------- shared parts

_STYLE = r"""<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#14161a;--muted:#4b5160;--line:#dde1e8;--accent:#1f5eff;--bad:#b42318;--ok:#0c6b4f;--soft:#eef3ff}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#181b21;--ink:#e8eaef;--muted:#a3a9b6;--line:#2c313b;--accent:#5b8cff;--bad:#f97066;--ok:#47cd89;--soft:#1d2535}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:16px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}
h3{font-size:15px;margin:16px 0 8px}h4{font-size:13px;margin:12px 0 4px;color:var(--muted)}
.sub{color:var(--muted);margin:0 0 20px}section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:0 0 16px;min-width:0}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}input,select,textarea{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 10px;max-width:100%}
input,textarea,select{width:100%}textarea{min-height:110px}textarea.short{min-height:70px}input[type=checkbox]{width:auto;margin:0}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end}.row>div{flex:1;min-width:150px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:8px 14px;cursor:pointer;white-space:nowrap}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}button:disabled{opacity:.55;cursor:default}
button[aria-pressed=true]{background:var(--soft);border-color:var(--accent);color:var(--accent)}
button.link{border:0;background:none;color:var(--accent);padding:2px 0;font-size:14px}
button.title{font-size:16px;font-weight:600;text-align:left;white-space:normal;color:var(--ink)}button.title:hover{color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:9px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:13px}td button{padding:4px 10px;font-size:13px}
.msg{min-height:1.4em;font-size:14px;margin-top:8px}.bad{color:var(--bad)}.ok{color:var(--ok)}.tag{font-size:12px;color:var(--muted)}
.wrap{overflow-x:auto}.mono{font-family:ui-monospace,monospace}.url{font-family:ui-monospace,monospace;font-size:12px;word-break:break-all}td.url{min-width:220px}
.text{white-space:pre-wrap;overflow-wrap:anywhere}.body{margin:12px 0}
.clamp{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.pill{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 9px;color:var(--muted);white-space:nowrap}
.pill.on{border-color:var(--ok);color:var(--ok)}.pill.warn{border-color:var(--bad);color:var(--bad)}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}
.nums{display:flex;flex-wrap:wrap;gap:10px 28px;margin:4px 0}.nums div b{display:block;font-size:20px}.nums:empty{display:none}
.item{border-top:1px solid var(--line);padding:12px 0}.item:first-child{border-top:0;padding-top:0}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}.chips button{border-radius:999px;padding:4px 12px;font-size:13px}
.chips button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}
.phead{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:0 0 4px}.phead h2,.phead h3{margin:0;flex:1;min-width:180px;font-size:17px}
.acts{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:0 12px}
.checks label{display:flex;gap:8px;align-items:center;color:var(--ink);font-size:14px;margin:10px 0 0}
.thread{display:flex;gap:12px}.grow{flex:1;min-width:0}
.vote{display:flex;flex-direction:column;align-items:center;min-width:42px}.vote button{padding:2px 8px;font-size:12px;line-height:1.2}
ol.steps li{margin:0 0 14px}ol.steps li div{margin-top:3px}
details{margin-top:10px}summary{cursor:pointer;color:var(--muted);font-size:14px}
nav.top{display:flex;flex-wrap:wrap;gap:4px;align-items:center;max-width:980px;margin:0 auto;padding:12px 16px 0}
nav.top a{color:var(--muted);text-decoration:none;font-size:14px;padding:6px 10px;border-radius:8px}
nav.top a:hover{background:var(--soft);color:var(--accent)}nav.top a[aria-current=page]{background:var(--soft);color:var(--accent);font-weight:600}
a{color:var(--accent)}[hidden]{display:none !important}
.toc div{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline;margin:0 0 6px}.toc b{font-size:13px;color:var(--muted);min-width:160px}
h2.grp{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:26px 0 10px}
</style>"""

# Operator-only links carry data-op and stay hidden until GET /brain/me says is_admin.
_NAV = r"""<nav class="top" aria-label="Pages">
<a href="/brain/graph/view">Search</a><a href="/brain/console/skills">Skills</a><a href="/brain/console/feed">Feed</a>
<a href="/brain/console/forum">Forum</a><a href="/brain/console/sources">Data sources</a><a href="/brain/people/manage">People</a>
<a href="/brain/crawl/manage" data-op hidden>Crawler</a><a href="/brain/console/admin" data-op hidden>Admin</a>
</nav>"""

# Every request goes through call(). Addresses with a variable part are written as templates and
# filled by P(), which encodes each value, so a page never builds an address by joining strings.
_LIB = r"""
const $=id=>document.getElementById(id);
function el(t,a,txt){const e=document.createElement(t);for(const k in (a||{}))e.setAttribute(k,a[k]);if(txt!==undefined&&txt!==null)e.textContent=String(txt);return e;}
function say(box,t,good){const m=typeof box==='string'?$(box):box;m.textContent=t||'';m.className='msg '+(good?'ok':'bad');}
function P(tpl,vals,query){
  let p=tpl.replace(/\{(\w+)\}/g,(m,k)=>encodeURIComponent(String(vals[k])));
  if(query){const q=new URLSearchParams();for(const k in query){const v=query[k];if(v!==undefined&&v!==null&&v!=='')q.set(k,String(v));}
    const s=q.toString();if(s)p+='?'+s;}
  return p;}
async function call(method,path,body){
  const r=await fetch(path,{method,credentials:'same-origin',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});
  const d=await r.json().catch(()=>({}));
  if(!r.ok){let m=(d&&d.detail)||'That did not work. Try again.';
    if(Array.isArray(m))m=m.map(x=>(x&&x.msg)||String(x)).join('; ');else if(typeof m!=='string')m=JSON.stringify(m);
    if(r.status===401)m='You are signed out. Sign in again on the search page.';
    const e=new Error(m);e.status=r.status;throw e;}
  return d;}
const num=v=>Number(v||0).toLocaleString();
const arr=v=>Array.isArray(v)?v:[];
function obj(v){if(typeof v==='string'){try{return JSON.parse(v)||{};}catch(e){return {};}}return v||{};}
function when(iso){if(!iso)return '';const d=new Date(iso);return isNaN(d)?String(iso):d.toLocaleString();}
function ago(iso){if(!iso)return '';const s=(Date.now()-new Date(iso).getTime())/1000;if(isNaN(s))return '';
  if(s<60)return 'just now';if(s<3600)return Math.floor(s/60)+' min ago';if(s<86400)return Math.floor(s/3600)+' h ago';
  const d=Math.floor(s/86400);return d+(d===1?' day ago':' days ago');}
function plural(n,one,many){return num(n)+' '+(Number(n)===1?one:many);}
function safeHref(u){const s=String(u||'');return /^https?:\/\//i.test(s)?s:null;}
function emptyRow(tb,cols,text){const tr=el('tr');tr.appendChild(el('td',{colspan:String(cols),class:'tag'},text));tb.appendChild(tr);}
function authorOf(x){const c=obj(x&&x.created_by);return c.name||'Someone';}
let ME=null;
async function boot(){
  const me=await call('GET','/brain/me').catch(()=>({anonymous:true}));
  if(me.anonymous){location.replace('/brain/graph/view');return null;}
  for(const a of document.querySelectorAll('[data-op]'))a.hidden=!me.is_admin;
  for(const a of document.querySelectorAll('nav.top a'))if(a.getAttribute('href')===location.pathname)a.setAttribute('aria-current','page');
  ME=me;return me;}
"""


def _page(title: str, part: str) -> str:
    """A whole self-contained page: head and style, the navigation, the library, then the page."""
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
            '<title>' + title + '</title>\n' + _STYLE + '</head><body>\n' + _NAV +
            '\n<script>' + _LIB + '</script>\n' + part + '</body></html>')


# ---------------------------------------------------------------- skills

_SKILLS = r"""<main>
<h1>Skills</h1>
<p class="sub">Step-by-step procedures written from your company's knowledge: the steps, the rules, who approves, and what must never happen. AI assistants connected to this install can follow them.</p>

<section id="nocompany" hidden><h2>Skills belong to a company</h2>
  <p class="tag">You are not a member of a company yet. Ask an owner or admin to add you.</p></section>

<div id="listview" hidden>
<section id="newsec"><h2>Write a skill</h2>
  <p class="tag">Name a process and ask how it is done. The brain reads what your company already has (uploads, posts, connected sources) and writes the procedure. It runs in the background, usually within a minute, and uses this install's AI model.</p>
  <div class="row"><div><label for="skname">Name (lowercase words joined by dashes)</label><input id="skname" autocomplete="off" maxlength="64" placeholder="handle-refund"></div>
  <div><label for="skvis">Who can see it</label><select id="skvis"><option value="company">Everyone in the company</option><option value="role">Owners and admins</option><option value="account">Only me</option></select></div></div>
  <label for="skq">What should it explain?</label>
  <textarea id="skq" maxlength="500" placeholder="How do customer refunds get handled, including exceptions and who approves them?"></textarea>
  <div class="acts"><button id="skgo" class="primary" type="button">Write skill</button></div>
  <div class="msg" id="skmsg" role="status"></div>
</section>
<section><div class="phead"><h2>Your company's skills</h2><button id="skreload" type="button">Refresh</button></div>
  <div class="wrap"><table><thead><tr><th>Skill</th><th>State</th><th>Version</th><th></th></tr></thead><tbody id="skrows"></tbody></table></div>
  <div class="msg" id="listmsg" role="status"></div>
</section>
</div>

<div id="detail" hidden>
  <p><button id="back" class="link" type="button">&larr; All skills</button></p>
  <section id="dhead"></section>
  <div id="dbody"></div>
</div>
</main>
<script>
const STATE={active:'Ready',compiling:'Being written',failed:'Failed',superseded:'Replaced'};
let POLL=null;
function pill(status){return el('span',{class:'pill'+(status==='active'?' on':status==='failed'?' warn':'')},STATE[status]||status);}
async function loadList(){
  const d=await call('GET','/brain/skills');const list=arr(d.skills);const tb=$('skrows');tb.textContent='';
  if(!list.length)emptyRow(tb,4,'No skills yet. Write the first one above, for example handle-refund.');
  for(const s of list){const tr=el('tr');
    const c=el('td');c.appendChild(el('div',{class:'mono'},s.name));
    const line=s.status==='failed'?(s.error||'Writing failed.'):(s.summary||s.title||'');if(line)c.appendChild(el('div',{class:'tag'},line));tr.appendChild(c);
    const st=el('td');st.appendChild(pill(s.status));
    if(typeof s.confidence==='number')st.appendChild(el('div',{class:'tag'},'Confidence '+Math.round(s.confidence*100)+'%'));tr.appendChild(st);
    tr.appendChild(el('td',{},'v'+s.version));
    const a=el('td');if(s.status!=='compiling'){const b=el('button',{type:'button'},'Open');b.onclick=()=>openSkill(s.name);a.appendChild(b);}
    tr.appendChild(a);tb.appendChild(tr);}
  const busy=list.some(s=>s.status==='compiling');
  if(busy&&!POLL)POLL=setInterval(()=>{loadList().catch(()=>{});},4000);
  if(!busy&&POLL){clearInterval(POLL);POLL=null;}
}
function listSection(parent,title,items){
  const xs=arr(items);if(!xs.length)return;
  const s=el('section');s.appendChild(el('h2',{},title));const ul=el('ul');for(const x of xs)ul.appendChild(el('li',{},x));s.appendChild(ul);parent.appendChild(s);}
async function openSkill(name){
  $('listview').hidden=true;$('detail').hidden=false;window.scrollTo(0,0);
  const head=$('dhead'),body=$('dbody');head.textContent='';body.textContent='';head.appendChild(el('p',{class:'tag'},'Loading…'));
  let s;
  try{s=await call('GET',P('/brain/skills/{name}',{name}));}catch(e){head.textContent='';head.appendChild(el('p',{class:'bad'},e.message));return;}
  head.textContent='';
  const top=el('div',{class:'phead'});top.appendChild(el('h2',{class:'mono'},s.name));top.appendChild(pill(s.status));head.appendChild(top);
  head.appendChild(el('div',{class:'tag'},'Version '+s.version+(s.compiled_at?' · written '+when(s.compiled_at):'')));
  if(s.title)head.appendChild(el('p',{},s.title));
  if(s.stale)head.appendChild(el('p',{class:'bad'},s.stale_reason||'The knowledge behind this skill changed since it was written. Write it again to update it.'));
  if(s.status==='failed')head.appendChild(el('p',{class:'bad'},s.error||'Writing failed.'));
  if(s.summary)head.appendChild(el('p',{class:'text'},s.summary));
  if(s.process_query)head.appendChild(el('p',{class:'tag'},'Written from the question: '+s.process_query));
  const again=el('button',{type:'button'},'Write it again');again.onclick=()=>rewrite(s);head.appendChild(again);
  const srcs=arr(s.sources);const idx={};srcs.forEach((x,i)=>{if(x&&x.node_id)idx[x.node_id]=i+1;});
  listSection(body,'What you need first',s.inputs_needed);
  const steps=arr(s.steps);
  if(steps.length){const sec=el('section');sec.appendChild(el('h2',{},'Steps'));const ol=el('ol',{class:'steps'});
    for(const raw of steps){const st=typeof raw==='string'?{action:raw}:(raw||{});const li=el('li');li.appendChild(el('b',{},st.action||''));
      const flags=[];if(st.needs_human)flags.push('A person must check this step');if(st.uncited)flags.push('No source backs this step');
      if(flags.length)li.appendChild(el('div',{class:'tag bad'},flags.join(' · ')));
      if(st.detail)li.appendChild(el('div',{class:'text'},st.detail));
      for(const x of arr(st.decision_rules))li.appendChild(el('div',{},'Rule: '+x));
      for(const x of arr(st.exceptions))li.appendChild(el('div',{},'Exception: '+x));
      if(st.approver)li.appendChild(el('div',{},'Approved by: '+st.approver));
      const cites=arr(st.citations).map(c=>idx[c]?'['+idx[c]+']':null).filter(Boolean);
      if(cites.length)li.appendChild(el('div',{class:'tag'},'Sources '+cites.join(' ')));
      ol.appendChild(li);}
    sec.appendChild(ol);body.appendChild(sec);}
  listSection(body,'Never do this',s.guardrails);
  listSection(body,'Not known yet: ask a person',s.unknowns);
  if(srcs.length){const sec=el('section');sec.appendChild(el('h2',{},'Sources ('+srcs.length+')'));const ol=el('ol');
    for(const x of srcs){const li=el('li');li.appendChild(document.createTextNode((x&&x.label)||'Untitled'));
      if(x&&x.content_date)li.appendChild(el('span',{class:'tag'},' · '+x.content_date));
      const h=safeHref(x&&x.source_url);
      if(h){li.appendChild(document.createTextNode(' '));li.appendChild(el('a',{href:h,target:'_blank',rel:'noopener noreferrer'},'Open'));}
      ol.appendChild(li);}
    sec.appendChild(ol);body.appendChild(sec);}
}
function rewrite(s){
  $('detail').hidden=true;$('listview').hidden=false;$('skname').value=s.name;$('skq').value=s.process_query||'';
  say('skmsg','Check the question and who can see it, then press Write skill. The new version replaces this one when it is ready.',true);
  $('newsec').scrollIntoView();$('skq').focus();}
$('skgo').onclick=async()=>{
  const vis=$('skvis').value;
  const body={name:$('skname').value.trim().toLowerCase(),process_query:$('skq').value.trim(),visibility:vis,
              allowed_roles:vis==='role'?['admin']:[],allowed_users:[]};
  if(!/^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$/.test(body.name)){say('skmsg','The name needs 3 to 64 lowercase letters, numbers or dashes, like handle-refund.');return;}
  if(body.process_query.length<3){say('skmsg','Say what the skill should explain.');return;}
  const b=$('skgo');b.disabled=true;
  try{await call('POST','/brain/skills/compile',body);$('skname').value='';$('skq').value='';
    say('skmsg','Started. It shows as Being written below until it is ready.',true);await loadList();}
  catch(e){say('skmsg',e.message);}finally{b.disabled=false;}};
$('skreload').onclick=()=>{loadList().catch(e=>say('listmsg',e.message));};
$('back').onclick=()=>{$('detail').hidden=true;$('listview').hidden=false;loadList().catch(e=>say('listmsg',e.message));};
(async()=>{
  const me=await boot();if(!me)return;
  if(!me.tenant_id){$('nocompany').hidden=false;return;}
  $('listview').hidden=false;loadList().catch(e=>say('listmsg',e.message));
})();
</script>"""


# ---------------------------------------------------------------- feed

_FEED = r"""<main>
<h1>Team feed</h1>
<p class="sub">Ideas, write-ups, questions and feedback from your company. Every post becomes searchable company knowledge as soon as it is shared.</p>

<section id="nocompany" hidden><h2>The feed belongs to a company</h2>
  <p class="tag">You are not a member of a company yet. Ask an owner or admin to add you.</p></section>

<div id="listview" hidden>
<section><h2>New post</h2>
  <label for="ptitle">Title</label><input id="ptitle" maxlength="200" autocomplete="off" placeholder="A shorter checklist for incidents">
  <label for="pbody">Post</label><textarea id="pbody" maxlength="64000" placeholder="Share the idea, the write-up or the feedback"></textarea>
  <div class="row"><div><label for="pkind">Kind</label><select id="pkind"></select></div>
  <div><label for="pvis">Who can see it</label><select id="pvis"><option value="company">Everyone in the company</option><option value="role">Owners and admins</option><option value="account">Only me</option></select></div>
  <div style="flex:0"><button id="pgo" class="primary" type="button">Post</button></div></div>
  <div class="msg" id="pmsg" role="status"></div>
</section>
<section><h2>Posts</h2>
  <div class="chips" id="chips" role="group" aria-label="Show posts of one kind"></div>
  <div id="posts"></div>
  <div class="acts"><button id="more" type="button" hidden>Show older posts</button></div>
  <div class="msg" id="listmsg" role="status"></div>
</section>
</div>

<div id="detail" hidden>
  <p><button id="back" class="link" type="button">&larr; Back to the feed</button></p>
  <section id="post"></section>
  <section><h2 id="ccount">Comments</h2><div id="comments"></div>
    <label for="ctext">Add a comment</label><textarea id="ctext" class="short" maxlength="4000"></textarea>
    <div class="acts"><button id="cgo" class="primary" type="button">Comment</button></div>
    <div class="msg" id="cmsg" role="status"></div>
  </section>
</div>
</main>
<script>
const KINDS=[['idea','Idea'],['brainstorm','Brainstorm'],['article','Article'],['blog','Blog post'],['question','Question'],['praise','Praise'],['complaint','Complaint'],['note','Note']];
const KIND=Object.fromEntries(KINDS);
const SEEN={company:'Everyone in the company',role:'Some roles',account:'Only some people',public:'Everyone'};
const REACT=[['up','Helpful'],['insightful','Insightful'],['down','Not helpful']];
const PAGE=30;
let FILTER='',OLDEST=null,OPEN=null;
for(const [v,l] of KINDS)$('pkind').appendChild(el('option',{value:v},l));
function kindOf(p){return p.kind?' · '+(KIND[p.kind]||p.kind):'';}
function drawChips(){
  const box=$('chips');box.textContent='';
  for(const [v,l] of [['','All'],...KINDS]){const b=el('button',{type:'button','aria-pressed':String(FILTER===v)},l);
    b.onclick=()=>{FILTER=v;drawChips();loadPosts(true).catch(e=>say('listmsg',e.message));};box.appendChild(b);}}
async function loadPosts(reset){
  if(reset)OLDEST=null;
  const d=await call('GET',P('/brain/posts',{},{kind:FILTER,limit:PAGE,before:OLDEST}));
  const box=$('posts');if(reset)box.textContent='';const posts=arr(d.posts);
  if(reset&&!posts.length)box.appendChild(el('p',{class:'tag'},FILTER?'No posts of this kind yet.':'No posts yet. Share the first one above.'));
  for(const p of posts){const it=el('div',{class:'item'});
    const t=el('button',{type:'button',class:'link title'},p.title);t.onclick=()=>openPost(p);it.appendChild(t);
    it.appendChild(el('div',{class:'tag'},authorOf(p)+' · '+ago(p.created_at)+kindOf(p)));
    it.appendChild(el('div',{class:'text clamp'},p.body||''));
    const r=p.reactions||{};
    it.appendChild(el('div',{class:'tag'},num(r.up)+' helpful · '+num(r.insightful)+' insightful · '+plural(p.comments,'comment','comments')));
    box.appendChild(it);}
  if(posts.length)OLDEST=posts[posts.length-1].created_at;
  $('more').hidden=posts.length<PAGE;
}
async function openPost(p){
  OPEN=p;$('listview').hidden=true;$('detail').hidden=false;window.scrollTo(0,0);say('cmsg','',true);
  const box=$('post');box.textContent='';
  box.appendChild(el('h2',{},p.title));
  box.appendChild(el('div',{class:'tag'},authorOf(p)+' · '+ago(p.created_at)+kindOf(p)+' · '+(SEEN[p.visibility]||p.visibility)));
  const body=el('div',{class:'text body'},p.body||'');box.appendChild(body);
  const bar=el('div',{class:'acts'});const rmsg=el('div',{class:'msg',role:'status'});box.appendChild(bar);box.appendChild(rmsg);
  let counts=p.reactions||{},mine=null;
  function drawReacts(){bar.textContent='';
    for(const [k,l] of REACT){const b=el('button',{type:'button','aria-pressed':String(mine===k)},l+' '+num(counts[k]));
      b.onclick=async()=>{const next=mine===k?null:k;
        try{const r=await call('POST',P('/brain/nodes/{id}/react',{id:p.qa_id}),{kind:next});counts=r.reactions||{};mine=next;rmsg.textContent='';drawReacts();}
        catch(e){say(rmsg,e.message);}};
      bar.appendChild(b);}}
  drawReacts();
  loadComments().catch(e=>say('cmsg',e.message));
  if((p.body||'').length>=2000){   // the feed sends a preview; the post itself has the whole text
    try{const n=await call('GET',P('/brain/nodes/{id}',{id:p.qa_id}));if(OPEN===p&&n&&n.answer)body.textContent=n.answer;}catch(e){}}
}
async function loadComments(){
  const p=OPEN;const d=await call('GET',P('/brain/nodes/{id}/comments',{id:p.qa_id}));if(OPEN!==p)return;
  const box=$('comments');box.textContent='';const cs=arr(d.comments);
  $('ccount').textContent=cs.length?plural(cs.length,'comment','comments'):'Comments';
  if(!cs.length)box.appendChild(el('p',{class:'tag'},'No comments yet.'));
  for(const c of cs){const it=el('div',{class:'item'});
    it.appendChild(el('div',{class:'tag'},(c.author_name||'Someone')+' · '+ago(c.created_at)));
    it.appendChild(el('div',{class:'text'},c.body));
    if(c.user_id===ME.user_id||ME.can_manage_people||ME.is_admin){
      const b=el('button',{type:'button',class:'link'},'Remove');
      b.onclick=async()=>{if(!confirm('Remove this comment?'))return;
        try{await call('DELETE',P('/brain/comments/{id}',{id:c.comment_id}));await loadComments();}catch(e){say('cmsg',e.message);}};
      it.appendChild(b);}
    box.appendChild(it);}
}
$('pgo').onclick=async()=>{
  const vis=$('pvis').value;
  const body={title:$('ptitle').value.trim(),body:$('pbody').value.trim(),kind:$('pkind').value,scope:vis,
              allowed_roles:vis==='role'?['admin']:[],allowed_users:[]};
  if(body.title.length<3){say('pmsg','Give the post a title of at least 3 characters.');return;}
  if(!body.body){say('pmsg','Write the post first.');return;}
  const b=$('pgo');b.disabled=true;
  try{await call('POST','/brain/posts',body);$('ptitle').value='';$('pbody').value='';
    say('pmsg','Posted. It is now searchable company knowledge.',true);await loadPosts(true);}
  catch(e){say('pmsg',e.message);}finally{b.disabled=false;}};
$('cgo').onclick=async()=>{
  const t=$('ctext').value.trim();if(!t){say('cmsg','Write the comment first.');return;}
  const b=$('cgo');b.disabled=true;
  try{await call('POST',P('/brain/nodes/{id}/comments',{id:OPEN.qa_id}),{body:t});$('ctext').value='';say('cmsg','',true);await loadComments();}
  catch(e){say('cmsg',e.message);}finally{b.disabled=false;}};
$('more').onclick=()=>{loadPosts(false).catch(e=>say('listmsg',e.message));};
$('back').onclick=()=>{OPEN=null;$('detail').hidden=true;$('listview').hidden=false;loadPosts(true).catch(e=>say('listmsg',e.message));};
(async()=>{
  const me=await boot();if(!me)return;
  if(!me.tenant_id){$('nocompany').hidden=false;return;}
  $('listview').hidden=false;drawChips();loadPosts(true).catch(e=>say('listmsg',e.message));
})();
</script>"""


# ---------------------------------------------------------------- forum

_FORUM = r"""<main>
<h1>Forum</h1>
<p class="sub">Ask questions, answer them, and vote the best answers to the top. Every thread becomes searchable knowledge.</p>

<div id="listview" hidden>
<section>
  <div class="chips" role="group" aria-label="Which forum"><button id="sccompany" type="button" aria-pressed="false">Company</button><button id="scpublic" type="button" aria-pressed="false">Public</button></div>
  <p class="tag" id="scopenote"></p>
  <div class="row"><div><label for="cat">Section</label><select id="cat"></select></div>
  <div><label for="sort">Order</label><select id="sort"><option value="hot">Active now</option><option value="top">Most votes</option><option value="new">Newest</option></select></div></div>
</section>
<section id="asksec" hidden><h2>Ask a question</h2>
  <label for="acat">Section</label><select id="acat"></select>
  <label for="atitle">Question</label><input id="atitle" maxlength="200" autocomplete="off" placeholder="How do we handle a refund after 30 days?">
  <label for="abody">Details</label><textarea id="abody" maxlength="64000" placeholder="Add what people need to know to answer well"></textarea>
  <div class="acts"><button id="askgo" class="primary" type="button">Post question</button></div>
  <p class="tag" id="anote"></p>
  <div class="msg" id="amsg" role="status"></div>
</section>
<section><h2>Threads</h2><div id="threads"></div><div class="msg" id="listmsg" role="status"></div></section>
<section id="catsec" hidden><h2>Add a section</h2>
  <p class="tag" id="catnote"></p>
  <div class="row"><div><label for="cname">Name</label><input id="cname" maxlength="120" autocomplete="off"></div>
  <div><label for="cdesc">Description (optional)</label><input id="cdesc" maxlength="500" autocomplete="off"></div>
  <div style="flex:0"><button id="cgo" type="button">Add section</button></div></div>
  <div class="msg" id="cmsg" role="status"></div>
</section>
</div>

<div id="detail" hidden>
  <p><button id="back" class="link" type="button">&larr; Back to the forum</button></p>
  <section><div id="thread"></div><div class="msg" id="tmsg" role="status"></div></section>
  <section><h2 id="acount">Answers</h2><div id="answers"></div></section>
  <section id="ansform" hidden><h2>Your answer</h2>
    <label for="anstext">Answer</label><textarea id="anstext" maxlength="4000" placeholder="Share what you know"></textarea>
    <div class="acts"><button id="ansgo" class="primary" type="button">Post answer</button></div>
    <div class="msg" id="ansmsg" role="status"></div>
  </section>
</div>
</main>
<script>
let SCOPE='company',CATS=[],OPEN=null;
function scopeCats(){return CATS.filter(c=>c.scope===SCOPE);}
function catName(slug){const c=CATS.find(x=>x.slug===slug);return c?c.name:slug;}
async function loadCats(){const d=await call('GET','/brain/forum/categories');CATS=arr(d.categories);}
function drawScope(){
  $('sccompany').setAttribute('aria-pressed',String(SCOPE==='company'));$('scpublic').setAttribute('aria-pressed',String(SCOPE==='public'));
  $('scopenote').textContent=SCOPE==='company'?'Only people in '+(ME.tenant_name||'your company')+' see these threads.'
    :'Everyone who uses this install can see these threads, including people outside your company.';
  const cats=scopeCats();
  const pick=$('cat');pick.textContent='';pick.appendChild(el('option',{value:''},'All sections'));
  const ask=$('acat');ask.textContent='';
  for(const c of cats){pick.appendChild(el('option',{value:c.slug},c.name));ask.appendChild(el('option',{value:c.slug},c.name));}
  $('asksec').hidden=!ME.tenant_id;$('askgo').disabled=!cats.length;
  $('anote').textContent=cats.length?'':(SCOPE==='company'?'There are no sections yet. An owner or admin adds the first one.'
    :'There are no public sections yet. The operator of this install adds them.');
  $('catsec').hidden=!(SCOPE==='company'?ME.can_manage_people:ME.is_admin);
  $('catnote').textContent=SCOPE==='company'?'A section groups company threads, for example Sales or IT help.'
    :'Public sections are visible to everyone who uses this install.';
}
async function loadThreads(){
  const d=await call('GET',P('/brain/forum/threads',{},{category:$('cat').value,scope:SCOPE,sort:$('sort').value,limit:50}));
  const box=$('threads');box.textContent='';const ts=arr(d.threads);
  if(!ts.length)box.appendChild(el('p',{class:'tag'},'No threads here yet. Ask the first question.'));
  for(const t of ts){const it=el('div',{class:'item thread'});
    const v=el('div',{class:'vote'});v.appendChild(el('b',{},String(t.score||0)));v.appendChild(el('span',{class:'tag'},'votes'));it.appendChild(v);
    const m=el('div',{class:'grow'});const tb=el('button',{type:'button',class:'link title'},t.title);tb.onclick=()=>openThread(t.qa_id);m.appendChild(tb);
    const tags=el('div',{class:'tags'});if(t.category)tags.appendChild(el('span',{class:'pill'},catName(t.category)));
    if(t.accepted)tags.appendChild(el('span',{class:'pill on'},'Answered'));if(tags.firstChild)m.appendChild(tags);
    if(t.body)m.appendChild(el('div',{class:'text clamp'},t.body));
    m.appendChild(el('div',{class:'tag'},authorOf(t)+' · '+ago(t.created_at)+' · '+plural(t.answers,'answer','answers')));
    it.appendChild(m);box.appendChild(it);}
}
function voter(id,score){
  const box=el('div',{class:'vote'});let mine=null;
  const up=el('button',{type:'button','aria-label':'Vote up','aria-pressed':'false'},'▲');
  const n=el('b',{},String(score||0));
  const dn=el('button',{type:'button','aria-label':'Vote down','aria-pressed':'false'},'▼');
  async function go(k){const next=mine===k?null:k;
    try{const r=await call('POST',P('/brain/nodes/{id}/react',{id}),{kind:next});const c=r.reactions||{};mine=next;
      n.textContent=String((c.up||0)-(c.down||0));up.setAttribute('aria-pressed',String(mine==='up'));dn.setAttribute('aria-pressed',String(mine==='down'));say('tmsg','',true);}
    catch(e){say('tmsg',e.message);}}
  up.onclick=()=>go('up');dn.onclick=()=>go('down');box.appendChild(up);box.appendChild(n);box.appendChild(dn);return box;}
async function openThread(id){OPEN=id;$('listview').hidden=true;$('detail').hidden=false;window.scrollTo(0,0);say('tmsg','',true);say('ansmsg','',true);await drawThread();}
async function drawThread(){
  const id=OPEN;const box=$('thread'),abox=$('answers');
  let t;
  try{t=await call('GET',P('/brain/forum/threads/{id}',{id}));}catch(e){box.textContent='';abox.textContent='';say('tmsg',e.message);return;}
  if(OPEN!==id)return;
  box.textContent='';const row=el('div',{class:'thread'});row.appendChild(voter(t.qa_id,t.score));
  const m=el('div',{class:'grow'});const tags=el('div',{class:'tags'});
  if(t.category)tags.appendChild(el('span',{class:'pill'},catName(t.category)));
  tags.appendChild(el('span',{class:'pill'},t.visibility==='public'?'Public':'Company'));m.appendChild(tags);
  m.appendChild(el('h2',{},t.title));m.appendChild(el('div',{class:'tag'},authorOf(t)));m.appendChild(el('div',{class:'text body'},t.body||''));
  row.appendChild(m);box.appendChild(row);
  const as=arr(t.answers);$('acount').textContent=as.length?plural(as.length,'answer','answers'):'No answers yet';
  const asker=obj(t.created_by).user_id;
  const mayAccept=(asker&&asker===ME.user_id)||ME.is_admin||(ME.can_manage_people&&t.visibility!=='public');
  abox.textContent='';
  for(const a of as){const it=el('div',{class:'item thread'});it.appendChild(voter(a.comment_id,a.score));
    const mm=el('div',{class:'grow'});if(a.accepted)mm.appendChild(el('span',{class:'pill on'},'Accepted answer'));
    mm.appendChild(el('div',{class:'text'},a.body));mm.appendChild(el('div',{class:'tag'},(a.author_name||'Someone')+' · '+ago(a.created_at)));
    if(mayAccept&&!a.accepted){const b=el('button',{type:'button',class:'link'},'Accept this answer');
      b.onclick=async()=>{try{await call('POST',P('/brain/forum/threads/{id}/accept',{id}),{answer_id:a.comment_id});await drawThread();}catch(e){say('tmsg',e.message);}};
      mm.appendChild(b);}
    it.appendChild(mm);abox.appendChild(it);}
  $('ansform').hidden=!ME.tenant_id;
}
$('askgo').onclick=async()=>{
  const body={category:$('acat').value,scope:SCOPE,title:$('atitle').value.trim(),body:$('abody').value.trim()};
  if(!body.category){say('amsg','Choose a section.');return;}
  if(body.title.length<5){say('amsg','Write the question in at least 5 characters.');return;}
  if(!body.body){say('amsg','Add some details.');return;}
  const b=$('askgo');b.disabled=true;
  try{const r=await call('POST','/brain/forum/threads',body);$('atitle').value='';$('abody').value='';say('amsg','',true);await openThread(r.qa_id);}
  catch(e){say('amsg',e.message);}finally{b.disabled=!scopeCats().length;}};
$('ansgo').onclick=async()=>{
  const t=$('anstext').value.trim();if(!t){say('ansmsg','Write the answer first.');return;}
  const b=$('ansgo');b.disabled=true;
  try{await call('POST',P('/brain/forum/threads/{id}/answers',{id:OPEN}),{body:t});$('anstext').value='';say('ansmsg','Answer posted.',true);await drawThread();}
  catch(e){say('ansmsg',e.message);}finally{b.disabled=false;}};
$('cgo').onclick=async()=>{
  const name=$('cname').value.trim();if(name.length<2){say('cmsg','Give the section a name of at least 2 characters.');return;}
  try{await call('POST','/brain/forum/categories',{name,scope:SCOPE,description:$('cdesc').value.trim()});$('cname').value='';$('cdesc').value='';
    say('cmsg','Section added.',true);await loadCats();drawScope();await loadThreads();}
  catch(e){say('cmsg',e.message);}};
function setScope(s){SCOPE=s;drawScope();loadThreads().catch(e=>say('listmsg',e.message));}
$('sccompany').onclick=()=>{if(ME.tenant_id)setScope('company');};
$('scpublic').onclick=()=>setScope('public');
$('cat').onchange=()=>{loadThreads().catch(e=>say('listmsg',e.message));};
$('sort').onchange=()=>{loadThreads().catch(e=>say('listmsg',e.message));};
$('back').onclick=()=>{OPEN=null;$('detail').hidden=true;$('listview').hidden=false;loadThreads().catch(e=>say('listmsg',e.message));};
(async()=>{
  const me=await boot();if(!me)return;
  SCOPE=me.tenant_id?'company':'public';$('sccompany').disabled=!me.tenant_id;
  try{await loadCats();}catch(e){say('listmsg',e.message);}
  drawScope();$('listview').hidden=false;loadThreads().catch(e=>say('listmsg',e.message));
})();
</script>"""


# ---------------------------------------------------------------- data sources

_SOURCES = r"""<main>
<h1>Data sources</h1>
<p class="sub">Connect the accounts where your company's knowledge lives. New items are added to the company brain on their own and become searchable.</p>

<section id="nocompany" hidden><h2>Data sources belong to a company</h2>
  <p class="tag">You are not a member of a company yet. Ask an owner or admin to add you.</p></section>

<div id="view" hidden>
<section><h2>Add a source</h2>
  <div class="row" style="align-items:center"><div><b>Gmail</b><div class="tag">Read-only. New mail is added to the company brain.</div></div>
  <div style="flex:0" id="gmailact"></div></div>
  <p class="tag" id="addnote"></p>
  <div class="msg" id="addmsg" role="status"></div>
</section>
<section><div class="phead"><h2>Connected</h2><button id="reload" type="button">Refresh</button></div>
  <p class="tag" id="sync"></p>
  <div class="wrap"><table><thead><tr><th>Account</th><th>State</th><th>Items added</th><th>Last sync</th><th>Next sync</th><th></th></tr></thead><tbody id="rows"></tbody></table></div>
  <div class="msg" id="rowmsg" role="status"></div>
</section>
</div>
</main>
<script>
const STATE={active:'Syncing',paused:'Paused',error:'Needs attention',revoked:'Disconnected'};
const NAME={gmail:'Gmail'};
let CAN=false;
function button(label,fn,primary){const b=el('button',{type:'button',class:primary?'primary':''},label);b.onclick=fn;return b;}
async function connectGmail(){
  say('addmsg','Opening Google…',true);
  try{const r=await call('GET','/brain/connectors/gmail/start');const url=safeHref(r.authorize_url);
    if(!url){say('addmsg','The sign-in link from the server was not a web address.');return;}
    location.assign(url);}
  catch(e){say('addmsg',e.message);}}
async function setStatus(c,status){
  try{await call('POST',P('/brain/connectors/{id}/status',{id:c.connector_id}),{status});say('rowmsg','Saved.',true);await load();}
  catch(e){say('rowmsg',e.message);}}
async function load(){
  const d=await call('GET','/brain/connectors');const av=d.available||{};
  const act=$('gmailact');act.textContent='';
  if(!av.gmail)act.appendChild(el('span',{class:'pill'},'Not set up on this install'));
  else if(CAN)act.appendChild(button('Connect Gmail',connectGmail,true));
  else act.appendChild(el('span',{class:'pill on'},'Available'));
  $('addnote').textContent=!av.gmail
    ?(ME.is_admin?'To turn Gmail on, set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET (a Google sign-in app with read-only Gmail access) and BYOM_ENCRYPTION_KEY (it protects the stored sign-in), then restart the search service.'
                 :'The person who runs this install can turn Gmail on.')
    :(CAN?'You sign in with Google and allow read-only access. Mail is added for the whole company.'
         :'Only owners and admins of your company can connect or change sources.');
  const w=d.worker||{};
  $('sync').textContent=w.last_at?'Background sync last ran '+when(w.last_at)+': '+plural(w.synced,'account','accounts')+', '+plural(w.items,'new item','new items')+'.'
    :'Background sync has not run since the search service started. The operator of this install turns it on.';
  const tb=$('rows');tb.textContent='';const cs=arr(d.connectors);
  if(!cs.length)emptyRow(tb,6,'No accounts connected yet.');
  for(const c of cs){const tr=el('tr');
    const a=el('td');a.appendChild(el('div',{},c.account_label||NAME[c.provider]||c.provider));a.appendChild(el('div',{class:'tag'},NAME[c.provider]||c.provider));tr.appendChild(a);
    const st=el('td');st.appendChild(el('span',{class:'pill'+(c.status==='active'?' on':c.status==='error'?' warn':'')},STATE[c.status]||c.status));
    if(c.error)st.appendChild(el('div',{class:'tag bad'},c.error));tr.appendChild(st);
    tr.appendChild(el('td',{},num(c.items_ingested)));
    const ss=obj(c.sync_state);tr.appendChild(el('td',{class:'tag'},ss.last_synced_at?when(ss.last_synced_at):'Not yet'));
    tr.appendChild(el('td',{class:'tag'},c.status==='active'&&c.next_sync_at?when(c.next_sync_at):'-'));
    const ac=el('td');
    if(CAN){
      if(c.status==='active')ac.appendChild(button('Pause',()=>setStatus(c,'paused')));
      else if(c.status!=='revoked')ac.appendChild(button('Resume',()=>setStatus(c,'active')));
      ac.appendChild(document.createTextNode(' '));
      ac.appendChild(button('Disconnect',()=>{if(confirm('Disconnect this account? What it already added stays in the company brain.'))setStatus(c,'revoked');}));}
    tr.appendChild(ac);tb.appendChild(tr);}
}
$('reload').onclick=()=>{load().catch(e=>say('rowmsg',e.message));};
(async()=>{
  const me=await boot();if(!me)return;
  if(!me.tenant_id){$('nocompany').hidden=false;return;}
  CAN=!!me.can_manage_people;$('view').hidden=false;load().catch(e=>say('rowmsg',e.message));
})();
</script>"""


# ---------------------------------------------------------------- admin (operator)

_ADMIN = r"""<main>
<h1>Admin</h1>
<p class="sub">Settings for the whole install: what the index grows from, which AI models it uses, and the limits for each company. Changes take effect within seconds, with no restart.</p>
<div class="msg" id="pagemsg" role="status"></div>
<section id="toc" class="toc" hidden><h2>On this page</h2></section>
<div id="panels"></div>
</main>
<script>
const WORKER={on:'Running',off:'Paused',start:'Start',stop:'Pause'};
const SWITCH={on:'On',off:'Off',start:'Turn on',stop:'Turn off'};
const PROVIDERS=[['local','Your own model server (LLM_BASE_URL)'],['deepinfra','DeepInfra'],['atlascloud','AtlasCloud'],['anthropic','Anthropic']];
const ANY_PROVIDER=[['','The install default'],...PROVIDERS];
const usd=v=>'$'+Number(v||0).toFixed(4);
const at=v=>when(v)||'Not yet';

function table(box,title,heads,rows,empty,cls){
  if(title)box.appendChild(el('h3',{},title));
  const w=el('div',{class:'wrap'}),t=el('table'),th=el('thead'),hr=el('tr'),tb=el('tbody');
  for(const h of heads)hr.appendChild(el('th',{},h));th.appendChild(hr);t.appendChild(th);
  if(!rows.length)emptyRow(tb,heads.length,empty||'None.');
  for(const r of rows){const tr=el('tr');r.forEach((c,i)=>tr.appendChild(el('td',cls&&cls[i]?{class:cls[i]}:{},c==null?'':String(c))));tb.appendChild(tr);}
  t.appendChild(tb);w.appendChild(t);box.appendChild(w);}
function tiles(box,pairs){box.textContent='';
  for(const [l,v] of pairs){const c=el('div');c.appendChild(el('b',{},v==null||v===''?'-':String(v)));c.appendChild(el('span',{class:'tag'},l));box.appendChild(c);}}
function cell(v){let s=v==null?'':String(v);if(/^[=+\-@\t\r]/.test(s))s="'"+s;return /[",\n\r]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
function visitorName(v){return v.anonymous?'Visitor (not signed in)':(v.name||v.email||'Member');}
function downloadVisits(rows){
  const lines=[['When','Who','Email','Where','Address','Country','Page','Visitor','Signed in','Operator'].join(',')];
  for(const v of rows)lines.push([v.ts||'',visitorName(v),v.email||'',v.place||'',v.ip||'',v.country_code||'',v.path||'',v.visitor_id||'',v.anonymous?'no':'yes',v.is_admin?'yes':'no'].map(cell).join(','));
  const url=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/csv;charset=utf-8'}));
  const a=el('a',{href:url,download:'visitors-'+new Date().toISOString().slice(0,10)+'.csv'});
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);}

// ---- the panels: what each reads, what it saves, and the fields it shows
const COVERAGE={id:'coverage',title:'Coverage and quality',
  help:'Where the index is weak: searches that found nothing in the last 30 days, the most used entries, the entries checked longest ago, the smallest topic groups, and entries people flagged as wrong.',
  load:[['GET','/brain/admin/analytics?days=30&limit=20'],['GET','/brain/admin/flags?limit=100']],
  stats:r=>{const t=r[0].totals||{};return [['Entries in use',num(t.active_nodes)],['Replaced entries',num(t.superseded_nodes)],['Open flags',num(t.open_flags)],['Searches with no answer',num(t.misses)]];},
  actions:[{label:'Merge near-duplicates',req:['POST','/brain/admin/dedupe'],ask:'Merge entries that say nearly the same thing? The older or weaker copy of each pair is retired.',
    done:r=>'Merged '+plural(r.merged,'duplicate entry','duplicate entries')+'.'}],
  extra:(box,r)=>{const a=r[0]||{};
    table(box,'Searches that found nothing',['Search','Times','Last'],arr(a.top_missed).map(x=>[x.query,num(x.misses),ago(x.last_seen)]),'None in the last 30 days.');
    table(box,'Most used entries',['Entry','Topic','Uses'],arr(a.top_used).map(x=>[x.label||x.qa_id,x.topic||'',num(x.usage_count)]),'None yet.');
    table(box,'Checked longest ago',['Entry','Topic','Last checked'],arr(a.stale).map(x=>[x.label||x.qa_id,x.topic||'',x.last_verified_at?when(x.last_verified_at):'Never']),'None.');
    table(box,'Smallest topic groups',['Group','Entries','Level'],arr(a.thin_clusters).map(x=>[x.label||x.cluster_id,num(x.member_count),x.level]),'None yet.');
    const fl=arr(r[1]&&r[1].flagged);
    table(box,'Flagged by people ('+num(fl.length)+')',['Entry','Why','Text'],fl.map(n=>{const f=arr(obj(n.flags));const first=f[0]||{};
      return [n.label||n.topic||n.qa_id,[first.reason||'Flagged',first.detail].filter(Boolean).join(': ')+(f.length>1?' (and '+(f.length-1)+' more)':''),String(n.answer||'').slice(0,160)];}),'No flagged entries.');}};

const VISITORS={id:'visitors',title:'Visitors',every:15000,
  help:'Who is using search right now and who visited in the last 30 days, with an approximate place from their network address. Refreshes every 15 seconds.',
  load:[['GET','/brain/admin/visitors?minutes=5&limit=5000&days=30']],
  stats:r=>{const s=r[0].stats||{};return [['Here now',num(s.viewing_now)],['Visits today',num(s.visits_today)],['Different visitors today',num(s.unique_today)],['Last 30 days',num(s.unique_30d)],['All time',num(s.unique_total)]];},
  extra:(box,r)=>{const d=r[0]||{};const act=arr(d.active),rec=arr(d.recent),top=rec.slice(0,100);
    table(box,'Here now ('+num(act.length)+')',['Who','Where','Page','Last seen'],act.map(v=>[visitorName(v)+(v.is_admin?' (operator)':''),v.place||v.ip||'',v.path||'',ago(v.last_seen)]),'Nobody right now.',[null,null,'url']);
    table(box,'Visits in the last 30 days',['When','Who','Where','Address','Page'],top.map(v=>[when(v.ts),visitorName(v)+(v.email&&!v.anonymous?' · '+v.email:''),v.place||'',v.ip||'',v.path||'']),'No visits yet.',[null,null,null,null,'url']);
    const row=el('div',{class:'acts'});if(rec.length>top.length)row.appendChild(el('span',{class:'tag'},'Showing the latest '+top.length+' of '+num(rec.length)+'.'));
    const b=el('button',{type:'button'},'Download all as CSV');b.disabled=!rec.length;b.onclick=()=>downloadVisits(rec);row.appendChild(b);box.appendChild(row);}};

const GROWTH={id:'growth',title:'Growth crawler',toggle:WORKER,
  help:'Takes searches that found nothing (or the seed topics below), looks them up on the web and adds what it finds to the index. It stays paused until you start it. Every run is logged below with what it cost.',
  load:[['GET','/brain/admin/growth'],['GET','/brain/admin/growth/log?limit=50']],save:['POST','/brain/admin/growth'],
  fields:[{k:'interval_seconds',label:'Seconds between runs',type:'int'},{k:'daily_node_cap',label:'Most entries added per day',type:'int'},
    {k:'max_results',label:'Web pages read per run',type:'int'},{k:'max_nodes_per_run',label:'Most entries added per run',type:'int'},
    {k:'seed_topics',label:'Seed topics, one per line (used when no search is waiting for an answer)',type:'lines',ph:'battery recycling rules\nopen-source licences'}],
  stats:r=>{const t=r[1].totals||{};return [['Added today',num(t.nodes_today)],['Spent today',usd(t.cost_today)],['Added in total',num(t.nodes_all)],['Spent in total',usd(t.cost_all)]];},
  extra:(box,r)=>table(box,'Recent runs',['When','Topic','Added','Tokens','Cost','Result'],
    arr(r[1].runs).map(x=>[when(x.started_at),x.query||'',num(x.nodes_created),num(x.total_tokens),usd(x.total_cost),(x.status||'')+(x.error?': '+x.error:'')]),'No runs yet. Press Start.')};

const GROW={id:'grow',title:'How pages become entries',
  help:'Plain text keeps the cleaned text of each page as it is, with no AI model (cheap). Questions and answers has the extraction model write question-and-answer entries from each page (more precise, uses AI tokens). This applies to growth on search and to the growth crawler.',
  load:[['GET','/brain/admin/grow']],save:['POST','/brain/admin/grow'],fixed:{search_provider:'searxng'},
  fields:[{k:'extract_mode',label:'Store pages as',type:'select',opts:[['raw','Plain text (no AI model)'],['llm','Questions and answers (AI model)']]},
    {k:'node_chars',label:'Most characters kept per entry',type:'int'},{k:'embed_chars',label:'Characters used for matching',type:'int'},
    {k:'enriched_results',label:'Web results turned into entries per search',type:'int'},
    {k:'searxng_url',label:'SearXNG address (blank: the one set for the install)',type:'text',blank:true,ph:'http://searxng:8080'},
    {k:'scrape_full',label:'Read the whole page, not only the search snippet',type:'bool'}]};

const FEEDS={id:'feeds',title:'News feeds and sitemaps',toggle:WORKER,nested:'config',
  help:'Checks RSS, Atom and news sitemaps for new and changed pages. An unchanged feed costs almost nothing. A changed page that is already in the index is marked for Freshness to re-read (so turn Freshness on too); a new article is read and added right away.',
  load:[['GET','/brain/admin/feeds']],save:['POST','/brain/admin/feeds'],
  fields:[{k:'interval_seconds',label:'Seconds between checks',type:'int'},{k:'max_items_per_feed',label:'Newest items read per feed',type:'int'},
    {k:'max_new_per_cycle',label:'Most new articles added per check',type:'int'},{k:'fresh_only_hours',label:'Ignore items older than (hours)',type:'num'},
    {k:'autodiscover_every',label:'Look for new feeds every N checks',type:'int'},{k:'max_discover_domains',label:'Sites searched for feeds each time',type:'int'},
    {k:'autodiscover',label:'Find feeds on the sites already in the index',type:'bool'}],
  actions:[{label:'Check now',req:['POST','/brain/admin/feeds/run'],
      done:r=>'Checked '+plural(r.feeds_polled,'feed','feeds')+': '+num(r.not_modified)+' unchanged, '+num(r.marked_due)+' pages marked for re-reading, '+plural(r.new_ingested,'new article','new articles')+', '+plural(r.created,'entry','entries')+' added.'},
    {label:'Find feeds now',req:['POST','/brain/admin/feeds/discover'],done:r=>'Found '+plural(r.added,'new feed','new feeds')+'.'}],
  stats:r=>{const s=r[0].status||{};return [['Last check',at(s.last_at)],['Feeds checked',num(s.feeds_polled)],['Unchanged',num(s.not_modified)],['Marked for re-reading',num(s.marked_due)],['New articles',num(s.new_ingested)]];},
  extra:(box,r,cfg,refresh,msg)=>{
    const row=el('div',{class:'row'});
    const u=el('div');u.appendChild(el('label',{for:'feedurl'},'Add a feed or sitemap'));const inp=el('input',{id:'feedurl',type:'url',autocomplete:'off',placeholder:'https://www.example.com/feed.xml'});u.appendChild(inp);row.appendChild(u);
    const k=el('div',{style:'flex:0;min-width:130px'});k.appendChild(el('label',{for:'feedkind'},'Kind'));const sel=el('select',{id:'feedkind'});
    for(const [v,l] of [['rss','RSS'],['atom','Atom'],['sitemap','Sitemap']])sel.appendChild(el('option',{value:v},l));k.appendChild(sel);row.appendChild(k);
    const bw=el('div',{style:'flex:0'});const b=el('button',{type:'button'},'Add');bw.appendChild(b);row.appendChild(bw);box.appendChild(row);
    b.onclick=async()=>{const url=inp.value.trim();if(!safeHref(url)){say(msg,'Enter a web address that starts with https:// or http://.');return;}
      b.disabled=true;
      try{const x=await call('POST','/brain/admin/feeds/add',{url,kind:sel.value});await refresh(false);say(msg,x.added?'Feed added.':'It was not added. It may already be on the list.',!!x.added);}
      catch(e){say(msg,e.message);b.disabled=false;}};
    const d=r[0]||{};
    table(box,'Feeds ('+num(d.total)+')',['Feed','Kind','Last result','Items','New','Last check'],
      arr(d.feeds).map(f=>[f.url,f.kind||'',(f.last_status||'Not checked')+(f.error?': '+f.error:''),num(f.items_seen),num(f.new_urls),when(f.last_polled_at)||'Never']),
      'No feeds yet. Press Find feeds now, or add one above.',['url']);}};

const FRESH={id:'freshness',title:'Freshness',toggle:WORKER,nested:'config',
  help:'Re-reads pages that are due and updates the index when they changed. Pages that change often are checked more often (down to the shortest wait), pages that never change less often (up to the longest wait). Uses the extraction model.',
  load:[['GET','/brain/admin/refresh']],save:['POST','/brain/admin/refresh'],
  fields:[{k:'interval_seconds',label:'Longest pause between checks (seconds)',type:'int'},{k:'batch_size',label:'Pages checked each time',type:'int'},
    {k:'min_hours',label:'Shortest wait per page (hours)',type:'num',hint:'Below 1 for news: 0.1 is six minutes.'},{k:'max_hours',label:'Longest wait per page (hours)',type:'num'},
    {k:'base_hours',label:'First wait for a new page (hours)',type:'num'},{k:'demand_days',label:'Days a page stays on the schedule after someone used it',type:'int'},
    {k:'demand_gate',label:'Only re-read pages someone used recently',type:'bool'},
    {k:'conditional_get',label:'Ask the site whether a page changed before downloading it again',type:'bool'},
    {k:'blob_reextract_on_tiled',label:'Also re-read pages split into paragraphs as one whole (slower, uses more AI tokens)',type:'bool'}],
  actions:[{label:'Run now',req:['POST','/brain/admin/refresh/run'],
    done:r=>'Checked '+plural(r.checked,'page','pages')+': '+num(r.changed)+' changed, '+plural(r.superseded,'entry','entries')+' replaced, '+num(r.created)+' added.'}],
  stats:r=>{const s=r[0].status||{};return [['Last run',at(s.last_at)],['Checked',num(s.checked)],['Changed',num(s.changed)],['Replaced',num(s.superseded)],['Next page due',when(s.next_due_at)||'None']];}};

const PASSAGES={id:'passages',title:'Passage splitter',toggle:WORKER,nested:'config',
  help:'Splits long pages into their main passages and adds each passage as its own entry, so search can point at the exact part. Uses no AI model. Each page is split once, most used pages first.',
  load:[['GET','/brain/admin/insights']],save:['POST','/brain/admin/insights'],
  fields:[{k:'batch_size',label:'Pages split each time',type:'int'},{k:'interval_seconds',label:'Seconds between runs',type:'int'},
    {k:'min_answer_chars',label:'Only split pages longer than (characters)',type:'int'},{k:'max_insights_per_page',label:'Most passages per page',type:'int'},
    {k:'min_passage_chars',label:'Shortest passage (characters)',type:'int'},{k:'max_passage_chars',label:'Longest passage (characters)',type:'int'}],
  actions:[{label:'Run now',req:['POST','/brain/admin/insights/run'],done:r=>'Split '+plural(r.pages,'page','pages')+' into '+plural(r.insights,'passage','passages')+'. '+plural(r.remaining,'page','pages')+' left.'}],
  stats:r=>{const s=r[0].status||{};return [['Last run',at(s.last_at)],['Pages, last run',num(s.pages)],['Passages, last run',num(s.insights)],['Pages left',s.remaining==null?'Unknown':num(s.remaining)]];}};

const IMAGES={id:'images',title:'Images',nested:'config',
  help:'Keeps pictures from the pages it reads, stores them with the entry and shows the first one on results. Describing the first picture with the vision model makes it searchable, and uses AI tokens.',
  load:[['GET','/brain/admin/images']],save:['POST','/brain/admin/images'],
  fields:[{k:'max_per_node',label:'Most pictures per entry',type:'int'},{k:'capture',label:'Keep and show pictures from pages',type:'bool'},
    {k:'caption',label:'Describe the first picture with the vision model',type:'bool'}]};

const TRUST={id:'trust',title:'Trusted sites',nested:'config',
  help:'Entries from the web get a trust level from the site they came from, which counts in ranking. Add sites to the lists to raise them, or to lower a site to general web. One site per line; its subdomains count too. New entries use the lists within a minute; press Re-sort existing entries to update the rest.',
  load:[['GET','/brain/admin/authority_domains']],save:['POST','/brain/admin/authority_domains'],
  fields:[{k:'tier3',label:'Most trusted (government, universities, standards, journals)',type:'words',ph:'example.gov'},
    {k:'tier2',label:'Trusted (major references, press, official documentation)',type:'words',ph:'docs.example.com'},
    {k:'tier1',label:'Lower to general web (overrides every other list)',type:'words',ph:'example.com'}],
  actions:[{label:'Re-sort existing entries',req:['POST','/brain/admin/authority_domains/reclassify'],ask:'Re-sort every web entry by the trust level of its site? This rewrites trust levels across the index.',
    done:r=>{const t=r.by_tier||{};return 'Re-sorted '+plural(r.updated,'entry','entries')+': '+num(t['3'])+' most trusted, '+num(t['2'])+' trusted, '+num(t['1'])+' general web.';}}],
  extra:(box,r)=>{const c=r[0].curated||{};const d=el('details');d.appendChild(el('summary',{},'Built-in lists'));
    for(const [l,k] of [['Most trusted endings and patterns','tier3_tld'],['Most trusted sites','tier3'],['Trusted sites','tier2']]){
      d.appendChild(el('h4',{},l));d.appendChild(el('p',{class:'tag url'},arr(c[k]).join(', ')||'None'));}
    box.appendChild(d);}};

const MAP={id:'mapupkeep',title:'Map upkeep',toggle:WORKER,
  help:'Keeps the links between entries, their importance and their topic groups up to date as the index grows; the map view uses them when zoomed out. A round is skipped when nothing new was added.',
  load:[['GET','/brain/admin/analytics_rebuild']],save:['POST','/brain/admin/analytics_rebuild'],
  fields:[{k:'interval_seconds',label:'Seconds between rounds',type:'int'},{k:'always_rebuild',label:'Run every round, even when nothing new was added',type:'bool'}],
  stats:r=>{const s=r[0].status||{};return [['Last round',at(s.last_at)],['Entries scored',s.last_nodes==null?'-':num(s.last_nodes)],
    ['Topic groups',s.last_communities==null?'-':num(s.last_communities)],['Result',s.last_skipped?'Skipped: nothing new':(s.last_at?'Updated':'-')]];}};

function modelPanel(id,title,help,load,save){return {id,title,help,load,save,required:['provider','model'],requiredMsg:'Choose a provider and type a model name.',
  fields:[{k:'provider',label:'Provider',type:'select',opts:PROVIDERS},{k:'model',label:'Model name',type:'text',ph:'Qwen/Qwen3-30B-A3B-Instruct-2507'},
    {k:'failover',label:'Providers to try in order if it fails, comma separated (optional)',type:'csv',ph:'local, deepinfra'}],
  stats:r=>[['Now using',r[0].model?(r[0].provider||'?')+' · '+r[0].model:'The install default']]};}
const GENERATION=modelPanel('generation','Chat and analysis model',
  'The model members use for chat, reasoning, analysis and skills. Until you save one here, the install default from the environment settings is used.',
  [['GET','/brain/admin/generation_model']],['POST','/brain/admin/generation_model']);
const EXTRACTION=modelPanel('extraction','Extraction model',
  'The model that builds the index: reading uploads, growth on search, the growth crawler and Freshness. Until you save one here, the install default is used.',
  [['GET','/brain/admin/extraction_model']],['POST','/brain/admin/extraction_model']);

const MEDIA={id:'media',title:'Pictures, audio and video',
  help:'How pictures, sound and video in uploads and pages become searchable text: a vision model describes and reads pictures, and a speech model writes down what is said.',
  load:[['GET','/brain/admin/media']],save:['POST','/brain/admin/media'],
  fields:[{k:'engine',label:'Which models read media',type:'select',opts:[['auto','Automatic: the bundled media service when it fits, else the provider'],['free','Always the bundled media service on this install'],['paid','Always the provider models below']]},
    {k:'vision_provider',label:'Vision provider',type:'select',opts:[['deepinfra','DeepInfra'],['atlascloud','AtlasCloud']]},{k:'vision_model',label:'Vision model',type:'text'},
    {k:'stt_provider',label:'Speech provider',type:'select',opts:[['deepinfra','DeepInfra']]},{k:'stt_model',label:'Speech model',type:'text'},
    {k:'free_whisper_size',label:'Bundled service: speech model size',type:'select',opts:[['tiny','tiny'],['base','base'],['small','small'],['medium','medium'],['large-v3','large-v3']]},
    {k:'free_caption_model',label:'Bundled service: picture model',type:'text'},
    {k:'enabled',label:'Read media at all',type:'bool'},{k:'image',label:'Pictures',type:'bool'},{k:'audio',label:'Audio',type:'bool'},{k:'video',label:'Video',type:'bool'}]};

const ANSWERS={id:'answers',title:'Written answers on search',toggle:SWITCH,
  help:'A short dated answer written above the search results. Off: results and highlighted quotes only, with no AI model on search. A smaller model here makes searches faster and cheaper.',
  load:[['GET','/brain/admin/synthesis']],save:['POST','/brain/admin/synthesis'],
  fields:[{k:'model_provider',label:'Provider',type:'select',opts:ANY_PROVIDER},{k:'model',label:'Model name (blank: the install default)',type:'text',blank:true}]};

const INTENT={id:'understanding',title:'Understanding searches',toggle:SWITCH,nested:'config',
  help:'Notices when a search is about time (today, latest, a year), works out the dates, and fetches fresh pages instead of serving an old answer. The rules cost nothing. The optional AI step helps with unclear searches and is off until you turn it on.',
  load:[['GET','/brain/admin/query_intent']],save:['POST','/brain/admin/query_intent'],
  fields:[{k:'model_provider',label:'AI step: provider',type:'select',opts:ANY_PROVIDER},{k:'model',label:'AI step: model name (blank: the install default)',type:'text',blank:true},
    {k:'qdf_grow_threshold',label:'How time-bound a search must be to fetch fresh pages (0 to 1)',type:'num'},
    {k:'llm_fallback_daily_cap_per_ip',label:'AI step: most uses per network address per day',type:'int'},
    {k:'cache_ttl_seconds',label:'Remember an understood search for (seconds)',type:'int'},
    {k:'tolerance_days',sub:'time_sensitive',label:'Oldest answer for news-like searches (days)',type:'num'},
    {k:'tolerance_days',sub:'informational',label:'Oldest answer for general questions (days)',type:'num'},
    {k:'tolerance_days',sub:'navigational',label:'Oldest answer when looking up a site (days)',type:'num'},
    {k:'llm_fallback',label:'Use the AI step for unclear searches',type:'bool'}]};

const RERANK={id:'reranker',title:'Reranker',
  help:'A second model re-reads the top results and puts the best first. It needs RERANK_URL in the environment settings. When it is slow or down, search keeps its own order.',
  load:[['GET','/brain/admin/reranker']],save:['POST','/brain/admin/reranker'],
  fields:[{k:'top_n',label:'Top results it re-reads (2 to 20)',type:'int'},{k:'enabled',label:'Use the reranker',type:'bool'}],
  stats:r=>[['Reranker service',r[0].available?'Connected':'Not set up'],['Model',r[0].model||'-']]};

const AWAKE={id:'awake',title:'Keep models awake',toggle:WORKER,
  help:'Some hosted models go to sleep when idle, and the next search then waits a long time. This sends a tiny request every few minutes so they stay ready. Each request uses a few tokens.',
  load:[['GET','/brain/admin/warmup']],save:['POST','/brain/admin/warmup'],
  fields:[{k:'interval_seconds',label:'Seconds between requests',type:'int',hint:'Stay under the time after which the provider puts a model to sleep (about 180 seconds for DeepInfra).'},
    {k:'targets',label:'Other models to keep awake, one provider:model per line',type:'pairs',ph:'deepinfra:Qwen/Qwen3-235B-A22B-Instruct-2507'},
    {k:'warm_extraction',label:'Keep the extraction model awake',type:'bool'}],
  stats:r=>{const s=r[0].status||{},c=r[0].cost||{},res=arr(s.last_results);
    return [['Last request',at(s.last_at)],['Answering',res.length?res.filter(x=>x&&x.ok).length+' of '+res.length:'-'],['Spent today',usd(c.cost_today)],['Spent in total',usd(c.cost_all)],['Expected per month',usd(c.projected_monthly)]];},
  extra:(box,r)=>{const res=arr((r[0].status||{}).last_results);if(!res.length)return;
    table(box,'Last round',['Model','Answer','Cost'],res.map(x=>[(x.provider||'?')+' · '+(x.model||'?'),x.ok?(x.ms!=null?x.ms+' ms':'OK'):'Failed'+(x.error?': '+String(x.error).slice(0,120):''),usd(x.cost)]));}};

const LIMITS={id:'limits',title:'Limits',
  help:'Caps for each company on this install. 0 means no limit.',
  load:[['GET','/brain/admin/limits']],save:['POST','/brain/admin/limits'],
  fields:[{k:'tokens_per_month_per_company',label:'AI tokens per company per month',type:'int'},{k:'media_minutes_per_month',label:'Audio and video minutes per company per month',type:'int'},
    {k:'storage_gb_per_company',label:'Stored uploads per company (GB)',type:'int'},{k:'uploads_per_user_per_day',label:'Uploads per person per day',type:'int'},
    {k:'api_requests_per_month',label:'Developer API requests per company per month',type:'int'},{k:'api_requests_per_second',label:'Developer API requests per second, per key',type:'int'}]};

const GROUPS=[['Quality and visitors',[COVERAGE,VISITORS]],
  ['Growing the index',[GROWTH,GROW,FEEDS,FRESH,PASSAGES,IMAGES,TRUST,MAP]],
  ['AI models',[GENERATION,EXTRACTION,MEDIA,ANSWERS,INTENT,RERANK,AWAKE]],
  ['Limits',[LIMITS]]];

// ---- one panel, drawn from its description
function shown(f,v){
  if(f.type==='lines'||f.type==='words')return arr(v).join('\n');
  if(f.type==='pairs')return arr(v).map(t=>((t&&t.provider)||'')+':'+((t&&t.model)||'')).join('\n');
  if(f.type==='csv')return arr(v).join(', ');
  return v==null?'':String(v);}
function parsed(f,raw){
  const v=String(raw);
  if(f.type==='int'||f.type==='num'){if(v.trim()==='')return undefined;const x=Number(v);
    if(!isFinite(x))throw new Error(f.label+': enter a number.');return f.type==='int'?Math.trunc(x):x;}
  if(f.type==='lines')return v.split('\n').map(s=>s.trim()).filter(Boolean);
  if(f.type==='words')return v.split(/[\s,]+/).map(s=>s.trim().toLowerCase()).filter(Boolean);
  if(f.type==='csv')return v.split(',').map(s=>s.trim()).filter(Boolean);
  if(f.type==='pairs')return v.split('\n').map(s=>s.trim()).filter(Boolean).map(s=>{const i=s.indexOf(':');
    if(i<1||i===s.length-1)throw new Error(f.label+': write each line as provider:model.');return {provider:s.slice(0,i).trim(),model:s.slice(i+1).trim()};});
  if(f.type==='select')return v;
  const t=v.trim();return t===''&&!f.blank?undefined:t;}
function makeField(spec,f,cfg){
  const id='f-'+spec.id+'-'+f.k+(f.sub?'-'+f.sub:'');
  const cur=f.sub?obj(cfg[f.k])[f.sub]:cfg[f.k];
  if(f.type==='bool'){const lab=el('label');const cb=el('input',{type:'checkbox',id});cb.checked=!!cur;
    lab.appendChild(cb);lab.appendChild(document.createTextNode(f.label));return {node:lab,bool:true,get:()=>cb.checked};}
  const w=el('div');w.appendChild(el('label',{for:id},f.label));let inp;
  const wide=['lines','words','pairs'].includes(f.type);
  if(f.type==='select'){inp=el('select',{id});const val=cur==null?'':String(cur);const opts=f.opts.slice();
    if(!opts.some(o=>o[0]===val))opts.unshift([val,val?val+' (now)':'Choose']);
    for(const [v,l] of opts){const o=el('option',{value:v},l);if(v===val)o.selected=true;inp.appendChild(o);}}
  else if(wide){inp=el('textarea',{id,class:'mono short'});inp.value=shown(f,cur);}
  else{inp=el('input',{id,autocomplete:'off',type:f.type==='int'||f.type==='num'?'number':'text'});if(f.type==='num')inp.setAttribute('step','any');inp.value=shown(f,cur);}
  if(f.ph)inp.setAttribute('placeholder',f.ph);
  w.appendChild(inp);if(f.hint)w.appendChild(el('div',{class:'tag'},f.hint));
  return {node:w,wide,get:()=>parsed(f,inp.value)};}
function panel(spec,parent){
  const s=el('section',{id:spec.id}),head=el('div',{class:'phead'});head.appendChild(el('h3',{},spec.title));
  const state=el('span',{class:'pill',hidden:''}),tog=el('button',{type:'button',hidden:''});head.appendChild(state);head.appendChild(tog);s.appendChild(head);
  s.appendChild(el('p',{class:'tag'},spec.help));
  const tl=el('div',{class:'nums'}),form=el('div'),acts=el('div',{class:'acts'}),msg=el('div',{class:'msg',role:'status'}),extra=el('div');
  for(const x of [tl,form,acts,msg,extra])s.appendChild(x);parent.appendChild(s);
  let raw=[],cfg={},getters=[];
  function busy(b,fn){b.disabled=true;say(msg,'Working…',true);fn().catch(e=>say(msg,e.message)).finally(()=>{b.disabled=false;});}
  function drawForm(){form.textContent='';getters=[];if(!spec.fields)return;
    const grid=el('div',{class:'grid'}),wide=el('div'),checks=el('div',{class:'checks'});
    for(const f of spec.fields){const x=makeField(spec,f,cfg);getters.push([f,x.get]);(x.bool?checks:x.wide?wide:grid).appendChild(x.node);}
    for(const x of [grid,wide,checks])if(x.firstChild)form.appendChild(x);}
  function drawInfo(){
    if(spec.stats)tiles(tl,spec.stats(raw,cfg));
    extra.textContent='';if(spec.extra)spec.extra(extra,raw,cfg,refresh,msg);
    if(spec.toggle){const on=!!cfg.enabled;state.hidden=false;tog.hidden=false;state.textContent=on?spec.toggle.on:spec.toggle.off;
      state.className='pill'+(on?' on':'');tog.textContent=on?spec.toggle.stop:spec.toggle.start;tog.className=on?'':'primary';}}
  async function refresh(all){
    raw=await Promise.all(spec.load.map(q=>call(q[0],q[1])));
    cfg=obj(spec.nested?raw[0][spec.nested]:raw[0]);if(all)drawForm();drawInfo();}
  if(spec.save&&spec.fields){const b=el('button',{type:'button',class:'primary'},'Save');
    b.onclick=()=>busy(b,async()=>{const body=Object.assign({},spec.fixed||{});
      for(const [f,get] of getters){const v=get();if(v===undefined)continue;
        if(f.sub){body[f.k]=Object.assign({},obj(cfg[f.k]),body[f.k]||{});body[f.k][f.sub]=v;}else body[f.k]=v;}
      for(const k of spec.required||[])if(body[k]===undefined||body[k]==='')throw new Error(spec.requiredMsg);
      await call(spec.save[0],spec.save[1],body);await refresh(true);say(msg,'Saved.',true);});
    acts.appendChild(b);}
  for(const a of spec.actions||[]){const b=el('button',{type:'button'},a.label);
    b.onclick=()=>{if(a.ask&&!confirm(a.ask))return;
      busy(b,async()=>{const r=(await call(a.req[0],a.req[1]))||{};await refresh(false);const t=a.done(r);if(r.error)say(msg,t+' '+r.error);else say(msg,t,true);});};
    acts.appendChild(b);}
  acts.hidden=!acts.firstChild;
  if(spec.toggle)tog.onclick=()=>busy(tog,async()=>{await call(spec.save[0],spec.save[1],{enabled:!cfg.enabled});await refresh(false);
    say(msg,(cfg.enabled?spec.toggle.on:spec.toggle.off)+'.',true);});
  return {refresh,msg};}

(async()=>{
  const me=await boot();if(!me)return;
  if(!me.is_admin){say('pagemsg','Only the operator of this install can use this page.');return;}
  const toc=$('toc'),root=$('panels');
  for(const [group,specs] of GROUPS){
    root.appendChild(el('h2',{class:'grp'},group));
    const line=el('div');line.appendChild(el('b',{},group));
    for(const spec of specs){line.appendChild(el('a',{href:'#'+spec.id},spec.title));
      const p=panel(spec,root);
      p.refresh(true).catch(e=>say(p.msg,e.status===403?'Only the operator of this install can use this page.':e.message));
      if(spec.every)setInterval(()=>{if(!document.hidden)p.refresh(false).catch(()=>{});},spec.every);}
    toc.appendChild(line);}
  toc.hidden=false;
})();
</script>"""


_SKILLS_PAGE = _page("Skills", _SKILLS)
_FEED_PAGE = _page("Team feed", _FEED)
_FORUM_PAGE = _page("Forum", _FORUM)
_SOURCES_PAGE = _page("Data sources", _SOURCES)
_ADMIN_PAGE = _page("Admin", _ADMIN)

PAGES = {"skills": _SKILLS_PAGE, "feed": _FEED_PAGE, "forum": _FORUM_PAGE,
         "sources": _SOURCES_PAGE, "admin": _ADMIN_PAGE}


def _serve(page: str) -> HTMLResponse:
    return HTMLResponse(page, headers=dict(_HEADERS))


@router.get("", include_in_schema=False)
async def console_home() -> RedirectResponse:
    """The bare /brain/console address opens the first page."""
    return RedirectResponse("/brain/console/skills", status_code=307)


@router.get("/skills", response_class=HTMLResponse)
async def skills_page() -> HTMLResponse:
    """Skills: reads /brain/skills*, writes /brain/skills/compile (company members)."""
    return _serve(_SKILLS_PAGE)


@router.get("/feed", response_class=HTMLResponse)
async def feed_page() -> HTMLResponse:
    """The team feed: /brain/posts, node comments and reactions (company members)."""
    return _serve(_FEED_PAGE)


@router.get("/forum", response_class=HTMLResponse)
async def forum_page() -> HTMLResponse:
    """The forum: /brain/forum/* plus node reactions for votes."""
    return _serve(_FORUM_PAGE)


@router.get("/sources", response_class=HTMLResponse)
async def sources_page() -> HTMLResponse:
    """Data sources: /brain/connectors* (changes are owner/admin only, checked by the endpoints)."""
    return _serve(_SOURCES_PAGE)


@router.get("/admin", response_class=HTMLResponse)
async def admin_page() -> HTMLResponse:
    """The operator's settings: the /brain/admin/* endpoints, which refuse everyone else."""
    return _serve(_ADMIN_PAGE)
