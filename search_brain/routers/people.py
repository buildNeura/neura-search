"""
People admin for a company (prefix /brain/people). Owners and admins only; the company is always
the one in the caller's verified session, never a value from the request (threat model A6, A7).

  GET   /brain/people                         list members
  POST  /brain/people                         invite {email, full_name, role, access_role} → one-time link
  PATCH /brain/people/{user_id}               change role, access, status, titles, departments, groups
  POST  /brain/people/{user_id}/reset-link    a fresh one-time set-password link
  GET   /brain/people/catalog                 titles, departments and groups
  POST  /brain/people/catalog                 add one {kind, label}
  GET   /brain/people/events                  recent changes to people and access (owners/admins)
  GET   /brain/people/manage                  the Account & people page (HTML)

No email is sent: an install may have no mail server, so the admin hands the link over.
"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import accounts
from auth import Principal, require_login
from netutil import same_origin

router = APIRouter(prefix="/brain/people", tags=["people"])


def _tenant(principal: Principal, request: Optional[Request] = None) -> str:
    if request is not None and not same_origin(request):
        raise HTTPException(status_code=403, detail="This request did not come from this site.")
    if not principal.viewer.tenant_id:
        raise HTTPException(status_code=403, detail="You are not an active member of a company.")
    return principal.viewer.tenant_id


def _refuse(e: accounts.AccountError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=str(e))


class InviteBody(BaseModel):
    email: str = Field(max_length=320)
    full_name: str = Field(default="", max_length=200)
    role: str = "member"
    access_role: Optional[str] = None


class MemberChange(BaseModel):
    role: Optional[str] = None
    access_role: Optional[str] = None
    status: Optional[str] = None
    title_ids: Optional[list[str]] = Field(default=None, max_length=100)
    dept_ids: Optional[list[str]] = Field(default=None, max_length=100)
    group_ids: Optional[list[str]] = Field(default=None, max_length=100)


class CatalogBody(BaseModel):
    kind: str
    label: str = Field(max_length=120)


@router.get("")
async def list_people(principal: Principal = Depends(require_login)) -> dict:
    try:
        return {"members": await accounts.list_members(_tenant(principal), principal.user_id)}
    except accounts.AccountError as e:
        raise _refuse(e)


@router.post("")
async def invite_person(body: InviteBody, request: Request,
                        principal: Principal = Depends(require_login)) -> dict:
    try:
        return await accounts.invite(_tenant(principal, request), principal.user_id, email=body.email,
                                     full_name=body.full_name, role=body.role,
                                     access_role=body.access_role)
    except accounts.AccountError as e:
        raise _refuse(e)


@router.patch("/{user_id}")
async def change_person(user_id: uuid.UUID, body: MemberChange, request: Request,
                        principal: Principal = Depends(require_login)) -> dict:
    try:
        await accounts.update_member(_tenant(principal, request), principal.user_id, str(user_id),
                                     **body.model_dump())
    except accounts.AccountError as e:
        raise _refuse(e)
    return {"ok": True}


@router.post("/{user_id}/reset-link")
async def reset_person(user_id: uuid.UUID, request: Request,
                       principal: Principal = Depends(require_login)) -> dict:
    try:
        return await accounts.reset_link(_tenant(principal, request), principal.user_id, str(user_id))
    except accounts.AccountError as e:
        raise _refuse(e)


@router.get("/events")
async def list_events(principal: Principal = Depends(require_login)) -> dict:
    try:
        return {"events": await accounts.people_events(_tenant(principal), principal.user_id)}
    except accounts.AccountError as e:
        raise _refuse(e)


@router.get("/catalog")
async def list_catalog(principal: Principal = Depends(require_login)) -> dict:
    try:
        return {"items": await accounts.catalog_list(_tenant(principal), principal.user_id)}
    except accounts.AccountError as e:
        raise _refuse(e)


@router.post("/catalog")
async def add_catalog(body: CatalogBody, request: Request,
                      principal: Principal = Depends(require_login)) -> dict:
    try:
        return await accounts.catalog_add(_tenant(principal, request), principal.user_id,
                                          body.kind, body.label)
    except accounts.AccountError as e:
        raise _refuse(e)


# ---------------------------------------------------------------- the page

_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Account and people</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#14161a;--muted:#4b5160;--line:#dde1e8;--accent:#1f5eff;--bad:#b42318;--ok:#0c6b4f}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#181b21;--ink:#e8eaef;--muted:#a3a9b6;--line:#2c313b;--accent:#5b8cff;--bad:#f97066;--ok:#47cd89}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}
.sub{color:var(--muted);margin:0 0 20px}section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:0 0 16px}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}input,select{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
input{width:100%}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end}.row>div{flex:1;min-width:180px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:8px 14px;cursor:pointer;white-space:nowrap}
.cats{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center}.cats b{font-weight:600;color:var(--muted);font-size:12px}
.cats label{display:inline-flex;gap:6px;align-items:center;margin:0;color:var(--ink);font-size:13px}.cats input{width:auto}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:9px 6px;border-bottom:1px solid var(--line);vertical-align:middle}th{font-weight:600;color:var(--muted);font-size:13px}
td select{padding:5px 6px}.msg{min-height:1.4em;font-size:14px;margin-top:8px}.bad{color:var(--bad)}.ok{color:var(--ok)}
.link{display:flex;gap:8px;margin-top:8px}.link input{font-family:ui-monospace,monospace;font-size:12px}.tag{font-size:12px;color:var(--muted)}
.wrap{overflow-x:auto}
</style></head><body><main>
<h1>Account and people</h1><p class="sub" id="who"></p>

<section id="mine"><h2>Your account</h2>
  <div class="row"><div><label for="cur">Current password</label><input id="cur" type="password" autocomplete="current-password"></div>
  <div><label for="np">New password</label><input id="np" type="password" autocomplete="new-password"></div>
  <div style="flex:0"><button id="pwgo" class="primary" type="button">Change password</button></div></div>
  <div class="row" style="margin-top:14px"><div style="flex:0"><button id="outall" type="button">Sign out on every device</button></div></div>
  <p class="tag">Changing your password disconnects every app you approved. Signing out on every device also revokes your API keys.</p>
  <div class="msg" id="minemsg" role="status"></div>
</section>

<section id="conns"><h2>Connected apps and keys</h2>
  <p class="tag">Apps you allowed to act for you (such as AI assistants), and API keys you created. Each sees only what you can see.</p>
  <div class="wrap"><table><thead><tr><th>Name</th><th>Can</th><th>Since</th><th>Last used</th><th></th></tr></thead><tbody id="connrows"></tbody></table></div>
  <div class="msg" id="connmsg" role="status"></div>
  <h2 style="margin-top:18px">Create an API key</h2>
  <div class="row"><div><label for="kname">Name</label><input id="kname" autocomplete="off" placeholder="e.g. reporting script"></div>
  <div style="flex:0;min-width:150px"><label for="kcan">Can</label><select id="kcan"><option value="read">Read</option><option value="write">Read and add knowledge</option></select></div>
  <div><label for="kpw">Your password</label><input id="kpw" type="password" autocomplete="current-password"></div>
  <div style="flex:0"><button id="kgo" type="button">Create key</button></div></div>
  <div class="msg" id="keymsg" role="status"></div>
</section>

<section id="admin" hidden><h2>People</h2>
  <div class="row"><div><label for="iemail">Email</label><input id="iemail" type="email" autocomplete="off"></div>
  <div><label for="iname">Name</label><input id="iname" autocomplete="off"></div>
  <div style="flex:0;min-width:130px"><label for="irole">Role</label><select id="irole"><option value="member">Member</option><option value="admin">Admin</option><option value="owner">Owner</option></select></div>
  <div style="flex:0"><button id="invite" class="primary" type="button">Add person</button></div></div>
  <div class="msg" id="invmsg" role="status"></div>
  <div class="wrap"><table><thead><tr><th>Person</th><th>Role</th><th>Access</th><th>Status</th><th>Last sign-in</th><th></th></tr></thead><tbody id="rows"></tbody></table></div>
  <div class="msg" id="rowmsg" role="status"></div>
</section>

<section id="events" hidden><h2>Recent changes</h2>
  <p class="tag">Every change to people and access in this company, newest first. Visible to all owners and admins.</p>
  <div class="wrap"><table><thead><tr><th>When</th><th>By</th><th>Person</th><th>Change</th></tr></thead><tbody id="evrows"></tbody></table></div>
</section>

<section id="catalog" hidden><h2>Titles, departments and groups</h2>
  <p class="tag">Knowledge can be limited to people with a title, department or group. Add them here, then assign them below each person.</p>
  <div class="row"><div style="flex:0;min-width:150px"><label for="ckind">Kind</label><select id="ckind"><option value="title">Title</option><option value="dept">Department</option><option value="group">Group</option></select></div>
  <div><label for="clabel">Name</label><input id="clabel" autocomplete="off"></div><div style="flex:0"><button id="cadd" type="button">Add</button></div></div>
  <div class="msg" id="catmsg" role="status"></div><div id="catlist" class="tag"></div>
</section>

</main>
<script>
const $=id=>document.getElementById(id);
function el(t,a,txt){const e=document.createElement(t);for(const k in (a||{}))e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;}
function say(id,t,good){const m=$(id);m.textContent=t;m.className='msg '+(good?'ok':'bad');}
async function call(method,path,body){
  const r=await fetch(path,{method,credentials:'same-origin',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});
  const d=await r.json().catch(()=>({}));if(!r.ok){const e=new Error((d&&d.detail)||'That did not work');e.status=r.status;throw e;}return d;}
function linkBox(where,url,hours){const box=el('div',{class:'link'});const i=el('input',{readonly:''});i.value=url;const b=el('button',{type:'button'},'Copy');
  b.onclick=()=>{i.select();navigator.clipboard&&navigator.clipboard.writeText(url);b.textContent='Copied';};box.appendChild(i);box.appendChild(b);
  const n=el('div',{class:'tag'},'Send this link to them yourself. It works once and expires in '+hours+' hours.');where.appendChild(box);where.appendChild(n);}
let CAT=[];
function selectOf(opts,val){const s=el('select');for(const [v,l] of opts){const o=el('option',{value:v},l);if(v===val)o.selected=true;s.appendChild(o);}return s;}
let ME_ID=null;
async function loadPeople(){
  const d=await call('GET','/brain/people');const tb=$('rows');tb.textContent='';
  for(const m of d.members){
    const self=m.user_id===ME_ID;
    const tr=el('tr');const who=el('td');who.appendChild(el('div',{},m.full_name||m.email));who.appendChild(el('div',{class:'tag'},m.email+(m.has_password?'':' · has not set a password yet')));tr.appendChild(who);
    const role=selectOf([['member','Member'],['admin','Admin'],['owner','Owner']],m.role);
    const access=selectOf([['editor','Can edit'],['viewer','View only']],m.access_role==='viewer'?'viewer':'editor');access.disabled=m.role!=='member';
    const status=selectOf([['active','Active'],['deactivated','Deactivated']],m.status);
    if(self){role.disabled=true;access.disabled=true;status.disabled=true;
      who.appendChild(el('div',{class:'tag'},'You (another owner or admin changes your role)'));}
    for(const [s,field] of [[role,'role'],[access,'access_role'],[status,'status']]){
      const td=el('td');td.appendChild(s);tr.appendChild(td);
      s.onchange=async()=>{try{await call('PATCH','/brain/people/'+m.user_id,{[field]:s.value});say('rowmsg','Saved.',true);loadPeople();}catch(e){say('rowmsg',e.message);loadPeople();}};}
    tr.appendChild(el('td',{class:'tag'},m.last_login_at?new Date(m.last_login_at).toLocaleString():'Never'));
    const act=el('td');
    if(!m.has_password&&!self){const reset=el('button',{type:'button'},'New sign-in link');
      reset.onclick=async()=>{try{const r=await call('POST','/brain/people/'+m.user_id+'/reset-link');const c=el('td',{colspan:'6'});linkBox(c,r.set_password_url,r.expires_in_hours);const row=el('tr');row.appendChild(c);tr.after(row);}catch(e){say('rowmsg',e.message);}};
      act.appendChild(reset);}
    tr.appendChild(act);tb.appendChild(tr);
    if(CAT.length){const cr=el('tr');const cd=el('td',{colspan:'6'});const wrap=el('div',{class:'cats'});
      for(const [kind,label,key] of [['title','Titles','title_ids'],['dept','Departments','dept_ids'],['group','Groups','group_ids']]){
        const items=CAT.filter(c=>c.kind===kind);if(!items.length)continue;
        wrap.appendChild(el('b',{},label));
        const boxes=[];
        for(const c of items){const lab=el('label');const cb=el('input',{type:'checkbox',value:c.role_id});cb.checked=(m[key]||[]).includes(c.role_id);
          boxes.push(cb);lab.appendChild(cb);lab.appendChild(document.createTextNode(c.label));wrap.appendChild(lab);
          cb.onchange=async()=>{try{await call('PATCH','/brain/people/'+m.user_id,{[key]:boxes.filter(b=>b.checked).map(b=>b.value)});say('rowmsg','Saved.',true);}
            catch(e){cb.checked=!cb.checked;say('rowmsg',e.message);}};}}
      cd.appendChild(wrap);cr.appendChild(cd);tb.appendChild(cr);}
  }
}
async function loadEvents(){const d=await call('GET','/brain/people/events');const tb=$('evrows');tb.textContent='';
  if(!d.events.length){const tr=el('tr');tr.appendChild(el('td',{colspan:'4',class:'tag'},'No changes yet.'));tb.appendChild(tr);return;}
  for(const e of d.events){const tr=el('tr');for(const v of [e.at,e.actor||'-',e.target||'-',e.change])tr.appendChild(el('td',{class:'tag'},v));tb.appendChild(tr);}}
$('kgo').onclick=async()=>{const box=$('keymsg');box.textContent='';box.className='msg';
  try{const r=await call('POST','/brain/api/keys',{name:$('kname').value,password:$('kpw').value,scopes:$('kcan').value==='write'?['brain:read','brain:write']:['brain:read']});
    $('kpw').value='';$('kname').value='';
    box.appendChild(el('div',{},'Key created. Copy the secret now; it is not shown again.'));
    for(const [label,val] of [['Client id',r.client_id],['Secret',r.client_secret]]){const w=el('div',{class:'link'});const i=el('input',{readonly:'','aria-label':label});i.value=val;w.appendChild(i);box.appendChild(w);}
    box.appendChild(el('div',{class:'tag'},'Exchange them at /brain/oauth/token (grant_type=client_credentials) for an access token.'));
    loadConns();}catch(e){say('keymsg',e.message);}};
async function loadCatalog(){const d=await call('GET','/brain/people/catalog');CAT=d.items;$('catlist').textContent=CAT.length?CAT.map(c=>c.label+' ('+c.kind+')').join(' · '):'None yet.';}
$('pwgo').onclick=async()=>{try{await call('POST','/brain/auth/password',{current_password:$('cur').value,new_password:$('np').value});$('cur').value='';$('np').value='';say('minemsg','Password changed. Other devices are signed out.',true);}catch(e){say('minemsg',e.message);}};
$('outall').onclick=async()=>{try{await call('POST','/brain/auth/logout-all',{});location.replace('/brain/graph/view');}catch(e){say('minemsg',e.message);}};
$('invite').onclick=async()=>{const box=$('invmsg');box.textContent='';box.className='msg';
  try{const r=await call('POST','/brain/people',{email:$('iemail').value,full_name:$('iname').value,role:$('irole').value});
    $('iemail').value='';$('iname').value='';linkBox(box,r.set_password_url,r.expires_in_hours);loadPeople();}catch(e){say('invmsg',e.message);}};
$('cadd').onclick=async()=>{try{await call('POST','/brain/people/catalog',{kind:$('ckind').value,label:$('clabel').value});$('clabel').value='';say('catmsg','Added.',true);await loadCatalog();loadPeople();}catch(e){say('catmsg',e.message);}};
const CAN={'brain:read':'read','brain:write':'add knowledge'};
function canText(s){return (Array.isArray(s)?s:String(s||'').split(' ')).map(x=>CAN[x]).filter(Boolean).join(', ');}
async function loadConns(){
  const d=await call('GET','/brain/auth/connections');const tb=$('connrows');tb.textContent='';
  const rows=[...d.apps.map(a=>({name:a.app,kind:'App',can:canText(a.scope),since:a.approved,used:a.last_used,body:{grant_id:a.grant_id}})),
              ...d.keys.map(k=>({name:k.name||k.key_id,kind:'API key',can:canText(k.scopes),since:k.created,used:k.last_used,body:{key_id:k.key_id}}))];
  if(!rows.length){const tr=el('tr');tr.appendChild(el('td',{colspan:'5',class:'tag'},'Nothing connected.'));tb.appendChild(tr);return;}
  for(const r of rows){const tr=el('tr');const n=el('td');n.appendChild(el('div',{},r.name));n.appendChild(el('div',{class:'tag'},r.kind));tr.appendChild(n);
    tr.appendChild(el('td',{},r.can));tr.appendChild(el('td',{class:'tag'},r.since||''));tr.appendChild(el('td',{class:'tag'},r.used||'Never'));
    const c=el('td');const b=el('button',{type:'button'},'Revoke');
    b.onclick=async()=>{try{await call('POST','/brain/auth/connections/revoke',r.body);say('connmsg','Revoked.',true);loadConns();}catch(e){say('connmsg',e.message);}};
    c.appendChild(b);tr.appendChild(c);tb.appendChild(tr);}
}
(async()=>{
  const me=await call('GET','/brain/me').catch(()=>({anonymous:true}));
  if(me.anonymous){location.replace('/brain/graph/view');return;}
  ME_ID=me.user_id;
  $('who').textContent=(me.full_name||me.email)+' · '+(me.tenant_name||'no company')+(me.role?' · '+me.role:'');
  if(me.can_manage_people){$('admin').hidden=false;$('catalog').hidden=false;$('events').hidden=false;await loadCatalog().catch(()=>{});await loadPeople().catch(e=>say('rowmsg',e.message));loadEvents().catch(()=>{});}
  loadConns().catch(e=>say('connmsg',e.message));
})();
</script></body></html>"""


@router.get("/manage", response_class=HTMLResponse)
async def people_page() -> HTMLResponse:
    """The page itself holds no data; it reads everything through the endpoints above, which
    enforce who may see and change what."""
    return HTMLResponse(_PAGE, headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                   "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
