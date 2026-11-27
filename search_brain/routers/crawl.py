"""
The crawler's controls, for the operator of this install (prefix /brain/crawl). Operator only:
adding a seed makes this install's bots fetch pages from other people's sites, so only the
person who runs the install may say where they go and how many run.

  GET    /brain/crawl                     the crawl at a glance, the settings, the processes
  POST   /brain/crawl/settings            on/off, bots in the search service, bots per crawler,
                                          pages per day
  GET    /brain/crawl/seeds               the seeds and how far each has got
  POST   /brain/crawl/seeds               add one {links, lists, text, scope, max_depth,
                                          max_pages, focus, label}
  POST   /brain/crawl/seeds/{id}/pause    hold its waiting pages
  POST   /brain/crawl/seeds/{id}/resume
  DELETE /brain/crawl/seeds/{id}          forget it and its to-do list (kept pages stay)
  GET    /brain/crawl/pages               the latest pages read, and what happened to each
  GET    /brain/crawl/manage              the Crawler page (HTML)

The same controls work from the command line: python -m crawl_cli (docs/crawler.md).
"""
from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import crawl_frontier
import crawler
from auth import Principal, require_admin
from netutil import same_origin

router = APIRouter(prefix="/brain/crawl", tags=["crawl"])


def _from_here(request: Request) -> None:
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="This request did not come from this site.")


class SettingsBody(BaseModel):
    enabled: Optional[bool] = None
    service_bots: Optional[int] = Field(default=None, ge=0, le=crawler.BOTS_MAX)
    crawler_bots: Optional[int] = Field(default=None, ge=0, le=crawler.BOTS_MAX)
    max_pages_per_day: Optional[int] = Field(default=None, ge=0)


Address = Annotated[str, Field(max_length=4096)]


class SeedBody(BaseModel):
    links: list[Address] = Field(default_factory=list, max_length=crawl_frontier.START_URLS_MAX)
    lists: list[Address] = Field(default_factory=list, max_length=crawl_frontier.START_URLS_MAX)
    text: str = Field(default="", max_length=crawl_frontier.TEXT_MAX)
    scope: str = Field(default="site", max_length=20)
    max_depth: Optional[int] = None
    max_pages: Optional[int] = None
    focus: list[Annotated[str, Field(max_length=crawl_frontier.FOCUS_WORD_MAX)]] = Field(
        default_factory=list, max_length=crawl_frontier.FOCUS_MAX)
    label: str = Field(default="", max_length=200)


async def _overview() -> dict:
    import crawl_clock
    from config import get_settings
    s = get_settings()
    return {
        "settings": await crawler.settings(),
        "status": await crawl_frontier.status(),
        "clock": crawl_clock.choice(),
        "pace_seconds": max(1.0, float(s.crawl_min_interval_seconds)),
        "this_process": {**(crawler.this_process() or {}),
                         "fixed_bots": s.crawl_bots,
                         "fetch_max_in_flight": s.fetch_max_in_flight,
                         "render_max_in_flight": s.render_max_in_flight},
    }


@router.get("")
async def overview(_: Principal = Depends(require_admin)) -> dict:
    return await _overview()


@router.post("/settings")
async def change_settings(body: SettingsBody, request: Request,
                          _: Principal = Depends(require_admin)) -> dict:
    """Only the fields given change. Every bot reads them again within seconds."""
    _from_here(request)
    import billing as billing_mod
    try:
        new = crawler.clean_settings(body.model_dump(), await crawler.settings())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await billing_mod.set_setting("crawl", new)
    return {"ok": True, "settings": new}


@router.get("/seeds")
async def seeds(_: Principal = Depends(require_admin)) -> dict:
    return {"seeds": await crawl_frontier.list_seeds()}


@router.post("/seeds")
async def add_seed(body: SeedBody, request: Request, p: Principal = Depends(require_admin)) -> dict:
    _from_here(request)
    try:
        return await crawl_frontier.add_seed(
            links=body.links, lists=body.lists, text=body.text, scope=body.scope,
            max_depth=body.max_depth, max_pages=body.max_pages, focus=body.focus,
            label=body.label, added_by=p.user_id)
    except crawl_frontier.SeedError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def _pause(seed_id: int, paused: bool) -> dict:
    out = await crawl_frontier.set_paused(seed_id, paused)
    if out is None:
        raise HTTPException(status_code=404, detail="No such seed.")
    return out


@router.post("/seeds/{seed_id}/pause")
async def pause_seed(seed_id: int, request: Request, _: Principal = Depends(require_admin)) -> dict:
    _from_here(request)
    return await _pause(seed_id, True)


@router.post("/seeds/{seed_id}/resume")
async def resume_seed(seed_id: int, request: Request, _: Principal = Depends(require_admin)) -> dict:
    _from_here(request)
    return await _pause(seed_id, False)


@router.delete("/seeds/{seed_id}")
async def remove_seed(seed_id: int, request: Request, _: Principal = Depends(require_admin)) -> dict:
    _from_here(request)
    if not await crawl_frontier.remove_seed(seed_id):
        raise HTTPException(status_code=404, detail="No such seed.")
    return {"ok": True}


@router.get("/pages")
async def pages(seed_id: Optional[int] = None, limit: int = Query(default=50, ge=1, le=500),
                _: Principal = Depends(require_admin)) -> dict:
    return {"pages": await crawl_frontier.recent(limit, seed_id)}


# ---------------------------------------------------------------- the page

_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crawler</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#14161a;--muted:#4b5160;--line:#dde1e8;--accent:#1f5eff;--bad:#b42318;--ok:#0c6b4f}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#181b21;--ink:#e8eaef;--muted:#a3a9b6;--line:#2c313b;--accent:#5b8cff;--bad:#f97066;--ok:#47cd89}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}
.sub{color:var(--muted);margin:0 0 20px}section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:0 0 16px}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}input,select,textarea{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
input,textarea{width:100%}textarea{min-height:110px;font-family:ui-monospace,monospace;font-size:13px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end}.row>div{flex:1;min-width:150px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:8px 14px;cursor:pointer;white-space:nowrap}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:9px 6px;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--muted);font-size:13px}
.msg{min-height:1.4em;font-size:14px;margin-top:8px}.bad{color:var(--bad)}.ok{color:var(--ok)}.tag{font-size:12px;color:var(--muted)}
.wrap{overflow-x:auto}.nums{display:flex;flex-wrap:wrap;gap:10px 28px}.nums div b{display:block;font-size:20px}
.url{font-family:ui-monospace,monospace;font-size:12px;word-break:break-all}td button{padding:4px 10px;font-size:13px}
details{margin-top:10px}summary{cursor:pointer;color:var(--muted);font-size:14px}
</style></head><body><main>
<h1>Crawler</h1><p class="sub">Where this install's bots start, how far they go, and how many run.</p>

<section><h2>Now</h2>
  <div class="nums" id="nums"></div>
  <div class="msg" id="nowmsg" role="status"></div>
</section>

<section><h2>Start the bots somewhere</h2>
  <label for="text">Links, or any text with links in it (a list, a document, an email)</label>
  <textarea id="text" placeholder="https://www.example.com/&#10;https://docs.example.com/guide/&#10;https://www.example.com/sitemap.xml"></textarea>
  <div class="row">
    <div><label for="scope">How far</label><select id="scope">
      <option value="site">The whole site of each link</option>
      <option value="section">Only under each link's folder</option>
      <option value="page">Only these pages (and what their sitemaps list)</option>
      <option value="web">Follow links anywhere</option></select></div>
    <div style="flex:0;min-width:120px"><label for="depth">Link hops</label><input id="depth" type="number" min="0" max="50" placeholder="default"></div>
    <div style="flex:0;min-width:140px"><label for="pages">Most pages</label><input id="pages" type="number" min="1" placeholder="10000"></div>
  </div>
  <div class="row">
    <div><label for="focus">Only keep pages that mention (optional, comma separated)</label><input id="focus" autocomplete="off" placeholder="e.g. battery, charging"></div>
    <div><label for="label">Name (optional)</label><input id="label" autocomplete="off"></div>
    <div style="flex:0"><button id="add" class="primary" type="button">Start</button></div>
  </div>
  <div class="msg" id="addmsg" role="status"></div>
</section>

<section><h2>Seeds</h2>
  <div class="wrap"><table><thead><tr><th>Seed</th><th>Reach</th><th>Read</th><th>Waiting</th><th>Left alone</th><th></th></tr></thead><tbody id="seedrows"></tbody></table></div>
  <div class="msg" id="seedmsg" role="status"></div>
</section>

<section><h2>Bots</h2>
  <div class="row">
    <div style="flex:0;min-width:150px"><label for="on">Crawling</label><select id="on"><option value="true">On</option><option value="false">Off everywhere</option></select></div>
    <div style="flex:0;min-width:170px"><label for="sbots">Bots in the search service</label><input id="sbots" type="number" min="0" max="256"></div>
    <div style="flex:0;min-width:170px"><label for="cbots">Bots per crawler process</label><input id="cbots" type="number" min="0" max="256"></div>
    <div style="flex:0;min-width:170px"><label for="cap">Pages per day (0: no limit)</label><input id="cap" type="number" min="0"></div>
    <div style="flex:0"><button id="save" type="button">Save</button></div>
  </div>
  <p class="tag" id="clock"></p>
  <div class="msg" id="botmsg" role="status"></div>
  <div class="wrap"><table><thead><tr><th>Process</th><th>Where</th><th>Bots</th><th>Busy</th><th>Pages read</th></tr></thead><tbody id="procrows"></tbody></table></div>
</section>

<section><h2>Latest pages</h2>
  <div class="wrap"><table><thead><tr><th>Page</th><th>What happened</th><th>When</th></tr></thead><tbody id="pagerows"></tbody></table></div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
function el(t,a,txt){const e=document.createElement(t);for(const k in (a||{}))e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;}
function say(id,t,good){const m=$(id);m.textContent=t;m.className='msg '+(good?'ok':'bad');}
async function call(method,path,body){
  const r=await fetch(path,{method,credentials:'same-origin',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});
  const d=await r.json().catch(()=>({}));if(!r.ok){let m=(d&&d.detail)||'That did not work';if(Array.isArray(m))m=m.map(x=>x.msg).join('; ');const e=new Error(m);e.status=r.status;throw e;}return d;}
const n=v=>Number(v||0).toLocaleString();
const STORE={local:'inside each process (one process only)',redis:'Redis, shared by every process',postgres:'Postgres, shared by every process'};
async function loadOverview(){
  const d=await call('GET','/brain/crawl');const s=d.status,p=s.pages;
  const box=$('nums');box.textContent='';
  for(const [label,val] of [['Bots running',s.bots_running],['Pages read, last hour',s.pages_last_hour],['Last 24 hours',s.pages_last_day],
                            ['Waiting',p.queued+p.taken],['Sites waiting',s.sites_waiting],['Left alone',p.refused+p.gone+p.skipped+p.failed]]){
    const c=el('div');c.appendChild(el('b',{},n(val)));c.appendChild(el('span',{class:'tag'},label));box.appendChild(c);}
  if(!d.settings.enabled)say('nowmsg','Crawling is off. Turn it on under Bots.');
  else if(s.clocks_agree===false)say('nowmsg','The running processes keep their per-site clock in different places (CRAWL_CLOCK), so they do not share one pace. Give every process the same shared store.');
  else $('nowmsg').textContent='';
  $('on').value=String(!!d.settings.enabled);$('sbots').value=d.settings.service_bots;$('cbots').value=d.settings.crawler_bots;$('cap').value=d.settings.max_pages_per_day;
  $('clock').textContent='Each site gets at most one request every '+d.pace_seconds+' s, or slower when its robots.txt asks. The per-site clock is kept in '+(STORE[d.clock]||d.clock)+' (CRAWL_CLOCK).'
    +(d.this_process&&d.this_process.fixed_bots!=null?' This search service runs a fixed '+d.this_process.fixed_bots+' bots (CRAWL_BOTS).':'');
  const tb=$('procrows');tb.textContent='';
  if(!s.workers.length){const tr=el('tr');tr.appendChild(el('td',{colspan:'5',class:'tag'},'No bots running.'));tb.appendChild(tr);}
  for(const w of s.workers){const tr=el('tr');tr.appendChild(el('td',{},w.role==='service'?'Search service':'Crawler'));
    tr.appendChild(el('td',{class:'tag'},w.machine));for(const v of [w.bots,w.busy,w.pages])tr.appendChild(el('td',{},n(v)));tb.appendChild(tr);}
}
const REACH={page:'These pages',section:'Under their folders',site:'Whole sites',web:'Anywhere'};
async function loadSeeds(){
  const d=await call('GET','/brain/crawl/seeds');const tb=$('seedrows');tb.textContent='';
  if(!d.seeds.length){const tr=el('tr');tr.appendChild(el('td',{colspan:'6',class:'tag'},'No seeds yet. Give the bots somewhere to start above.'));tb.appendChild(tr);}
  for(const s of d.seeds){const tr=el('tr');const p=s.pages;
    const name=el('td');name.appendChild(el('div',{},s.label||('Seed '+s.seed_id)));
    name.appendChild(el('div',{class:'tag'},(s.paused?'Paused · ':'')+n(s.pages_queued)+' of '+n(s.max_pages)+' pages used'+(s.focus.length?' · keeps: '+s.focus.join(', '):'')));
    tr.appendChild(name);
    const r=el('td');r.appendChild(el('div',{},REACH[s.scope]||s.scope));r.appendChild(el('div',{class:'tag url'},(s.reach||[]).slice(0,4).join(' · ')+((s.reach||[]).length>4?' …':'')));
    if(s.max_depth)r.appendChild(el('div',{class:'tag'},s.max_depth+' link hops'));tr.appendChild(r);
    tr.appendChild(el('td',{},n(p.done)));tr.appendChild(el('td',{},n(p.queued+p.taken+p.held)));
    tr.appendChild(el('td',{},n(p.refused+p.gone+p.skipped+p.failed)));
    const act=el('td');const pb=el('button',{type:'button'},s.paused?'Resume':'Pause');
    pb.onclick=async()=>{try{await call('POST','/brain/crawl/seeds/'+s.seed_id+(s.paused?'/resume':'/pause'));loadSeeds();}catch(e){say('seedmsg',e.message);}};
    const rb=el('button',{type:'button'},'Remove');
    rb.onclick=async()=>{if(!confirm('Stop this seed and forget its to-do list? Pages already kept stay in the index.'))return;
      try{await call('DELETE','/brain/crawl/seeds/'+s.seed_id);say('seedmsg','Removed.',true);loadSeeds();}catch(e){say('seedmsg',e.message);}};
    act.appendChild(pb);act.appendChild(document.createTextNode(' '));act.appendChild(rb);tr.appendChild(act);tb.appendChild(tr);}
}
const WHAT={done:'Read',gone:'No longer exists',refused:'Left alone',skipped:'Skipped',failed:'Could not be read',queued:'Waiting',taken:'Being read',held:'Paused'};
async function loadPages(){
  const d=await call('GET','/brain/crawl/pages?limit=40');const tb=$('pagerows');tb.textContent='';
  if(!d.pages.length){const tr=el('tr');tr.appendChild(el('td',{colspan:'3',class:'tag'},'Nothing read yet.'));tb.appendChild(tr);}
  for(const p of d.pages){const tr=el('tr');tr.appendChild(el('td',{class:'url'},p.url));
    const w=el('td');w.appendChild(el('div',{},WHAT[p.state]||p.state));if(p.note)w.appendChild(el('div',{class:'tag'},p.note));tr.appendChild(w);
    tr.appendChild(el('td',{class:'tag'},new Date(p.done_at).toLocaleString()));tb.appendChild(tr);}
}
$('add').onclick=async()=>{const box=$('addmsg');box.textContent='';
  const num=v=>v===''?null:Number(v);
  try{const r=await call('POST','/brain/crawl/seeds',{text:$('text').value,scope:$('scope').value,max_depth:num($('depth').value),max_pages:num($('pages').value),
      focus:$('focus').value.split(',').map(x=>x.trim()).filter(Boolean),label:$('label').value});
    say('addmsg','Started from '+n(r.starting_addresses)+' address'+(r.starting_addresses===1?'':'es')+'.',true);$('text').value='';loadSeeds();loadOverview();}
  catch(e){say('addmsg',e.message);}};
$('save').onclick=async()=>{try{await call('POST','/brain/crawl/settings',{enabled:$('on').value==='true',service_bots:Number($('sbots').value),
    crawler_bots:Number($('cbots').value),max_pages_per_day:Number($('cap').value)});say('botmsg','Saved. The bots pick this up within seconds.',true);loadOverview();}
  catch(e){say('botmsg',e.message);}};
(async()=>{
  const me=await call('GET','/brain/me').catch(()=>({anonymous:true}));
  if(me.anonymous){location.replace('/brain/graph/view');return;}
  try{await loadOverview();}catch(e){say('nowmsg',e.status===403?'Only the operator of this install can use this page.':e.message);return;}
  loadSeeds().catch(e=>say('seedmsg',e.message));loadPages().catch(()=>{});
  setInterval(()=>{loadOverview().catch(()=>{});loadPages().catch(()=>{});},15000);
})();
</script></body></html>"""


@router.get("/manage", response_class=HTMLResponse)
async def crawl_page() -> HTMLResponse:
    """The page holds no data; it reads everything through the operator-only endpoints above."""
    return HTMLResponse(_PAGE, headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                   "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
