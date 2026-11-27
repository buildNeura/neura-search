"""
The drop-in website search-bar widget (GAP-1). Served as /brain/embed/v1/widget.js.

A company pastes ONE line into its site:

    <script src="https://search.example.com/brain/embed/v1/widget.js"
            data-key="nbe_..." async></script>

Security posture (embed audit 2026-07-17):
  * TEXT-ONLY rendering — every answer/snippet lands via textContent/createElement, never
    innerHTML. The graph stores raw (attacker-influenced web/email/ticket) text by design;
    this widget is a new render sink, so escaping happens HERE.
  * Result links are re-validated client-side (http/https only) even though the server
    sanitizes source_url — defense in depth against a poisoned stored URL.
  * Shadow DOM isolates styles both ways; no globals leak beyond one init guard.
  * The key is publishable by design (origin-pinned + public-scope-only server-side).

Plain Python string (NOT an f-string): the widget JS uses regex/backslashes and py3.11
containers hard-crash on f-string backslashes. Keep it that way. `node --check` the JS on
every change (extract between the markers).
"""

WIDGET_JS = r"""(function () {
  'use strict';
  var script = document.currentScript;
  if (!script || script.dataset.neuraEmbedLoaded) { return; }
  script.dataset.neuraEmbedLoaded = '1';
  var KEY = script.dataset.key || '';
  if (!/^nbe_[A-Za-z0-9_-]{16,64}$/.test(KEY)) { return; }
  var BASE = new URL(script.src).origin;
  var PLACEHOLDER = script.dataset.placeholder || 'Search our knowledge...';
  var EMPTY_MSG = script.dataset.emptyMessage || 'No published answer for that yet.';

  var host = document.createElement('div');
  host.setAttribute('data-neura-embed', '');
  var target = null;
  if (script.dataset.target) {
    try { target = document.querySelector(script.dataset.target); } catch (e) { target = null; }
  }
  if (target) { target.appendChild(host); }
  else if (script.parentNode) { script.parentNode.insertBefore(host, script); }
  else { return; }

  var root = host.attachShadow ? host.attachShadow({ mode: 'open' }) : host;

  var style = document.createElement('style');
  style.textContent = [
    ':host{all:initial;display:block;contain:content}',
    '*{box-sizing:border-box;margin:0;padding:0}',
    '.wrap{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#1a1d21;max-width:640px}',
    'form{display:flex;gap:8px}',
    'input{flex:1;padding:10px 14px;border:1px solid #d0d5dd;border-radius:10px;font-size:15px;outline:none;background:#fff;color:#1a1d21}',
    'input:focus{border-color:#6b8afd;box-shadow:0 0 0 3px rgba(107,138,253,.18)}',
    'button{display:flex;align-items:center;justify-content:center;width:42px;border:1px solid #d0d5dd;border-radius:10px;background:#fff;cursor:pointer}',
    'button:hover{background:#f4f6f8}',
    'button svg{width:17px;height:17px;stroke:#475467;fill:none;stroke-width:2;stroke-linecap:round}',
    '.status{margin-top:10px;font-size:13px;color:#667085}',
    '.answer{margin-top:12px;padding:14px 16px;background:#f8fafc;border:1px solid #e6e9ef;border-radius:12px}',
    '.answer p{font-size:15px}',
    '.cites{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px}',
    '.cites a{font-size:12.5px;color:#3550c4;text-decoration:none;border:1px solid #dbe1f5;background:#fff;border-radius:999px;padding:2px 10px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '.cites a:hover{background:#eef1fd}',
    '.results{margin-top:10px;display:flex;flex-direction:column;gap:8px}',
    '.card{padding:11px 14px;border:1px solid #e6e9ef;border-radius:12px;background:#fff}',
    '.card a.title,.card .title{font-size:14.5px;font-weight:600;color:#1f3bb3;text-decoration:none;display:block}',
    '.card a.title:hover{text-decoration:underline}',
    '.card .snip{margin-top:3px;font-size:13.5px;color:#475467}',
    '.gwrap{margin-top:14px;border:1px solid #e6e9ef;border-radius:12px;background:#fff;overflow:hidden}',
    '.ghead{display:flex;align-items:center;justify-content:space-between;padding:9px 13px;cursor:pointer;font-size:13px;color:#475467;font-weight:600}',
    '.ghead .chev{transition:transform .18s} .ghead.open .chev{transform:rotate(90deg)}',
    '.gbody{border-top:1px solid #eef1f5}',
    '.gbody iframe{display:block;width:100%;height:400px;border:0;background:transparent}',
    '@media (prefers-color-scheme: dark){',
    '.gwrap{background:#15181d;border-color:#2c313a} .gbody{border-color:#2c313a}',
    '.ghead{color:#9aa4b2}',
    '.card .title{color:#8fa6ff}',
    '.wrap{color:#e6e8ec}',
    'input{background:#15181d;border-color:#2c313a;color:#e6e8ec}',
    'button{background:#15181d;border-color:#2c313a}',
    'button:hover{background:#1c2027}',
    'button svg{stroke:#9aa4b2}',
    '.answer{background:#171b21;border-color:#2c313a}',
    '.card{background:#15181d;border-color:#2c313a}',
    '.card a.title{color:#8fa6ff}',
    '.card .snip{color:#9aa4b2}',
    '.cites a{background:#15181d;border-color:#33405f;color:#a9b8f5}',
    '.status{color:#8a93a1}',
    '}'
  ].join('');
  root.appendChild(style);

  var wrap = document.createElement('div');
  wrap.className = 'wrap';
  var form = document.createElement('form');
  var input = document.createElement('input');
  input.type = 'search';
  input.placeholder = PLACEHOLDER;
  input.setAttribute('aria-label', PLACEHOLDER);
  input.maxLength = 300;
  var btn = document.createElement('button');
  btn.type = 'submit';
  btn.setAttribute('aria-label', 'Search');
  btn.innerHTML = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"></circle><line x1="16.5" y1="16.5" x2="21" y2="21"></line></svg>';
  form.appendChild(input);
  form.appendChild(btn);
  var out = document.createElement('div');
  wrap.appendChild(form);
  wrap.appendChild(out);
  root.appendChild(wrap);

  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }

  function safeHref(url) {
    if (typeof url !== 'string') { return null; }
    try {
      var u = new URL(url, BASE);
      if (u.protocol === 'http:' || u.protocol === 'https:') { return u.href; }
    } catch (e) {}
    return null;
  }

  // Every published node has a Neura-hosted answer page, so a result is ALWAYS clickable even when
  // it has no public source URL of its own.
  function answerUrl(id) {
    if (!id) { return null; }
    return BASE + '/brain/embed/v1/answer?key=' + encodeURIComponent(KEY) + '&id=' + encodeURIComponent(id);
  }
  function destFor(url, id) { return safeHref(url) || answerUrl(id); }

  function link(href, text, cls) {
    var a = document.createElement('a');
    a.href = href;
    a.target = '_blank';
    a.rel = 'noopener noreferrer nofollow';
    if (cls) { a.className = cls; }
    a.textContent = text;
    return a;
  }

  function status(msg) {
    clear(out);
    var s = document.createElement('div');
    s.className = 'status';
    s.textContent = msg;
    out.appendChild(s);
  }

  function render(data) {
    clear(out);
    var results = (data && data.results) || [];
    var answer = data && data.answer;
    if (!answer && results.length === 0) { status(EMPTY_MSG); return; }
    if (answer && answer.text) {
      var box = document.createElement('div');
      box.className = 'answer';
      var p = document.createElement('p');
      p.textContent = answer.text;
      box.appendChild(p);
      var cites = document.createElement('div');
      cites.className = 'cites';
      (answer.citations || []).forEach(function (c) {
        var href = destFor(c && c.url, c && c.id);
        var label = (c && c.label) ? String(c.label).slice(0, 80) : 'source';
        if (href) { cites.appendChild(link(href, label)); }
      });
      if (cites.childNodes.length) { box.appendChild(cites); }
      out.appendChild(box);
    }
    if (results.length) {
      var list = document.createElement('div');
      list.className = 'results';
      results.forEach(function (r) {
        var card = document.createElement('div');
        card.className = 'card';
        var title = (r && r.title) ? String(r.title).slice(0, 140) : 'Untitled';
        var href = destFor(r && r.url, r && r.id);
        if (href) { card.appendChild(link(href, title, 'title')); }
        else {
          var t = document.createElement('div');
          t.className = 'title';
          t.textContent = title;
          card.appendChild(t);
        }
        if (r && r.snippet) {
          var sn = document.createElement('div');
          sn.className = 'snip';
          sn.textContent = String(r.snippet).slice(0, 400);
          card.appendChild(sn);
        }
        list.appendChild(card);
      });
      out.appendChild(list);
    }
  }

  // ---- knowledge graph (emit the graph too) ----
  // The real, interactive graph is rendered by a hosted page on OUR origin, shown here through an
  // isolated iframe. That page can safely load the same Cytoscape engine the main viewer uses
  // (drag / zoom / hover-highlight / click-through) — a drop-in widget must never inject a graph
  // library straight into the host site, so the iframe is the clean boundary.
  var gPanel = document.createElement('div');
  gPanel.className = 'gwrap';
  gPanel.style.display = 'none';
  var gHead = document.createElement('div');
  gHead.className = 'ghead open';
  var gLbl = document.createElement('span');
  gLbl.textContent = 'Knowledge graph';
  var gChev = document.createElement('span');
  gChev.className = 'chev';
  gChev.textContent = '›';
  gHead.appendChild(gLbl); gHead.appendChild(gChev);
  var gBody = document.createElement('div');
  gBody.className = 'gbody';
  gPanel.appendChild(gHead); gPanel.appendChild(gBody);
  wrap.appendChild(gPanel);   // persists below results (results live in `out`, cleared per search)
  var gFrame = null, gSrc = '';
  gHead.addEventListener('click', function () {
    var open = gHead.classList.toggle('open');
    gBody.style.display = open ? '' : 'none';
  });

  // The graph is SEARCH-DRIVEN: it shows exactly the result nodes of the last query, sized by
  // contribution (relevance), matching the main search graph. Hidden until there's a search with
  // >= 2 result nodes.
  function showGraph(q, ids) {
    if (!ids || ids.length < 2) { gPanel.style.display = 'none'; return; }
    var src = BASE + '/brain/embed/v1/graph-view?key=' + encodeURIComponent(KEY) +
      (q ? '&q=' + encodeURIComponent(q) : '') + '&ids=' + encodeURIComponent(ids.join(','));
    if (!gFrame) {
      gFrame = document.createElement('iframe');
      gFrame.setAttribute('title', 'Knowledge graph');
      gFrame.setAttribute('scrolling', 'no');
      gFrame.setAttribute('referrerpolicy', 'same-origin');
      gBody.appendChild(gFrame);
    }
    if (src !== gSrc) { gFrame.src = src; gSrc = src; }
    gPanel.style.display = '';
    if (!gHead.classList.contains('open')) { gHead.classList.add('open'); gBody.style.display = ''; }
  }

  var inflight = null;
  form.addEventListener('submit', function (ev) {
    ev.preventDefault();
    var q = (input.value || '').trim();
    if (q.length < 2) { return; }
    if (inflight && inflight.abort) { inflight.abort(); }
    inflight = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    status('Searching...');
    gPanel.style.display = 'none';   // hide the previous query's graph while the new one loads
    var url = BASE + '/brain/embed/v1/search?key=' + encodeURIComponent(KEY) +
      '&q=' + encodeURIComponent(q);
    fetch(url, { signal: inflight && inflight.signal, credentials: 'omit', mode: 'cors' })
      .then(function (res) {
        if (res.status === 429) { throw new Error('busy'); }
        if (!res.ok) { throw new Error('bad'); }
        return res.json();
      })
      .then(function (data) {
        render(data);
        var ids = ((data && data.results) || []).map(function (r) { return r && r.id; }).filter(Boolean);
        showGraph(q, ids);   // graph = exactly this query's result nodes
      })
      .catch(function (err) {
        if (err && err.name === 'AbortError') { return; }
        status(err && err.message === 'busy'
          ? 'A lot of searches right now - try again in a moment.'
          : 'Search is unavailable right now.');
      });
  });
})();
"""


# Demo page shell (GAP-7 tie-in). The key is validated against KEY_RE before substitution — the
# only dynamic value on the page — so nothing user-controlled is ever interpolated raw.
DEMO_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Search-bar embed demo</title>
<style>
  body{margin:0;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
       background:#f4f6f8;color:#1a1d21}
  .page{max-width:760px;margin:0 auto;padding:48px 20px}
  h1{font-size:26px;margin:0 0 6px}
  p.sub{color:#667085;margin:0 0 28px}
  .site{background:#fff;border:1px solid #e6e9ef;border-radius:16px;padding:32px}
  .site h2{font-size:19px;margin:0 0 14px}
  code{background:#eef1f5;border-radius:6px;padding:2px 6px;font-size:13px}
  @media (prefers-color-scheme: dark){
    body{background:#0f1216;color:#e6e8ec}
    .site{background:#15181d;border-color:#2c313a}
    p.sub{color:#8a93a1}
    code{background:#1c2027}
  }
</style>
</head>
<body>
<div class="page">
  <h1>Your site, answering for itself</h1>
  <p class="sub">This page stands in for a company website. The search bar below is the one-line
  embed — it serves only what the workspace explicitly published.</p>
  <div class="site">
    <h2>Help center</h2>
    <div id="search-here"></div>
  </div>
</div>
<script src="/brain/embed/v1/widget.js" data-key="__EMBED_KEY__" data-target="#search-here" async></script>
</body>
</html>
"""


# Hosted interactive knowledge-graph page (the "same graph as our search graph"). Rendered with
# Cytoscape + fcose — the SAME engine the main viewer uses — but scoped to the tenant's published
# set (data comes from /brain/embed/v1/graph, which is embed-viewer-filtered). Shown inside the
# widget through an isolated iframe on our origin, so the customer's page never loads a graph lib.
# Plain string (NOT an f-string): the JS carries a key regex + braces. Labels are rendered by
# Cytoscape onto a canvas (not innerHTML), so node text cannot inject markup. The `key` is read
# client-side from the page's own URL and only used to call the (key-enforced) data endpoint.
GRAPH_VIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knowledge graph</title>
<style>
  html,body{margin:0;height:100%;overflow:hidden;background:#f7f9fb;
    font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
  #cy{position:absolute;inset:0}
  #hint{position:absolute;left:12px;bottom:9px;font-size:11px;color:#98a2b3;pointer-events:none;user-select:none}
  #empty{position:absolute;inset:0;display:none;align-items:center;justify-content:center;color:#98a2b3}
  #empty.show{display:flex}
  @media (prefers-color-scheme:dark){html,body{background:#0f1216} #hint{color:#5b6472}}
</style></head>
<body>
<div id="cy"></div>
<div id="empty">No published knowledge to graph yet.</div>
<div id="hint">Drag to explore · scroll to zoom · click a topic to open it</div>
<script src="https://unpkg.com/cytoscape@3.30.2/dist/cytoscape.min.js"></script>
<script src="https://unpkg.com/layout-base@2.0.1/layout-base.js"></script>
<script src="https://unpkg.com/cose-base@2.2.0/cose-base.js"></script>
<script src="https://unpkg.com/cytoscape-fcose@2.2.0/cytoscape-fcose.js"></script>
<script>
(function(){
  var P = new URLSearchParams(location.search);
  var KEY = P.get('key') || '', Q = P.get('q') || '', IDS = P.get('ids') || '';
  var empty = document.getElementById('empty');
  if(!/^nbe_[A-Za-z0-9_-]{16,64}$/.test(KEY)){ empty.classList.add('show'); return; }
  var BASE = location.origin;
  var dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  var col = dark
    ? {node:'#6b8afd', page:'#a78bfa', edge:'#39415a', label:'#c7d0dc', outline:'#0f1216'}
    : {node:'#4f6ef2', page:'#8b5cf6', edge:'#cad2df', label:'#3a4356', outline:'#f7f9fb'};
  function answerUrl(id){ return BASE+'/brain/embed/v1/answer?key='+encodeURIComponent(KEY)+'&id='+encodeURIComponent(id); }
  var url = BASE+'/brain/embed/v1/graph?key='+encodeURIComponent(KEY)+
    (Q?'&q='+encodeURIComponent(Q):'')+(IDS?'&ids='+encodeURIComponent(IDS):'')+'&limit=60';
  fetch(url,{credentials:'omit'}).then(function(r){ return r.ok ? r.json() : null; }).then(function(d){
    if(!d || !d.nodes || !d.nodes.length){ empty.classList.add('show'); return; }
    var els=[];
    // `score` is the node's CONTRIBUTION (query relevance blended with graph centrality) — nodes are
    // sized by it, mirroring the main search graph.
    d.nodes.forEach(function(n){ els.push({data:{id:n.id, label:(n.label||''), kind:(n.kind||'node'),
      score:(typeof n.score==='number'?n.score:0.4)}}); });
    (d.edges||[]).forEach(function(e,i){ if(e.source && e.target){
      els.push({data:{id:'e'+i, source:e.source, target:e.target, w:(typeof e.score==='number'?e.score:0.5)}}); } });
    var cy = cytoscape({
      container: document.getElementById('cy'),
      elements: els,
      minZoom:0.3, maxZoom:2.6, wheelSensitivity:0.25,
      style:[
        {selector:'node', style:{
          'background-color':col.node,
          'width':'mapData(score,0,1,20,60)','height':'mapData(score,0,1,20,60)',
          'label':'data(label)','font-size':10,'color':col.label,
          'text-valign':'bottom','text-halign':'center','text-margin-y':5,
          'text-wrap':'ellipsis','text-max-width':'96px',
          'text-outline-color':col.outline,'text-outline-width':2,
          'border-width':0,'transition-property':'opacity','transition-duration':'150ms'
        }},
        {selector:'node[kind = "page"]', style:{'background-color':col.page}},
        {selector:'edge', style:{'width':'mapData(w,0,1,1,4)','line-color':col.edge,'curve-style':'bezier','opacity':0.75}},
        {selector:'.dim', style:{'opacity':0.12}},
        {selector:'node:selected', style:{'border-width':3,'border-color':col.page}}
      ],
      layout:{ name:'fcose', quality:'proof', animate:true, animationDuration:600,
               nodeRepulsion:6500, idealEdgeLength:95, padding:34, randomize:true }
    });
    cy.ready(function(){ cy.fit(undefined, 42); });
    cy.on('tap','node',function(ev){ var id=ev.target.id(); if(id){ window.open(answerUrl(id),'_blank','noopener'); } });
    cy.on('mouseover','node',function(ev){ cy.elements().addClass('dim'); ev.target.closedNeighborhood().removeClass('dim'); });
    cy.on('mouseout','node',function(){ cy.elements().removeClass('dim'); });
  }).catch(function(){ empty.classList.add('show'); });
})();
</script>
</body></html>"""
