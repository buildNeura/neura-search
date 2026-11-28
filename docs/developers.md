# Developer guide

This guide is for people who connect to a Neura Search install: wiring an AI agent to it over
MCP, calling the REST API from their own code, putting the search box on a website, adding
knowledge from a script, or scripting the operator's controls.

To see what people and agents work with first, there is [a tour in screenshots](screenshots.md).

Every example uses `https://your.domain`. Replace it with your install's address, the value of
`PUBLIC_URL` in `.env`.

Contents:

1. [What you can connect to](#1-what-you-can-connect-to)
2. [Authentication](#2-authentication)
3. [MCP](#3-mcp)
4. [REST API](#4-rest-api)
5. [Limits and errors](#5-limits-and-errors)
6. [Website search box](#6-website-search-box)
7. [Adding knowledge](#7-adding-knowledge)
8. [Operator API and command line](#8-operator-api-and-command-line)
9. [Other documents](#9-other-documents)

---

## 1. What you can connect to

| Surface | Address | How the caller signs in | Use it for |
|---|---|---|---|
| MCP research server | `POST /brain/mcp` | A member approves the client through OAuth (or a script sends an API key's token) | AI agents: 26 tools for search, lookup, matching, graph context, sources, analysis, forum, feed, skills and contributions |
| MCP lookup server | `POST /brain/spy/mcp` | Same as above; one approval covers both servers | Agents that only look up named things: one tool, `spy` |
| REST API | `/brain/v1/*` | `Authorization: Bearer` token from an API key (or from an approved app) | Your own code. Every MCP tool has a REST twin |
| Website search box | `/brain/embed/*` | A publishable embed key, pinned to your website's origins | A search box on a public website, over knowledge you chose to publish |
| Adding knowledge | `/brain/ingest`, `/brain/ingest/file`, `/brain/ingest/tickets` | A member's signed-in session | Text, documents, media files and helpdesk exports |
| Operator API | `/brain/crawl/*`, `/brain/admin/*` | The operator's signed-in session | The crawler and the install's settings |
| Command line | `python -m crawl_cli`, `python -m accounts_cli` | Shell access to the search container | The same crawler controls; accounts |

In production the service sends no CORS headers on `/brain/v1/*` or `/brain/mcp`, so a web page
on another site cannot call them from the browser. Call them from a server. The website search
box sets its own CORS headers per key (section 6).

---

## 2. Authentication

### 2.1 Scopes

| Scope | Allows |
|---|---|
| `brain:read` | Every read: search, lookup, match, nodes, sources, analysis, forum, feed, skills, usage |
| `brain:write` | The four writes: `upload_media`, `contribute_node`, `link_nodes`, `compile_skill` (and their REST twins) |

`brain:admin` appears in the metadata documents but is never issued to an app or an API key.
Operator actions need the operator's signed-in session (section 8).

A token acts for one member, in that member's company. It sees only what that member can see.
A view-only member can only ever hold `brain:read`, whatever the app or key asked for.

### 2.2 MCP clients: OAuth 2.1

Give your MCP client the URL `https://your.domain/brain/mcp`. Do not give it a key. The client
finds out how to sign in by itself:

1. Its first call has no token. The server answers `401` with
   `WWW-Authenticate: Bearer resource_metadata="https://your.domain/.well-known/oauth-protected-resource/brain/mcp"`.
2. The client reads that document (RFC 9728). It names the authorization server,
   `https://your.domain/brain`.
3. The client reads `https://your.domain/.well-known/oauth-authorization-server/brain`
   (RFC 8414) for the endpoints below.
4. It registers itself (RFC 7591), then opens the consent page in a browser.
5. The member signs in on that page if needed, sees which app is asking, what it may do and
   which address the approval will be sent back to, and chooses Allow or Deny.
6. The client exchanges the code (with PKCE) for an access token and a refresh token.

The lookup server works the same way, with its own metadata document at
`/.well-known/oauth-protected-resource/brain/spy/mcp`. A token for either server is accepted by
both.

| Endpoint | Path | Notes |
|---|---|---|
| Authorization server metadata | `GET /.well-known/oauth-authorization-server/brain` | RFC 8414 |
| Protected resource metadata | `GET /.well-known/oauth-protected-resource/brain/mcp` and `.../brain/spy/mcp` | RFC 9728 |
| Registration | `POST /brain/oauth/register` | RFC 7591, open, JSON body |
| Authorization (consent page) | `GET /brain/oauth/authorize` | Authorization code flow only, PKCE `S256` required |
| Token | `POST /brain/oauth/token` | Form-encoded or JSON body; client auth by HTTP Basic or in the body |
| Revocation | `POST /brain/oauth/revoke` | RFC 7009, for registered clients; always answers `200` |

**Registration.** Send `redirect_uris` (1 to 10; each `https`, or `http` only to `localhost`,
`127.0.0.1` or `::1`; no fragment), and optionally `client_name`, `scope` (default
`brain:read brain:write`) and `token_endpoint_auth_method` (`none`, the default, for a public
client that proves itself with PKCE; or `client_secret_basic` / `client_secret_post`). The
answer is `201` with a `client_id` starting `sbo_`, and a `client_secret` starting `sbs_` for a
confidential client. Registration is limited to 10 per client address per hour and 1,000 per
hour in total (`429` with `Retry-After`). A registration nobody approves within a day is deleted.

**Authorization request.** Query parameters: `client_id`, `redirect_uri` (one the client
registered), `response_type=code`, `code_challenge`, `code_challenge_method=S256`, and optionally
`scope` and `state`. The redirect back carries `code`, `iss` and `state`, or `error=access_denied`.
A code lives 120 seconds and works once.

**Tokens.** The granted scope is what the client asked for, what it registered, and what the
member may hold, all three. Access tokens last `API_TOKEN_TTL` seconds (default 3600). Refresh
tokens last 30 days and rotate: each refresh returns a new one and the old one stops working. A
refresh may narrow the scope, never widen it. A used code presented again by its client, or a
rotated-out refresh token presented again, revokes the whole connection.

### 2.3 Scripts: API keys

An API key is a credential pair for code you run yourself. It acts for the member who created it.

**Create one.** Sign in and open the account page, `https://your.domain/brain/people/manage`.
Under "Create an API key", give it a name, choose Read or Read and add knowledge, and confirm
with your password. You get a `client_id` (starts `sbk_`) and a `client_secret` (starts `sbs_`).
The secret is shown once; store it then.

The same from a script with a signed-in session (section 2.5):

```bash
# newkey.json: {"name": "reporting script", "scopes": ["brain:read"], "password": "your password"}
curl -sS -b cookies.txt https://your.domain/brain/api/keys \
  -H 'Content-Type: application/json' -d @newkey.json
```

The answer holds `client_id`, `client_secret`, `name`, `scopes`, `status`, `token_endpoint`
(`/brain/oauth/token`) and `mcp_endpoint` (`/brain/mcp`). Without `scopes`, a key gets both
scopes the member may hold. Too many attempts answer `429`.

**Get a token.** Exchange the pair with the `client_credentials` grant:

```bash
curl -sS https://your.domain/brain/oauth/token \
  -u "$CLIENT_ID:$CLIENT_SECRET" \
  -d grant_type=client_credentials
```

```json
{"access_token": "eyJ...", "token_type": "Bearer", "expires_in": 3600, "scope": "brain:read brain:write"}
```

You can also send `client_id` and `client_secret` in the form body instead of `-u`. There is no
refresh token for this grant: when the token expires, ask for a new one.

**Use it.** Send `Authorization: Bearer <access_token>` on every `/brain/v1/*` call. The same
token also works on `/brain/mcp` and `/brain/spy/mcp`, which helps when you test MCP with curl.

**List and revoke keys.**

| Method and path | Does |
|---|---|
| `GET /brain/api/keys` | Your own keys (session) |
| `DELETE /brain/api/keys/{client_id}` | Revoke one of your keys (session) |
| `GET /brain/auth/connections` | The apps you approved and the keys you created (session) |
| `POST /brain/auth/connections/revoke` | `{"grant_id": "..."}` ends an app connection; `{"key_id": "..."}` revokes a key (session, JSON) |
| `GET /brain/api/usage` | This month's API usage for your company (session) |

The account page does all of this too.

### 2.4 When a token stops working

Every MCP and REST call re-checks the credential, not only when the token expires:

- The key is still active, or the app's connection is still live.
- The member is still an active member of the same company.
- The scopes are cut down to what the member may hold now (view-only means read only).

If any check cannot be made, the call is refused (`401`).

| Event | Approved apps | API keys |
|---|---|---|
| The member changes their password, or uses a set-password link | End | Keep working (by design; they are listed and revocable on the account page) |
| "Sign out on every device" (`POST /brain/auth/logout-all`) | End | Revoked |
| The member's role or status changes | End | Keep working while the member stays active in the company |
| The member is disabled, removed, or moved to another company | Stop | Stop |
| The key or the connection is revoked | Stops | Stops |

Tokens name this install's address as issuer and audience. A token minted for any other address
is refused.

### 2.5 Signed-in sessions, for scripts

Adding knowledge (section 7), embed key management (section 6) and the operator API (section 8)
use a member's session, the same one the browser uses. A script signs in once and keeps the
cookie:

```bash
# login.json: {"email": "you@company.com", "password": "your password"}
curl -sS -c cookies.txt https://your.domain/brain/auth/login \
  -H 'Content-Type: application/json' -d @login.json

curl -sS -b cookies.txt https://your.domain/brain/me
```

Login accepts JSON only, and refuses a browser `Origin` other than the install's own address
(curl sends none). The session token is only ever set as an HttpOnly cookie on `/brain`; it is
never in a response body. A session lasts `SESSION_TTL_HOURS` (default 168).
`POST /brain/auth/logout` ends it. `GET /brain/me` shows who you are, and `is_admin` is true for
the operator of the install. Keep the password in a file, as above, so it does not land in your
shell history.

---

## 3. MCP

### 3.1 Endpoints and protocol

| Server | Endpoint | Server name | Tools |
|---|---|---|---|
| Research | `POST https://your.domain/brain/mcp` | `neura-search-brain` | 26 |
| Lookup | `POST https://your.domain/brain/spy/mcp` | `neura-spy` | 1 (`spy`) |

The lookup server exists so an agent that only looks things up does not carry 26 tool
definitions in every conversation, and cannot call a slower research tool by mistake. Its `spy`
tool is the same as the research server's.

Both servers speak JSON-RPC 2.0 over the MCP Streamable HTTP transport:

- One JSON-RPC message per `POST`. Answers are `application/json`. Batches (JSON arrays) are
  refused with `-32600`.
- Methods: `initialize`, `ping`, `tools/list`, `tools/call`. `initialize` returns the server's
  instructions for the model.
- Notifications and responses from the client get `202` with no body.
- There is no server-to-client event stream: `GET` answers `405`.
- An `MCP-Protocol-Version` header, if sent, must look like `YYYY-MM-DD` (else `400`). Any such
  revision is served. `initialize` agrees to the revision the client asks for; the newest one
  the code knows is `2025-06-18`.
- A message may be up to 16 MB (else `413`). This leaves room for base64 media in
  `upload_media` and `match`.
- The bearer token is checked before the body is read.

### 3.2 Adding it to a client

Most clients take a URL and do the OAuth steps in section 2.2 themselves. The file name and key
names differ between clients; the shape is usually like this:

```json
{
  "mcpServers": {
    "neura-search": { "type": "http", "url": "https://your.domain/brain/mcp" },
    "neura-spy":    { "type": "http", "url": "https://your.domain/brain/spy/mcp" }
  }
}
```

Add only `neura-spy` if the agent only needs lookups. After the member approves, the app is
listed on their account page, where they can revoke it.

A client that cannot do OAuth can send an API key's access token as an
`Authorization: Bearer` header instead. That token expires after `API_TOKEN_TTL` seconds, so
something has to renew it.

### 3.3 Calling it by hand

The servers keep no session, so any method can be the first call:

```bash
curl -sS https://your.domain/brain/mcp \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'

curl -sS https://your.domain/brain/mcp \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call",
       "params":{"name":"search","arguments":{"query":"how are customer refunds handled","scope":"internal","top_k":10}}}'
```

### 3.4 Results and refusals

A `tools/call` result has:

- `content`: one text item holding the payload as JSON (for the model),
- `structuredContent`: the same payload as an object (a non-object payload is wrapped as
  `{"result": ...}`),
- `isError`: true when the call was refused or failed.

**Refusals come back in band.** A refused call is a normal tool result with `isError: true`,
not a JSON-RPC or HTTP error, because MCP clients swallow those and the model would see nothing.
The text says what was refused and whether a retry helps. `structuredContent` holds the same in
machine-readable form, with `refused: true` and the HTTP-style `status`. This covers:

- missing scope (for example a write on a read-only connection): the text tells the user to
  reconnect and approve write access;
- the per-second rate limit: wait about a second and retry;
- the monthly quota: retrying will not help before the stated reset; an admin of the install
  can raise the limit;
- a tool-level failure whose payload is only `{"error": "..."}`, such as a node that does not
  exist or is not visible.

Other failures are JSON-RPC errors: `-32700` (body is not JSON), `-32600` (invalid message),
`-32601` (unknown method), `-32602` (unknown tool or invalid arguments), `-32603` (the tool
failed unexpectedly; the detail is logged on the server, not sent). A missing, expired or
revoked token is an HTTP `401` with a `WWW-Authenticate` header, before any JSON-RPC.

**MCP results leave out engine fields.** Before a payload reaches the model, the server removes
fields that describe how the engine worked rather than what it found: the per-result `score`,
`matched`, `coverage`, `fresh`, growth flags such as `grew`, `growing` and `fresh_node_ids`,
`ordering`, `indexing`, the term-gating fields of `spy`, and "more is on the way" notes. What a
model needs to trust a result stays: ids, sources, `confidence`, `evidence_recency`, and
`indexed: false` on unverified web previews. The REST API returns the full payload. Use it when
your code needs those fields.

### 3.5 Tools

The research server lists **26 tools**: 22 reads and 4 writes. Reads need `brain:read`; writes
need `brain:write`. `spy`, `search` and `match` count as reads, but they may fetch pages from the
live web and add them to the index while they work; set `grow: false` to stay with what is
already stored.

Node ids are the `node_id` values in results (the same id is called `qa_id` in some payloads).

#### `spy` (read)

Look up records that contain the distinctive words of the query: a product, company, place,
person, error message, standard. It returns records and writes no answer. When nothing stored
covers the query, it returns live web previews instead, marked `indexed: false` with no
`node_id`: leads, not stored facts. They are stored as you read them, so the same lookup shortly
afterwards comes back stored and citable.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `query` | string | yes | What to look up. Include the distinctive name. |
| `limit` | integer, 1 to 50 | no | How many records. Default 10. |
| `grow` | boolean | no | Default true. False searches only stored material and may return nothing. |

No other parameters are accepted.

#### `search` (read)

Research a question across the company's own knowledge and public knowledge, ranked together.
Each result carries a snippet, a highlight, the answer text, the source link, a paragraph
citation tag and a relevance score; the payload also has a composed `answer`, `confidence` and
`evidence_recency` (dates of the sources behind the results). A topic the index has not covered
is filled from the live web during the call, which is slower.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `query` | string | yes | The question. |
| `top_k` | integer, 1 to 100 | no | Result cap. Omit to get every result above the relevance threshold. On a self-hosted install a call returns at most 50 results. |
| `min_results` | integer, 1 to 100 | no | Result floor, default 10: keep working until this many results exist. Never above `top_k`. |
| `grow` | boolean | no | Default true. False answers only from what is stored, at once. |
| `mode` | `replay` or `live` | no | `replay` (default): the same query returns the same answer. `live`: never blocks, serves the best available now and keeps improving between calls. |
| `min_score` | number, 0 to 1 | no | Relevance bar: only results at or above it. |
| `max_evidence_age_days` | integer, 0 to 3650 | no | Refetch when the newest supporting source is older than this. |
| `grow_timeout_seconds` | number, 5 to 90 | no | How long a web fill may take. Default 45. |
| `location` | string | no | The end user's place as free text, for location-shaped queries. Without it, the key owner's saved location, then the caller's IP, decide the region. |
| `max_context_tokens` | integer, 100 to 24000 | no | Cap the response at about this many tokens. |
| `as_of` | string | no | ISO date: only knowledge that existed by then. |
| `scope` | `all`, `internal` or `web` | no | `all` (default): company and public knowledge together. `internal`: only the company's own knowledge (uploads, tickets, forum, contributions); never grows from the web. `web`: public knowledge only. |

#### `match` (read)

Identify what something is from facets: visual attributes, symptoms, specs, quotes, error
messages, whatever fits the case. Retrieval runs once per facet and once over all facets;
candidates are ranked by how many facets they evidence. A facet nothing supports is returned in
`unmatched_clues`. You can instead pass images or videos in `media`; then your own model, called
with your own key, turns them into facets on the server (videos are cut into still frames first,
without a model). The server never uses its own model for this: without `caller_model` (or a
model key stored on the member's account plus `model`), a media call fails. The facets your model
produced come back in `derived_clues`.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `attributes` | array, 1 to 16 items | one of `attributes` / `media` | Facets. Each is a string or `{"text": "...", "weight": 0.1 to 5}`. |
| `media` | array, 1 to 4 items | one of `attributes` / `media` | Each `{"content_base64" or "url", "filename", "mime"}`. `content_base64` may be raw base64 or a `data:` URL; `url` must be public http(s), redirects are not followed. |
| `caller_model` | object | with `media` | `{"provider", "base_url", "model", "api_key"}`; `model` and `api_key` are required. `provider` is one of `openai`, `anthropic`, `google`, `deepseek`, `mistral`, `xai`, `qwen`, `glm`; `base_url` (an OpenAI-compatible endpoint) overrides it. The model must read images. |
| `model` | string | no | Vision model name, used with a stored key. |
| `text` | string, up to 400 | no | The user's request, so perception favours attributes that tell this apart from similar things. |
| `top_k` | integer, 1 to 100 | no | Candidates returned. The server uses 25 when it is left out. |
| `per_attribute_k` | integer, 5 to 100 | no | Hits per facet. Default 25. |
| `grow` | boolean | no | Default true: one bounded web round for the facets the top candidate is missing. False is deterministic over stored material. |
| `min_pool` | integer, 0 to 100 | no | Fewer distinct candidates than this also triggers the web round. Default 25. |
| `grow_timeout_seconds` | number, 5 to 60 | no | Default 30. |
| `max_grow_queries` | integer, 1 to 5 | no | Most missing facets searched on the web per call. Default 5. |
| `min_coverage` | number, 0 to 1 | no | Only candidates matching at least this fraction of facets. 0 (default) is the best partial match; 1.0 means all facets or no answer. |
| `max_context_tokens` | integer, 100 to 24000 | no | Cap the response size. |

#### `get_node` (read)

The full body of one node: answer, label, entities, source link, evidence, images, metadata,
public author block.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_id` | string | yes | The node id. |

#### `node_context` (read)

A node, its directly connected nodes, the edges between them (type and score), and its cluster
(label and summary).

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_id` | string | yes | The node id. |

#### `conflicts` (read)

Nodes that contradict the given node. Check before trusting a claim.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_id` | string | yes | The node id. |

#### `clusters` (read)

The graph's topic clusters: label, summary, hierarchy, member counts.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `cluster_id` | string | no | One cluster and its children. |
| `limit` | integer, 1 to 500 | no | Default 100. |

#### `get_source_raw` (read)

The raw text of a source page or document as it was captured, even if the live page is gone.
Page through long sources with `offset`. The answer has `text`, `total_chars`, `offset` and
`truncated`. Source ids come back from `match` candidates, `upload_media` and file uploads.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `source_id` | string | yes | The source id. |
| `offset` | integer, 0 or more | no | Character offset. Default 0. |
| `max_chars` | integer, 200 to 20000 | no | Default 20000. |

#### `search_graph` (read)

The graph for a query, from stored knowledge only: the result nodes, related nearby nodes
(each with a `role` of `result` or `related`) and the edges among them. Run `search` first if
the topic may be new.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `query` | string | yes | The query. |
| `related` | integer, 0 to 30 | no | How many related nodes to add. Default 8. |
| `location` | string | no | The end user's place, as in `search`. |

#### `site` (read)

What a website is, read from the site itself: title, description, lead image, its own pages and
the social profiles it links to. A domain with no address record comes back `reachable: false`
with the reason. Public http(s) hosts only; at most 120 lookups per company per hour.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `url` | string | yes | A link or a bare domain, such as `example.com`. |

#### `suggest` (read)

Autocomplete over known node labels and topics.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `q` | string | yes | The prefix or words. |
| `limit` | integer, 1 to 20 | no | Default 8. |

#### `dataset_rows` (read)

Per-node feature rows for a set of nodes (authority, centrality, recency, text length, degree,
entities, text and more; `columns_available` lists them). Derive your own columns from these and
pass them back to `analyze_dataset` or `analyze_widget` as `derived`.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_ids` | array of strings | yes | The node set (the first 300 are used). |
| `columns` | array of strings | no | Keep only these columns (plus `id`). |
| `limit` | integer, 1 to 500 | no | Default 500. |

#### `analyze_dataset` (read)

Run several statistical widgets over a node set and get every payload at once. The answer lists
all widget keys in `widgets_available`. The keys in the code are: `overview`, `table`,
`distributions`, `embedding`, `clusters`, `keywords`, `relationships`, `correlations`, `topics`,
`communities`, `distances`, `hierarchical`, `proj_mds`, `proj_tsne`, `dbscan`, `box`,
`outliers`, `neighbors`, `sentiment`, `radviz`, `proj_isomap`, `proj_lle`, `proj_spectral`,
`gmm`, `som`, `feature_rank`, `correspondence`, `violin`, `forecast`, `regression`, `signif`,
`causal`, `abtest`. One call runs at most 28.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_ids` | array of strings | yes | The node set. |
| `widgets` | array of strings | no | Widget keys. Default: the first eight above. |
| `filter` | object | no | A subset filter. |
| `derived` | object | no | Your own columns: `{column: {node_id: value}}`. |
| `derived_meta` | object | no | Notes about your derived columns. |

#### `analyze_widget` (read)

Recompute one widget with your own parameters (for example `k`, `top`, `eps`, `group_by`), then
adjust and run again.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_ids` | array of strings | yes | The node set. |
| `widget` | string | yes | One widget key. |
| `params` | object | no | The widget's parameters. |
| `derived`, `derived_meta`, `filter` | object | no | As in `analyze_dataset`. |

#### `analyze_expand` (read)

Find existing nodes most like a set, to widen an analysis.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_ids` | array of strings | yes | The node set. |
| `count` | integer, 0 to 100 | no | How many to find. 0 (default) lets the server choose. |

#### `analyze_predict` (read)

Label a few nodes yourself; nearest-neighbour voting spreads your labels across the rest. No
model is involved.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `node_ids` | array of strings | yes | The node set. |
| `labeled` | object | yes | Seed labels: `{node_id: label}`. |

#### `forum_threads` (read)

Forum threads the member can see: public sections plus the company's own, ranked, with vote
scores, answer counts and the visible sections (`categories`).

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `category` | string | no | A section slug, from `categories`. |
| `scope` | `public` or `company` | no | Omit for both. |
| `sort` | `hot`, `top` or `new` | no | Default `hot`. |
| `limit` | integer, 1 to 100 | no | Default 30. |

#### `forum_thread` (read)

One thread with its answers ranked by votes, the accepted answer first.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `thread_id` | string | yes | The thread's node id. |

#### `feed` (read)

The company's posts, newest first, with comment and reaction counts. Bodies are cut to 2,000
characters; `get_node` returns a full one.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `kind` | string | no | A post kind, such as `update`, `question`, `insight`. |
| `limit` | integer, 1 to 100 | no | Default 30. |
| `before` | string | no | ISO timestamp: posts older than this. Pass the last post's `created_at` to page. |

#### `usage` (read)

This month's API usage for the company, the limits in force and when they reset. No parameters.
Over MCP this call counts as a request; the REST twin does not (section 5).

#### `list_skills` (read)

The company's compiled skills (written step-by-step procedures): name, version, status
(`active`, `compiling`, `failed`), summary, compile time. No parameters.

#### `get_skill` (read)

One compiled skill: a `SKILL.md` body, structured steps with decision rules, exceptions,
approvers, guardrails and per-step node citations. The read re-checks the cited nodes; `stale:
true` means the underlying knowledge changed since it was compiled.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | The skill's name, from `list_skills`. |
| `version` | integer | no | A specific version. Default: the latest. |

#### `compile_skill` (write)

Compile the knowledge around a process into a named skill. It runs in the background on the
install's chat model (the only tool that uses it) and returns `{skill_id, status: "compiling"}`
at once; poll `get_skill`. It uses only knowledge already in the index, and fails if there is too
little. It needs a chat model connected to the install ([models.md](models.md)).

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | Kebab-case id, such as `handle-refund`. |
| `process_query` | string, up to 500 | yes | What to mine, such as "how do customer refunds get handled?". |
| `visibility` | `company`, `role` or `account` | no | Default `company`. |
| `allowed_roles` | array of strings | no | For `role`. |
| `allowed_users` | array of strings | no | For `account`. |

#### `upload_media` (write)

Store an image, audio, video or other file as an original, and get a `media_id` to reference
from `match` or `contribute_node`. Nothing on the server reads the file; extract its attributes
with your own model. Files are limited to 8 MB.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `filename` | string | yes | The file name. |
| `content_base64` | string | yes | The file, base64. |
| `mime` | string | no | Its media type. |
| `visibility` | `private` or `public` | no | `private` (default): the company. The code also accepts `personal` (only the key's owner). |

#### `contribute_node` (write)

Store a confirmed conclusion as a node. Free-form `attributes` are kept as given and also made
searchable. `media_ids` link the evidence you uploaded; `matched_node_ids` link the nodes that
confirmed it. Limits: label 300 characters, body and attributes 64 KB each, 8 media ids, 12
matched node ids.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `label` | string | yes | The conclusion, one line. |
| `body` | string | yes | The full finding: what it is and how you identified it. |
| `attributes` | any JSON | no | Whatever structure your case produced. |
| `media_ids` | array of strings | no | From `upload_media`; must be your own uploads. |
| `matched_node_ids` | array of strings | no | Nodes that confirmed it. |
| `links` | array of `{to_node, edge_type, score}` | no | Extra edges; `edge_type` is `related`, `contradicts` or `same_source`. |
| `source_url` | string | no | Where it came from. |
| `visibility` | string | no | `private` or `company` (default `private`): the whole company. `personal`: only the key's owner. `role`: members holding any of `allowed_roles`. `account`: the people in `allowed_users` (the key's owner is always added). `public`: readable by anyone, attributed, and listed in the operator's review queue. |
| `allowed_roles` | array of strings | for `role` | The company's role tokens, such as `title:cto`, `dept:accounting`, `group:...`, `access:...`. |
| `allowed_users` | array of strings | for `account` | User ids. |

#### `link_nodes` (write)

Add an edge between two nodes you can see.

| Parameter | Type | Required | Meaning |
|---|---|---|---|
| `from_node` | string | yes | Node id. |
| `to_node` | string | yes | Node id. |
| `edge_type` | `related`, `contradicts` or `same_source` | no | Default `related`. |
| `score` | number, 0 to 1 | no | Default 0.9. |

---

## 4. REST API

### 4.1 Conventions

- Base: `https://your.domain/brain/v1`.
- Every call needs `Authorization: Bearer <token>` (section 2.3) and goes through the same
  checks as an MCP `tools/call`: token, scope, rate limit, monthly quota.
- `POST` bodies are JSON objects with the same field names as the MCP tool's parameters.
- A problem with the request itself (a missing `query`, a node that is not visible) comes back
  as `200` with `{"error": "..."}`. Refusals use HTTP status codes (section 5).
- REST returns the full payload, including the engine fields MCP leaves out (section 3.4).

### 4.2 Endpoints

| Group | Method and path | Parameters | Scope | MCP twin |
|---|---|---|---|---|
| Search | `POST /v1/search` | body as `search` | read | `search` |
| Search | `POST /v1/search/stream` | body as `search`; answers with Server-Sent Events | read | (none) |
| Answer | `GET /v1/answer` | query: `q`, `grow`, `grow_timeout_seconds`, `mode`, `max_context_tokens`, `scope` | read | (none) |
| Lookup | `POST /v1/spy` | body: `query`, `limit`, `grow` | read | `spy` |
| Match | `POST /v1/match` | body as `match` | read | `match` |
| Nodes and context | `GET /v1/nodes/{node_id}` | | read | `get_node` |
| Nodes and context | `GET /v1/nodes/{node_id}/context` | | read | `node_context` |
| Nodes and context | `GET /v1/nodes/{node_id}/conflicts` | | read | `conflicts` |
| Nodes and context | `GET /v1/clusters` | query: `cluster_id`, `limit` | read | `clusters` |
| Nodes and context | `GET /v1/graph` | query: `q`, `related` | read | `search_graph` |
| Nodes and context | `GET /v1/suggest` | query: `q`, `limit` | read | `suggest` |
| Sources | `GET /v1/sources/{source_id}/raw` | query: `offset`, `max_chars` | read | `get_source_raw` |
| Sources | `GET /v1/site` | query: `url` | read | `site` |
| Datasets and analysis | `POST /v1/dataset_rows` | body as `dataset_rows` | read | `dataset_rows` |
| Datasets and analysis | `POST /v1/analyze/dataset` | body as `analyze_dataset` | read | `analyze_dataset` |
| Datasets and analysis | `POST /v1/analyze/widget` | body as `analyze_widget` | read | `analyze_widget` |
| Datasets and analysis | `POST /v1/analyze/expand` | body as `analyze_expand` | read | `analyze_expand` |
| Datasets and analysis | `POST /v1/analyze/predict` | body as `analyze_predict` | read | `analyze_predict` |
| Forum | `GET /v1/forum/threads` | query: `category`, `scope`, `sort`, `limit` | read | `forum_threads` |
| Forum | `GET /v1/forum/threads/{thread_id}` | | read | `forum_thread` |
| Feed | `GET /v1/feed` | query: `kind`, `limit`, `before` | read | `feed` |
| Skills | `GET /v1/skills` | | read | `list_skills` |
| Skills | `GET /v1/skills/{name}` | query: `version` | read | `get_skill` |
| Skills | `POST /v1/skills/compile` | body as `compile_skill` | write | `compile_skill` |
| Media and contributions | `POST /v1/media` | body as `upload_media` | write | `upload_media` |
| Media and contributions | `POST /v1/nodes` | body as `contribute_node` | write | `contribute_node` |
| Media and contributions | `POST /v1/edges` | body as `link_nodes` | write | `link_nodes` |
| Usage | `GET /v1/usage` | | read | `usage` |

Differences from the MCP tools: `GET /v1/graph` takes `q` (not `query`) and no `location`;
`GET /v1/usage` does not count against the quota.

### 4.3 Search

```bash
curl -sS https://your.domain/brain/v1/search \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query": "how are customer refunds handled", "scope": "internal", "top_k": 10}'
```

The answer has:

- `results[]`, each with `node_id`, `label`, `score`, `snippet`, `highlight`, `answer`,
  `source_url`, `item_url`, `tag`, `content_date`, `match`, and where they apply `authority`,
  `quality`, `variants`, `superseded_by`, `fresh`, `rescued`, `canonical`, `endorsed`, `stale`;
- `matched`, `count`, `mode`, `confidence` (the best score in the set), `grew`, and while pages
  are still arriving `growing` and `fresh_node_ids`;
- `ordering`: results are ordered by how much of the query they cover, then quality and
  locality, so `score` does not decrease steadily down the list;
- `evidence_recency`: `newest_source`, `oldest_source`, `newest_age_days`, `dated_results`,
  `undated_results`;
- the composed answer: `answer`, `answer_citations`, and `snippet`, `source_link` and `label`
  of the result it leans on most;
- `note` or `message` when something limited the answer.

On a topic the index does not cover yet, the first call may return live web previews:
`node_id: null`, `indexed: false`, `confidence: null`, with a `message` saying they are not
stored or citable yet. Ask again shortly for the stored, ranked version.

**Streaming.** `POST /v1/search/stream` takes the same body and returns the same results as
Server-Sent Events, as they become known. It counts as one request.

```bash
curl -N -sS https://your.domain/brain/v1/search/stream \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query": "solid state battery recycling", "top_k": 20}'
```

| Event | Data |
|---|---|
| `meta` | The call is alive: `query`, `mode`, `scope`, `top_k`, `min_results` |
| `stage` | `stage`: `serving`, `growing` (with `target` and `have`) or `ranking` |
| `result` | One result card (same shape as in `/v1/search`) in `result`, with `seq`, its arrival number |
| `link` | A live web preview: `url`, `title`, `snippet`, `score`. Not stored or citable yet |
| `done` | `response`: the complete `/v1/search` payload |
| `error` | A failure after the stream began, reported in the stream |

A result that has been streamed is never taken back: it is also in `done.response.results`.
The stream is in arrival order; `done` is ranked and is the answer to rely on.

### 4.4 Answer

One cited, composed answer (no model writes it; sentences are picked from the sources), with
the full result set:

```bash
curl -sS -G https://your.domain/brain/v1/answer \
  -H "Authorization: Bearer $TOKEN" \
  --data-urlencode 'q=what is our parental leave policy' \
  --data-urlencode 'scope=internal'
```

The answer has `answer`, `citations`, `confidence`, `results`, `matched`, `count`, `grew`, and
`growing: true` with `refresh_after_seconds` when more pages are arriving. Only results that
cover the question are cited. When nothing citable is found, `answer` is `null` and `message`
says so; do not invent one. `q` must be at least three characters.

### 4.5 Lookup and match

```bash
curl -sS https://your.domain/brain/v1/spy \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query": "ERR_CERT_DATE_INVALID", "limit": 10, "grow": false}'
```

The answer has `mode`: `corpus` (stored, citable results) or `web` (live previews with
`node_id: null` and `indexed: false`, because nothing stored covered the query). It also has
`results`, `count`, `matched`, `took_ms`, `message`, and in `corpus` mode `terms_required`, the
terms every result had to contain. Use `/v1/search` when the answer needs reading across
sources, or when the words you have will not appear in it.

```bash
curl -sS https://your.domain/brain/v1/match \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"attributes": ["green skin with red blush", "fibreless flesh", "kidney shaped", "from Sri Lanka"],
       "min_coverage": 0.5, "grow": false}'
```

Each candidate has `node_id`, `label`, `snippet`, `final_score`, `semantic_score`, `coverage`,
`matched_attributes`, `per_attribute` evidence, `source_url` and `source_id`.

### 4.6 Nodes, sources and contributions

```bash
curl -sS https://your.domain/brain/v1/nodes/$NODE_ID -H "Authorization: Bearer $TOKEN"
curl -sS "https://your.domain/brain/v1/sources/$SOURCE_ID/raw?offset=0&max_chars=5000" \
  -H "Authorization: Bearer $TOKEN"
```

A script with `brain:write` can store a finding and link it:

```bash
curl -sS https://your.domain/brain/v1/nodes \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"label": "Refunds over 500 need a second approver",
       "body": "Confirmed from the finance handbook and two resolved tickets.",
       "attributes": {"threshold": 500, "approver": "finance lead"},
       "matched_node_ids": ["'"$NODE_ID"'"],
       "visibility": "company"}'
```

The answer has `node_id`, `label`, `visibility`, `source_id`, `media_ids`, `edges` and, for a
public contribution, a `moderation` note.

---

## 5. Limits and errors

### 5.1 The limits

An admin of the install sets the developer-API limits on the Developer API page
(`/brain/admin/devapi`) or with `POST /brain/admin/limits` (section 8). Changes apply within a
minute.

| Limit | Setting | Default | Counts |
|---|---|---|---|
| Requests per month | `api_requests_per_month` | 0 (no limit) | Every MCP `tools/call` and every `/v1` call, for the whole company: all its keys and apps together. The month is the calendar month in UTC. |
| Requests per second | `api_requests_per_second` | 10 | Per credential (`client_id`). Each 2-second window allows up to twice this, and at least 20. A value of 0 falls back to 10; it does not switch the limit off. |

Fixed in the code, not settings:

- A call returns at most 50 results (`search`, `spy`, `search_graph`); `match` may return up to
  100 candidates.
- Media in `upload_media` and `match` is limited to 8 MB per file.
- An MCP message is limited to 16 MB. The bundled front door (Caddy) refuses request bodies over
  20 MB.
- `site` lookups: 120 per company per hour.
- Growing from the web is capped per company per day by `SB_GROWTH_DAILY_CAP` in `.env`
  (default 2000). Past the cap, calls answer from stored material and say so.

A self-hosted install has no separate write cap and no separate cap for `scope: "internal"`
searches. Both count toward the one monthly request limit like any other call; writes are also
counted in `writes_used`. If the install cannot read its limit settings, it applies fallback
caps for the next minute: 1,000 requests, 50 writes and 5,000 internal searches a month, 5
requests a second with bursts of 10, 25 results per call, and `match` refused. If the rate
counter (Redis) is down, each worker process limits on its own instead of not limiting.

Check usage with `GET /v1/usage` (free) or the `usage` tool:

```json
{"tier": "self-hosted", "period": "2026-11", "requests_used": 1840, "requests_limit": 0,
 "internal_used": 0, "internal_limit": 0, "writes_used": 12, "writes_limit": 0,
 "rps": 10, "burst": 20, "max_results": 50, "resets_at": "2026-12-01T00:00:00+00:00",
 "per_key": [{"client_id": "sbk_...", "requests": 1840, "internal": 0, "writes": 12}]}
```

A limit of 0 means no limit.

### 5.2 REST status codes

| Status | When | Body |
|---|---|---|
| `200` with `{"error": "..."}` | The request was understood but cannot be answered: a required field is missing, a node is not found or not visible | `{"error": "..."}` |
| `401` | No token, or the token is expired, for another address, or revoked; or the member behind it no longer has access | `{"detail": "..."}`, plus `WWW-Authenticate: Bearer resource_metadata="...", error="invalid_token", error_description="..."` |
| `403` | The token lacks the scope | `{"detail": "insufficient_scope: this call needs brain:write"}`, plus `WWW-Authenticate: Bearer error="insufficient_scope", scope="brain:write"` |
| `403` | `match` under the fallback caps | `{"detail": {"error": "feature_not_in_plan", "feature": "api_match", "message": "..."}}` |
| `422` | A query parameter has the wrong type (for example `limit=abc`) | FastAPI's validation detail |
| `429` | Rate limit | `{"detail": {"error": "rate_limited", "limit_rps": 10, "burst": 20}}`, `Retry-After: 1` |
| `429` | Monthly quota | `{"detail": {"error": "quota_exhausted", "limit": ..., "used": ..., "resets_at": "...", "tier": "..."}}`, `Retry-After` set to the seconds until the month ends. Under the fallback caps the error may be `write_quota_exhausted` or `internal_quota_exhausted` |

The token endpoint answers in the OAuth format: `{"error": "invalid_client" | "invalid_grant" |
"unsupported_grant_type" | "invalid_scope", "error_description": "..."}`, with `401` for
`invalid_client` and `400` otherwise.

### 5.3 MCP

The same refusals reach an MCP client as tool results with `isError: true` and readable text
(section 3.4), so the model can tell the user what happened. Only a bad token is an HTTP error
(`401`).

---

## 6. Website search box

A company can put a search box on its own website. It searches only the knowledge the company
chose to publish, never anything else. It is read-only: it does not grow from the web and runs
no model.

### 6.1 Set it up

The steps need a signed-in session of a company owner or admin who is not view-only (section
2.5).

**1. Create an embed key** pinned to the origins of your website:

```bash
curl -sS -b cookies.txt https://your.domain/brain/embed/keys \
  -H 'Content-Type: application/json' \
  -d '{"name": "website", "allowed_origins": ["https://www.example.com"]}'
```

The answer holds `key_id`, the full `key` (starts `nbe_`, shown once), `key_prefix`, and a
ready-made snippet in `note`. A company can hold 10 active keys; a key can list 20 origins.
Write origins as `scheme://host[:port]`. The key is meant to be visible in your page's HTML: it
only works from the listed origins and only shows published knowledge.

**2. Publish what the box may show.** Only nodes of your company with company visibility and no
role or person restriction can be published:

```bash
curl -sS -b cookies.txt https://your.domain/brain/embed/publish \
  -H 'Content-Type: application/json' -d '{"qa_id": "'"$NODE_ID"'", "embeddable": true}'
```

Pass `source_id` instead of `qa_id` to publish every node of one source. `"embeddable": false`
unpublishes. `GET /brain/embed/published` lists what is published.

**3. Paste the snippet** on your site:

```html
<script src="https://your.domain/brain/embed/v1/widget.js" data-key="nbe_..." async></script>
```

Optional attributes: `data-target` (a CSS selector to place the box in; otherwise it goes where
the script tag is), `data-placeholder`, `data-empty-message`. The box draws itself in a Shadow
DOM and renders all text as text, never as HTML.

`GET /brain/embed/v1/demo?key=nbe_...` shows the box on a plain page served by the install.

### 6.2 Endpoints

| Method and path | Parameters | Gate | Returns |
|---|---|---|---|
| `GET /brain/embed/v1/widget.js` | | none | The script |
| `GET /brain/embed/v1/search` | `key`, `q` (1 to 300 characters), `limit` (1 to 10, default 5) | key and origin | `{query, answer, results, total}`; `answer` is `{text, citations: [{id, label, url}]}` or `null`; each result is `{id, title, snippet, url}` |
| `GET /brain/embed/v1/graph` | `key`, and `ids` (comma-separated node ids) or `q`; `limit` (4 to 60, default 40) | key and origin | `{nodes, edges}` for the results, or for the whole published set when neither is given |
| `GET /brain/embed/v1/graph-view` | `key` | key format | The graph page the box opens in a frame |
| `GET /brain/embed/v1/answer` | `key`, `id` | key | An HTML page for one published node, for results with no public web address |
| `GET /brain/embed/v1/demo` | `key` | key format | A demo page |
| `POST /brain/embed/keys` | `name`, `allowed_origins` | owner or admin session | A new key |
| `GET /brain/embed/keys` | | owner or admin session | Keys, by prefix only |
| `POST /brain/embed/keys/{key_id}/revoke` | | owner or admin session | `{revoked}` |
| `POST /brain/embed/publish` | `qa_id` or `source_id`, `embeddable` | owner or admin session | `{updated, count, embeddable}` |
| `GET /brain/embed/published` | | owner or admin session | What is published |

The search and graph endpoints read the browser's `Origin` header (or the `Referer`) and refuse
any origin the key does not list (`403 origin_not_allowed`), and a request with neither header.
To try one with curl, send the origin yourself:

```bash
curl -sS -G https://your.domain/brain/embed/v1/search \
  -H 'Origin: https://www.example.com' \
  --data-urlencode 'key=nbe_...' --data-urlencode 'q=opening hours'
```

An unknown or revoked key answers `401`. Rate limits are set in `.env`: `SB_EMBED_PER_MINUTE`
(default 30, per key and client address, and per address before the key is looked up),
`SB_EMBED_DAILY_CAP_PER_KEY` (default 20000) and `SB_EMBED_DAILY_CAP_PER_IP` (default 2000).
Over a limit the answer is `429`. Results below `SB_EMBED_RELEVANCE_FLOOR`
(default 0.30) are dropped unless they also match by keyword; an empty answer is returned rather
than a weak one.

---

## 7. Adding knowledge

### 7.1 From a script with an API key

A key with `brain:write` adds knowledge through `POST /v1/media`, `POST /v1/nodes` and
`POST /v1/edges` (or the matching MCP tools). Upload the evidence first, then contribute the
conclusion with the `media_id`:

```bash
curl -sS https://your.domain/brain/v1/media \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"filename": "label.jpg", "mime": "image/jpeg", "content_base64": "'"$(base64 < label.jpg | tr -d '\n')"'"}'
```

The answer holds `media_id` (also `source_id`), `modality`, `visibility` and `bytes`. Public
contributions are listed in the operator's review queue (section 8.3).

The ingest endpoints below do not accept API keys.

### 7.2 Documents, text and media (member session)

These need a signed-in member who is not view-only (section 2.5). The page
`https://your.domain/brain/ingest/view` does the same in a browser.

**Say who may see it.** Send `scope`. If you leave it out, the older `visibility` field
decides, and if that is left out too, the content is for your company only. Nothing becomes
public unless you send `public`.

| `scope` | Who sees it |
|---|---|
| `public` | Anyone |
| `personal` | Only you |
| `company` | Your company |
| `role` | Members holding any of `allowed_roles` (`title:...`, `dept:...`, `group:...`, `access:...`) |
| `account` | The user ids in `allowed_users` (you are always added) |

**Paste text.** `POST /brain/ingest`, JSON:

| Field | Meaning |
|---|---|
| `text` | Up to 2,000,000 characters. Required. |
| `title`, `source_url` | Optional. A `source_url` that is not a public http(s) address is dropped. |
| `scope`, `allowed_roles`, `allowed_users` | As above. |
| `deep` | Default false: the text is stored as is, with no model. True asks the chat model to extract question-and-answer nodes; it answers `402` if no chat model is connected. |

```bash
curl -sS -b cookies.txt https://your.domain/brain/ingest \
  -H 'Content-Type: application/json' \
  -d '{"title": "Refund policy", "text": "Refunds are issued within 14 days...", "scope": "company"}'
```

The answer is `{created, truncated, communities, nodes: [{qa_id, label, question}]}`.

**Upload a file.** `POST /brain/ingest/file`, multipart form: `file`, and optionally `title`,
`source_url`, `scope`, `allowed_roles` and `allowed_users` (comma-separated), `deep`.

```bash
curl -sS -b cookies.txt https://your.domain/brain/ingest/file \
  -F file=@handbook.pdf -F scope=company --form-string 'title=Staff handbook'
```

| Kind | Extensions |
|---|---|
| Documents | `.pdf`, `.docx`, `.md`, `.txt`, `.csv` |
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`, `.tiff` |
| Audio | `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.aac` |
| Video | `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v` |

Other types answer `415`. The size limit is `MAX_UPLOAD_MB` (default 32), and the bundled front
door refuses bodies over 20 MB. Documents are read without a model. Images, audio and video need
the chat model or the media service an admin sets up, else `402` (see [models.md](models.md) for
speech to text). The original file is kept. The answer is
`{source_id, status: "indexing", message}`: passages are extracted in the background and become
searchable shortly. With `deep=true` the nodes are extracted during the call instead.

Uploads and pastes count against the operator's per-member daily limit
(`uploads_per_user_per_day`, `429` when reached) and the company's media-minutes and storage
limits (an `error` in the answer when reached).

### 7.3 Helpdesk exports

`POST /brain/ingest/tickets`, multipart form, for a company owner or admin:

| Field | Meaning |
|---|---|
| `file` | A `.csv` or `.json` export, up to 10 MB. JSON is a list of ticket objects, or an object holding one under `tickets`, `results`, `data` or `conversations`. |
| `mapping` | Optional JSON object naming the column for a field, such as `{"subject": "Ticket title", "resolution": "Agent reply"}`. |

Fields: `external_id`, `subject`, `body`, `resolution`, `status`, `priority`, `requester`,
`created_at`. Common column names from helpdesk exports are recognised without a mapping; a CSV
needs at least a subject or a description column.

```bash
curl -sS -b cookies.txt https://your.domain/brain/ingest/tickets \
  -F file=@tickets.csv --form-string 'mapping={"resolution": "Last comment"}'
```

Each ticket becomes a page with Problem and Resolution sections. Tickets are always company-only;
they reach the website search box only if someone publishes a node. One import takes up to 150
tickets (the rest are counted in `dropped_over_cap`) and up to 64,000 characters per ticket.
Importing the same export again adds nothing new: tickets are matched by external id, or by
content when there is none. The answer is `{imported, duplicates, errors, dropped_over_cap,
scope, note}`.

### 7.4 From the web

The operator points the crawler at sites (section 8.2, [crawler.md](crawler.md)). Searches also
add pages from the live web as they go (section 3.5).

---

## 8. Operator API and command line

### 8.1 Who the operator is, and why only the operator

The operator is the person who runs the install. A person created with
`python -m accounts_cli create-admin` is an operator; only the command line makes one.
Company owners and admins manage their people, embed keys and ticket imports; they are not
operators unless the command line made them so.

The routes in this section work only with the operator's signed-in session (section 2.5). An
API key or an approved app never reaches them: those tokens are checked by a different path,
and `brain:admin` is never issued. The reason is what these routes control: where the bots go on
other people's sites, which models run and what they cost, the limits of every company, and
every company's keys and usage. Keys and app tokens get pasted into scripts and outside tools;
if one leaks, it must not carry that power. Anyone else gets `403 Admin only.`

### 8.2 Crawler

| Method and path | Does |
|---|---|
| `GET /brain/crawl` | The crawl at a glance: `settings`, `status`, the per-site `clock`, `pace_seconds`, `this_process` |
| `POST /brain/crawl/settings` | Change any of `enabled`, `service_bots` (0 to 256, default 4), `crawler_bots` (0 to 256, default 16), `max_pages_per_day` (0 for no limit, the default). Only the fields given change; bots pick it up within seconds |
| `GET /brain/crawl/seeds` | The seeds and how far each has got |
| `POST /brain/crawl/seeds` | Add a seed (below) |
| `POST /brain/crawl/seeds/{seed_id}/pause` | Hold its waiting pages |
| `POST /brain/crawl/seeds/{seed_id}/resume` | Release them |
| `DELETE /brain/crawl/seeds/{seed_id}` | Forget the seed and its to-do list; pages already kept stay |
| `GET /brain/crawl/pages` | The latest pages read and what happened to each: `seed_id`, `limit` (1 to 500, default 50) |
| `GET /brain/crawl/manage` | The Crawler page |

A seed (`POST /brain/crawl/seeds`, JSON):

| Field | Meaning |
|---|---|
| `links` | Page addresses. A sitemap or feed address is read as a list of pages. |
| `lists` | Sitemap or RSS/Atom feed addresses. |
| `text` | Any text up to 1,000,000 characters; every web address in it becomes a starting point. |
| `scope` | `page`, `section`, `site` (default) or `web`. |
| `max_depth` | Link hops from a starting page, 0 to 50. Default 10 for `section` and `site`, 3 for `web`; always 0 for `page`. |
| `max_pages` | The most pages this seed may put on its list, 1 to 100,000,000. Default 10,000. |
| `focus` | Up to 50 words or phrases; a page reached by following links is kept only if it mentions one. |
| `label` | A name, up to 200 characters. |

At most 10,000 starting addresses per seed. The answer has `seed_id`, `scope`, `max_depth`,
`max_pages`, `focus`, `reach`, `starting_addresses` and `on_the_list`.

```bash
curl -sS -b cookies.txt https://your.domain/brain/crawl/seeds \
  -H 'Content-Type: application/json' \
  -d '{"links": ["https://docs.example.com/guide/"], "scope": "section", "max_pages": 2000, "label": "Example docs"}'
```

The `POST` and `DELETE` crawler routes refuse a browser `Origin` other than the install's own
address; curl sends none.

The same controls from the command line, inside the search container:

```bash
docker compose exec search python -m crawl_cli add https://www.example.com/ --scope site --depth 10 --pages 10000 --focus "battery, charging" --label "Example"
docker compose exec search python -m crawl_cli add --file links.txt --scope page
docker compose exec search python -m crawl_cli seeds
docker compose exec search python -m crawl_cli pause 3     # also: resume 3, remove 3
docker compose exec search python -m crawl_cli status
docker compose exec search python -m crawl_cli bots --service 4 --crawler 16 --per-day 0
docker compose exec search python -m crawl_cli on          # or: off
```

How the bots behave, and how to run more of them: [crawler.md](crawler.md) and
[design/crawler-fleet.md](design/crawler-fleet.md).

### 8.3 Developer API administration

| Method and path | Does |
|---|---|
| `GET /brain/admin/devapi` | The Developer API page: limits, usage, keys, review queue |
| `GET /brain/admin/limits` | The operator's limits (0 means no limit) |
| `POST /brain/admin/limits` | Change any of them; negative values are refused |
| `GET /brain/admin/devapi/keys` | Every API key on the install |
| `POST /brain/admin/devapi/keys/{client_id}/revoke` | Revoke any key |
| `GET /brain/admin/devapi/usage` | This month's requests and writes per company and key |
| `GET /brain/admin/devapi/moderation` | Public contributions from agents, newest first |
| `POST /brain/admin/devapi/moderation/{qa_id}` | `{"action": "approve" \| "hide" \| "delete"}` |

The limits, with their defaults:

| Setting | Default | Meaning |
|---|---|---|
| `api_requests_per_month` | 0 | Developer-API and MCP calls per company per month |
| `api_requests_per_second` | 10 | Calls per second per credential (0 falls back to 10) |
| `tokens_per_month_per_company` | 0 | AI model tokens a company may use per month |
| `media_minutes_per_month` | 0 | Audio and video minutes transcribed per company per month |
| `storage_gb_per_company` | 0 | Stored upload bytes per company |
| `uploads_per_user_per_day` | 0 | File uploads and pasted texts per member per day |

```bash
curl -sS -b cookies.txt https://your.domain/brain/admin/limits \
  -H 'Content-Type: application/json' -d '{"api_requests_per_month": 100000, "api_requests_per_second": 20}'
```

### 8.4 Other settings

Where a route holds a setting, `GET` returns the current values (defaults filled in) and `POST`
changes only the fields you send; changes take effect without a restart. The other routes
either report (`GET`) or run a job once (`POST`, including every `/run`).

| Purpose | Routes under `/brain/admin/` |
|---|---|
| Models: the chat model members' AI features use, the model that builds the index, the reranker, image/audio/video handling, the short dated answer on reads | `generation_model`, `extraction_model`, `reranker`, `media`, `synthesis` ([models.md](models.md)) |
| Growing from the web: how grown pages are stored, the scheduled topic-growth worker (off by default) and its run log | `grow`, `growth`, `growth/log` |
| Keeping sources fresh: dead-link checks, re-reading changed pages, feeds and sitemaps, fetch counts, lead images, trusted-domain tiers | `linkcheck` (+ `/run`), `refresh` (+ `/run`), `feeds` (+ `/add`, `/discover`, `/run`), `fetch-stats`, `images`, `authority_domains` (+ `/reclassify`) |
| Query understanding: date and freshness intent | `query_intent` |
| Graph upkeep: clusters and their names, scheduled rebuilds, edges, expired nodes, passages, near-duplicates, labels, model keep-warm pings | `clusters` (+ `/relabel`), `analytics_rebuild`, `build_edges`, `rebuild_raw`, `prune`, `prune_expired`, `backfill_sentences`, `tiling_backfill` (+ `/stop`), `insights` (+ `/run`), `dedupe`, `relabel_generic`, `warmup` |
| Content review: flagged nodes, accredited authors, which model made each node, bulk scholarly import, demo data | `flags`, `verify_author`, `model_provenance`, `ingest_scholarly`, `seed`, `seed_samples` |
| Coverage and visits: most-missed queries, most-used and stale nodes, thin clusters; who is viewing | `analytics`, `visitors` |

### 8.5 Accounts from the command line

```bash
docker compose exec search python -m accounts_cli create-admin --email you@company.com --company "Company name" [--name "Your name"] [--link]
docker compose exec search python -m accounts_cli reset-link --email someone@company.com
docker compose exec search python -m accounts_cli disable --email someone@company.com
docker compose exec search python -m accounts_cli enable --email someone@company.com
docker compose exec search python -m accounts_cli list
```

Passwords are asked on the terminal, never taken as arguments. `--link` prints a one-time
set-password link instead.

---

## 9. Other documents

- [models.md](models.md): the embedding model, reranker, chat model and speech to text, and the
  score cutoffs to check for your embedding model.
- [crawler.md](crawler.md): how the crawler behaves, what site owners can do, and how to run it.
- [design/crawler-fleet.md](design/crawler-fleet.md): running crawler processes on several
  machines.
- [design/accounts-and-access.md](design/accounts-and-access.md): accounts, sessions, OAuth and
  the threat model behind sections 2 and 8.
- [../SECURITY.md](../SECURITY.md): reporting a vulnerability.
