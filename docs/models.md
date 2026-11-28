# Models

Neura Search uses four kinds of model. You choose and run them; Search connects to them over
the APIs almost every provider and local model server speaks. Only the first is required.

| Slot | Required | What it does | Without it |
|---|---|---|---|
| Embedding model | yes | Turns pages, questions and queries into vectors, so search finds by meaning | Search cannot work |
| Reranker | no | Re-reads the top 20 results next to the query and puts the best first | Results come in a good order, just not the best |
| Chat model | no | Writes answers for chat, reasoning, analysis and skills (default: DeepSeek V4 Pro on DeepInfra) | Those features are switched off; search and browsing work |
| Speech to text | no | Turns recordings into searchable text: uploaded meetings, calls and videos, and audio files on sites the crawler reads | Audio and video are skipped |

`install.sh` asks which models to use. Everything below can also be set in `.env`; run
`docker compose up -d` after a change.

## The defaults, and where to change them

The installer offers three choices. The first is the default:

| Slot | 1. DeepInfra, one key (default) | 2. On this machine, no account | Change it in |
|---|---|---|---|
| Embedding model | [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B), vectors cut to 1024 numbers | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), 1024 numbers, in the `embed` service ([text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference), TEI, on the CPU) | `.env`; the `embed` service for the bundled server |
| Reranker | [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B), re-reads the top 20 | none (add one any time) | `.env`, and the Admin console |
| Chat model | DeepSeek V4 Pro | none | `.env` |
| Speech to text | none | none | `.env` |

With choice 1, `DEEPINFRA_API_KEY` is the only model setting: Search fills in the rest whenever
`EMBED_URL`, `RERANK_URL` and `LLM_BASE_URL` are empty. Your page text, questions and company
documents are then sent to DeepInfra to be embedded and reranked. Choice 2 keeps everything on the
machine and needs no GPU; the third choice is your own servers. What each model costs at 10 billion
pages is in the [10 billion page example](example-10b-pages.md#the-models).

There are four places to change a model:

| Place | What it decides | When it applies |
|---|---|---|
| `install.sh` | first run only: the three choices above. It writes `.env` | at install |
| `.env` | every model setting: which server, which model, keys, vector size | `docker compose up -d` (recreates the services whose settings changed) |
| `docker-compose.override.yml` | the bundled `embed` server: which model it loads, CPU or GPU image | `docker compose up -d` |
| Admin console, Reranker card (`/brain/console/admin`), or `POST /brain/admin/reranker` | reranker on or off, and how many top results it re-reads (2 to 20) | at once, no restart |

Put changes to the bundled server in `docker-compose.override.yml` beside `docker-compose.yml`
rather than editing the main file: Docker Compose reads both, and your changes survive a
`git pull`.

The reranker only reorders results, so it can be changed at any time. **The embedding model
cannot be changed under an existing index**: see
[Changing the embedding model](#changing-the-embedding-model) before you switch it.

### Recipes

**The bundled model on an NVIDIA GPU** (choice 2). Indexing gets much faster. The machine needs the
NVIDIA driver and the NVIDIA Container Toolkit.

```yaml
# docker-compose.override.yml
services:
  embed:
    image: ghcr.io/huggingface/text-embeddings-inference:89-1.10
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: all, capabilities: [gpu]}]
```

Pick the image for your GPU. These are the tags TEI's README lists for its 1.10 release:

| GPU | Image tag |
|---|---|
| Ada Lovelace: RTX 4000 series, L4, L40S | `89-1.10` |
| Ampere A100, A30 | `1.10` |
| Ampere A10, A40 and other 8.6 cards | `86-1.10` |
| Hopper: H100 | `hopper-1.10` (experimental) |
| Blackwell B200, GB200 | `100-1.10` (experimental) |
| Blackwell RTX 50 series, RTX PRO Blackwell (Hetzner GEX45, GEX63) | `120-1.10` (experimental) |
| Turing: T4, RTX 2000 series | `turing-1.10` (experimental) |

The same model on the same vector size: no new index is needed.

**The bundled model on an ARM machine** (Apple silicon, Graviton, Ampere Altra). The bundled
`cpu-1.10` image is x86-64 only; TEI publishes an ARM one:

```yaml
# docker-compose.override.yml
services:
  embed:
    image: ghcr.io/huggingface/text-embeddings-inference:cpu-arm64-1.10
```

**A smaller model on DeepInfra** (choice 1 with Qwen3-Embedding-4B or 0.6B, cheaper at large sizes):

```
# .env
DEEPINFRA_API_KEY=...
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-4B
EMBEDDING_DIM=1024
RERANK_MODEL=Qwen/Qwen3-Reranker-4B
```

The vectors are cut to `EMBEDDING_DIM` numbers by themselves. A new model needs a
[fresh index](#changing-the-embedding-model); a new reranker does not.

**An embedding model on Ollama**, the setup measured below:

```
ollama pull qwen3-embedding:0.6b
```
```
# .env
EMBED_URL=http://your-ollama:11434/v1
EMBEDDING_MODEL=qwen3-embedding:0.6b
EMBEDDING_DIM=1024
EMBED_TEXT_SUFFIX="<|endoftext|>"
```

**Qwen3-Embedding-8B on a GPU server, vectors cut to 1024 numbers.** The 8B model was the most
accurate in our test below; cutting its vectors to 1024 numbers cost one question of thirty and
makes the index a quarter of the size. On the GPU server:

```
docker run -d --gpus all -p 8080:80 -v "$PWD/tei-data:/data" \
  ghcr.io/huggingface/text-embeddings-inference:89-1.10 --model-id Qwen/Qwen3-Embedding-8B
```
```
# .env on the Search machine
EMBED_URL=http://gpu-server:8080/v1
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
EMBEDDING_DIM=1024
EMBED_TRUNCATE=true
```

Keep port 8080 reachable only from the Search machine (a private network or a firewall rule):
TEI as started here asks for no key.

**A hosted embeddings API**, for example OpenAI:

```
# .env
EMBED_URL=https://api.openai.com/v1
EMBED_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
```

Your pages and questions then go to that provider. If you were on choice 2, remove `local-models`
from `COMPOSE_PROFILES` in `.env` so the bundled server stops.

**Qwen3-Reranker on DeepInfra** (the default with choice 1; written out, for example to use it with
another embedding model):

```
# .env
RERANK_URL=https://api.deepinfra.com/v1/inference
RERANK_FORMAT=deepinfra
RERANK_MODEL=Qwen/Qwen3-Reranker-8B         # or Qwen3-Reranker-4B, Qwen3-Reranker-0.6B
RERANK_API_KEY=...                          # your DeepInfra key
```

**A hosted or Cohere-style reranker** (Cohere, Jina, Infinity and others that answer Cohere's
rerank format):

```
# .env: Cohere
RERANK_URL=https://api.cohere.com/v2
RERANK_FORMAT=cohere
RERANK_MODEL=rerank-v3.5
RERANK_API_KEY=...
```
```
# .env: Jina
RERANK_URL=https://api.jina.ai/v1
RERANK_FORMAT=cohere
RERANK_MODEL=jina-reranker-v2-base-multilingual
RERANK_API_KEY=jina_...
```

**Voyage's reranker** has its own client: leave `RERANK_URL` empty, set `VOYAGE_API_KEY`, and
switch the reranker on in the Admin console. It uses `rerank-2.5`.

**No reranker**: empty `RERANK_URL`, or switch it off in the Admin console:

```
curl -X POST https://search.example.com/brain/admin/reranker \
  -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"enabled": false}'
```

The same call with `{"enabled": true, "top_n": 10}` turns it back on and has it re-read the top
10 instead of 20. `GET /brain/admin/reranker` shows whether a reranker is connected and which
model it is.

### What Search sends to your servers

For anyone putting their own server behind these settings:

| Setting | Request | Answer expected |
|---|---|---|
| `EMBED_URL` | `POST {EMBED_URL}/embeddings` with `{"input": [texts], "model": EMBEDDING_MODEL, "encoding_format": "float"}`, `EMBED_BATCH` texts at a time (32) | `{"data": [{"index": 0, "embedding": [numbers]}, ...]}`, one per text |
| `RERANK_URL`, `RERANK_FORMAT=tei` | `POST {RERANK_URL}/rerank` with `{"query": q, "texts": [texts], "truncate": true}` | `[{"index": 0, "score": 0.98}, ...]` |
| `RERANK_URL`, `RERANK_FORMAT=cohere` | `POST {RERANK_URL}/rerank` with `{"model": RERANK_MODEL, "query": q, "documents": [texts], "top_n": n}` | `{"results": [{"index": 0, "relevance_score": 0.98}, ...]}` |
| `RERANK_URL`, `RERANK_FORMAT=deepinfra` | `POST {RERANK_URL}/{RERANK_MODEL}` with `{"queries": [q], "documents": [texts]}` | `{"scores": [0.98, ...]}`, in the order of the documents |

`EMBED_API_KEY` and `RERANK_API_KEY`, when set, are sent as `Authorization: Bearer ...`. Every
vector must have `EMBEDDING_DIM` numbers (or more, with `EMBED_TRUNCATE=true`). A reranker that
takes longer than two seconds, or fails, is skipped for that search and the results keep their
own order.

## Embedding model

Any server speaking the OpenAI embeddings API (`POST /embeddings`):

```
EMBED_URL=https://api.openai.com/v1         # base URL, including /v1
EMBED_API_KEY=sk-...                        # if the server needs one
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536                          # the model's vector size
```

Some examples:

| Where | EMBED_URL | Model | EMBEDDING_DIM |
|---|---|---|---|
| DeepInfra (install choice 1, the default) | `https://api.deepinfra.com/v1/openai` | `Qwen/Qwen3-Embedding-8B` | 1024, cut from 4096 |
| Bundled, on this machine (install choice 2) | `http://embed:80/v1` | `Qwen/Qwen3-Embedding-0.6B` | 1024 |
| Ollama | `http://your-ollama:11434/v1` | `nomic-embed-text` | 768 |
| OpenAI | `https://api.openai.com/v1` | `text-embedding-3-small` | 1536 |
| vLLM, LM Studio, Azure OpenAI, Mistral, Together, DeepInfra... | their OpenAI-compatible URL | their model name | per model |

Models trained with prefixes need them set:

```
EMBED_QUERY_PREFIX="query: "            # e5 models; nomic: "search_query: "
EMBED_DOCUMENT_PREFIX="passage: "       # e5 models; nomic: "search_document: "
```

The bundled choice runs Qwen3-Embedding-0.6B on
[text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference) (the
`local-models` compose profile). Its CPU image is x86-64 only; with an NVIDIA GPU, switch the
image tag to the matching GPU tag for much faster indexing (see the recipes above).

Hosted Voyage is also supported natively: leave `EMBED_URL` empty and set `VOYAGE_API_KEY`.

### Shorter vectors and end tokens

Some models are trained so their vectors can be cut short (Matryoshka models: Qwen3-Embedding,
OpenAI text-embedding-3, nomic-embed v1.5, jina v3). Set `EMBED_TRUNCATE=true` and
`EMBEDDING_DIM` to the size you want: Search keeps that many numbers of each vector. Shorter
vectors make the index smaller and faster at some cost in accuracy. Never use it with a model that
was not trained for it.

Qwen3-Embedding reads its vector from an end-of-text token that Ollama and llama.cpp do not add.
Through those servers, set `EMBED_TEXT_SUFFIX="<|endoftext|>"`. (Servers that tokenize the way
the model card does, such as text-embeddings-inference, add it themselves.)

### Which embedding model for which size

The model embeds every passage of every page, so its size decides how many GPUs indexing takes.
Search needs one model for the whole index: queries and pages must be embedded by the same one.

| Model | Parameters | Vector | Work per page | Good for |
|---|---|---|---|---|
| BAAI/bge-m3 | 0.57B | 1024 | about 1× | any size; on DeepInfra it costs as much as 8B |
| Qwen3-Embedding-0.6B (bundled) | 0.6B | 1024, can be cut shorter | 1× | any size; the cheapest on your own GPUs |
| Qwen3-Embedding-4B | 4B | 2560, can be cut shorter | about 7× | between the two; not in our test |
| Qwen3-Embedding-8B (default, on DeepInfra) | 7.6B | 4096, can be cut shorter | about 14.5× | the most accurate in our test; on DeepInfra any size, on your own GPU server a company's knowledge and up to about ten million web pages |

Measured on one Apple M2 (16 GB, Ollama, under heavy memory load, so slow in absolute terms):
123 passages from these docs and 30 questions whose answers sit in known passages.

| Model | Tokens per second | Right passage first | In the top 5 |
|---|---|---|---|
| BGE-M3 | 801 | 22 of 30 | 28 of 30 |
| Qwen3-Embedding-0.6B (8-bit), end token, plain questions | 478 | 20 of 30 | 27 of 30 |
| Qwen3-Embedding-0.6B, without the end token | | 12 of 30 | 25 of 30 |
| Qwen3-Embedding-8B (4-bit), end token, plain questions | 30 to 33 | 24 of 30 | 29 of 30 |
| Qwen3-Embedding-8B, the same, cut to 1024 numbers | | 23 of 30 | 28 of 30 |
| Qwen3-Embedding-8B, without the end token | | 17 of 30 | 28 of 30 |

On the same machine the 8B model was 14.5 times slower than the 0.6B, close to the ratio of their
sizes, which is how it compares on a GPU too. Thirty questions over one set of documents is a
small test: run your own questions over your own documents before you choose. What it showed: the 8B
model found the right passage most often; cutting its vectors to a quarter cost one question; the
end token matters for Qwen3 through Ollama; and plain questions did better than Qwen's suggested
instruction line ("Instruct: ... Query:") here, so try both.

### Changing the embedding model

Vectors from two models cannot be compared, so Search records which model built the index and
will not start under another one (or with another `EMBEDDING_DIM`). It stops with a message that
names both: "this index was built with Qwen/Qwen3-Embedding-8B (1024 dimensions), but the service
is configured for ...". The record is the model name exactly as `EMBEDDING_MODEL` spells it, so the
same model moved to a server that names it differently (`Qwen/Qwen3-Embedding-0.6B` on TEI,
`qwen3-embedding:0.6b` on Ollama) also counts as a change.

To change model, start a fresh index, then re-add your content:

```
docker compose down
docker volume rm neura-search_qdrant_data
docker compose up -d postgres
docker compose exec postgres psql -U search -d search \
  -c "DELETE FROM sb_settings WHERE key = 'embedding_index';"
# set the new model in .env (and docker-compose.override.yml), then:
docker compose up -d
```

The first start records the new model. The reranker, the chat model and speech to text can be
changed at any time without any of this.

## Reranker (optional)

With a DeepInfra key and no `RERANK_URL`, Qwen3-Reranker-8B on DeepInfra (see the recipes above).
A text-embeddings-inference server:
```
RERANK_URL=http://your-reranker:80
RERANK_FORMAT=tei
```
or any Cohere-style rerank API (Cohere, Jina, Infinity...; Voyage has its own client, see the
recipes above):
```
RERANK_URL=https://api.cohere.com/v2
RERANK_FORMAT=cohere
RERANK_MODEL=rerank-v3.5
RERANK_API_KEY=...
```
It is turned on automatically when `RERANK_URL` is set; the operator can switch it off or change
how many results it re-reads with `POST /brain/admin/reranker {"enabled": false}`. If it is slow
or down, search keeps its own order (it never blocks a search for more than two seconds).

## Chat model (optional)

The default is **DeepSeek V4 Pro on DeepInfra**: set the key and nothing else.

```
DEEPINFRA_API_KEY=...       # chat, reasoning, analysis, skills: deepseek-ai/DeepSeek-V4-Pro
SB_GEN_MODEL=               # optional: another DeepInfra model for those jobs
```

Bulk extraction from pages stays on the cheaper `deepseek-ai/DeepSeek-V4-Flash`. The screenshots
in [screenshots.md](screenshots.md) were taken with this setup.

Or any OpenAI-compatible chat server, which takes precedence when set:

```
LLM_BASE_URL=http://vllm:8000/v1        # vLLM, Ollama, LM Studio, OpenAI, Groq, Together...
LLM_API_KEY=
LLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
LLM_FAST_MODEL=                         # optional smaller model for query understanding
```

Anthropic is supported natively (`ANTHROPIC_API_KEY`, `SB_GEN_PROVIDER=anthropic`, used when
`LLM_BASE_URL` is empty; its default model is `claude-haiku-4-5`). On a machine with an NVIDIA GPU, `docker compose --profile gpu-llm up -d`
starts vLLM with `LLM_MODEL`. A model on CPU works but answers slowly.

Admins can choose a different model per job and set monthly limits per company through the
admin settings (`/brain/admin/generation_model`, `/brain/admin/limits`).

## Speech to text (optional)

Any server speaking the OpenAI audio API (`POST /audio/transcriptions`):

```
STT_URL=https://api.openai.com/v1         # base URL, including /v1
STT_API_KEY=sk-...                        # if the server needs one
STT_MODEL=whisper-1
STT_MAX_MB=25                             # larger files are skipped
```

| Where | STT_URL | Model |
|---|---|---|
| Your own machine: speaches (faster-whisper), vLLM with a Whisper model, LocalAI | e.g. `http://stt:8000/v1` | e.g. `Systran/faster-whisper-large-v3` |
| OpenAI | `https://api.openai.com/v1` | `whisper-1`, `gpt-4o-mini-transcribe` |
| Groq, DeepInfra, Together... | their OpenAI-compatible URL | their Whisper model |

When `STT_URL` is set it is the only speech model used: if it fails, the recording is skipped,
never sent to another provider. Recordings people upload go straight to it. Audio files on the
web are fetched by the crawler first, under its rules ([crawler.md](crawler.md)), and only the
bytes are sent to the model.

**YouTube.** Search reads a video from its watch page (title, channel, date and full
description, chapters included), which YouTube's robots.txt allows. It does not download
captions or audio from YouTube: robots.txt disallows the caption addresses, and YouTube's terms
forbid downloading its content. To make your own videos searchable word for word, upload the
video or audio files you already have; your speech-to-text model transcribes them.

## Score cutoffs: check them for your embedding model

Search decides "this result really matches" with similarity cutoffs. **They were tuned with the
Voyage voyage-4 model.** Other models score on different scales, so with yours the defaults may
let unrelated results through or hide real ones.

For **Qwen3-Embedding-8B cut to 1024 numbers** (the default), we measured on our test install:
passages that answer a question scored 0.74 to 0.87, and the best passages for unrelated
questions 0.40 to 0.46, so the 0.45 defaults let one unrelated result through. Setting
`CONFIDENCE_THRESHOLD`, `VIEWER_RELEVANCE_THRESHOLD` and `FALLBACK_RELEVANCE_THRESHOLD` to 0.55
kept every real result and dropped the unrelated ones. Check with your own documents.

They are all settings:

| Setting | Default | Decides |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.45 | whether search says it found an answer |
| `VIEWER_RELEVANCE_THRESHOLD` | 0.45 | which results the search page shows |
| `FALLBACK_RELEVANCE_THRESHOLD` | 0.45 | whether a passage is close enough to answer from |
| `CHAT_RELEVANCE_FLOOR` / `CHAT_CONFIDENT_FLOOR` | 0.45 / 0.62 | when chat looks on the web instead |
| `VIEWER_PHRASE_STRICT_FLOOR` | 0.55 | how close a result without the exact phrase must be |
| `MISSING_TERM_FLOOR` | 0.72 | how close a result missing one of the query's key words must be |
| `REASON_PARA_FLOOR`, `RESCUE_DENSE_FLOOR`, `HIGHLIGHT_MIN_SIMILARITY`, `SB_EMBED_RELEVANCE_FLOOR` | 0.30 | smaller decisions (paragraph choice, rescue, highlighting, website widget) |
| `EDGE_SIMILARITY_THRESHOLD` | 0.50 | when two pieces of knowledge are linked in the graph |

A quick way to set them: add a few documents you know, then search for things they answer and
for things they do not. Each search's `confidence` is the model's score. Set
`CONFIDENCE_THRESHOLD` (and the three 0.45 settings with it) between the two groups, and move the
others by the same amount.
