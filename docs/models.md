# Models

Neura Search uses four kinds of model. You choose and run them; Search connects to them over
the APIs almost every provider and local model server speaks. Only the first is required.

| Slot | Required | What it does | Without it |
|---|---|---|---|
| Embedding model | yes | Turns pages, questions and queries into vectors, so search finds by meaning | Search cannot work |
| Reranker | no | Re-reads the top 20 results next to the query and puts the best first | Results come in a good order, just not the best |
| Chat model | no | Writes answers for chat, reasoning, analysis and skills | Those features are switched off; search and browsing work |
| Speech to text | no | Turns recordings into searchable text: uploaded meetings, calls and videos, and audio files on sites the crawler reads | Audio and video are skipped |

`install.sh` asks for the embedding model and, optionally, the other two. Everything below can
also be set in `.env`; run `docker compose up -d search` after a change.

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
| Bundled, on this machine (install option 1) | `http://embed:80/v1` | `BAAI/bge-m3` | 1024 |
| Ollama | `http://your-ollama:11434/v1` | `nomic-embed-text` | 768 |
| OpenAI | `https://api.openai.com/v1` | `text-embedding-3-small` | 1536 |
| vLLM, LM Studio, Azure OpenAI, Mistral, Together, DeepInfra... | their OpenAI-compatible URL | their model name | per model |

Models trained with prefixes need them set:

```
EMBED_QUERY_PREFIX="query: "            # e5 models; nomic: "search_query: "
EMBED_DOCUMENT_PREFIX="passage: "       # e5 models; nomic: "search_document: "
```

The bundled option runs BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 on
[text-embeddings-inference](https://github.com/huggingface/text-embeddings-inference) (the
`local-models` compose profile). Its CPU images are x86-64 only; with an NVIDIA GPU, switch the
image tag to the matching GPU tag for much faster indexing.

Hosted Voyage is also supported natively: leave `EMBED_URL` empty and set `VOYAGE_API_KEY`.

### Changing the embedding model

Vectors from two models cannot be compared, so Search records which model built the index and
will not start under another one (or with another `EMBEDDING_DIM`). To change model, start a
fresh index: stop the stack, remove the `qdrant_data` volume and the `embedding_index` row in
`sb_settings`, then start again and re-add your content.

## Reranker (optional)

```
RERANK_URL=http://rerank:80            # bundled (text-embeddings-inference format)
RERANK_FORMAT=tei
```
or any Cohere-style rerank API (Cohere, Jina, Voyage, Infinity...):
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

Any OpenAI-compatible chat server:

```
LLM_BASE_URL=http://vllm:8000/v1        # vLLM, Ollama, LM Studio, OpenAI, Groq, Together...
LLM_API_KEY=
LLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
LLM_FAST_MODEL=                         # optional smaller model for query understanding
```

Anthropic is supported natively (`ANTHROPIC_API_KEY`, `SB_GEN_PROVIDER=anthropic`, used when
`LLM_BASE_URL` is empty). On a machine with an NVIDIA GPU, `docker compose --profile gpu-llm up -d`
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
let unrelated results through or hide real ones. They are all settings:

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
