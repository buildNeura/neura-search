#!/usr/bin/env bash
# Neura Search installer: generates every password and key, writes .env and the two generated
# config files, starts the stack, then creates the first admin (you type the password; it never
# appears in your shell history). Safe to re-run: an existing .env is kept.
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\n\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

command -v docker >/dev/null || fail "Docker is not installed. See https://docs.docker.com/engine/install/"
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is needed (the 'docker compose' command)."

# 32 random bytes as URL-safe text (no Python needed on the host).
secret() { head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n'; }
fernet() { head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '\n'; }

if [ -f .env ]; then
  say "Using the existing .env (delete it to start from scratch)."
else
  say "Where will people reach Neura Search?"
  echo "  A domain whose DNS points at this machine, e.g. https://search.example.com"
  echo "  (a certificate is obtained automatically), or http://localhost for a local try-out."
  read -r -p "Address: " PUBLIC_URL
  PUBLIC_URL="${PUBLIC_URL%/}"
  HTTP_PORT=80
  case "$PUBLIC_URL" in
    https://*) SITE_ADDRESS="${PUBLIC_URL#https://}" ;;
    http://localhost|http://127.0.0.1) SITE_ADDRESS=":80" ;;
    http://localhost:*|http://127.0.0.1:*) SITE_ADDRESS=":80"; HTTP_PORT="${PUBLIC_URL##*:}" ;;
    *) fail "Use https://your.domain, or http://localhost for a local try-out." ;;
  esac
  case "${PUBLIC_URL#*://}" in */*) fail "Give only the address, without a path." ;; esac

  say "How can a website owner reach you about this install's crawler? (optional)"
  echo "  An email address or a web page. It is shown on ${PUBLIC_URL}/bot, the page the crawler's"
  echo "  User-Agent links to. Enter to leave it empty."
  read -r -p "Contact: " CRAWLER_CONTACT
  case "$CRAWLER_CONTACT" in *'$'*|*'"'*|*"'"*|*'`'*) fail "The contact cannot contain \$, quotes or backticks." ;; esac

  say "AI models. Search needs an embedding model; a reranker and a chat model make it better."
  echo "  1) DeepInfra, one API key for all three (recommended):"
  echo "     Qwen3-Embedding-8B, Qwen3-Reranker-8B and DeepSeek V4 Pro"
  echo "  2) On this machine, no account: Qwen3-Embedding-0.6B (downloads ~1.2 GB; x86-64 only; no reranker)"
  echo "  3) Your own: any OpenAI-compatible embeddings API (OpenAI, Azure, Ollama, vLLM...)"
  read -r -p "Choose 1, 2 or 3: " EMBED_CHOICE
  EMBED_URL=""; EMBEDDING_MODEL=""; EMBEDDING_DIM=1024; DEEPINFRA_API_KEY=""
  RERANK_URL=""; RERANK_FORMAT="tei"; RERANK_MODEL=""; RERANK_API_KEY=""; EMBED_API_KEY=""; PROFILES=""
  if [ "$EMBED_CHOICE" = "1" ]; then
    read -r -s -p "DeepInfra API key: " DEEPINFRA_API_KEY; echo
    [ -n "$DEEPINFRA_API_KEY" ] || fail "This choice needs a DeepInfra API key."
  elif [ "$EMBED_CHOICE" = "3" ]; then
    read -r -p "Embeddings API base URL (e.g. https://api.openai.com/v1): " EMBED_URL
    read -r -s -p "API key (empty if none): " EMBED_API_KEY; echo
    read -r -p "Model name (e.g. text-embedding-3-small): " EMBEDDING_MODEL
    read -r -p "Vector size of that model (e.g. 1536): " EMBEDDING_DIM
    case "$EMBEDDING_DIM" in ''|*[!0-9]*) fail "The vector size must be a number." ;; esac
    read -r -p "Optional reranker base URL (Cohere-style /rerank; empty to skip): " RERANK_URL
    if [ -n "$RERANK_URL" ]; then
      RERANK_FORMAT="cohere"
      read -r -p "Reranker model name: " RERANK_MODEL
      read -r -s -p "Reranker API key (empty if none): " RERANK_API_KEY; echo
    fi
  else
    EMBED_URL="http://embed:80/v1"; EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"; EMBEDDING_DIM=1024
    PROFILES="local-models"
  fi

  LLM_BASE_URL=""; LLM_MODEL=""; LLM_API_KEY=""
  if [ -z "$DEEPINFRA_API_KEY" ]; then
  say "Optional: the AI model for chat, reasoning and analysis. Press Enter to set it later."
  echo "  1) DeepSeek V4 Pro on DeepInfra (needs a DeepInfra API key)"
  echo "  2) Your own OpenAI-compatible server: vLLM, Ollama, LM Studio... e.g. http://vllm:8000/v1"
  read -r -p "Choose 1 or 2: " LLM_CHOICE
  if [ "$LLM_CHOICE" = "1" ]; then
    read -r -s -p "DeepInfra API key: " DEEPINFRA_API_KEY; echo
  elif [ "$LLM_CHOICE" = "2" ]; then
    read -r -p "Model server URL: " LLM_BASE_URL
    read -r -p "Model name: " LLM_MODEL
    read -r -s -p "API key (empty if none): " LLM_API_KEY; echo
  fi
  fi

  say "Optional: your speech-to-text server (makes uploaded recordings searchable). Leave empty to skip."
  echo "  Any OpenAI-compatible /audio/transcriptions endpoint, e.g. https://api.openai.com/v1"
  read -r -p "Speech-to-text URL: " STT_URL
  STT_MODEL="whisper-1"; STT_API_KEY=""
  if [ -n "$STT_URL" ]; then
    read -r -p "Model name [whisper-1]: " m; STT_MODEL="${m:-whisper-1}"
    read -r -s -p "API key (empty if none): " STT_API_KEY; echo
  fi

  # Every typed value goes into .env as-is, so none may expand or break out of its line there.
  for name in PUBLIC_URL EMBED_URL EMBED_API_KEY EMBEDDING_MODEL RERANK_URL RERANK_MODEL RERANK_API_KEY \
              LLM_BASE_URL LLM_MODEL LLM_API_KEY DEEPINFRA_API_KEY STT_URL STT_MODEL STT_API_KEY; do
    case "${!name}" in *'$'*|*'"'*|*"'"*|*'`'*|*'\'*|*' '*) fail "$name cannot contain \$, quotes, backslashes, backticks or spaces." ;; esac
  done

  POSTGRES_PASSWORD="$(secret)"; REDIS_PASSWORD="$(secret)"; S3_KEY="search-$(secret | cut -c1-8)"
  umask 077
  cat > .env <<EOF
# Generated by install.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Keep this file private; back it up.
ENVIRONMENT=production
PUBLIC_URL=${PUBLIC_URL}
SITE_ADDRESS=${SITE_ADDRESS}
HTTP_PORT=${HTTP_PORT}
JWT_SECRET_KEY=$(secret)$(secret)
BYOM_ENCRYPTION_KEY=$(fernet)
POSTGRES_PASSWORD=${POSTGRES_PASSWORD}
POSTGRES_URL=postgresql://search:${POSTGRES_PASSWORD}@postgres:5432/search
REDIS_PASSWORD=${REDIS_PASSWORD}
REDIS_URL=redis://:${REDIS_PASSWORD}@redis:6379/0
QDRANT_API_KEY=$(secret)
MINIO_ACCESS_KEY=${S3_KEY}
MINIO_SECRET_KEY=$(secret)
SEARXNG_SECRET=$(secret)
FIRECRAWL_POSTGRES_PASSWORD=$(secret)
FIRECRAWL_BULL_AUTH_KEY=$(secret)
FIRECRAWL_RABBITMQ_COOKIE=$(secret)
COMPOSE_PROFILES=${PROFILES}
EMBED_URL=${EMBED_URL}
EMBED_API_KEY=${EMBED_API_KEY}
EMBEDDING_MODEL=${EMBEDDING_MODEL}
EMBEDDING_DIM=${EMBEDDING_DIM}
RERANK_URL=${RERANK_URL}
RERANK_FORMAT=${RERANK_FORMAT}
RERANK_MODEL=${RERANK_MODEL}
RERANK_API_KEY=${RERANK_API_KEY}
LLM_BASE_URL=${LLM_BASE_URL}
LLM_API_KEY=${LLM_API_KEY}
LLM_MODEL=${LLM_MODEL}
# One DeepInfra key: Qwen3-Embedding-8B and Qwen3-Reranker-8B when EMBED_URL and RERANK_URL are empty,
# and DeepSeek V4 Pro for chat, reasoning and analysis when LLM_BASE_URL is empty.
DEEPINFRA_API_KEY=${DEEPINFRA_API_KEY}
STT_URL=${STT_URL}
STT_API_KEY=${STT_API_KEY}
STT_MODEL=${STT_MODEL}
# OpenStreetMap geocoding needs a User-Agent naming your install and a contact address.
GEO_NOMINATIM_UA=
# The crawler (docs/crawler.md): who site owners can contact, its pace per site, and where the
# per-site clock lives (auto: Redis here, shared by the search service and every crawler process).
CRAWLER_CONTACT=${CRAWLER_CONTACT}
CRAWL_MIN_INTERVAL_SECONDS=1
CRAWL_CLOCK=auto
EOF
  chmod 600 .env
  say "Wrote .env with generated passwords and keys."
fi

set -a; . ./.env; set +a

# Generated config files (secrets inside, git-ignored).
mkdir -p deploy/seaweedfs
if [ ! -f deploy/seaweedfs/s3.json ]; then
  umask 077
  cat > deploy/seaweedfs/s3.json <<EOF
{"identities": [{"name": "search",
  "credentials": [{"accessKey": "${MINIO_ACCESS_KEY}", "secretKey": "${MINIO_SECRET_KEY}"}],
  "actions": ["Admin", "Read", "Write", "List", "Tagging"]}]}
EOF
fi
if [ ! -f deploy/searxng/settings.yml ]; then
  umask 077
  sed "s|__SECRET_KEY__|${SEARXNG_SECRET}|" deploy/searxng/settings.template.yml > deploy/searxng/settings.yml
fi
chmod 644 deploy/searxng/settings.yml deploy/seaweedfs/s3.json   # read by non-root container users

say "Building and starting (the first run downloads models and builds the scraper: allow 15-30 minutes)."
docker compose up -d --build

say "Waiting for the search service to be ready..."
for _ in $(seq 1 120); do
  state="$(docker compose ps --format '{{.Health}}' search 2>/dev/null || true)"
  [ "$state" = "healthy" ] && break
  sleep 5
done
[ "$(docker compose ps --format '{{.Health}}' search)" = "healthy" ] || fail "The search service did not become ready. See: docker compose logs search"

if docker compose exec -T search python -m accounts_cli list | grep -q .; then
  say "Accounts already exist; skipping the first admin."
else
  say "Create the first admin (owner of your company and operator of this install)."
  read -r -p "Your email: " ADMIN_EMAIL
  read -r -p "Company name: " COMPANY
  docker compose exec search python -m accounts_cli create-admin --email "$ADMIN_EMAIL" --company "$COMPANY"
fi

say "Done. Open ${PUBLIC_URL} and sign in."
echo "  Add people from your account menu (People). Back up .env and the docker volumes."
