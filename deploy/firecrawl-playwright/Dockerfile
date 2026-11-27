# Firecrawl's headless-browser service, upstream at a pinned commit plus our two patches
# (SSRF egress guard; the crawler's own User-Agent).
# Build context: the repository root (so the patch can be copied in).
FROM node:18-slim AS source
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG FIRECRAWL_COMMIT=a45a11d55203fc99a0e09eb2ac06ca825d1b9c2e
RUN git init /fc && cd /fc \
    && git remote add origin https://github.com/firecrawl/firecrawl.git \
    && git fetch --depth 1 origin "$FIRECRAWL_COMMIT" && git checkout FETCH_HEAD
COPY third_party/firecrawl/ssrf-egress-guard.patch third_party/firecrawl/bot-user-agent.patch /tmp/
RUN cd /fc && git apply /tmp/ssrf-egress-guard.patch && git apply /tmp/bot-user-agent.patch

FROM node:18-slim
WORKDIR /usr/src/app
COPY --from=source /fc/apps/playwright-service-ts/package*.json ./
RUN npm install
COPY --from=source /fc/apps/playwright-service-ts/ ./
ENV PLAYWRIGHT_BROWSERS_PATH=/usr/local/share/playwright
RUN npx playwright install chromium --with-deps && npm run build
ENV PORT=3000
EXPOSE 3000
CMD ["npm", "start"]
