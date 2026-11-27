"""Developer API / MCP tier for the Search Brain.

External AI agents use the brain as external memory + matching engine — via MCP
(JSON-RPC over HTTP at POST /brain/mcp) or REST (/brain/v1/*). Strictly ZERO-LLM on
our side: the caller's LLM does all extraction/evaluation/synthesis; we serve query
embeddings + ANN/hybrid retrieval, graph primitives, numpy analysis, and the raw
archived pages layer. OAuth 2.1 (client_credentials) auth; tier caps live in
sb_tiers.features and are admin-editable with no redeploy.
"""
