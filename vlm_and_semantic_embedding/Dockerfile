# =============================================================================
# VLM + text embedding service — Ollama
#
# Runs the official ollama/ollama image. It serves two roles for find_it:
#   1. Vision Language Model:  minicpm-v-4.6   (frame captioning, /v1/chat/completions)
#   2. Text embeddings:        qwen3-embedding:0.6b  (/api/embed)
#
# The models are pulled at runtime into the shared /root/.ollama volume by the
# `ollama-init` one-shot service in docker-compose.yml (the declarative
# equivalent of `docker exec ollama ollama pull ...`).
#
# The official image ships without curl, so we add it for the compose
# healthcheck (`curl http://localhost:11434/api/tags`).
#
# Port: 11434
# =============================================================================
FROM ollama/ollama:latest

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

EXPOSE 11434

# Keep the image's default behaviour: ollama serve on 0.0.0.0:11434.
ENTRYPOINT ["/bin/ollama"]
CMD ["serve"]
