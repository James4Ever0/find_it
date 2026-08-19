# =============================================================================
# WordLlama semantic highlight service
#
# Pinned python:3.11-slim. Global pip mirror is configured from the
# PIP_INDEX_URL build arg (defaults to pypi.org; set it to a mirror such as
# https://mirrors.aliyun.com/pypi/simple when building behind the firewall).
#
# The WordLlama weights are NOT vendored — they are downloaded at build time
# from Hugging Face (or hf-mirror.com fallback) into /app/models in the
# exact layout the wordllama loader expects:
#
#   /app/models/weights/l2_supercat_64.safetensors
#   /app/models/tokenizers/l2_supercat_tokenizer_config.json
#
# Runtime port: 7283
# =============================================================================
FROM python:3.11-slim

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG HF_ENDPOINT=https://huggingface.co

# curl is needed for the downloads and the compose healthcheck.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ---- global pip mirror (env-driven, applied to every pip install below) ----
RUN pip install --upgrade pip \
 && pip config set global.index-url "${PIP_INDEX_URL}"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY wordllama_query_highlight_api.py .

# ---- WordLlama l2_supercat weights (dim-64) + tokenizer --------------------
# Downloaded at build time; the tokenizer file is required to stay fully
# offline at runtime (disable_download=True in the server script).
RUN mkdir -p /app/models/weights /app/models/tokenizers \
 && ( curl -fsSL -o /app/models/weights/l2_supercat_64.safetensors \
        "${HF_ENDPOINT}/dleemiller/word-llama-l2-supercat/resolve/main/l2_supercat_64.safetensors?download=true" \
      || curl -fsSL -o /app/models/weights/l2_supercat_64.safetensors \
        "https://hf-mirror.com/dleemiller/word-llama-l2-supercat/resolve/main/l2_supercat_64.safetensors?download=true" ) \
 && ( curl -fsSL -o /app/models/tokenizers/l2_supercat_tokenizer_config.json \
        "${HF_ENDPOINT}/dleemiller/word-llama-l2-supercat/resolve/main/l2_supercat_tokenizer_config.json?download=true" \
      || curl -fsSL -o /app/models/tokenizers/l2_supercat_tokenizer_config.json \
        "https://hf-mirror.com/dleemiller/word-llama-l2-supercat/resolve/main/l2_supercat_tokenizer_config.json?download=true" )

EXPOSE 7283

# 0.0.0.0 so find_it can reach us at http://semantic_highlight:7283.
CMD ["python", "wordllama_query_highlight_api.py", \
     "--host", "0.0.0.0", \
     "--port", "7283", \
     "--config", "l2_supercat", \
     "--dim", "64", \
     "--cache-dir", "/app/models"]
