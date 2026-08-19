# =============================================================================
# ASR service — whisper.cpp server (CPU, no Python, no pip needed)
#
# Base image is pinned ubuntu:22.04 (matches the upstream prebuilt binaries).
# The whisper.cpp v1.9.1 release tarball and the ggml-tiny model are both
# downloaded at build time from their canonical URLs (nothing is vendored in
# the repo). Model download supports a Hugging Face mirror via HF_ENDPOINT.
#
# Runtime port: 8080  (whisper-server)
# =============================================================================
FROM ubuntu:22.04

ARG WHISPER_CPP_VERSION=v1.9.1

# curl + ca-certificates are needed for the downloads and for the compose
# healthcheck (`curl http://localhost:8080/health`).
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ---- download the prebuilt whisper.cpp binaries -----------------------------
RUN mkdir -p /opt/whisper \
 && curl -fsSL -o /tmp/whisper-bin-ubuntu-x64.tar.gz \
        "https://github.com/ggml-org/whisper.cpp/releases/download/${WHISPER_CPP_VERSION}/whisper-bin-ubuntu-x64.tar.gz" \
 && tar xzf /tmp/whisper-bin-ubuntu-x64.tar.gz -C /opt/whisper \
 && rm -f /tmp/whisper-bin-ubuntu-x64.tar.gz

# ---- download the ggml-tiny ASR model ---------------------------------------
# Not copied into the repo — fetched from Hugging Face at build time. If
# HF_ENDPOINT is unreachable we fall back to the hf-mirror.com endpoint.
ARG HF_ENDPOINT=https://huggingface.co
RUN mkdir -p /models \
 && ( curl -fsSL -o /models/ggml-tiny.bin \
        "${HF_ENDPOINT}/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin?download=true" \
      || curl -fsSL -o /models/ggml-tiny.bin \
        "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin?download=true" )

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
