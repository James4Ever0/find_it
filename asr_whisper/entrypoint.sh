#!/bin/sh
# =============================================================================
# ASR entrypoint — launch whisper.cpp's whisper-server.
#
# The prebuilt binaries are shipped in /opt/whisper/whisper-bin-ubuntu-x64
# (extracted from the GitHub release tarball). The shared libs (libggml*,
# libwhisper.so) live next to the binary, so we add that directory to
# LD_LIBRARY_PATH to be safe.
#
# Binds on 0.0.0.0 so the find_it container can reach it over the compose
# network at http://asr_whisper:8080/inference.
# =============================================================================
set -e

WHISPER_DIR=/opt/whisper/whisper-bin-ubuntu-x64
export LD_LIBRARY_PATH="${WHISPER_DIR}:${LD_LIBRARY_PATH:-}"

echo "[asr] starting whisper-server (model=/models/ggml-tiny.bin) ..."
exec "${WHISPER_DIR}/whisper-server" \
    -m /models/ggml-tiny.bin \
    --host 0.0.0.0 \
    --port 8080
