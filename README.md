# Find it — Multimodal Personal Memory & Search Agent

> **Our agent is top in class.** It does **fact checking**, **semantic search across
> text and audio (multimodal)**, and it can handle intricate, complex queries that
> ordinary keyword searching simply cannot compete with. Point it at your videos,
> voice notes and documents and ask it anything — it finds *what you meant*,
> not just what you typed.

Find it is a self-hosted, Dockerized media + AI search stack. Upload a video,
the stack transcribes the speech, captions the frames with a vision-language
model, and indexes both text and audio into a semantic (vector) store. Search
for a phrase — even one that never literally appears on screen — and it returns
the exact clip, timestamped and highlighted.

View Find it in action [here](./GALLERY.md).

## What's inside

| Service | Directory | Image / model | Port | Role |
|---|---|---|---|---|
| **Find it** (main app) | `find_it/` | `python:3.11-slim` + FastAPI | **8090** | Web UI, upload/transcode, search API, agentic retrieval |
| **Ollama** (VLM + embeddings) | `vlm_and_semantic_embedding/` | `ollama/ollama` | **11434** | `minicpm-v-4.6` (frame captioning) + `qwen3-embedding:0.6b` (text embeddings) |
| **ASR** | `asr_whisper/` | `ubuntu:22.04` + whisper.cpp | **8080** | Speech→text (`ggml-tiny.bin`) |
| **Semantic highlight** | `semantic_highlight/` | `python:3.11-slim` + WordLlama | **7283** | Offline `l2_supercat` phrase highlighting for search results |

### Capabilities

- **Multimodal semantic search** — query across transcribed audio *and* frame
  captions (VLM). Findings are returned as highlighted, timestamped excerpts.
- **Fact checking / agentic retrieval** — an LLM-driven agent (configurable via
  `AGENT_LLM_*`) reasons over search results, cross-checks excerpts and cites
  the clips it used.
- **Frame captioning** — every frame (default 1/sec) is described by the VLM, so
  visual content is searchable text.
- **Word-level semantic highlighting** — search-result excerpts get the exact
  phrases that match your intent marked up, powered by the local WordLlama model.
- **Agent sessions, memory & feedback** — persistent chat sessions, a memory
  store, and a feedback loop that sharpens future retrieval.

## Quick start

> Requires **Docker Engine 24+ / Compose v2**. The first run downloads
> **several GB of models** (the largest is the `minicpm-v-4.6` VLM). Everything
> is fetched by URL at build time — **no model weights are vendored in this
> repository.**

```bash
# 1. Configure the main app (optional — ships with sensible defaults).
cp find_it/.env.example find_it/.env
#    Edit find_it/.env to set your agent LLM (e.g. DeepSeek) if you want the
#    fact-checking agent; leave MOCK_MODE=false for real AI services.

# 2. Build and start the whole stack (models are pulled in dependency order).
docker compose up -d --build

# 3. Open the app.
open http://localhost:8090        # web UI: upload a video and search it

# 4. Useful commands.
docker compose ps                 # status of all four services
docker compose logs -f find_it    # follow the main app
docker compose logs ollama-init   # see model-pull progress
docker compose down               # stop (keeps your data)
docker compose down -v            # stop AND wipe DB / uploads / index
```

The first `up` takes a while: three images build, then `ollama-init` pulls
`minicpm-v-4.6` and `qwen3-embedding:0.6b`, and the ASR + highlight services
download their models. `docker compose up -d` returns when the **Find it** app is
healthy; model pulls keep running until `ollama-init` exits.

## Architecture & startup order

```
┌───────────────┐  healthy   ┌────────────────┐
│    ollama     │──────────▶ │   ollama-init  │  pulls minicpm-v-4.6 +
│  (VLM+embed)  │            │  (one-shot)    │  qwen3-embedding:0.6b
└───────┬───────┘            └───────┬────────┘
        │                            │ completed
        │                            ▼
┌───────┴───────┐  healthy    ┌───────────────┐
│ asr_whisper   │──────────▶ │    Find it     │
│ (whisper.cpp) │            │  (FastAPI,     │
└───────────────┘  healthy   │    port 8090)  │
┌───────────────┐──────────▶ │               │
│semantic_hlght │            └───────────────┘
└───────────────┘
```

- `ollama` must be **healthy** before `ollama-init` pulls the models into the
  shared `ollama_models:/root/.ollama` volume; the same volume is what the
  running server reads from.
- Find it waits on `service_healthy` for `asr_whisper` + `semantic_highlight`
  + `ollama`, and on `service_completed_successfully` for `ollama-init`, so the
  app only starts when every backing service is actually ready.

## Configuration

### Build-time (mirrors)

A **global pip mirror** is configured in every Python image via the
`PIP_INDEX_URL` build arg — set it once in your shell and every image build
honours it. Hugging Face model downloads honour `HF_ENDPOINT` and
**automatically fall back to hf-mirror.com** if the primary endpoint is
unreachable.

```bash
# Chinese mirrors example — set once, then build.
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
export HF_ENDPOINT=https://hf-mirror.com
docker compose up -d --build

# Or persist them in an env file:
#   echo 'PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple' > env.config
#   echo 'HF_ENDPOINT=https://hf-mirror.com'                    >> env.config
#   docker compose --env-file ./env.config up -d --build
```

### Runtime (the main app's `.env`)

Find it reads its config from `find_it/.env` (see `find_it/.env.example` for
the full reference). **The host file is bind-mounted into the container** at
`/app/.env:ro` — edit it on your machine, then:

```bash
docker compose restart find_it     # no rebuild needed
```

Key variables: `VLM_API_URL`/`VLM_MODEL_NAME`, `OLLAMA_API_URL`/`OLLAMA_EMBED_MODEL`,
`ASR_API_URL`, `WORDLLAMA_HIGHLIGHT_URL`, `CHROMA_PERSIST_DIR`, `MOCK_MODE`, and
the `AGENT_LLM_*` group (set `AGENT_LLM_API_URL` + `AGENT_LLM_API_KEY` to your
OpenAI-compatible endpoint — e.g. DeepSeek — for the fact-checking agent).

> In the compose file, the in-container service URLs (`http://ollama:11434`,
> `http://asr_whisper:8080/inference`, …) are set explicitly under
> `environment:` so they override any `localhost` defaults in `.env`.

### GPU for Ollama

`minicpm-v-4.6` is far faster with VRAM. Requires the
[NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed and configured for Docker:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

No GPU? Just run the plain command — the stack is fully CPU-capable.

### Ports

Override any host port with an env var: `OLLAMA_PORT`, `ASR_WHISPER_PORT`,
`HIGHLIGHT_PORT`, `FINDIT_PORT`.

### Data persistence

| Data | Location | Volume |
|---|---|---|
| Ollama models | `/root/.ollama` | `ollama_models` |
| Uploaded media + transcodes | `/app/uploads` | `findit_uploads` |
| ChromaDB semantic index | `/data/chroma` | `findit_chroma` |
| SQLite `videos.db` | `/var/lib/findit` | `findit_db` |

All volumes survive `docker compose down`; `docker compose down -v` wipes them.

## Using the app

1. **Upload** — `http://localhost:8090` → *Upload* tab: drop a video, transcode
   it, and it lands in the library.
2. **Transcribe & index** — a background worker extracts frames (VLM-captioned)
   and audio chunks (ASR-transcribed), embeds them, and stores the vectors.
3. **Search** — type a query. Results come back as video clips with
   word-level semantic highlights. Use the *Search* helpers (`image-to-text`,
   `audio-to-text`) to search by a picture or a snippet of audio.
4. **Agent** — chat with the agentic retriever for fact-checked answers that
   cite the source clips, or review its sessions in the *Agent* tab.

## API ingestion

Besides recording and manual upload, **everything is API-callable**. Upload a
video directly to the server:

```bash
# Upload a local video and let the pipeline transcribe + index it.
curl -fsS -X POST http://localhost:8090/videos \
  -H "Content-Type: multipart/form-data" \
  -F "file=@./recording.mp4" \
  -F "title=My meeting" \
  -F "description=Weekly sync" \
  | python3 -m json.tool
```

Then use the returned `video_id` to trigger transcription/indexing and search:

```bash
VIDEO_ID="$(curl -fsS -X POST http://localhost:8090/videos -F file=@./recording.mp4 | jq -r .id)"

# Transcribe + index the upload (may take a while — polls /videos/{id}).
curl -fsS -X POST "http://localhost:8090/videos/$VIDEO_ID/transcribe"

# Search across everything (text + audio embeddings).
curl -fsS -X POST http://localhost:8090/search \
  -H "Content-Type: application/json" \
  -d '{"query": "when did we agree on the launch date?"}' \
  | python3 -m json.tool

# Semantic highlight for a result excerpt.
curl -fsS -X POST http://localhost:8090/search/highlight \
  -H "Content-Type: application/json" \
  -d '{"query": "launch date", "document": "We agreed the launch date is Friday."}'
```

## Roadmap

The core pipeline is complete and battle-tested. The following are **planned,
not yet built**:

- **API-first capture (demonstrated above).** Formalize a full ingestion API —
  `POST /videos` (multipart), plus JSON/note ingestion — and publish a
  developer guide for pushing media programmatically.
- **Personal memory bank / shared context.** Beyond video & audio, accept
  personal screenshots, memos, notes, and agent-runtime summaries from anywhere.
  Every capture becomes part of a persistent, queryable personal memory that any
  agent or device can read and write to — a shared context across your tools.
- **Raw-image processing.** Process raw images → excerpt + summary → files and
  documents, so you can find anything anywhere, not just recordings.
- **Lightweight cross-platform capture device/software.** A small capture client
  that:
  - buffers the **past 1 minute and next 1 minute** of screen & audio as
    rolling context;
  - lets you attach **notes** to a capture;
  - **instantly POSTs** the buffer + notes to the Find it server on demand;
  - supports multiple capture modes: **screenshot, photo, typed words, voice**
    (just say what you mean), or a short **audio recording**.

## Troubleshooting

- **`ollama-init` never finishes** — check `docker compose logs ollama-init`;
  if the pull stalls, re-run with `HF_ENDPOINT=https://hf-mirror.com` set and
  `docker compose up -d --build`.
- **`asr_whisper` / `semantic_highlight` failing healthcheck** — confirm the
  model downloads finished during build (`docker compose build asr_whisper`);
  slow networks may need the `HF_ENDPOINT` mirror.
- **Search works but no highlights** — the highlight service is optional by
  design; verify `semantic_highlight` is healthy and reachable from Find it.
- **Agent returns nothing** — set `AGENT_LLM_API_URL` + `AGENT_LLM_API_KEY` in
  `find_it/.env` and `docker compose restart find_it`.
- **GPU not detected** — confirm `nvidia-container-toolkit` is installed and
  restart the Docker daemon, then use the `-f docker-compose.gpu.yml` override.

## Repository layout

```
find_it_github/
├── docker-compose.yml          # main orchestration (all services + ordering)
├── docker-compose.gpu.yml      # optional GPU override for Ollama
├── find_it/                    # main FastAPI app + Dockerfile (port 8090)
├── asr_whisper/                # whisper.cpp server + Dockerfile (port 8080)
├── semantic_highlight/         # WordLlama highlight API + Dockerfile (port 7283)
└── vlm_and_semantic_embedding/ # Ollama + Dockerfile (port 11434)
```

> **Status note:** the Dockerfiles, Compose files and this README were authored
> without executing a full build (mirrors / GPU / ports are all configurable).
> If a mirror or endpoint differs in your environment, the build-time env vars
> above are the single place to adjust.
