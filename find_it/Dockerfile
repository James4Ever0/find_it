# =============================================================================
# find_it — the main FastAPI application (web UI + search + agent)
#
# Pinned python:3.11-slim. Global pip mirror is configured from the
# PIP_INDEX_URL build arg (env-driven, default pypi.org — set it to a mirror
# such as https://mirrors.aliyun.com/pypi/simple when building behind the
# firewall). The same arg pattern is used by every Python service image in
# this stack.
#
# ffmpeg/ffprobe are required at runtime for previews, transcoding and
# probing. curl is required for the compose healthcheck.
#
# videos.db is symlinked into /var/lib/findit so the SQLite database can live
# on a persistent Docker volume without shadowing the code in /app.
#
# Port: 8090  (uvicorn main:app)
# =============================================================================
FROM python:3.11-slim

ARG PIP_INDEX_URL=https://pypi.org/simple

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ---- global pip mirror (env-driven, applied to every pip install below) ----
RUN pip install --upgrade pip \
 && pip config set global.index-url "${PIP_INDEX_URL}"

WORKDIR /app

# Install deps first so a code change does not re-resolve dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Persistent volume for the SQLite database (see docker-compose.yml). The app
# hard-codes DB_PATH as <app dir>/videos.db, so we symlink it to the volume.
RUN mkdir -p /var/lib/findit \
 && ln -sf /var/lib/findit/videos.db /app/videos.db

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8090/ || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8090"]
