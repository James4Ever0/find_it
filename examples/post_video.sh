#!/usr/bin/env bash
# =============================================================================
# post_video.sh — demonstrate API ingestion into find_it.
#
# Uploads a video, waits for it to be accepted, triggers transcription/indexing
# and runs a quick semantic search. Nothing here requires the web UI.
#
# Usage:
#   ./examples/post_video.sh <video-file> ["search query"]
#
# Examples:
#   ./examples/post_video.sh ./recording.mp4
#   ./examples/post_video.sh ./recording.mp4 "when did we agree on the launch date?"
#
# Env overrides:
#   FINDIT_URL   base URL of the find_it server (default http://localhost:8090)
#   FINDIT_TITLE title to give the upload (default = the filename)
# =============================================================================
set -euo pipefail

VIDEO="${1:?usage: post_video.sh <video-file> [search-query]}"
QUERY="${2:-}"
BASE_URL="${FINDIT_URL:-http://localhost:8090}"
TITLE="${FINDIT_TITLE:-$(basename "$VIDEO")}"

[ -f "$VIDEO" ] || { echo "file not found: $VIDEO" >&2; exit 1; }
command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v jq  >/dev/null || { echo "jq is required" >&2; exit 1; }

echo ">> POST $BASE_URL/videos (title=$TITLE)"
RESP="$(curl -fsS -X POST "$BASE_URL/videos" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@$VIDEO" \
  -F "title=$TITLE")"
VIDEO_ID="$(echo "$RESP" | jq -r '.id // .video_id // empty')"
[ -n "$VIDEO_ID" ] || { echo "could not parse video id from:" >&2; echo "$RESP" >&2; exit 1; }
echo ">> uploaded video_id=$VIDEO_ID"
echo "$RESP" | jq .

echo ">> POST /videos/$VIDEO_ID/transcribe"
curl -fsS -X POST "$BASE_URL/videos/$VIDEO_ID/transcribe" | jq .

echo ">> waiting for transcode/transcription to finish ..."
for i in $(seq 1 60); do
  ST="$(curl -fsS "$BASE_URL/videos/$VIDEO_ID" | jq -r '.status // empty')"
  case "$ST" in
    ready|completed|done) echo ">> done (status=$ST)"; break ;;
    failed|error)         echo "!! job failed (status=$ST)" >&2; exit 1 ;;
  esac
  sleep 5
done

if [ -n "$QUERY" ]; then
  echo ">> POST /search  (query=$QUERY)"
  curl -fsS -X POST "$BASE_URL/search" \
    -H "Content-Type: application/json" \
    -d "{\"query\": \"$QUERY\"}" | jq .
fi
