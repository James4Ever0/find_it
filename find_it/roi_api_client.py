#!/usr/bin/env python3
"""Standalone HTML5 test client for a YOLO/PF ROI detection API.

Usage:
    python roi_api_client.py --host 127.0.0.1 --port 8080 --api-host 127.0.0.1 --api-port 8000

The script serves a small web UI that lets you:
  * upload a video, seek to any frame with the native player, and ask the model
    to create ROIs (the backend extracts the frame via ffmpeg)
  * upload an image and ask the model to create ROIs

All detection requests are proxied through this script to the API server so
browser CORS is not an issue.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import requests
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("roi_client")

app = FastAPI(title="ROI API test client")

API_BASE_URL: str = "http://127.0.0.1:8000"

# --------------------------------------------------------------------------- #
# Temporary video storage (in-memory map + temp dir, cleared on restart)
# --------------------------------------------------------------------------- #
_UPLOAD_DIR: Path = Path(tempfile.mkdtemp(prefix="roi_client_"))
_UPLOADED_VIDEOS: dict[str, Path] = {}


# --------------------------------------------------------------------------- #
# Upstream helpers
# --------------------------------------------------------------------------- #
def _call_detect(image_bytes: bytes, content_type: str = "image/jpeg") -> dict:
    """Forward raw image bytes to the upstream /detect endpoint and return JSON."""
    upstream = requests.post(
        f"{API_BASE_URL}/detect",
        data=image_bytes,
        headers={"Content-Type": content_type},
        timeout=120,
    )
    upstream.raise_for_status()
    return upstream.json()


def _draw_boxes_on_image(
    image_bytes: bytes,
    objects: list[dict],
    target_width: int | None = None,
    target_height: int | None = None,
) -> bytes:
    """Draw FastSAM boxes on the image and return JPEG bytes.

    The upstream ROI server resizes the image for inference and returns boxes in
    the resized coordinate space.  If *target_width* / *target_height* are given,
    the source image is resized to that space before drawing so the boxes align.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if target_width and target_height:
        img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img)
    colors = [
        (239, 68, 68), (249, 115, 22), (234, 179, 8), (132, 204, 22),
        (34, 197, 94), (20, 184, 166), (56, 189, 248), (99, 102, 241),
        (168, 85, 247), (236, 72, 153),
    ]
    for i, obj in enumerate(objects):
        x1 = int(obj.get("x1", obj.get("box_xyxy", [0])[0]))
        y1 = int(obj.get("y1", obj.get("box_xyxy", [0])[1]))
        x2 = int(obj.get("x2", obj.get("box_xyxy", [0])[2]))
        y2 = int(obj.get("y2", obj.get("box_xyxy", [0])[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        color = colors[i % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{obj.get('mark', i)} · {obj.get('type', 'roi')}"
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - th - 4, x1 + tw + 6, y1], fill=color)
        draw.text((x1 + 3, y1 - th - 2), label, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _extract_frame(video_path: Path, ts: float) -> bytes:
    """Extract a single JPEG frame at *ts* seconds using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-ss", f"{max(ts, 0.0):.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg frame extraction failed: {err}")
    return proc.stdout


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.post("/upload-video")
async def upload_video(video: UploadFile = File(...)) -> dict[str, str]:
    """Store the uploaded video on disk and return a video_id for later use."""
    video_id = uuid.uuid4().hex
    dest = _UPLOAD_DIR / f"{video_id}.mp4"
    with open(dest, "wb") as f:
        shutil.copyfileobj(video.file, f)
    _UPLOADED_VIDEOS[video_id] = dest
    logger.info("uploaded video %s -> %s (%d bytes)", video_id, dest, dest.stat().st_size)
    return {"video_id": video_id}


@app.get("/video/{video_id}")
def serve_video(video_id: str) -> FileResponse:
    """Serve an uploaded video back to the frontend player."""
    path = _UPLOADED_VIDEOS.get(video_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="video not found")
    return FileResponse(path, media_type="video/mp4")


@app.post("/detect-frame/{video_id}")
async def detect_frame(
    video_id: str,
    ts: float = Query(..., description="timestamp in seconds"),
) -> Response:
    """Extract frame at *ts*, detect ROIs upstream, render boxes, return image + JSON."""
    path = _UPLOADED_VIDEOS.get(video_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="video not found")

    logger.info("detect-frame | video=%s ts=%.3fs", video_id, ts)
    try:
        frame_bytes = _extract_frame(path, ts)
        logger.info("detect-frame | extracted %d bytes at ts=%.3fs", len(frame_bytes), ts)
    except Exception as exc:
        logger.error("detect-frame | ffmpeg failed for %s @ %.3fs: %s", video_id, ts, exc)
        return Response(
            content=json.dumps({"error": f"frame extraction failed: {exc}"}),
            media_type="application/json",
            status_code=500,
        )

    try:
        data = _call_detect(frame_bytes)
        objects = data.get("objects") or []
        img_info = data.get("image") or {}
        logger.info(
            "detect-frame | upstream returned %d objects model_size=%sx%s",
            len(objects),
            img_info.get("width"),
            img_info.get("height"),
        )
        annotated = _draw_boxes_on_image(
            frame_bytes,
            objects,
            target_width=img_info.get("width"),
            target_height=img_info.get("height"),
        )
        b64 = base64.b64encode(annotated).decode()
        payload = {
            "ts": ts,
            "objects": objects,
            "annotated_image": f"data:image/jpeg;base64,{b64}",
        }
        return Response(content=json.dumps(payload), media_type="application/json")
    except requests.exceptions.ConnectionError as exc:
        logger.error("detect-frame | cannot connect to %s: %s", API_BASE_URL, exc)
        return Response(
            content=json.dumps({"error": f"cannot reach ROI API at {API_BASE_URL}: {exc}"}),
            media_type="application/json",
            status_code=502,
        )
    except requests.exceptions.HTTPError as exc:
        logger.error("detect-frame | upstream HTTP error: %s", exc)
        return Response(
            content=json.dumps({"error": f"upstream error: {exc}"}),
            media_type="application/json",
            status_code=502,
        )
    except Exception as exc:
        logger.exception("detect-frame | unexpected error")
        return Response(
            content=json.dumps({"error": f"proxy error: {exc}"}),
            media_type="application/json",
            status_code=500,
        )


@app.post("/detect-render")
async def detect_render(request: Request) -> Response:
    """Detect ROIs upstream for a raw image, draw boxes, return annotated image + objects."""
    body = await request.body()
    content_type = request.headers.get("content-type", "image/jpeg")
    logger.info("frontend -> /detect-render | %d bytes | content-type=%s", len(body), content_type)

    try:
        data = _call_detect(body, content_type)
        objects = data.get("objects") or []
        img_info = data.get("image") or {}
        logger.info("/detect-render | %d objects from upstream", len(objects))
        annotated = _draw_boxes_on_image(
            body,
            objects,
            target_width=img_info.get("width"),
            target_height=img_info.get("height"),
        )
        b64 = base64.b64encode(annotated).decode()
        payload = {
            "objects": objects,
            "annotated_image": f"data:image/jpeg;base64,{b64}",
        }
        return Response(content=json.dumps(payload), media_type="application/json")
    except requests.exceptions.ConnectionError as exc:
        logger.error("/detect-render | cannot connect to %s: %s", API_BASE_URL, exc)
        return Response(
            content=json.dumps({"error": f"cannot reach ROI API at {API_BASE_URL}: {exc}"}),
            media_type="application/json",
            status_code=502,
        )
    except requests.exceptions.HTTPError as exc:
        logger.error("/detect-render | upstream HTTP error: %s", exc)
        return Response(
            content=json.dumps({"error": f"upstream error: {exc}"}),
            media_type="application/json",
            status_code=502,
        )
    except Exception as exc:
        logger.exception("/detect-render | unexpected error")
        return Response(
            content=json.dumps({"error": f"proxy error: {exc}"}),
            media_type="application/json",
            status_code=500,
        )


INDEX_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ROI API Test Client</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --accent:#2563eb; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, sans-serif; background: var(--bg); color:#e2e8f0; line-height:1.5; }
    header { padding:16px 24px; border-bottom:1px solid #334155; }
    header h1 { margin:0; font-size:20px; }
    main { max-width:1100px; margin:0 auto; padding:24px; }
    .card { background: var(--card); border:1px solid #334155; border-radius:12px; padding:18px; }

    /* tabs */
    .tab-nav { display:flex; gap:8px; margin-bottom:16px; }
    .tab-btn { cursor:pointer; border:none; border-radius:8px; padding:8px 18px; background:#334155; color:#e2e8f0; font-size:14px; }
    .tab-btn.active { background:var(--accent); color:#fff; }
    .tab-panel { display:none; }
    .tab-panel.active { display:block; }

    h2 { margin-top:0; font-size:16px; }
    label { display:block; font-size:13px; color:var(--muted); margin:12px 0 6px; }
    input[type=file] { color:#e2e8f0; }
    .detect-btn { cursor:pointer; border:none; border-radius:8px; padding:8px 16px; background:var(--accent); color:#fff; font-size:14px; font-weight:600; transition: opacity .2s, box-shadow .2s, background .2s; }
    .detect-btn:disabled { opacity:.45; cursor:not-allowed; background:#475569; }
    .detect-btn.ready { background:#16a34a; box-shadow:0 0 14px rgba(34,197,94,.55); }
    .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
    .muted { color:var(--muted); font-size:12px; }
    .stage { position:relative; display:inline-block; min-width:320px; min-height:180px; max-width:100%; background:#0b1220; border-radius:8px; overflow:hidden; margin-top:12px; }
    .stage img, .stage video { display:block; max-width:100%; max-height:65vh; object-fit:contain; background:#000; }
    .controls { margin-top:12px; padding:12px; background:#0b1220; border:1px solid #334155; border-radius:8px; }
    .results { margin-top:12px; font-size:13px; }
    .results pre { background:#0b1220; border:1px solid #334155; border-radius:8px; padding:10px; overflow:auto; max-height:240px; white-space:pre-wrap; }
    .obj-list { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
    .chip { background:#1e3a8a; color:#bfdbfe; border-radius:999px; padding:2px 10px; font-size:12px; }
    .msg { font-size:13px; margin-top:8px; min-height:18px; }
    .msg.err { color:#fca5a5; }
    .msg.ok { color:#86efac; }

    /* video + result side by side */
    .media-row { display:flex; gap:16px; align-items:stretch; flex-wrap:wrap; margin-top:12px; }
    .media-cell { flex:1 1 45%; min-width:300px; display:flex; flex-direction:column; }
    .media-cell video, .media-cell img { width:100%; max-height:60vh; border-radius:8px; background:#0b1220; object-fit:contain; }
    .media-label { font-size:12px; color:var(--muted); margin-bottom:6px; }
  </style>
</head>
<body>
  <header><h1>🎯 ROI API Test Client</h1></header>
  <main>
    <div class="tab-nav">
      <button class="tab-btn active" type="button" data-tab="video">🎬 Video frame</button>
      <button class="tab-btn" type="button" data-tab="image">🖼 Image</button>
    </div>

    <!-- ============ VIDEO TAB ============ -->
    <section class="card tab-panel active" id="videoPanel">
      <h2>Video frame → ROI</h2>
      <p class="muted">Upload a video, seek to any frame with the player, then click Detect.</p>
      <input type="file" id="videoFile" accept="video/*" />

      <div class="controls" id="videoControls" hidden>
        <div class="row" style="margin-top:4px;">
          <button class="detect-btn" id="videoDetectBtn" disabled>🔍 Detect ROI at current frame</button>
          <span class="muted" id="videoStatus">select a video first</span>
        </div>
      </div>

      <div class="media-row" id="videoStage" hidden>
        <div class="media-cell">
          <div class="media-label">Player @ <span id="videoTime">0.00s</span> / <span id="videoDuration">0.00s</span></div>
          <video id="videoEl" controls preload="metadata"></video>
        </div>
        <div class="media-cell" id="videoResultCell" hidden>
          <div class="media-label">ROI result</div>
          <img id="videoResultImg" alt="annotated ROI" />
        </div>
      </div>

      <div class="results" id="videoResults"></div>
    </section>

    <!-- ============ IMAGE TAB ============ -->
    <section class="card tab-panel" id="imagePanel">
      <h2>Image → ROI</h2>
      <p class="muted">Upload an image and click Detect.</p>
      <input type="file" id="imageFile" accept="image/*" />

      <div class="row controls" style="margin-top:10px;">
        <button class="detect-btn" id="imageDetectBtn" disabled>🔍 Detect ROI</button>
        <span class="muted" id="imageStatus">select a photo first</span>
      </div>

      <div class="stage" id="imageStage" hidden>
        <img id="imageEl" alt="uploaded" />
      </div>

      <div class="results" id="imageResults"></div>
    </section>
  </main>

<script>
const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function setStatus(el, msg) {
  el.textContent = msg;
  console.log("[roi-client]", msg);
}

async function postDetectRender(blob, statusEl) {
  setStatus(statusEl, `sending ${blob.size} bytes to /detect-render …`);
  const r = await fetch("/detect-render", {
    method: "POST",
    body: blob,
    headers: { "Content-Type": blob.type || "image/jpeg" },
  });
  setStatus(statusEl, `received HTTP ${r.status} (${r.statusText})`);
  const text = await r.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!r.ok || data.error) {
    statusEl.textContent = "";
    throw new Error(data.error || `HTTP ${r.status}`);
  }
  setStatus(statusEl, `✓ ${(data.objects || []).length} object(s)`);
  return data;
}

function renderResults(container, data) {
  const objs = data.objects || [];
  const chips = objs.map(o =>
    `<span class="chip">${escapeHtml(o.mark || "?")} · ${escapeHtml(o.type || "roi")} · ` +
    `[${Math.round(o.x1 || 0)}, ${Math.round(o.y1 || 0)}, ${Math.round(o.x2 || 0)}, ${Math.round(o.y2 || 0)}]</span>`
  ).join("");
  container.innerHTML = `
    <div class="obj-list">${chips || '<span class="muted">No objects</span>'}</div>
    <pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>
  `;
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(btn.dataset.tab + "Panel").classList.add("active");
  };
});

// ---------------------------------------------------------------------------
// Video section
// ---------------------------------------------------------------------------
const videoEl = $("videoEl");
const videoStage = $("videoStage");
const videoControls = $("videoControls");
const videoDetectBtn = $("videoDetectBtn");
const videoStatus = $("videoStatus");
const videoResultCell = $("videoResultCell");
const videoResultImg = $("videoResultImg");
let videoId = null;

async function uploadVideo(file) {
  const form = new FormData();
  form.append("video", file);
  const r = await fetch("/upload-video", { method: "POST", body: form });
  const text = await r.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data.video_id;
}

$("videoFile").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  videoId = null;
  videoStage.hidden = true;
  videoResultCell.hidden = true;
  videoDetectBtn.disabled = true;
  videoDetectBtn.classList.remove("ready");
  setStatus(videoStatus, "uploading video …");
  $("videoResults").innerHTML = "";
  try {
    videoId = await uploadVideo(f);
    console.log("[roi-client] uploaded video id=" + videoId);
    videoEl.src = `/video/${videoId}`;
    videoStage.hidden = false;
    videoControls.hidden = false;
    setStatus(videoStatus, "seek to a frame, then click Detect");
  } catch (err) {
    console.error("[roi-client] upload failed:", err);
    setStatus(videoStatus, "upload failed");
    $("videoResults").innerHTML = `<div class="msg err">${escapeHtml(err.message)}</div>`;
  }
};

videoEl.onloadedmetadata = () => {
  $("videoDuration").textContent = videoEl.duration.toFixed(2) + "s";
  videoDetectBtn.disabled = false;
  videoDetectBtn.classList.add("ready");
};

videoEl.ontimeupdate = () => {
  $("videoTime").textContent = videoEl.currentTime.toFixed(2) + "s";
};

videoDetectBtn.onclick = async () => {
  if (!videoId) { setStatus(videoStatus, "no video uploaded"); return; }
  const ts = videoEl.currentTime;
  console.log(`[roi-client] requesting ROI @ ${ts.toFixed(3)}s`);
  setStatus(videoStatus, `requesting ROI @ ${ts.toFixed(2)}s…`);
  try {
    const r = await fetch(`/detect-frame/${videoId}?ts=${ts}`, { method: "POST" });
    const text = await r.text();
    let data;
    try { data = JSON.parse(text); } catch { data = { error: text }; }
    if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
    setStatus(videoStatus, `✓ ${(data.objects || []).length} object(s) @ ${data.ts.toFixed(2)}s`);
    videoResultImg.src = data.annotated_image;
    videoResultCell.hidden = false;
    renderResults($("videoResults"), data);
  } catch (err) {
    console.error("[roi-client] detect failed:", err);
    setStatus(videoStatus, "detect failed");
    $("videoResults").innerHTML = `<div class="msg err">${escapeHtml(err.message)}</div>`;
  }
};

// ---------------------------------------------------------------------------
// Image section
// ---------------------------------------------------------------------------
const imageEl = $("imageEl");
const imageStage = $("imageStage");
const imageDetectBtn = $("imageDetectBtn");
const imageStatus = $("imageStatus");
let imageFile = null;

$("imageFile").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  imageFile = f;
  imageEl.src = URL.createObjectURL(f);
  imageStage.hidden = false;
  imageDetectBtn.disabled = true;
  imageDetectBtn.classList.remove("ready");
  setStatus(imageStatus, "loading image …");
  $("imageResults").innerHTML = "";
};

imageEl.onload = () => {
  imageDetectBtn.disabled = false;
  imageDetectBtn.classList.add("ready");
  setStatus(imageStatus, "click Detect ROI to run the model");
};

imageEl.onerror = (e) => {
  console.error("[roi-client] image error", e);
  setStatus(imageStatus, "error loading image — see browser console");
};

imageDetectBtn.onclick = async () => {
  if (!imageFile) { setStatus(imageStatus, "no image selected"); return; }
  if (!imageEl.complete) { setStatus(imageStatus, "image not loaded yet"); return; }
  setStatus(imageStatus, "sending original image to backend …");
  try {
    const data = await postDetectRender(imageFile, imageStatus);
    imageEl.src = data.annotated_image;
    renderResults($("imageResults"), data);
  } catch (err) {
    console.error("[roi-client] detect failed:", err);
    $("imageResults").innerHTML = `<div class="msg err">${escapeHtml(err.message)}</div>`;
  }
};
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="HTML5 test client for a YOLO/PF ROI API")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind this UI on")
    parser.add_argument("--port", type=int, default=8080, help="port to bind this UI on")
    parser.add_argument("--api-host", default="127.0.0.1", help="upstream ROI API host")
    parser.add_argument("--api-port", type=int, default=8000, help="upstream ROI API port")
    args = parser.parse_args()

    global API_BASE_URL
    API_BASE_URL = f"http://{args.api_host}:{args.api_port}"
    print(f"UI:   http://{args.host}:{args.port}")
    print(f"API:  {API_BASE_URL}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
