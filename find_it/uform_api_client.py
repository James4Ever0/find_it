#!/usr/bin/env python3
"""Standalone HTML5 test client for FastSAM + UForm ROI search.

Usage:
    python uform_api_client.py --host 127.0.0.1 --port 8080 \
        --roi-host 127.0.0.1 --roi-port 8000 \
        --uform-host 127.0.0.1 --uform-port 8001

The script serves a web UI that lets you:
  * upload a video, scrub to a frame, run FastSAM /detect
  * upload an image and run FastSAM /detect
  * embed every detected ROI with UForm /embed/image
  * type a text query, embed it with UForm /embed/text
  * rank ROIs by numpy cosine similarity — nothing is stored to any database.

All upstream requests are proxied through this script.
"""

from __future__ import annotations

import argparse

import requests
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse

app = FastAPI(title="UForm ROI search test client")

ROI_API_BASE_URL: str = "http://127.0.0.1:8000"
UFORM_API_BASE_URL: str = "http://127.0.0.1:8001"


def _proxy(method: str, upstream_url: str, body: bytes, content_type: str) -> Response:
    try:
        if method.upper() == "GET":
            upstream = requests.get(upstream_url, timeout=30)
        else:
            upstream = requests.post(
                upstream_url,
                data=body,
                headers={"Content-Type": content_type},
                timeout=120,
            )
        upstream.raise_for_status()
        return Response(
            content=upstream.content,
            media_type=upstream.headers.get("content-type", "application/json"),
            status_code=upstream.status_code,
        )
    except requests.exceptions.ConnectionError as exc:
        return Response(
            content=f'{{"error": "cannot reach API at {upstream_url}: {exc}"}}',
            media_type="application/json",
            status_code=502,
        )
    except requests.exceptions.RequestException as exc:
        return Response(
            content=f'{{"error": "upstream error: {exc}"}}',
            media_type="application/json",
            status_code=502,
        )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.post("/detect")
async def proxy_detect(request: Request) -> Response:
    body = await request.body()
    content_type = request.headers.get("content-type", "image/jpeg")
    return _proxy("POST", f"{ROI_API_BASE_URL}/detect", body, content_type)


@app.post("/embed/image")
async def proxy_embed_image(request: Request) -> Response:
    body = await request.body()
    content_type = request.headers.get("content-type", "multipart/form-data")
    return _proxy("POST", f"{UFORM_API_BASE_URL}/embed/image", body, content_type)


@app.post("/embed/text")
async def proxy_embed_text(request: Request) -> Response:
    body = await request.body()
    content_type = request.headers.get("content-type", "application/json")
    return _proxy("POST", f"{UFORM_API_BASE_URL}/embed/text", body, content_type)


INDEX_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>UForm ROI Search Test Client</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --accent:#2563eb; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, sans-serif; background: var(--bg); color:#e2e8f0; line-height:1.5; }
    header { padding:16px 24px; border-bottom:1px solid #334155; }
    header h1 { margin:0; font-size:20px; }
    main { max-width:1100px; margin:0 auto; padding:24px; }
    .card { background: var(--card); border:1px solid #334155; border-radius:12px; padding:18px; margin-bottom:24px; }
    h2 { margin-top:0; font-size:16px; }
    label { display:block; font-size:13px; color:var(--muted); margin:12px 0 6px; }
    input[type=range] { width:100%; }
    input[type=file] { color:#e2e8f0; }
    input[type=text] {
      width:100%; padding:8px 10px; border-radius:8px; border:1px solid #475569;
      background:#0b1220; color:#e2e8f0;
    }
    button { cursor:pointer; border:none; border-radius:8px; padding:8px 14px; background:var(--accent); color:#fff; font-size:14px; }
    button.ghost { background:#334155; }
    button:disabled { opacity:.5; cursor:not-allowed; }
    .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
    .muted { color:var(--muted); font-size:12px; }
    .stage { position:relative; display:inline-block; max-width:100%; background:#0b1220; border-radius:8px; overflow:hidden; }
    .stage img, .stage video { display:block; max-width:100%; max-height:55vh; }
    .stage canvas { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
    .controls { margin-top:12px; }
    .results { margin-top:12px; font-size:13px; }
    .results pre { background:#0b1220; border:1px solid #334155; border-radius:8px; padding:10px; overflow:auto; max-height:240px; white-space:pre-wrap; }
    .obj-list { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
    .chip { background:#1e3a8a; color:#bfdbfe; border-radius:999px; padding:2px 10px; font-size:12px; }
    .search-result { display:flex; gap:12px; align-items:center; background:#0b1220; border:1px solid #334155; border-radius:8px; padding:8px; margin-bottom:6px; }
    .search-result img { width:64px; height:64px; object-fit:cover; border-radius:6px; background:#1e293b; }
    .msg { font-size:13px; margin-top:8px; min-height:18px; }
    .msg.err { color:#fca5a5; }
    .msg.ok { color:#86efac; }
  </style>
</head>
<body>
  <header><h1>🔍 UForm ROI Search Test Client</h1></header>
  <main>
    <section class="card">
      <h2>1. Pick a video frame or image</h2>
      <div class="row">
        <div>
          <label for="videoFile">Upload video</label>
          <input type="file" id="videoFile" accept="video/*" />
        </div>
        <div>
          <label for="imageFile">Upload image</label>
          <input type="file" id="imageFile" accept="image/*" />
        </div>
      </div>

      <div class="controls" id="videoControls" hidden>
        <label for="videoSeek">Frame position: <span id="videoTime">0.00s</span> / <span id="videoDuration">0.00s</span></label>
        <input type="range" id="videoSeek" min="0" max="1" step="0.001" value="0" />
      </div>

      <div class="stage" id="mediaStage" hidden>
        <video id="mediaVideo" crossorigin="anonymous" playsinline muted preload="metadata" hidden></video>
        <img id="mediaImage" alt="uploaded" hidden />
        <canvas id="overlayCanvas"></canvas>
      </div>

      <div class="row controls" style="margin-top:10px;">
        <button id="detectBtn" disabled>🎯 Detect ROIs</button>
        <button id="embedBtn" disabled>📊 Embed all ROIs</button>
        <span class="muted" id="status"></span>
      </div>

      <div class="results" id="detectResults"></div>
    </section>

    <section class="card">
      <h2>2. Search ROIs by text</h2>
      <div class="row" style="gap:8px;">
        <input type="text" id="query" placeholder="type a phrase, e.g. red cup on desk" style="flex:1;" />
        <button id="searchBtn" disabled>🔎 Search</button>
      </div>
      <div class="results" id="searchResults"></div>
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

let detectData = null;          // last /detect response
let roiEmbeddings = [];         // {mark, type, box, embedding, cropBlobUrl}
let currentMode = null;         // 'video' | 'image'
let currentFrameCanvas = null;  // offscreen canvas of the current frame/image

// ---------------------------------------------------------------------------
// Media loading
// ---------------------------------------------------------------------------
const mediaVideo = $("mediaVideo");
const mediaImage = $("mediaImage");
const mediaStage = $("mediaStage");
const overlayCanvas = $("overlayCanvas");

function resetAll() {
  detectData = null;
  roiEmbeddings = [];
  currentFrameCanvas = null;
  $("detectBtn").disabled = true;
  $("embedBtn").disabled = true;
  $("searchBtn").disabled = true;
  $("detectResults").innerHTML = "";
  $("searchResults").innerHTML = "";
  $("status").textContent = "";
  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

$("videoFile").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  resetAll();
  currentMode = "video";
  mediaVideo.hidden = false;
  mediaImage.hidden = true;
  mediaVideo.src = URL.createObjectURL(f);
  mediaVideo.load();
  mediaStage.hidden = false;
  $("videoControls").hidden = false;
};

mediaVideo.onloadedmetadata = () => {
  $("videoDuration").textContent = mediaVideo.duration.toFixed(2) + "s";
  $("videoSeek").max = mediaVideo.duration;
  $("videoSeek").value = 0;
  mediaVideo.currentTime = 0;
};

mediaVideo.ontimeupdate = () => {
  $("videoTime").textContent = mediaVideo.currentTime.toFixed(2) + "s";
  $("videoSeek").value = mediaVideo.currentTime;
};

$("videoSeek").oninput = () => {
  mediaVideo.currentTime = parseFloat($("videoSeek").value);
};

$("imageFile").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  resetAll();
  currentMode = "image";
  mediaVideo.hidden = true;
  mediaImage.hidden = false;
  mediaImage.src = URL.createObjectURL(f);
  mediaStage.hidden = false;
  $("videoControls").hidden = true;
};

mediaImage.onload = () => {
  syncOverlay();
  $("detectBtn").disabled = false;
};

mediaVideo.onloadeddata = () => {
  syncOverlay();
  $("detectBtn").disabled = false;
};

function syncOverlay() {
  const el = currentMode === "video" ? mediaVideo : mediaImage;
  const w = currentMode === "video" ? mediaVideo.videoWidth : mediaImage.naturalWidth;
  const h = currentMode === "video" ? mediaVideo.videoHeight : mediaImage.naturalHeight;
  overlayCanvas.width = w;
  overlayCanvas.height = h;
  // The CSS sizes the canvas to 100% of the stage via absolute positioning.
}

function getCurrentFrameCanvas() {
  if (currentFrameCanvas) return currentFrameCanvas;
  const el = currentMode === "video" ? mediaVideo : mediaImage;
  const w = currentMode === "video" ? mediaVideo.videoWidth : mediaImage.naturalWidth;
  const h = currentMode === "video" ? mediaVideo.videoHeight : mediaImage.naturalHeight;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.drawImage(el, 0, 0, w, h);
  currentFrameCanvas = c;
  return c;
}

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------
async function postDetect(blob) {
  const r = await fetch("/detect", { method: "POST", body: blob, headers: { "Content-Type": "image/jpeg" } });
  const text = await r.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

function drawBoxes(objects) {
  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (!objects || !objects.length) return;
  objects.forEach((obj, i) => {
    const x1 = obj.x1 ?? obj.box_xyxy?.[0] ?? 0;
    const y1 = obj.y1 ?? obj.box_xyxy?.[1] ?? 0;
    const x2 = obj.x2 ?? obj.box_xyxy?.[2] ?? 0;
    const y2 = obj.y2 ?? obj.box_xyxy?.[3] ?? 0;
    const hue = (i * 47) % 360;
    ctx.strokeStyle = `hsl(${hue}, 80%, 60%)`;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = `hsl(${hue}, 80%, 40%)`;
    const label = `${obj.mark || i} · ${obj.type || "roi"}`;
    ctx.font = "12px system-ui";
    const tw = ctx.measureText(label).width;
    ctx.fillRect(x1, y1 - 16, tw + 8, 16);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x1 + 4, y1 - 4);
  });
}

function renderDetectResults(data) {
  const objs = data.objects || [];
  const chips = objs.map(o =>
    `<span class="chip">${escapeHtml(o.mark || "?")} · ${escapeHtml(o.type || "roi")} · ` +
    `[${Math.round(o.x1 || 0)}, ${Math.round(o.y1 || 0)}, ${Math.round(o.x2 || 0)}, ${Math.round(o.y2 || 0)}]</span>`
  ).join("");
  $("detectResults").innerHTML = `
    <div class="obj-list">${chips || "<span class=\"muted\">No objects</span>"}</div>
    <pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>
  `;
}

$("detectBtn").onclick = async () => {
  if (!currentMode) return;
  syncOverlay();
  const c = getCurrentFrameCanvas();
  $("status").textContent = "Detecting ROIs …";
  try {
    const blob = await new Promise((res, rej) => c.toBlob(res, "image/jpeg", 0.92) || rej("toBlob failed"));
    detectData = await postDetect(blob);
    drawBoxes(detectData.objects);
    renderDetectResults(detectData);
    $("embedBtn").disabled = !(detectData.objects || []).length;
    $("status").textContent = `✓ ${(detectData.objects || []).length} ROI(s)`;
  } catch (err) {
    $("status").textContent = "";
    $("detectResults").innerHTML = `<div class="msg err">${escapeHtml(err.message)}</div>`;
  }
};

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
async function postEmbedImage(blob) {
  const fd = new FormData();
  fd.append("image", blob, "crop.jpg");
  const r = await fetch("/embed/image", { method: "POST", body: fd });
  const text = await r.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data.embedding;
}

async function postEmbedText(text) {
  const r = await fetch("/embed/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await r.json();
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data.embedding;
}

function cropBox(box) {
  const c = getCurrentFrameCanvas();
  const out = document.createElement("canvas");
  const x1 = Math.max(0, Math.floor(box.x1 ?? box.box_xyxy?.[0] ?? 0));
  const y1 = Math.max(0, Math.floor(box.y1 ?? box.box_xyxy?.[1] ?? 0));
  const x2 = Math.min(c.width, Math.ceil(box.x2 ?? box.box_xyxy?.[2] ?? 0));
  const y2 = Math.min(c.height, Math.ceil(box.y2 ?? box.box_xyxy?.[3] ?? 0));
  out.width = Math.max(1, x2 - x1);
  out.height = Math.max(1, y2 - y1);
  out.getContext("2d").drawImage(c, x1, y1, out.width, out.height, 0, 0, out.width, out.height);
  return { canvas: out, x1, y1, x2, y2 };
}

$("embedBtn").onclick = async () => {
  if (!detectData || !detectData.objects) return;
  $("status").textContent = "Embedding ROIs …";
  roiEmbeddings = [];
  try {
    for (const obj of detectData.objects) {
      const { canvas, x1, y1, x2, y2 } = cropBox(obj);
      const blob = await new Promise((res, rej) => canvas.toBlob(res, "image/jpeg", 0.92) || rej("toBlob failed"));
      const embedding = await postEmbedImage(blob);
      roiEmbeddings.push({
        mark: obj.mark,
        type: obj.type || "roi",
        box: { x1, y1, x2, y2 },
        embedding,
        cropUrl: canvas.toDataURL("image/jpeg", 0.92),
      });
    }
    $("searchBtn").disabled = false;
    $("status").textContent = `✓ embedded ${roiEmbeddings.length} ROI(s)`;
  } catch (err) {
    $("status").textContent = "";
    $("detectResults").innerHTML += `<div class="msg err">Embedding failed: ${escapeHtml(err.message)}</div>`;
  }
};

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
function cosineSimilarity(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

$("searchBtn").onclick = async () => {
  const q = $("query").value.trim();
  if (!q || !roiEmbeddings.length) return;
  $("searchResults").innerHTML = "<span class=\"muted\">Embedding query …</span>";
  try {
    const qemb = await postEmbedText(q);
    const ranked = roiEmbeddings
      .map((r) => ({ ...r, similarity: cosineSimilarity(qemb, r.embedding) }))
      .sort((a, b) => b.similarity - a.similarity);

    // Highlight top result on the overlay.
    drawBoxes(detectData.objects);
    const top = ranked[0];
    if (top) {
      const ctx = overlayCanvas.getContext("2d");
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 3;
      ctx.strokeRect(top.box.x1, top.box.y1, top.box.x2 - top.box.x1, top.box.y2 - top.box.y1);
    }

    $("searchResults").innerHTML = ranked.map((r) => `
      <div class="search-result">
        <img src="${r.cropUrl}" alt="" />
        <div style="flex:1;">
          <div><strong>${escapeHtml(r.mark || "?")} · ${escapeHtml(r.type)}</strong> · similarity <b>${r.similarity.toFixed(4)}</b></div>
          <div class="muted">box: [${r.box.x1}, ${r.box.y1}, ${r.box.x2}, ${r.box.y2}]</div>
        </div>
      </div>
    `).join("");
  } catch (err) {
    $("searchResults").innerHTML = `<div class="msg err">Search failed: ${escapeHtml(err.message)}</div>`;
  }
};

$("query").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !$("searchBtn").disabled) $("searchBtn").click();
});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="HTML5 test client for FastSAM + UForm ROI search")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind this UI on")
    parser.add_argument("--port", type=int, default=8080, help="port to bind this UI on")
    parser.add_argument("--roi-host", default="127.0.0.1", help="upstream ROI (FastSAM/YOLO) API host")
    parser.add_argument("--roi-port", type=int, default=8000, help="upstream ROI API port")
    parser.add_argument("--uform-host", default="127.0.0.1", help="upstream UForm embedding API host")
    parser.add_argument("--uform-port", type=int, default=8001, help="upstream UForm API port")
    args = parser.parse_args()

    global ROI_API_BASE_URL, UFORM_API_BASE_URL
    ROI_API_BASE_URL = f"http://{args.roi_host}:{args.roi_port}"
    UFORM_API_BASE_URL = f"http://{args.uform_host}:{args.uform_port}"
    print(f"UI:    http://{args.host}:{args.port}")
    print(f"ROI:   {ROI_API_BASE_URL}")
    print(f"UForm: {UFORM_API_BASE_URL}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
