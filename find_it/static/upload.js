const $ = (id) => document.getElementById(id);

let stageId = null;
let rotation = 0;
let mirrored = false;
let duration = 0;

function currentTs() { return parseFloat($("seek").value || "0"); }

function controlsEnabled(on) {
  ["seek","rotL","rotR","mirror"].forEach(id => $(id).disabled = !on);
}

function refreshPreview() {
  if (!stageId) return;
  const url = `/stage/${stageId}/preview`
    + `?rotation=${encodeURIComponent(rotation)}`
    + `&mirror=${mirrored ? 1 : 0}`
    + `&ts=${currentTs()}`;
  $("preview").src = url;
  $("preview").hidden = false;
  $("previewHint").hidden = true;
  $("resetX").hidden = false;
  $("seekTime").hidden = false;
}

function resetForm() {
  stageId = null;
  rotation = 0;
  mirrored = false;
  duration = 0;
  $("file").value = "";
  $("name").value = "";
  $("location").value = "";
  $("preview").src = "";
  $("preview").hidden = true;
  $("previewHint").hidden = false;
  $("resetX").hidden = true;
  $("seekTime").hidden = true;
  $("detected").textContent = "";
  $("seek").max = 1;
  $("seek").value = 0.5;
  $("seek").disabled = true;
  updateSeekLabel();
  controlsEnabled(false);
  $("uploadBtn").disabled = true;
}

function updateSeekLabel() {
  $("seekLabel").textContent = currentTs().toFixed(1) + "s";
  if (!stageId) $("seekTime").hidden = true;
}

// Click the preview area to open the file picker (allows re-selecting after a failed staging).
$("previewWrap").onclick = (e) => {
  if (e.target.closest("#resetX")) return;
  $("file").click();
};

async function stageFile(file) {
  if (!file) return;
  // Assign the dropped/selected file to the hidden input so upload can read it.
  const dt = new DataTransfer();
  dt.items.add(file);
  $("file").files = dt.files;

  // Keep the reset button hidden until a video is successfully staged.
  $("resetX").hidden = true;
  $("detected").textContent = "Staging + probing on backend…";
  try {
    const fd = new FormData();
    fd.append("file", file);
    const r = await fetch("/stage", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const p = await r.json();
    stageId = p.stage_id;
    duration = p.duration || 0;
    $("seek").max = Math.max(duration, 0.5);
    $("seek").value = Math.min(0.5, duration);
    updateSeekLabel();
    $("detected").innerHTML =
      `fps: <b>${p.fps ?? "?"}</b> · audio: <b>${p.has_audio ? "yes" : "no"}</b> · ` +
      `${p.width ?? "?"}×${p.height ?? "?"} · duration: <b>${p.duration ?? "?"}s</b> · ${p.container ?? ""}`;
    controlsEnabled(true);
    $("uploadBtn").disabled = false;
    refreshPreview();
  } catch (err) {
    $("detected").innerHTML = `<span style="color:#fca5a5">stage failed: ${err.message}</span>`;
    $("file").value = "";
    $("seekTime").hidden = true;
  }
}

$("file").addEventListener("change", async (e) => {
  await stageFile(e.target.files[0]);
});

// Drag-and-drop on the preview area.
$("previewWrap").addEventListener("dragover", (e) => {
  e.preventDefault();
  e.stopPropagation();
  $("previewWrap").classList.add("drag-over");
});
$("previewWrap").addEventListener("dragleave", (e) => {
  e.preventDefault();
  e.stopPropagation();
  $("previewWrap").classList.remove("drag-over");
});
$("previewWrap").addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  $("previewWrap").classList.remove("drag-over");
  const files = e.dataTransfer.files;
  if (files.length) stageFile(files[0]);
});

$("rotL").onclick   = () => { rotation -= 90; refreshPreview(); };
$("rotR").onclick   = () => { rotation += 90; refreshPreview(); };
$("mirror").onclick = () => { mirrored = !mirrored; refreshPreview(); };
$("resetX").onclick = resetForm;

$("seek").addEventListener("input", () => { updateSeekLabel(); refreshPreview(); });

function setNow() {
  const d = new Date();
  d.setSeconds(0, 0);
  const local = new Date(d.getTime() - d.getTimezoneOffset() * 60000);
  $("record_time").value = local.toISOString().slice(0, 16);
}
$("nowBtn").onclick = setNow;

$("uploadBtn").onclick = async () => {
  const f = $("file").files[0];
  const location = $("location").value.trim();
  const msg = $("upMsg");
  if (!f) { msg.className = "msg err"; msg.textContent = "choose a file first"; return; }
  if (!location) { msg.className = "msg err"; msg.textContent = "location is required"; return; }

  const fd = new FormData();
  fd.append("file", f);
  fd.append("name", $("name").value.trim());
  fd.append("location", location);
  if ($("record_time").value) fd.append("record_time", new Date($("record_time").value).toISOString());
  fd.append("rotation", String(rotation));
  fd.append("mirror", mirrored ? "1" : "0");
  if (stageId) fd.append("stage_id", stageId);

  msg.className = "msg"; msg.textContent = "Uploading…";
  $("uploadBtn").disabled = true;
  try {
    const r = await fetch("/videos", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    msg.className = "msg ok"; msg.textContent = "Uploaded ✓";
    setTimeout(() => { window.location.href = "/"; }, 600);
  } catch (err) {
    msg.className = "msg err"; msg.textContent = "upload failed: " + err.message;
    $("uploadBtn").disabled = false;
  }
};

async function loadLocations() {
  try {
    const r = await fetch("/locations");
    const places = await r.json();
    $("locations").innerHTML = places.map(p => `<option value="${p}">`).join("");
  } catch (err) {
    // ignore
  }
}

setNow();
loadLocations();
