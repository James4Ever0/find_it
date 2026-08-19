# Find it

Step-1 demo for the **Find it** project: a basic
video upload + catalogue service.

- **Backend:** Python + FastAPI (this repo's venv, Python 3.11; works on 3.10+)
- **Media probing:** `ffprobe` (from ffmpeg) detects **fps** and whether the video
  **has audio**, plus duration / resolution / container.
- **Front-end:** single HTML5 page — pick a video, preview it, **rotate** / **mirror**
  it (display-only CSS transforms; the stored file is untouched), fill in the
  metadata entries, and browse/sort the library.

## Metadata entries (per video)

| field        | rule                                                        |
|--------------|-------------------------------------------------------------|
| `name`       | optional — may be left blank                                |
| `location`   | required — pick an existing place (autocomplete) or type new |
| `record_time`| defaults to "now", or set manually                          |

`upload_time` is set by the server automatically.

## Setup & launch

```bash
# from this directory (uses the repo venv at ../.venv)
./setup.sh     # checks ffmpeg, installs deps via uv pip
./launch.sh    # serves on http://localhost:8090
```

Or manually:

```bash
source ../.venv/bin/activate
uv pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8090
```

Then open <http://localhost:8090>. Interactive API docs: <http://localhost:8090/docs>.

## API

| method   | path                | purpose                                        |
|----------|---------------------|------------------------------------------------|
| `POST`   | `/probe`            | probe fps/audio **without** storing the file   |
| `POST`   | `/videos`           | upload video + metadata, store to disk         |
| `GET`    | `/videos`           | list all; `?sort_by=location\|upload_time\|name\|record_time&order=asc\|desc` |
| `GET`    | `/videos/{id}`      | one video's metadata + properties              |
| `GET`    | `/media/{id}`       | stream the raw video (for `<video>` preview)   |
| `GET`    | `/locations`        | distinct known locations (autocomplete)        |
| `DELETE` | `/videos/{id}`      | remove from disk + catalogue                   |

## Storage layout

```
video_upload_demo/
├── main.py            # FastAPI app (self-contained: ffprobe + sqlite)
├── requirements.txt
├── setup.sh / launch.sh
├── static/index.html  # front-end
├── uploads/           # stored video files (created at runtime)
└── videos.db          # sqlite metadata catalogue (created at runtime)
```

> Note: rotation/mirroring are client-side display transforms only. If you later
> need the transforms baked into the file, add an `ffmpeg` transpose/hflip pass
> at upload time.
