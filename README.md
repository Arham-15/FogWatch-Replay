![FogWatch Replay — animated illustration of a vehicle tracked on a foggy highway](docs/fogwatch.gif)

# FogWatch Replay

FogWatch Replay helps you review recorded road video when fog obscures lane markings and vehicles. Upload a clip to compare the original with a contrast-enhanced replay, follow tracked vehicles, and download a JSON report.

Built for **AWS Winter Hacks 2026** by a team inspired by winter fog on highways in northern India. The full analysis runs locally on CPU. Amazon S3 is optional.

[Quick start](#quick-start) · [Example results](#example-results) · [How it works](#how-it-works) · [API](#api) · [AWS deployment](#aws-deployment)

## Quick start

Use Python 3.10 or later. Run these commands in Bash from the directory where you keep your projects.

```bash
git clone https://github.com/Arham-15/FogWatch-Replay.git
cd FogWatch-Replay
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`.

Place the official [Ultralytics YOLO11n weights](https://docs.ultralytics.com/models/yolo11/) in the repository root as `yolo11n.pt`. If you already have the weights elsewhere, set `FOGWATCH_MODEL_PATH` to their full path.

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [localhost:8000](http://localhost:8000/) and upload a short road clip. The API accepts MP4, MOV, M4V, AVI, MKV and WebM files up to **500 MiB** by default. The video must be decodable by OpenCV.

Once processing finishes, play both views, seek to the same moment, and download the report. FFmpeg encodes the browser videos as H.264 MP4. The app can use a system installation or the bundled `imageio-ffmpeg` binary.

## Example results

The team recorded these results in one end-to-end test on a foggy road clip.

| Frames processed | Median edge density | Fog score | Fog level | Detections | Distinct track IDs |
| ---: | ---: | ---: | :--- | ---: | ---: |
| 332 | 0.93% | 77.48 / 100 | HIGH | 145 | 4 |

**Why 145 detections but only 4 IDs?** A car visible for 30 frames can contribute 30 detections while keeping one ID. ByteTrack can also lose a vehicle behind fog and assign a new ID when it reappears. Treat the ID count as a tracking summary, not an exact traffic count.

## How it works

```mermaid
flowchart TD
    A[Uploaded video] --> B[Original frames]
    B --> C[Canny edge sampling]
    B --> D[YOLO11n and ByteTrack]
    B --> E[CLAHE contrast enhancement]
    D --> F[Annotated replay]
    E --> F
    C --> G[JSON report]
    D --> G
    G -. Optional .-> H[Amazon S3]
```

- **Fog estimation** — Every 30 frames, [the replay pipeline](src/replay.py) samples a fixed region of the distant road. [The estimator](src/fog.py) measures the percentage of pixels that Canny identifies as edges. Fewer visible edges produce a higher fog score.
- **Vehicle tracking** — [YOLO11n and ByteTrack](src/vehicle_tracker.py) detect and track cars, motorcycles, buses and trucks on the original frames. This keeps the detector input independent of the contrast adjustment.
- **Replay** — [CLAHE](src/enhancement.py) adjusts local contrast on the lightness channel in LAB colour space. The app draws boxes and IDs on the enhanced frames so you can compare them with the original.

<details>
<summary>How to interpret the fog score</summary>

The clear-weather reference is **4.13% edge density**, the median from three clear clips. With density expressed as a percentage, the calculation is `clip(100 × (1 − density / 4.13), 0, 100)`. The replay uses the median of up to five recent samples. The final report uses the median across the entire clip.

| Rule, evaluated in order | Level |
| --- | --- |
| Density ≥ 3.25% | LOW |
| Density > 3.00% and < 3.25% | UNCERTAIN |
| Remaining samples with a score ≥ 60 | HIGH |
| All other samples | MODERATE |

</details>

> **Limitations** — The score measures loss of visible detail. Darkness, camera blur and roads with few markings can also reduce edge density. The score cannot tell you how many metres ahead are visible. This prototype is for reviewing recordings and should never guide driving decisions.

## API

| Method and path | Description |
| --- | --- |
| `GET /api/health` | API health (`{"status":"ok"}`); AWS is checked per report, not here. |
| `POST /api/analyze` | Multipart upload with field `file`; returns `202` and a `job_id`. Reuse an optional `Idempotency-Key` to make repeated submissions idempotent. |
| `GET /api/jobs/{job_id}` | Job status; completed jobs include actual metrics, video URLs, local report URL, and S3 verification status. |
| `GET /api/jobs/{job_id}/videos/original` | Browser-compatible original upload. |
| `GET /api/jobs/{job_id}/videos/enhanced` | Enhanced footage with vehicle boxes and tracking IDs. |
| `GET /api/report/{job_id}` | Download the generated JSON report, including when S3 is unavailable. |

### Submit a clip from the terminal

With the server running, replace `road.mp4` with your own file. Copy the returned `job_id` into the second command.

```bash
curl -F "file=@road.mp4" http://127.0.0.1:8000/api/analyze
JOB_ID="replace-with-returned-id"
curl "http://127.0.0.1:8000/api/jobs/$JOB_ID"
```

Repeat the last command until the status is `completed` or `failed`. For a completed job, download the report.

```bash
curl -f "http://127.0.0.1:8000/api/report/$JOB_ID" -o report.json
```

## AWS deployment

The hackathon deployment used Nginx on Ubuntu EC2 to forward requests to FastAPI. Keep **one Uvicorn worker** because job status lives in process memory. Restarting the service clears job lookups. Plan disk cleanup separately for uploads and generated videos.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `FOGWATCH_BUCKET` | No | unset | S3 bucket for JSON reports. Without it, reports remain available locally. |
| `FOGWATCH_MODEL_PATH` | No | `<repo>/yolo11n.pt` | YOLO model weights path. |
| `FOGWATCH_DATA_DIR` | No | `<repo>/data` | Parent directory for per-job uploads, outputs, and reports. |
| `FOGWATCH_MAX_UPLOAD_MB` | No | `500` | Maximum accepted upload size in MiB. |

To enable S3, set `FOGWATCH_BUCKET` before starting the server. Use an EC2 instance role or a local AWS profile with `s3:PutObject` and `s3:GetObject` on the bucket’s `reports/*` prefix. Keep credentials out of the repository.

[The uploader](src/aws_storage.py) writes a JSON report to `reports/{run_id}.json`, reads it back and compares the contents. Videos stay on the server. If verification fails, the local report remains available.

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

To exercise the computer vision pipeline directly, supply your own video and the model weights. The CLI writes one side-by-side replay and prints the analysis as JSON.

```bash
python -m src.replay road.mp4 outputs/replay.mp4
```

To test contrast enhancement alone, run `python enhance.py --input road.mp4 --output enhanced.mp4`.

## Team

**[Arham Hassan](https://github.com/Arham-15)** (team lead) · Eshal Ali · Arisha Khanam · Alveera Haidari

