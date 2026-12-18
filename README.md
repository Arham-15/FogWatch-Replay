
# FogWatch Replay

FogWatch Replay analyzes road footage using edge-density fog estimation, CLAHE enhancement, YOLO vehicle detection, and ByteTrack tracking. The Stitch frontend is served by the same FastAPI application as the analysis API.

## Requirements and installation

- Python 3.10 or later
- The official `yolo11n.pt` YOLO11n model weights (excluded from the repository) in the repository root, or set `FOGWATCH_MODEL_PATH` to an existing weights file
- AWS credentials and an S3 bucket are optional; analysis and local reports work without them

Create and activate a virtual environment, then install the application:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`imageio-ffmpeg` provides FFmpeg for H.264 MP4 output with fast-start metadata. Alternatively, the API uses `ffmpeg` from `PATH` when available.

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `FOGWATCH_BUCKET` | No | unset | S3 bucket for JSON reports. Without it, reports remain available locally. |
| `FOGWATCH_MODEL_PATH` | No | `<repo>/yolo11n.pt` | YOLO model weights path. |
| `FOGWATCH_DATA_DIR` | No | `<repo>/data` | Parent directory for per-job uploads, outputs, and reports. |
| `FOGWATCH_MAX_UPLOAD_MB` | No | `500` | Maximum accepted upload size in MiB. |

AWS credentials are resolved by the standard Boto3 credential chain (for example, an AWS profile or environment-provided credentials). Do not put credentials in the repository. S3 verification is reported only after `upload_report` successfully reads back and compares the uploaded JSON. `/api/health` reports API availability only; it does not indicate AWS connectivity.

Example optional configuration:

```bash
export FOGWATCH_BUCKET=your-report-bucket
export FOGWATCH_MODEL_PATH=/path/to/yolo11n.pt
export FOGWATCH_MAX_UPLOAD_MB=500
```

## Start and preview the website

From the repository root:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` (or the forwarded port URL in GitHub Codespaces). The root redirects to the approved Stitch frontend at `/stitch-source/code.html`; its images and cinematic hero video assets are served by the same application. API requests use same-origin relative URLs.

Uploads are size- and format-checked, decoded before acceptance, and stored under unique job IDs. Processing runs in a background worker; the browser polls job status and displays an indeterminate processing message because exact progress is not available. Original and enhanced-only outputs are transcoded to H.264 MP4. The legacy combined side-by-side CLI output remains unchanged.

## API

| Method and path | Description |
| --- | --- |
| `GET /api/health` | API health (`{"status":"ok"}`); AWS is checked per report, not here. |
| `POST /api/analyze` | Multipart upload with field `file`; returns `202` and a `job_id`. Reuse an optional `Idempotency-Key` to make repeated submissions idempotent. |
| `GET /api/jobs/{job_id}` | Job status; completed jobs include actual metrics, video URLs, local report URL, and S3 verification status. |
| `GET /api/jobs/{job_id}/videos/original` | Browser-compatible original upload. |
| `GET /api/jobs/{job_id}/videos/enhanced` | Enhanced footage with vehicle boxes and tracking IDs. |
| `GET /api/report/{job_id}` | Download the generated JSON report, including when S3 is unavailable. |

The analysis fields are `fog_score` (0–100), `fog_level`, `edge_density`, `frames_processed`, `total_detections`, and `unique_track_ids`. Distinct track IDs are tracker output and are not guaranteed counts of physical vehicles.

## Testing

Install test tools and run the API tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Run the existing replay CLI against the bundled short clip to exercise the real CV pipeline and preserve its combined output:

```bash
python src/replay.py data/foggy.mp4 outputs/foggy_combined_test.mp4
```

For an end-to-end website check, start the API as above, open `/`, upload a supported road video, and verify that the job completes, both video panels play and seek, the metrics populate, and the report downloads. Confirm S3 upload/readback when valid bucket configuration and AWS credentials are available; otherwise the UI reports that local analysis completed without AWS verification.

The standalone enhancement command remains available:

```bash
python enhance.py --input input.mp4 --output output.mp4
```
