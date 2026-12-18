from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import uuid

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.aws_storage import upload_report
from src.replay import process_video


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "stitch-source"
VIDEO_ASSETS_DIR = PROJECT_ROOT / "video-assets"
DATA_DIR = Path(os.environ.get("FOGWATCH_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
JOBS_DIR = DATA_DIR / "jobs"
ALLOWED_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
MAX_UPLOAD_MB = int(os.environ.get("FOGWATCH_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_REQUEST_OVERHEAD_BYTES = 1024 * 1024
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

if MAX_UPLOAD_MB <= 0:
    raise RuntimeError("FOGWATCH_MAX_UPLOAD_MB must be a positive integer")


@dataclass
class AnalysisJob:
    job_id: str
    status: str
    filename: str
    input_path: Path
    created_at: str
    analysis: dict[str, Any] | None = None
    error: str | None = None
    aws_status: str = "pending"
    aws_object_key: str | None = None
    aws_message: str | None = None


_jobs: dict[str, AnalysisJob] = {}
_idempotency_keys: dict[str, str] = {}
_pending_idempotency_keys: set[str] = set()
_jobs_lock = threading.RLock()

app = FastAPI(title="FogWatch Replay API", version="1.0.0")


class UploadSizeLimitMiddleware:
    def __init__(self, application: Any) -> None:
        self.application = application
        self.max_request_bytes = MAX_UPLOAD_BYTES + MAX_REQUEST_OVERHEAD_BYTES

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] == "/api/analyze" and scope["method"] == "POST":
            headers = dict(scope.get("headers", []))
            content_length = headers.get(b"content-length")
            if content_length is None:
                response = JSONResponse(
                    {"detail": "A Content-Length header is required for video uploads."},
                    status_code=411,
                )
                await response(scope, receive, send)
                return

            try:
                request_bytes = int(content_length)
            except ValueError:
                response = JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
                await response(scope, receive, send)
                return

            if request_bytes > self.max_request_bytes:
                response = JSONResponse(
                    {"detail": f"Upload exceeds the {MAX_UPLOAD_MB} MB limit."},
                    status_code=413,
                )
                await response(scope, receive, send)
                return

        await self.application(scope, receive, send)


app.add_middleware(UploadSizeLimitMiddleware)


def _job_directory(job_id: str) -> Path:
    try:
        canonical_id = str(uuid.UUID(job_id))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=404, detail="Analysis job not found.") from exc

    directory = (JOBS_DIR / canonical_id).resolve()
    if directory.parent != JOBS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return directory


def _get_job(job_id: str) -> AnalysisJob:
    _job_directory(job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return job


def _job_payload(job: AnalysisJob) -> dict[str, Any]:
    result: dict[str, Any] = {
        "job_id": job.job_id,
        "status": job.status,
        "filename": job.filename,
        "created_at": job.created_at,
    }

    if job.status == "failed":
        result["error"] = job.error
    if job.status == "completed":
        result.update(
            {
                "analysis": job.analysis,
                "videos": {
                    "original": f"/api/jobs/{job.job_id}/videos/original",
                    "enhanced": f"/api/jobs/{job.job_id}/videos/enhanced",
                },
                "report_url": f"/api/report/{job.job_id}",
                "aws": {
                    "status": job.aws_status,
                    "verified": job.aws_status == "verified",
                    "object_key": job.aws_object_key,
                    "message": job.aws_message,
                },
            }
        )
    return result


def _validate_video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("The uploaded file is not a readable video.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("The video has invalid dimensions or frame rate.")
        if width * height > 33_554_432:
            raise ValueError("Video dimensions exceed the supported 8K limit.")

        readable, frame = capture.read()
        if not readable or frame is None or frame.size == 0:
            raise ValueError("The video contains no readable frames or uses an unsupported codec.")
    finally:
        capture.release()


def _ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        system_ffmpeg = shutil.which("ffmpeg")
        if system_ffmpeg:
            return system_ffmpeg
        raise RuntimeError(
            "FFmpeg is required to create browser-compatible H.264 videos. "
            "Install the imageio-ffmpeg dependency or add ffmpeg to PATH."
        ) from exc


def _transcode_to_h264(source: Path, destination: Path, preserve_audio: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if preserve_audio:
        command.extend(["-map", "0:a?", "-c:a", "aac", "-b:a", "128k"])
    else:
        command.append("-an")
    command.append(str(destination))

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg video conversion exceeded the one-hour limit.") from exc

    if completed.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        reason = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "Unknown FFmpeg error."
        raise RuntimeError(f"Could not convert video to browser-compatible H.264 MP4: {reason}")


def _write_report(path: Path, report: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, allow_nan=False)
        report_file.write("\n")
    temporary_path.replace(path)


def _run_analysis(job_id: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.status = "processing"

    job_dir = _job_directory(job_id)
    combined_path = job_dir / "combined.mp4"
    enhanced_intermediate_path = job_dir / "enhanced-opencv.mp4"
    original_browser_path = job_dir / "original.mp4"
    enhanced_browser_path = job_dir / "enhanced.mp4"

    try:
        analysis = process_video(
            job.input_path,
            combined_path,
            enhanced_output_path=enhanced_intermediate_path,
        )
        analysis.pop("output_video", None)
        _transcode_to_h264(job.input_path, original_browser_path, preserve_audio=True)
        _transcode_to_h264(enhanced_intermediate_path, enhanced_browser_path)
        for temporary_path in (job.input_path, combined_path, enhanced_intermediate_path):
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as exc:
                LOGGER.warning(
                    "Could not remove temporary processing file for job %s (%s).",
                    job_id,
                    type(exc).__name__,
                )

        aws_status = "not_configured"
        aws_object_key = None
        aws_message = "FOGWATCH_BUCKET is not configured; the local report is available."
        if os.environ.get("FOGWATCH_BUCKET"):
            try:
                aws_object_key = upload_report(analysis)
                aws_status = "verified"
                aws_message = "The report was uploaded to S3 and verified by readback."
            except Exception as exc:
                aws_status = "failed"
                aws_message = "S3 upload or readback verification failed; local analysis is complete."
                LOGGER.warning(
                    "S3 report upload/verification failed for job %s (%s).",
                    job_id,
                    type(exc).__name__,
                )

        report = {
            "job_id": job_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_filename": job.filename,
            "analysis": analysis,
            "aws": {
                "status": aws_status,
                "verified": aws_status == "verified",
                "object_key": aws_object_key,
                "message": aws_message,
            },
        }
        _write_report(job_dir / "report.json", report)

        with _jobs_lock:
            job.analysis = analysis
            job.aws_status = aws_status
            job.aws_object_key = aws_object_key
            job.aws_message = aws_message
            job.status = "completed"
    except Exception as exc:
        LOGGER.exception("Video analysis failed for job %s.", job_id)
        if isinstance(exc, (ValueError, RuntimeError, FileNotFoundError)):
            message = str(exc)
        else:
            message = "Video processing failed. Check the video codec, YOLO weights, and server logs."
        with _jobs_lock:
            job.status = "failed"
            job.error = message


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze", status_code=202)
async def analyze(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> JSONResponse:
    request_key = request.headers.get("Idempotency-Key") or str(uuid.uuid4())
    if not IDEMPOTENCY_KEY_PATTERN.fullmatch(request_key):
        await file.close()
        raise HTTPException(status_code=400, detail="Invalid Idempotency-Key header.")

    duplicate_job: AnalysisJob | None = None
    upload_in_progress = False
    with _jobs_lock:
        previous_job_id = _idempotency_keys.get(request_key)
        if previous_job_id:
            duplicate_job = _jobs[previous_job_id]
        elif request_key in _pending_idempotency_keys:
            upload_in_progress = True
        else:
            _pending_idempotency_keys.add(request_key)
    if duplicate_job is not None:
        await file.close()
        return JSONResponse(status_code=200, content=_job_payload(duplicate_job))
    if upload_in_progress:
        await file.close()
        raise HTTPException(status_code=409, detail="An upload with this idempotency key is already being accepted.")

    job_dir: Path | None = None
    try:
        original_filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(original_filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Unsupported video format. Use MP4, MOV, M4V, WebM, AVI, or MKV.")
        if file.content_type and not (
            file.content_type.startswith("video/") or file.content_type == "application/octet-stream"
        ):
            raise HTTPException(status_code=415, detail="The uploaded content type is not a video.")

        job_id = str(uuid.uuid4())
        job_dir = _job_directory(job_id)
        job_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        temporary_path = job_dir / f"upload{suffix}.part"
        input_path = job_dir / f"upload{suffix}"
        bytes_written = 0

        with temporary_path.open("wb") as uploaded_file:
            while chunk := await file.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {MAX_UPLOAD_MB} MB limit.",
                    )
                await run_in_threadpool(uploaded_file.write, chunk)

        if bytes_written == 0:
            raise HTTPException(status_code=422, detail="The uploaded video is empty.")

        try:
            await run_in_threadpool(_validate_video, temporary_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        temporary_path.replace(input_path)
        safe_filename = "".join(
            character for character in original_filename[:255] if character.isprintable()
        ) or f"upload{suffix}"
        job = AnalysisJob(
            job_id=job_id,
            status="queued",
            filename=safe_filename,
            input_path=input_path,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with _jobs_lock:
            _jobs[job_id] = job
            _idempotency_keys[request_key] = job_id

        background_tasks.add_task(_run_analysis, job_id)
        return JSONResponse(status_code=202, content=_job_payload(job))
    except HTTPException:
        if job_dir is not None:
            shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        if job_dir is not None:
            shutil.rmtree(job_dir, ignore_errors=True)
        LOGGER.exception("Could not accept video upload.")
        raise HTTPException(status_code=500, detail="The server could not store or validate the upload.") from exc
    finally:
        with _jobs_lock:
            _pending_idempotency_keys.discard(request_key)
        await file.close()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    return _job_payload(_get_job(job_id))


@app.get("/api/jobs/{job_id}/videos/{video_kind}")
async def get_job_video(job_id: str, video_kind: str) -> FileResponse:
    if video_kind not in {"original", "enhanced"}:
        raise HTTPException(status_code=404, detail="Video not found.")
    job = _get_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="Video is not ready yet.")

    filename = f"{video_kind}.mp4"
    path = _job_directory(job_id) / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="inline",
    )


@app.get("/api/report/{job_id}")
async def get_report(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="Report is not ready yet.")

    path = _job_directory(job_id) / "report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(
        path,
        media_type="application/json",
        filename=f"fogwatch-report-{job_id}.json",
    )


@app.get("/")
async def frontend() -> RedirectResponse:
    return RedirectResponse("/stitch-source/code.html")


app.mount("/stitch-source", StaticFiles(directory=FRONTEND_DIR), name="stitch-source")
app.mount("/video-assets", StaticFiles(directory=VIDEO_ASSETS_DIR), name="video-assets")
