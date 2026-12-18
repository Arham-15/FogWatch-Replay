from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api


ANALYSIS_RESULT = {
    "fog_score": 63.27,
    "fog_level": "HIGH",
    "edge_density": 1.52,
    "frames_processed": 3,
    "total_detections": 2,
    "unique_track_ids": 1,
}


def create_video(path: Path) -> bytes:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5,
        (64, 48),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4V writer is unavailable in this environment")
    for shade in (40, 100, 160):
        writer.write(np.full((48, 64, 3), shade, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
    with api._jobs_lock:
        api._jobs.clear()
        api._idempotency_keys.clear()
        api._pending_idempotency_keys.clear()
    with TestClient(api.app) as test_client:
        yield test_client
    with api._jobs_lock:
        api._jobs.clear()
        api._idempotency_keys.clear()
        api._pending_idempotency_keys.clear()


def stub_pipeline(monkeypatch, calls):
    def fake_process_video(input_path, output_path, enhanced_output_path=None):
        calls.append(str(input_path))
        Path(output_path).write_bytes(b"combined")
        Path(enhanced_output_path).write_bytes(b"enhanced")
        return ANALYSIS_RESULT.copy()

    def fake_transcode(source, destination, preserve_audio=False):
        Path(destination).write_bytes(Path(source).read_bytes())
        if preserve_audio:
            assert Path(destination).name == "original.mp4"

    monkeypatch.setattr(api, "process_video", fake_process_video)
    monkeypatch.setattr(api, "_transcode_to_h264", fake_transcode)


def upload_video(client, video_bytes, key="test-request-001"):
    return client.post(
        "/api/analyze",
        headers={"Idempotency-Key": key},
        files={"file": ("sample.mp4", video_bytes, "video/mp4")},
    )


def test_health_and_frontend_are_served(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/", follow_redirects=False).status_code == 307
    assert client.get("/stitch-source/code.html").status_code == 200
    assert client.get("/video-assets/FogWatch_Web_1080p.webm").status_code == 200


def test_invalid_uploads_are_rejected(client):
    unsupported = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert unsupported.status_code == 415

    corrupt = client.post(
        "/api/analyze",
        files={"file": ("broken.mp4", b"not an mp4", "video/mp4")},
    )
    assert corrupt.status_code == 422


def test_upload_runs_once_and_serves_analysis_videos_and_report(
    client, tmp_path, monkeypatch
):
    video_bytes = create_video(tmp_path / "sample.mp4")
    calls = []
    stub_pipeline(monkeypatch, calls)
    monkeypatch.delenv("FOGWATCH_BUCKET", raising=False)

    response = upload_video(client, video_bytes)
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    status = client.get(f"/api/jobs/{job_id}")
    assert status.status_code == 200
    result = status.json()
    assert result["status"] == "completed"
    assert result["analysis"] == ANALYSIS_RESULT
    assert result["aws"]["status"] == "not_configured"
    assert result["aws"]["verified"] is False
    assert len(calls) == 1

    duplicate = upload_video(client, video_bytes)
    assert duplicate.status_code == 200
    assert duplicate.json()["job_id"] == job_id
    assert len(calls) == 1

    original = client.get(result["videos"]["original"])
    enhanced = client.get(result["videos"]["enhanced"])
    assert original.status_code == 200
    assert original.headers["content-type"] == "video/mp4"
    assert "inline" in original.headers["content-disposition"]
    assert original.content
    assert enhanced.status_code == 200
    assert enhanced.content == b"enhanced"

    report_response = client.get(result["report_url"])
    assert report_response.status_code == 200
    assert "attachment" in report_response.headers["content-disposition"]
    report = report_response.json()
    assert report["analysis"] == ANALYSIS_RESULT
    assert report["aws"]["status"] == "not_configured"


def test_s3_failure_does_not_discard_local_analysis_or_report(
    client, tmp_path, monkeypatch
):
    video_bytes = create_video(tmp_path / "sample.mp4")
    stub_pipeline(monkeypatch, [])
    monkeypatch.setenv("FOGWATCH_BUCKET", "test-bucket")

    def fail_upload(summary):
        assert summary == ANALYSIS_RESULT
        raise RuntimeError("simulated S3 failure")

    monkeypatch.setattr(api, "upload_report", fail_upload)
    response = upload_video(client, video_bytes, "s3-failure-case")
    assert response.status_code == 202

    job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["analysis"] == ANALYSIS_RESULT
    assert job["aws"]["status"] == "failed"
    assert job["aws"]["verified"] is False
    assert client.get(job["report_url"]).status_code == 200


def test_s3_is_reported_verified_only_after_upload_report_returns(
    client, tmp_path, monkeypatch
):
    video_bytes = create_video(tmp_path / "sample.mp4")
    stub_pipeline(monkeypatch, [])
    monkeypatch.setenv("FOGWATCH_BUCKET", "test-bucket")
    uploaded_summaries = []

    def verified_upload(summary):
        uploaded_summaries.append(summary.copy())
        return "reports/verified.json"

    monkeypatch.setattr(api, "upload_report", verified_upload)
    response = upload_video(client, video_bytes, "s3-success-case")
    job = client.get(f"/api/jobs/{response.json()['job_id']}").json()

    assert job["status"] == "completed"
    assert job["aws"]["status"] == "verified"
    assert job["aws"]["verified"] is True
    assert job["aws"]["object_key"] == "reports/verified.json"
    assert uploaded_summaries == [ANALYSIS_RESULT]


def test_job_file_routes_reject_unknown_ids_and_video_kinds(client):
    assert client.get("/api/jobs/not-a-uuid").status_code == 404
    assert client.get(f"/api/jobs/{'0' * 32}/videos/../../README.md").status_code in {404, 422}
