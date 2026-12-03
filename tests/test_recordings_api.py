"""Testes da galeria de gravações e da exportação CSV de eventos."""

import csv
import io
import os
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.camera_manager import CameraManager
from app.config import SystemConfig


def _make_manager(recordings_dir: Path | None = None) -> CameraManager:
    cfg = SystemConfig(source="simulator", width=320, height=240, target_fps=10)
    return CameraManager(cfg, recordings_dir=recordings_dir)


def _make_client(recordings_dir: Path | None = None) -> TestClient:
    return TestClient(create_app(_make_manager(recordings_dir)))


def test_recordings_listing_orders_newest_first_and_includes_timings(tmp_path: Path):
    day_new = tmp_path / "2026-12-02"
    day_new.mkdir()
    video = day_new / "10-00-00-000_movimento.mp4"
    video.write_bytes(b"video-novo")
    timings = day_new / "10-00-00-000_movimento_tempos.csv"
    timings.write_text(
        "quadro;data_hora;tempo_s\r\n1;02/12/2026 10:00:00,000;0,000\r\n",
        encoding="utf-8",
    )

    day_old = tmp_path / "2026-12-01"
    day_old.mkdir()
    old_video = day_old / "09-00-00-000_movimento.avi"
    old_video.write_bytes(b"video-antigo")
    os.utime(old_video, (1_000_000, 1_000_000))
    now = datetime.now(UTC).timestamp()
    os.utime(video, (now, now))
    (day_new / "nota.txt").write_text("não é vídeo", encoding="utf-8")

    res = _make_client(tmp_path).get("/api/recordings")

    assert res.status_code == 200
    data = res.json()["data"]
    assert data["available"] is True
    assert data["total"] == 2
    newest, oldest = data["items"]
    assert newest["path"] == "2026-12-02/10-00-00-000_movimento.mp4"
    assert newest["size_bytes"] == len(b"video-novo")
    assert newest["timings_path"] == "2026-12-02/10-00-00-000_movimento_tempos.csv"
    assert newest["url"] == "/api/recordings/2026-12-02/10-00-00-000_movimento.mp4"
    assert oldest["path"] == "2026-12-01/09-00-00-000_movimento.avi"
    assert oldest["timings_path"] is None


def test_recording_files_are_served_inline_or_as_download(tmp_path: Path):
    folder = tmp_path / "2026-12-02"
    folder.mkdir()
    (folder / "video.mp4").write_bytes(b"conteudo-video")
    (folder / "video_tempos.csv").write_text("quadro;data_hora\r\n", encoding="utf-8")

    client = _make_client(tmp_path)

    video_res = client.get("/api/recordings/2026-12-02/video.mp4")
    assert video_res.status_code == 200
    assert video_res.headers["content-type"].startswith("video/mp4")
    assert "inline" in video_res.headers["content-disposition"]
    assert video_res.content == b"conteudo-video"

    download_res = client.get("/api/recordings/2026-12-02/video.mp4?download=true")
    assert download_res.status_code == 200
    assert "attachment" in download_res.headers["content-disposition"]

    # O CSV de tempos é sempre entregue como anexo.
    csv_res = client.get("/api/recordings/2026-12-02/video_tempos.csv")
    assert csv_res.status_code == 200
    assert csv_res.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv_res.headers["content-disposition"]


def test_recording_resolution_blocks_traversal_and_foreign_extensions(tmp_path: Path):
    recordings = tmp_path / "gravacoes"
    recordings.mkdir()
    (recordings / "ok.mp4").write_bytes(b"ok")
    (recordings / "nota.txt").write_text("nao e video", encoding="utf-8")
    outside = tmp_path / "segredo.mp4"
    outside.write_bytes(b"segredo")

    manager = _make_manager(recordings)

    assert manager.resolve_recording("ok.mp4") == (recordings / "ok.mp4").resolve()
    assert manager.resolve_recording("../segredo.mp4") is None
    assert manager.resolve_recording(str(outside)) is None
    assert manager.resolve_recording("nota.txt") is None

    client = TestClient(create_app(manager))
    assert client.get("/api/recordings/..%2Fsegredo.mp4").status_code == 404
    assert client.get("/api/recordings/nota.txt").status_code == 404


def test_recordings_unavailable_without_directory():
    res = _make_client(None).get("/api/recordings")

    assert res.status_code == 200
    data = res.json()["data"]
    assert data["available"] is False
    assert data["items"] == []


def test_dashboard_has_recordings_gallery_and_event_export():
    res = _make_client(None).get("/")

    assert res.status_code == 200
    assert "Gravações de Movimento" in res.text
    assert 'href="/api/events/export.csv"' in res.text
    assert 'id="recordings-list"' in res.text


def test_events_csv_export_has_bom_headers_and_chronological_rows():
    client = _make_client(None)
    client.post("/api/anomaly", json={"kind": "intrusion", "duration_frames": 2})

    res = client.get("/api/events/export.csv")

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/csv")
    assert "attachment" in res.headers["content-disposition"]
    assert res.content.startswith(b"\xef\xbb\xbf")

    rows = list(csv.reader(io.StringIO(res.content.decode("utf-8-sig")), delimiter=";"))
    assert rows[0] == [
        "id",
        "data_hora",
        "categoria",
        "severidade",
        "mensagem",
        "detalhes",
    ]
    assert len(rows) >= 3
    assert rows[1][2] == "SYSTEM"
    ids = [int(row[0]) for row in rows[1:]]
    assert ids == sorted(ids)
