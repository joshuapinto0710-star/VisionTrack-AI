from src.processing.rtsp import RTSPConnection, validate_rtsp_url


def test_validate_rtsp_url() -> None:
    assert validate_rtsp_url("rtsp://127.0.0.1:8554/traffic")
    assert not validate_rtsp_url("http://example.com")
    assert not validate_rtsp_url("rtsp://")
    assert not validate_rtsp_url("")


def test_rtsp_connection_invalid() -> None:
    conn = RTSPConnection(url="rtsp://127.0.0.1:9999/nope")
    assert not conn.connect(timeout_seconds=1.0)
    assert conn.last_error is not None
    assert not conn.is_connected
