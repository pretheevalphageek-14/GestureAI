"""Production desktop launcher for GestureAI Command Center."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

try:
    import uvicorn
    from src.api.server import create_app
    from src.dashboard.app_state import CommandCenterService
    from src.platform import configure_production_logging, get_runtime_paths
except Exception:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    crash_dir = Path(local_app) / "GestureAI" / "logs"
    crash_dir.mkdir(parents=True, exist_ok=True)
    (crash_dir / "startup_crash.log").write_text(traceback.format_exc(), encoding="utf-8")
    raise

logger = logging.getLogger("gestureai.launcher")


def find_available_port(host: str = "127.0.0.1", start_port: int = 8000, span: int = 20) -> int:
    """Find the first free TCP port starting at start_port."""
    for port in range(start_port, start_port + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex((host, port)) != 0:
                return port
    return start_port


def _open_browser_when_ready(url: str, delay_sec: float = 1.2) -> None:
    time.sleep(delay_sec)
    try:
        webbrowser.open(url)
    except Exception as exc:
        logger.warning("Could not open default browser automatically: %s", exc)


def main() -> None:
    paths = get_runtime_paths()
    configure_production_logging(paths.logs_dir)
    logger.info("Starting GestureAI Desktop (frozen=%s, data_root=%s)", paths.is_frozen, paths.data_root)

    service = CommandCenterService()
    app = create_app(service)

    host = "127.0.0.1"
    port = find_available_port(host=host, start_port=8000)
    url = f"http://{host}:{port}"
    logger.info("Launching Command Center UI at %s", url)

    threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    try:
        uvicorn.run(app, host=host, port=port, log_level="info", log_config=None)
    finally:
        service.live_runner.stop()
        service.gesture_os.safety.master_disable()
        service.isl_pipeline.stop_speech()
        logger.info("GestureAI Desktop shut down cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        crash_dir = Path(local_app) / "GestureAI" / "logs"
        crash_dir.mkdir(parents=True, exist_ok=True)
        (crash_dir / "startup_crash.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
