from __future__ import annotations

import socket
import threading
import time
import webbrowser

import uvicorn

from backend.config import settings


def open_when_ready() -> None:
    target_host = "127.0.0.1" if settings.host in {"0.0.0.0", "::"} else settings.host
    for _ in range(80):
        try:
            with socket.create_connection((target_host, settings.port), timeout=0.25):
                webbrowser.open(f"http://{target_host}:{settings.port}")
                return
        except OSError:
            time.sleep(0.25)


if __name__ == "__main__":
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("backend.app:app", host=settings.host, port=settings.port, log_level="info")
