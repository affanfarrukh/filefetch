"""Native Windows desktop entry point for FileFetch (FastAPI + pywebview Edge WebView2)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path

import requests
import uvicorn

# Ensure project root is on sys.path (especially when running under Windows Embeddable Python)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.server import create_app
from src.config import APP_NAME, get_data_dir
from src.windows_utils import normalize_folder_input


def _configure_windowless_logging() -> None:
    """Under pythonw.exe, stdout/stderr are None; redirect them to a local log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log_path = get_data_dir() / "desktop.log"
        log_file = log_path.open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file
    except Exception:
        devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull


def find_free_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class DesktopBridge:
    """JS-to-Python bridge exposed as window.pywebview.api in Edge WebView2."""

    def __init__(self) -> None:
        self._window = None

    def attach_window(self, window) -> None:
        self._window = window

    def pick_folder(self, initial_dir: str = "") -> str | None:
        """Open the native Windows Explorer folder picker owned directly by the desktop window."""
        import webview

        if self._window is None:
            return None

        start = normalize_folder_input(initial_dir) or Path.home()
        dialog_type = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
        if dialog_type is None:
            dialog_type = getattr(webview, "FOLDER_DIALOG")

        result = self._window.create_file_dialog(
            dialog_type,
            directory=str(start),
            allow_multiple=False,
        )
        if not result:
            return None
        chosen = result[0] if isinstance(result, (list, tuple)) else str(result)
        return str(Path(chosen)) if chosen else None


def wait_for_server(url: str, timeout_seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            resp = requests.get(f"{url}/api/health", timeout=0.5)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.15)
    return False


def _set_windows_app_id() -> None:
    """Assign a dedicated Windows AppUserModelID so the taskbar uses our custom app icon."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "FileFetch.Desktop.1"
            )
        except Exception:
            pass


def main(*, auto_close_after_load: bool = False) -> None:
    import webview

    _configure_windowless_logging()
    _set_windows_app_id()

    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    if not (dist_dir / "index.html").is_file():
        print(
            "Frontend production build not found at frontend/dist/index.html.\n"
            "Run 'cd frontend && npm install && npm run build' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    icon_ico = PROJECT_ROOT / "assets" / "app_icon.ico"
    icon_png = PROJECT_ROOT / "assets" / "app_icon.png"
    icon_path = str(icon_ico) if icon_ico.is_file() else (str(icon_png) if icon_png.is_file() else None)

    port = find_free_localhost_port()
    base_url = f"http://127.0.0.1:{port}"
    fastapi_app = create_app(frontend_dist_dir=dist_dir)

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not wait_for_server(base_url):
        server.should_exit = True
        print("FileFetch backend failed to start on localhost.", file=sys.stderr)
        sys.exit(1)

    bridge = DesktopBridge()
    window = webview.create_window(
        APP_NAME,
        url=base_url,
        width=1240,
        height=820,
        min_size=(920, 620),
        js_api=bridge,
        text_select=True,
    )
    bridge.attach_window(window)

    def on_closed() -> None:
        server.should_exit = True

    window.events.closed += on_closed

    if auto_close_after_load:
        def on_loaded() -> None:
            time.sleep(0.5)
            window.destroy()

        window.events.loaded += on_loaded

    try:
        gui_backend = "edgechromium" if os.name == "nt" else None
        # pywebview applies icon_path natively on the WinForms UI thread
        webview.start(gui=gui_backend, debug=False, icon=icon_path)
    finally:
        server.should_exit = True
        server_thread.join(timeout=2.0)


if __name__ == "__main__":
    main(auto_close_after_load=("--smoke-test" in sys.argv))
