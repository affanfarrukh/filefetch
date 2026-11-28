"""Windows-first helpers for local folder browsing and opening original documents."""

from __future__ import annotations

import os
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from src.config import (
    SUPPORTED_EXTENSIONS,
    get_configured_ollama_dir,
    get_configured_ollama_models_dir,
    is_subpath,
    save_configured_ollama_dir,
    save_configured_ollama_models_dir,
)

_PICKER_LOCK = threading.Lock()


def normalize_folder_input(raw_path: str | None) -> Path | None:
    """Clean a user-pasted folder path (including Windows 'Copy as path' quotes)."""
    cleaned = (raw_path or "").strip().strip('"').strip("'").strip()
    if not cleaned:
        return None
    try:
        candidate = Path(cleaned).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
    except OSError:
        return None
    return None


def list_windows_drives() -> list[str]:
    """Return available drive roots on Windows (e.g., ['C:\\\\', 'D:\\\\']), or ['/'] elsewhere."""
    if os.name != "nt":
        return ["/"]
    return [f"{letter}:\\" for letter in string.ascii_uppercase if os.path.exists(f"{letter}:\\")]


def list_quick_access_folders() -> list[tuple[str, str]]:
    """Return common existing user folders for one-click navigation."""
    home = Path.home()
    candidates = [
        ("Home", home),
        ("Desktop", home / "Desktop"),
        ("Documents", home / "Documents"),
        ("Downloads", home / "Downloads"),
    ]
    return [(label, str(p)) for label, p in candidates if p.is_dir()]


def list_subfolders(folder: Path) -> tuple[list[Path], int, str | None]:
    """List readable child folders and count supported files directly inside folder."""
    subfolders: list[Path] = []
    supported_file_count = 0
    try:
        with os.scandir(folder) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or name.startswith("$"):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        subfolders.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
                            supported_file_count += 1
                except OSError:
                    continue
    except PermissionError:
        return [], 0, "Access denied for this folder."
    except OSError as exc:
        return [], 0, f"Cannot read folder ({exc})."

    subfolders.sort(key=lambda p: p.name.lower())
    return subfolders, supported_file_count, None


def is_default_windows_desktop() -> bool:
    """Return True when running on the user's interactive Windows 'Default' desktop."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        import ctypes.wintypes as wt

        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        u32.GetThreadDesktop.argtypes = [wt.DWORD]
        u32.GetThreadDesktop.restype = wt.HANDLE
        k32.GetCurrentThreadId.argtypes = []
        k32.GetCurrentThreadId.restype = wt.DWORD
        u32.GetUserObjectInformationW.argtypes = [
            wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)
        ]
        u32.GetUserObjectInformationW.restype = wt.BOOL

        hdt = u32.GetThreadDesktop(k32.GetCurrentThreadId())
        if not hdt:
            return True
        buf = ctypes.create_unicode_buffer(256)
        needed = wt.DWORD(0)
        # UOI_NAME = 2
        if u32.GetUserObjectInformationW(hdt, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)):
            return buf.value.lower() == "default"
    except Exception:
        return True
    return True


def pick_folder_dialog(initial_dir: str | None = None) -> tuple[str | None, str | None]:
    """Open the native Windows Explorer folder picker dialog (IFileOpenDialog).

    Returns (selected_folder_path, error_message).
    """
    if os.name == "nt" and not is_default_windows_desktop():
        return (
            None,
            "App is running on an isolated non-default desktop, so native Windows dialogs cannot appear on your screen. "
            "Launch run_app.bat from Windows Explorer or your own terminal to use native dialogs.",
        )

    if not _PICKER_LOCK.acquire(blocking=False):
        return None, "A folder picker dialog is already open."

    try:
        init_path = normalize_folder_input(initial_dir) or Path.home()
        init = str(init_path)
        project_root = str(Path(__file__).resolve().parent.parent)

        if os.name == "nt":
            cmd = [sys.executable, "-m", "src.win_folder_dialog", init]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            proc = subprocess.run(
                cmd,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
                creationflags=creationflags,
            )
        else:
            script = (
                "import sys, tkinter as tk; from tkinter import filedialog; "
                "r = tk.Tk(); r.withdraw(); "
                "p = filedialog.askdirectory(initialdir=sys.argv[1]); r.destroy(); "
                "print(p or '', flush=True)"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script, init],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )

        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or f"Dialog exited with code {proc.returncode}"
            return None, err

        selected = (proc.stdout or "").strip()
        if selected:
            return str(Path(selected)), None
        return None, None
    except subprocess.TimeoutExpired:
        return None, "Folder picker timed out."
    except Exception as exc:
        return None, str(exc)
    finally:
        _PICKER_LOCK.release()


def open_original_file(file_path: str, workspace_root: str | None = None) -> tuple[bool, str]:
    """Launch an original document in its Windows default application (read-only by this app)."""
    target = Path(file_path).resolve()

    if workspace_root is not None:
        root = Path(workspace_root).resolve()
        if not is_subpath(target, root):
            return False, "Blocked opening file outside the active workspace folder."

    if not target.exists() or not target.is_file():
        return False, f"Original file not found: {target}"

    try:
        if os.name == "nt" and hasattr(os, "startfile"):
            os.startfile(str(target))  # type: ignore[attr-defined]
            return True, f"Opened {target.name} in its default Windows application."
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
            return True, f"Opened {target.name}."
        subprocess.Popen(["xdg-open", str(target)])
        return True, f"Opened {target.name}."
    except Exception as exc:
        return False, f"Could not open {target.name}: {exc}"


def get_system_memory_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) on Windows via GlobalMemoryStatusEx."""
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024 ** 3
                return round(stat.ullTotalPhys / gb, 1), round(stat.ullAvailPhys / gb, 1)
        except Exception:
            pass
    return 0.0, 0.0


def set_windows_user_env(name: str, value: str) -> bool:
    """Persist a user-level environment variable on Windows (HKCU\\Environment) and in this process."""
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    os.environ[name] = cleaned
    if os.name != "nt":
        return True
    try:
        import ctypes
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, cleaned)
        # Broadcast WM_SETTINGCHANGE so newly started apps pick up the new env var immediately
        try:
            ctypes.windll.user32.SendMessageTimeoutW(
                0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, None
            )
        except Exception:
            pass
        return True
    except Exception:
        return False


def find_ollama_executable() -> str | None:
    """Locate ollama.exe in custom configured dir, PATH, or standard Windows locations."""
    configured_dir = get_configured_ollama_dir()
    if configured_dir is not None:
        custom_exe = configured_dir / "ollama.exe"
        if custom_exe.is_file():
            return str(custom_exe)

    on_path = shutil.which("ollama")
    if on_path:
        return on_path
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Ollama" / "ollama.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


def start_ollama_service() -> tuple[bool, str]:
    """Start Ollama locally in the background if installed (respecting custom OLLAMA_MODELS)."""
    exe = find_ollama_executable()
    if not exe:
        return False, "Ollama is not installed on this computer."
    try:
        env = os.environ.copy()
        models_dir = get_configured_ollama_models_dir()
        if models_dir is not None:
            models_dir.mkdir(parents=True, exist_ok=True)
            env["OLLAMA_MODELS"] = str(models_dir)

        kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            )
        subprocess.Popen([exe, "serve"], **kwargs)
        return True, "Started local Ollama service."
    except Exception as exc:
        return False, f"Could not start Ollama: {exc}"


OLLAMA_WINDOWS_SETUP_URL = "https://ollama.com/download/OllamaSetup.exe"


def install_ollama_windows_stream(
    *,
    install_dir: Path | None = None,
    models_dir: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Download and silently install Ollama on Windows, yielding live progress dicts."""
    if os.name != "nt":
        yield {"phase": "error", "error": "Automatic Ollama installer is only supported on Windows."}
        return

    target_models_dir = (
        Path(models_dir).expanduser().resolve()
        if models_dir is not None
        else get_configured_ollama_models_dir()
    )
    if target_models_dir is not None:
        target_models_dir.mkdir(parents=True, exist_ok=True)
        save_configured_ollama_models_dir(target_models_dir)
        set_windows_user_env("OLLAMA_MODELS", str(target_models_dir))

    target_install_dir = (
        Path(install_dir).expanduser().resolve()
        if install_dir is not None
        else get_configured_ollama_dir()
    )

    existing = find_ollama_executable()
    if existing:
        yield {
            "phase": "already_installed",
            "status": f"Ollama is already installed at {existing}.",
            "percent": 100.0,
        }
        return

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    # Download temporary installer onto the destination drive when customized so a tight C: drive never fills up
    if target_install_dir is not None:
        try:
            target_install_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir = target_install_dir
        except OSError:
            tmp_dir = Path(tempfile.gettempdir())
    else:
        tmp_dir = Path(tempfile.gettempdir())

    part_path = tmp_dir / "OllamaSetup.exe.part"
    setup_path = tmp_dir / "OllamaSetup.exe"

    try:
        import requests

        yield {
            "phase": "downloading",
            "status": "Connecting to ollama.com...",
            "completed": 0,
            "total": 0,
            "percent": 0.0,
        }

        with requests.get(
            OLLAMA_WINDOWS_SETUP_URL,
            stream=True,
            timeout=(15.0, 60.0),
        ) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_emit_time = 0.0
            last_emit_pct = -1.0

            with part_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    pct = round((downloaded / total_bytes) * 100.0, 1) if total_bytes > 0 else None
                    if (
                        now - last_emit_time >= 0.35
                        or (pct is not None and pct - last_emit_pct >= 1.0)
                        or (total_bytes > 0 and downloaded >= total_bytes)
                    ):
                        last_emit_time = now
                        if pct is not None:
                            last_emit_pct = pct
                        yield {
                            "phase": "downloading",
                            "status": "Downloading Ollama installer...",
                            "completed": downloaded,
                            "total": total_bytes,
                            "percent": pct if pct is not None else 15.0,
                        }

        if setup_path.exists():
            try:
                setup_path.unlink()
            except OSError:
                pass
        part_path.replace(setup_path)

        install_label = (
            f"Installing Ollama to {target_install_dir} (~30–60s)..."
            if target_install_dir is not None
            else "Installing Ollama silently (extracting runtime, ~30–60s)..."
        )
        yield {
            "phase": "installing",
            "status": install_label,
            "completed": total_bytes,
            "total": total_bytes,
            "percent": 92.0,
        }

        cmd = [str(setup_path), "/VERYSILENT", "/NORESTART"]
        if target_install_dir is not None:
            cmd.append(f"/DIR={target_install_dir}")

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            creationflags=creationflags,
        )

        # Clean up ~1.1 GB downloaded installer right away so Temp doesn't stay bloated
        try:
            setup_path.unlink()
        except OSError:
            pass

        if target_install_dir is not None and (target_install_dir / "ollama.exe").is_file():
            save_configured_ollama_dir(target_install_dir)

        if proc.returncode != 0 and not find_ollama_executable():
            yield {
                "phase": "error",
                "error": f"Ollama installer exited with code {proc.returncode}.",
            }
            return

        yield {
            "phase": "starting",
            "status": "Starting local Ollama service...",
            "percent": 96.0,
        }
        start_ollama_service()

        yield {
            "phase": "done",
            "status": "Ollama installed and ready.",
            "percent": 100.0,
        }
    except Exception as exc:
        for p in (part_path, setup_path):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        yield {
            "phase": "error",
            "error": f"Automatic Ollama installation failed: {exc}",
        }


def install_ollama_windows(
    *,
    install_dir: Path | None = None,
    models_dir: Path | None = None,
) -> tuple[bool, str]:
    """Install Ollama silently on Windows (direct streaming installer, no winget stall)."""
    last_msg = "Installed Ollama."
    for ev in install_ollama_windows_stream(install_dir=install_dir, models_dir=models_dir):
        if ev.get("error"):
            return False, str(ev["error"])
        if ev.get("status"):
            last_msg = str(ev["status"])
    return True, last_msg

