"""Windowless 1-Click Desktop Launcher for Creator Studio.

- Checks if `http://127.0.0.1:8501/_stcore/health` is already running.
- Restarts the background server automatically if `.streamlit/config.toml` is newer than `studio_server.log`.
- Opens `http://localhost:8501` directly in Edge/Chrome `--app=` window or default browser.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDIO_DIR.parent
PORT = 8501
HEALTH_URL = f"http://127.0.0.1:{PORT}/_stcore/health"
APP_URL = f"http://localhost:{PORT}"
LOG_FILE = STUDIO_DIR / "studio_server.log"


def is_server_up() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=0.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _config_newer_than_server() -> bool:
    if not LOG_FILE.exists():
        return False
    log_mtime = LOG_FILE.stat().st_mtime
    for cfg in (STUDIO_DIR / ".streamlit" / "config.toml", ROOT_DIR / ".streamlit" / "config.toml"):
        if cfg.exists() and cfg.stat().st_mtime > log_mtime:
            return True
    return False


def _stop_existing_server_on_port() -> None:
    try:
        out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if f":{PORT} " in line and "LISTENING" in line:
                pid = line.strip().split()[-1]
                if pid.isdigit():
                    subprocess.run(
                        ["taskkill", "/F", "/PID", pid],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
        time.sleep(0.8)
    except Exception:
        pass


def open_app_window() -> None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for exe in candidates:
        if exe.exists():
            subprocess.Popen([str(exe), f"--app={APP_URL}"], close_fds=True)
            return
    webbrowser.open(APP_URL)


def main() -> None:
    if is_server_up() and _config_newer_than_server():
        _stop_existing_server_on_port()

    if not is_server_up():
        py_exe = Path(sys.executable).with_name("python.exe")
        if not py_exe.exists():
            py_exe = Path(sys.executable)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        log_fh = open(LOG_FILE, "a", encoding="utf-8")
        subprocess.Popen(
            [
                str(py_exe), "-m", "streamlit", "run",
                str(STUDIO_DIR / "app.py"),
                "--server.port", str(PORT),
                "--server.headless", "true",
                "--server.fileWatcherType", "none",
                "--browser.gatherUsageStats", "false",
            ],
            cwd=str(ROOT_DIR),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            close_fds=True,
        )
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if is_server_up():
                break
            time.sleep(0.2)

    open_app_window()


if __name__ == "__main__":
    main()
