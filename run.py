#!/usr/bin/env python3
"""
Starts everything with one command: python run.py

The first start installs the libraries into .venv and loads the sample documents.
Needs only Python 3.11 or newer.
"""

import hashlib
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
API = "http://127.0.0.1:8000"
APP = "http://127.0.0.1:8501"


def install() -> None:
    requirements = ROOT / "requirements.txt"
    wanted = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = VENV / "installed.txt"
    if marker.exists() and marker.read_text() == wanted:
        return
    print("Installing the libraries. The first time takes several minutes.", flush=True)
    if not PYTHON.exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    subprocess.run([PYTHON, "-m", "ensurepip"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PYTHON, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "-r", str(requirements)], check=True)
    marker.write_text(wanted)


def in_use(url: str) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", int(url.rsplit(":", 1)[1]))) == 0


def wait_for(url: str, process: subprocess.Popen) -> None:
    while process.poll() is None:
        try:
            urllib.request.urlopen(url, timeout=5)
            return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    sys.exit("The app could not start. The reason is in the messages above.")


def main() -> None:
    if sys.version_info < (3, 11):  # noqa: UP036 - runs on whatever Python the user has
        sys.exit("This needs Python 3.11 or newer: https://www.python.org/downloads/")
    for url in (API, APP):
        if in_use(url):
            sys.exit(f"{url} is already in use. Is the app already running? Close it first.")
    os.chdir(ROOT)
    os.environ["PYTHONUTF8"] = "1"  # Windows consoles can't print every character otherwise
    install()
    subprocess.run([PYTHON, "scripts/load_samples.py"], check=True)

    print("Starting. The first time also downloads the search models.", flush=True)
    processes = []
    try:
        api = subprocess.Popen([PYTHON, "-m", "uvicorn", "src.api.main:app", "--port", "8000"])
        processes.append(api)
        wait_for(f"{API}/health", api)
        app = subprocess.Popen(
            [PYTHON, "-m", "streamlit", "run", "streamlit_app/app.py", "--server.port", "8501",
             "--server.address", "127.0.0.1", "--server.headless", "true"],
            env=os.environ | {"API_BASE": API},
        )
        processes.append(app)
        wait_for(APP, app)
        print(f"\nReady: {APP}\nClose this window or press Ctrl+C to stop.\n", flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(APP)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in processes:
            p.terminate()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit("Setup did not finish. The reason is in the messages above.")
