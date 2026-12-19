"""Run the local PACS as a plain program, no Docker.

Orthanc is two files in .tooling/orthanc/ (gitignored), for Windows or a Mac. If they are missing,
this prints where to get them. Settings are in orthanc.json.

  python scripts/run_orthanc.py
"""

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / ".tooling" / "orthanc"
CONFIG = ROOT / "orthanc.json"
PORT = 8042

SITE = "https://orthanc.uclouvain.be/downloads/windows-64"
FILES = {
    "Orthanc.exe": (
        f"{SITE}/orthanc/1.13.1/Orthanc.exe",
        "34cec0bb4eadacb47938b0c7c89c934b241e67b66998869c0bb52821b819e384",
    ),
    "OrthancDicomWeb.dll": (
        f"{SITE}/orthanc-dicomweb/OrthancDicomWeb-1.24.dll",
        "d4311cef4cf63fa580be30d3177f8f0ae03499ebcfc9e1364a4141291e9e99f9",
    ),
}

# the same versions for a Mac, in one zip with many more plugins
MAC_ZIP = "https://orthanc.uclouvain.be/downloads/macos/packages/universal/Orthanc-macOS-26.12.0.zip"
MAC_FILES = ("Orthanc", "libOrthancDicomWeb.dylib")

MAC = sys.platform == "darwin"
PROGRAM, PLUGIN = MAC_FILES if MAC else FILES


def check_files() -> list[str]:
    """What is missing or not the version this was tested with."""
    if MAC:
        missing = [name for name in MAC_FILES if not (FOLDER / name).is_file()]
        # on one line: Argus shows the last line when Orthanc doesn't start
        return [f"{' and '.join(missing)} missing from {FOLDER}, copy from {MAC_ZIP}"] if missing else []
    problems = []
    for name, (url, sha256) in FILES.items():
        path = FOLDER / name
        if not path.is_file():
            problems.append(f"missing {path}\n  download {url}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            problems.append(f"{path} is not the tested version\n  download {url}")
    return problems


def port_in_use() -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def main() -> int:
    problems = check_files()
    if problems:
        print("\n".join(problems))
        return 1
    if port_in_use():
        print(f"port {PORT} is already in use; Orthanc may be running already")
        return 1

    print(f"Orthanc on http://localhost:{PORT}, Ctrl+C to stop", flush=True)
    try:
        env = {**os.environ, "ARGUS_DICOMWEB": PLUGIN}
        return subprocess.call([str(FOLDER / PROGRAM), str(CONFIG)], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
