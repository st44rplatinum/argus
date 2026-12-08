"""Load chosen patients' original scans into another Orthanc, for the installer.

Reads the files in orthanc-db directly, so the main Orthanc can stay closed.
Registered copies are left out: the installed copy makes its own.

  python scripts/pick_cases.py --port 8043 TL-s0012 FU-s0012
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import httpx
import pydicom

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patients", nargs="+")
    parser.add_argument("--port", type=int, default=8043)
    parser.add_argument("--source", type=Path, default=ROOT / "orthanc-db")
    args = parser.parse_args()

    wanted = set(args.patients)
    sent = Counter()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=60) as client:
        # Orthanc names its files by UUID, without an extension; the index is
        # the only other thing in the folder
        for path in args.source.rglob("*"):
            if not path.is_file() or path.suffix or path.name.startswith("index"):
                continue
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["PatientID", "SeriesDescription"])
            except Exception:
                continue
            patient = str(ds.get("PatientID", ""))
            if patient not in wanted or "registered" in str(ds.get("SeriesDescription", "")).lower():
                continue
            client.post("/instances", content=path.read_bytes()).raise_for_status()
            sent[patient] += 1

    for patient in sorted(wanted):
        print(f"{patient}: {sent[patient]} images")
    missing = wanted - set(sent)
    if missing:
        print(f"not found: {', '.join(sorted(missing))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
