"""Import a folder of CT images, anonymised on the way in.

Each file is read, checked and anonymised here; nothing of the original is
stored. Files that are not CT slices are counted and left behind: screen
captures and dose reports can have the name in the pixels, and no tag
editing removes that.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path

from pydicom import dcmread

from ..anonymise import CT_IMAGE, Links, anonymise, links_path, who

BATCH = 20


def why_not(dataset) -> str | None:
    """Why a file is left behind, or None if it is a CT slice to import."""
    if "SOPClassUID" not in dataset:
        return "not DICOM"
    if dataset.SOPClassUID != CT_IMAGE:
        return "not a CT slice"
    image_type = [str(v).upper() for v in dataset.get("ImageType", [])]
    if "LOCALIZER" in image_type:
        return "scout"
    if "SCREEN SAVE" in image_type or str(dataset.get("BurnedInAnnotation", "")).upper() == "YES":
        return "screen capture"
    if dataset.get("PhotometricInterpretation") not in ("MONOCHROME1", "MONOCHROME2"):
        return "screen capture"
    if not all(k in dataset for k in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing")):
        return "no position"
    return None


def survey(folder: Path, progress=lambda stage: None):
    """The CT slices in a folder, by patient, and a count of what was left behind."""
    files = [Path(root) / name for root, _, names in os.walk(folder) for name in names]
    patients = defaultdict(list)
    skipped = Counter()
    for index, path in enumerate(files, 1):
        if index % 100 == 0:
            progress(f"reading {index} of {len(files)} files")
        try:
            dataset = dcmread(path, stop_before_pixels=True)
        except Exception:
            skipped["not DICOM"] += 1
            continue
        reason = why_not(dataset)
        if reason:
            skipped[reason] += 1
            continue
        patients[who(dataset)].append(path)
    return patients, skipped, len(files)


def read(path):
    try:
        return dcmread(path)
    except Exception as e:
        # the job's error is saved, and a path can name the patient
        raise RuntimeError(f"a file changed while importing ({type(e).__name__})") from None


def store(client, datasets) -> None:
    response = client.store_instances(datasets)
    failed = getattr(response, "FailedSOPSequence", None)
    if failed:
        raise RuntimeError(f"Orthanc refused {len(failed)} of {len(datasets)} images")


def run(request, progress):
    from ..dicomweb import client_for

    folder = Path(request["folder"])
    progress("reading files")
    patients, skipped, files = survey(folder, progress)
    if not patients:
        return {"files": files, "patients": [], "skipped": dict(skipped)}

    # saved before storing, so a stopped import that is run again joins the same pseudonyms
    links = Links(Path(request.get("links") or links_path()))
    plan = [(paths, *links.patient(key)) for key, paths in patients.items()]
    links.save()

    client = client_for(request["dicomweb_url"])
    total = sum(len(paths) for paths, *_ in plan)
    done = 0
    result = []
    for paths, pseudonym, shift, new in plan:
        series = set()
        for start in range(0, len(paths), BATCH):
            batch = [anonymise(read(path), pseudonym, shift, links) for path in paths[start:start + BATCH]]
            series.update(d.SeriesInstanceUID for d in batch)
            store(client, batch)
            done += len(batch)
            progress(f"storing {done} of {total} images")
        result.append({"pseudonym": pseudonym, "new": new, "series": len(series), "images": len(paths)})
    return {"files": files, "patients": result, "skipped": dict(skipped)}
