"""The AI service.

A synchronous /segment for checking the service is sane, and a job queue for
work that takes minutes — which is everything once a real model is involved.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache

import numpy as np
from dicomweb_client.api import DICOMwebClient
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydicom.dataset import Dataset
from pydantic import BaseModel

from . import db, jobs, worker
from .cache import code_version, make_cache_key
from .config import (
    ARGUS_DEVICE,
    ARGUS_THREADS,
    DICOMWEB_URL,
    MODEL_NAME,
    MODEL_VERSION,
)
from .dicom_seg import build_segmentation, store_segmentation
from .dicomweb import Volume, client_for, load_series
from .dose import DoseError, NoDose, load_dose
from .phase import PHASES
from .segment import calculate_bounding_box, threshold_segment


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    # Anything left running or queued died with the last process.
    db.mark_interrupted_jobs_failed()
    worker.start()
    yield
    worker.stop_all()


app = FastAPI(title="Argus", lifespan=lifespan)

# Named origins, never a wildcard. OHIF's dev server proxies DICOMweb for us,
# but its proxy config is a single env-driven rule that replaces the list
# rather than appending, so the panel cannot reach this service the same way.
#
# This is not the mistake the Orthanc config made: that was "*" on an
# unauthenticated PACS, which let any page the user visited read studies. An
# allowlist of one localhost origin does not.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_client: DICOMwebClient | None = None


def client() -> DICOMwebClient:
    global _client
    if _client is None:
        _client = client_for(DICOMWEB_URL)
    return _client


@lru_cache(maxsize=4)
def cached_load_series(study_uid: str, series_uid: str) -> Volume:
    return load_series(client(), study_uid, series_uid)


NOT_KNOWN = {"thickness_mm": None, "axial": None, "kernel": ""}


@lru_cache(maxsize=None)
def slice_details(study_uid: str, series_uid: str) -> dict:
    """from one slice: they aren't in what a series search returns."""
    found = client().search_for_instances(study_uid, series_uid, limit=1)
    if not found:
        return NOT_KNOWN
    sop_uid = found[0]["00080018"]["Value"][0]
    metadata = client().retrieve_instance_metadata(study_uid, series_uid, sop_uid)

    def values(tag):
        return metadata.get(tag, {}).get("Value") or [None]

    thickness, directions = values("00180050")[0], values("00200037")
    return {
        "thickness_mm": float(thickness) if thickness else None,
        # the same limits as in the app's volume.rs
        "axial": all(abs(float(directions[i])) > 0.9 for i in (0, 4)) if len(directions) == 6 else None,
        "kernel": str(values("00181210")[0] or ""),
    }


def details_or_not_known(scan: dict) -> dict:
    try:
        return slice_details(scan["study_uid"], scan["series_uid"])
    except Exception:
        # shown as unknown; a missing detail must not hide the scan
        return NOT_KNOWN


class SegmentRequest(BaseModel):
    study_uid: str
    series_uid: str

    low: float = 300
    high: float = 3000

    store: bool = False

    model: str = "threshold"
    fast: bool = True

    organ: str | None = None
    k: int = 5
    phase_centred: bool = False
    exclude_case: str | None = None

    # register / lesion_change / place: study_uid and series_uid are the current scan
    prior_study_uid: str | None = None
    prior_series_uid: str | None = None
    prior_study_date: str | None = None

    # lesion change
    point: list[float] | None = None

    # track: one point per lesion, and every earlier scan to follow them through
    # place: the points are where the lesions were marked on the prior
    points: list[list[float]] | None = None
    priors: list[dict] | None = None
    study_date: str | None = None
    # which of the points have an outline drawn by hand on the current scan,
    # counted from 0. not being able to measure those doesn't stop the job
    by_hand: list[int] | None = None

@app.get("/health")
def health():
    return {
        "status": "ok",
        "dicomweb": DICOMWEB_URL,
        "device": ARGUS_DEVICE,
        "threads": ARGUS_THREADS,
        "model": f"{MODEL_NAME}@{MODEL_VERSION}",
    }


@app.get("/scans")
def scans():
    items = client().search_for_series(
        search_filters={"Modality": "CT"},
        fields=[
            "PatientID",
            "StudyDate",
            "SeriesDescription",
            "NumberOfSeriesRelatedInstances",
            "StudyInstanceUID",
            "SeriesInstanceUID",
        ],
        get_remaining=True,
    )

    result = []
    for item in items:
        dataset = Dataset.from_json(item)
        description = str(getattr(dataset, "SeriesDescription", ""))
        if "registered" in description.lower():
            continue

        study_uid = getattr(dataset, "StudyInstanceUID", None)
        series_uid = getattr(dataset, "SeriesInstanceUID", None)
        if not study_uid or not series_uid:
            continue

        result.append(
            {
                "patient_id": str(getattr(dataset, "PatientID", "")),
                "study_date": str(getattr(dataset, "StudyDate", "")),
                "study_uid": str(study_uid),
                "series_uid": str(series_uid),
                "slices": int(getattr(dataset, "NumberOfSeriesRelatedInstances", 0) or 0),
                # import writes the phase here; any other description isn't passed on
                "phase": description if description in PHASES else "",
            }
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        for scan, details in zip(result, pool.map(details_or_not_known, result)):
            scan.update(details)

    # Stable sorts: newest first inside each patient, patients together.
    result.sort(key=lambda scan: scan["study_date"], reverse=True)
    result.sort(key=lambda scan: scan["patient_id"])
    return result


@app.get("/volume")
def volume(study_uid: str, series_uid: str):
    try:
        loaded = cached_load_series(study_uid, series_uid)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=404, detail=f"Could not load series: {exc}"
        ) from exc

    geometry = {
        "shape": list(loaded.shape),
        "spacing": list(loaded.spacing),
        "origin": list(loaded.origin),
        "orientation": list(loaded.orientation),
    }
    voxels = (
        np.rint(loaded.array)
        .clip(-32768, 32767)
        .astype("<i2")
        .tobytes()
    )
    return Response(
        voxels,
        media_type="application/octet-stream",
        headers={"X-Geometry": json.dumps(geometry, separators=(",", ":"))},
    )


@app.get("/dose")
def dose(study_uid: str, series_uid: str):
    """The plan's dose for the CT on screen, in Gy, on its own grid."""
    try:
        ct = cached_load_series(study_uid, series_uid)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Could not load series: {exc}") from exc
    if not ct.frame_of_reference_uid:
        raise HTTPException(422, "the scan has no frame of reference, so no dose can be placed on it")
    try:
        loaded = load_dose(client(), study_uid, ct.frame_of_reference_uid)
    except NoDose as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DoseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    geometry = {
        "shape": list(loaded.shape),
        "spacing": list(loaded.spacing),
        "origin": list(loaded.origin),
        "orientation": list(loaded.orientation),
    }
    return Response(
        loaded.gy.astype("<f4").tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Geometry": json.dumps(geometry, separators=(",", ":")),
            # json keeps it plain ascii, which a header has to be
            "X-Dose-From": json.dumps(loaded.made_by),
        },
    )


@app.post("/segment")
def segment(request: SegmentRequest):
    """Synchronous. Fine for a threshold, useless for anything slower."""
    try:
        volume = cached_load_series(request.study_uid, request.series_uid)
    except ValueError as exc:
        # A series that exists but is not a coherent volume. Not "not found".
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=404, detail=f"Could not load series: {exc}"
        ) from exc

    mask = threshold_segment(volume, request.low, request.high)
    box = calculate_bounding_box(mask)

    result = {
        "study_uid": request.study_uid,
        "series_uid": request.series_uid,
        "shape": list(volume.shape),
        "spacing_mm": list(volume.spacing),
        "voxel_count": int(mask.sum()),
        # Inclusive indices, so a width is max - min + 1.
        "bounding_box": box,
        "seg_series_uid": None,
    }

    if not request.store:
        return result

    if box is None:
        raise HTTPException(
            status_code=422,
            detail=f"No voxels in [{request.low}, {request.high}] HU to store",
        )

    sources = client().retrieve_series(
        study_instance_uid=request.study_uid,
        series_instance_uid=request.series_uid,
    )
    segmentation = build_segmentation(sources, mask, volume.sop_uids)
    result["seg_series_uid"] = store_segmentation(client(), segmentation)

    return result


class MeasureRequest(BaseModel):
    study_uid: str
    series_uid: str
    point: list[float]
    # CTV around the GTV, then PTV around the CTV: right, left, front, back, head, feet
    margins_mm: list[list[float]] = []


@app.post("/measure")
def measure(request: MeasureRequest):
    """One lesion in one scan, the way Track measures it. Well under a second, longer for a big one."""
    from .nifti import crop_to_sitk
    from .tasks.lesion_change import WIDE_MM, measure_lesion, shift, spread

    if len(request.point) != 3:
        raise HTTPException(422, "the point is x, y, z")
    if len(request.margins_mm) > 2 or any(len(six) != 6 for six in request.margins_mm):
        raise HTTPException(422, "margins are six for the CTV, then six for the PTV")
    if not all(0 <= m <= 30 for six in request.margins_mm for m in six):
        raise HTTPException(422, "margins are between 0 and 30 mm")
    try:
        volume = cached_load_series(request.study_uid, request.series_uid)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Could not load series: {exc}") from exc

    # the biggest box measure_lesion looks in, the widest margin, and a little over
    reach = WIDE_MM[-1] + max((sum(side) for side in zip(*request.margins_mm)), default=0.0) + 3.0
    try:
        image, offset = crop_to_sitk(volume, request.point, reach)
        measured = measure_lesion(image, request.point, margins_mm=request.margins_mm)
        measured["spread"] = {**spread(image, request.point, measured["long_axis_mm"]), "unclear": measured["unclear"]}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return shift(measured, offset)


class DrawnRequest(BaseModel):
    study_uid: str
    series_uid: str
    slice: int
    # row and column in the stored slice, whole numbers at pixel centres
    points: list[list[float]]


@app.post("/measure-hand")
def measure_drawn(request: DrawnRequest):
    """What is inside an outline drawn by hand, on its one slice."""
    from . import hand

    try:
        volume = cached_load_series(request.study_uid, request.series_uid)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Could not load series: {exc}") from exc
    if not 0 <= request.slice < volume.shape[0]:
        raise HTTPException(422, "the scan has no such slice")
    try:
        found = hand.measure(request.points, volume.array[request.slice], volume.spacing[1:])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    found["outline"] = {"slice": request.slice, "edge": found.pop("edge"), "long_axis": found.pop("long_axis")}
    return found


# a change to the model or to any service code starts the cache afresh
CACHE_VERSION = f"{MODEL_VERSION}+{code_version()}"


def registration_key(series_uid: str, prior_series_uid: str) -> str:
    """Cache key of a register job, also where its transform is saved."""
    return make_cache_key(
        series_uid,
        "register",
        CACHE_VERSION,
        {"prior_series_uid": prior_series_uid},
    )


@app.post("/jobs")
def create_job(request: SegmentRequest):
    # The parameters belong in the key. Threshold 300-3000 and 400-3000 are
    # different answers for the same series and the same model.
    parameters = {"store": request.store}
    if request.model == "similar":
        from .similar import load

        if request.organ is None:
            raise HTTPException(422, "similar needs an organ")
        parameters = {
            "organ": request.organ,
            "k": request.k,
            "phase_centred": request.phase_centred,
            "exclude_case": request.exclude_case,
            "index": load().version,
        }
    elif request.model in ("register", "lesion_change", "place"):
        if not (request.prior_study_uid and request.prior_series_uid):
            raise HTTPException(422, f"{request.model} needs prior_study_uid and prior_series_uid")
        parameters = {"prior_series_uid": request.prior_series_uid}
        if request.model == "lesion_change":
            if request.point is None or len(request.point) != 3:
                raise HTTPException(422, "lesion_change needs a 3D point")
            parameters["point"] = [round(v, 2) for v in request.point]
        if request.model == "place":
            if not request.points or any(len(p) != 3 for p in request.points):
                raise HTTPException(422, "place needs 3D points")
            parameters["points"] = [[round(v, 2) for v in p] for p in request.points]
    elif request.model == "track":
        if not request.points or not request.priors:
            raise HTTPException(422, "track needs points and priors")
        if any(len(p) != 3 for p in request.points):
            raise HTTPException(422, "each point is x, y, z")
        if any(not {"study_uid", "series_uid", "date"} <= set(p) for p in request.priors):
            raise HTTPException(422, "each prior needs study_uid, series_uid and date")
        parameters = {
            "priors": sorted(p["series_uid"] for p in request.priors),
            "points": [[round(v, 2) for v in p] for p in request.points],
            "by_hand": sorted(request.by_hand or []),
        }
    elif request.model == "totalsegmentator":
        parameters["fast"] = request.fast
    else:
        parameters.update({"low": request.low, "high": request.high})

    cache_key = make_cache_key(
        request.series_uid,
        request.model,
        CACHE_VERSION,
        parameters,
    )

    cached = db.find_cached_result(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    payload = request.model_dump()
    payload["cache_key"] = cache_key
    payload["dicomweb_url"] = DICOMWEB_URL
    if request.model == "track":
        # each pair of scans is registered once and shared with the other jobs
        for prior in payload["priors"]:
            prior["registration_key"] = registration_key(request.series_uid, prior["series_uid"])
    if request.model in ("lesion_change", "place"):
        payload["registration_key"] = registration_key(
            request.series_uid, request.prior_series_uid
        )

    return {**jobs.submit_job(payload), "cached": False}


class ImportRequest(BaseModel):
    folder: str


@app.post("/import")
def import_scans(request: ImportRequest):
    """Anonymise and store the CT images in a folder. Never cached: the folder may have changed."""
    if not os.path.isdir(request.folder):
        raise HTTPException(422, "no such folder")
    # folder names are often patient names, so the folder is not saved with the job
    return jobs.submit_job({"model": "import", "dicomweb_url": DICOMWEB_URL}, {"folder": request.folder})


@app.get("/jobs")
def list_jobs():
    return jobs.list_jobs()


@app.get("/jobs/{job_id}")
def read_job(job_id: str):
    job = jobs.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="No such job")

    return job


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = jobs.cancel_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="No such job")

    return job
