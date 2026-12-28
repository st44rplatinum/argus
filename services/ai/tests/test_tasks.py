"""Every job type the worker knows has a task module with a run()."""

from __future__ import annotations

import importlib

from app.cache import make_cache_key
from app.main import CACHE_VERSION, registration_key
from app.worker import TASKS


def test_every_model_has_a_runnable_task():
    for model, module in TASKS.items():
        task = importlib.import_module(f"app.tasks.{module}")
        assert callable(task.run), model


def test_lesion_change_finds_the_register_jobs_transform():
    # the transform is saved under the register job's cache key
    assert registration_key("cur", "pri") == make_cache_key(
        "cur", "register", CACHE_VERSION, {"prior_series_uid": "pri"}
    )


def test_place_shares_the_register_jobs_transform(monkeypatch):
    from app import main

    monkeypatch.setattr(main.db, "find_cached_result", lambda key: None)
    monkeypatch.setattr(main.jobs, "submit_job", lambda payload: {"payload": payload})
    request = main.SegmentRequest(
        model="place", study_uid="s2", series_uid="cur",
        prior_study_uid="s1", prior_series_uid="pri", points=[[1.0, 2.0, 3.0]],
    )
    assert main.create_job(request)["payload"]["registration_key"] == registration_key("cur", "pri")


def test_code_version_changes_with_the_code(tmp_path):
    from app.cache import code_version

    (tmp_path / "task.py").write_text("x = 1")
    before = code_version(tmp_path)
    (tmp_path / "task.py").write_text("x = 2")
    assert code_version(tmp_path) != before
