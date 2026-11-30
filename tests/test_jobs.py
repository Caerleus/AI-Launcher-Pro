import threading

import pytest

from ainode.jobs import JobManager, UnknownJob


def test_job_runs_in_background_and_reports_phases():
    gate, jobs = threading.Event(), JobManager()
    job = jobs.start("demo", lambda progress: (progress("working"), gate.wait(5), {"x": 1})[2])
    running = jobs.result(job.id, wait=0.2)
    assert running["state"] == "running" and running["phase"] == "working"
    gate.set()
    assert jobs.result(job.id, wait=5)["state"] == "done" and jobs.result(job.id)["result"] == {"x": 1}


def test_a_failing_job_ends_as_failed_with_the_message():
    jobs = JobManager()
    job = jobs.start("demo", lambda progress: (_ for _ in ()).throw(RuntimeError("boom")))
    snap = jobs.result(job.id, wait=5)
    assert snap["state"] == "failed" and snap["error"] == "boom"


def test_wait_is_capped_and_unknown_jobs_are_reported():
    jobs = JobManager()
    assert JobManager.MAX_WAIT <= 50
    with pytest.raises(UnknownJob):
        jobs.result("nope")


def test_old_jobs_are_forgotten():
    jobs = JobManager(keep=2)
    ids = [jobs.start("n", lambda p: None).id for _ in range(4)]
    jobs.result(ids[-1], 1)
    with pytest.raises(UnknownJob):
        jobs.result(ids[0])
