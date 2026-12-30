"""Long operations (loading a model takes up to minutes) run as jobs: start returns an id, job_result waits a little."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Callable


class UnknownJob(Exception):
    pass


class JobFailed(Exception):
    """Raise from a job to end it as failed while still reporting a result (for example what happened to each step)."""

    def __init__(self, message: str, result=None):
        super().__init__(message)
        self.result = result


class Progress:
    """What a job calls to report its phase; `job_id` lets it label its own audit lines."""

    def __init__(self, job: "Job"):
        self._job = job
        self.job_id = job.id

    def __call__(self, phase: str) -> None:
        self._job.phase = phase


class Job:
    def __init__(self, name: str):
        self.id = uuid.uuid4().hex[:8]
        self.name = name
        self.started = time.time()
        self.phase = "starting"
        self.result = None
        self.error: str | None = None
        self.done = threading.Event()
        self._launched = False
        self.launch = lambda: None

    def started_flag(self) -> bool:
        """True after the first launch (so launching twice is harmless)."""
        was, self._launched = self._launched, True
        return was

    def snapshot(self) -> dict:
        state = "running" if not self.done.is_set() else ("failed" if self.error else "done")
        out = {"job_id": self.id, "name": self.name, "state": state, "phase": self.phase,
               "seconds": round(time.time() - self.started, 1)}
        if state == "done":
            out["result"] = self.result
        elif state == "failed":
            out["error"] = self.error
            if self.result is not None:
                out["result"] = self.result
        return out


class JobManager:
    MAX_WAIT = 50.0     # one call must stay well under the ~60 s limit of HTTP bridges

    def __init__(self, keep: int = 50):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._keep = keep

    def start(self, name: str, work: Callable[[Callable[[str], None]], object],
              on_finish: Callable[[Job], None] | None = None, start_now: bool = True) -> Job:
        """With start_now=False the job exists (it has an id) but runs only when `job.launch()` is called."""
        job = Job(name)
        with self._lock:
            self._jobs[job.id] = job
            for old in [j for j in list(self._jobs)[:-self._keep] if self._jobs[j].done.is_set()]:      # a job still running is never forgotten
                del self._jobs[old]

        def run():
            try:
                job.result = work(Progress(job))
            except JobFailed as e:
                job.error, job.result = str(e), e.result
            except Exception as e:                      # a job must always end, whatever goes wrong
                job.error = str(e) or e.__class__.__name__
            finally:
                job.phase = "finished"
                try:
                    if on_finish:
                        on_finish(job)              # before `done`, so the audit line exists by the time anyone sees the result
                finally:
                    job.done.set()

        thread = threading.Thread(target=run, daemon=True, name=f"job-{job.id}")

        def launch():
            if not job.started_flag():
                thread.start()
        job.launch = launch
        if start_now:
            job.launch()
        return job

    def result(self, job_id: str, wait: float = 40.0) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise UnknownJob(f"unknown job '{job_id}' (the node may have restarted)")
        job.done.wait(max(0.0, min(float(wait), self.MAX_WAIT)))
        return job.snapshot()
