"""Process-local coordination for heavyweight meeting processing.

Desktop inference jobs share a single execution slot.  The coordinator deliberately keeps
the queue in memory: database status columns describe work that has actually started, while
``GET /jobs`` is the source of truth for queued/running/cancelling UI state.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Literal, TypedDict

logger = logging.getLogger(__name__)

JobKind = Literal["agent", "transcribe", "retranscribe", "diarize", "summary"]
JobState = Literal["queued", "running", "cancelling"]
Work = Callable[["JobContext"], None]


PHASES: dict[JobKind, tuple[str, ...]] = {
    "agent": (
        "Transcribing saved recording…",
        "Detecting meeting type…",
        "Creating report…",
    ),
    "transcribe": ("Transcribing…",),
    "retranscribe": ("Improving transcript…",),
    "diarize": ("Identifying speakers…",),
    "summary": ("Summarizing…",),
}


class JobSnapshot(TypedDict):
    meeting_id: int
    kind: JobKind
    phase: str
    state: JobState
    queued_ahead: int
    progress: float | None


class JobConflictError(RuntimeError):
    """Raised when a meeting already has a different queued/running job."""

    def __init__(self, current: JobSnapshot):
        super().__init__(f"meeting {current['meeting_id']} is busy with {current['kind']}")
        self.current = current


class JobNotFoundError(LookupError):
    """Raised when cancellation targets a meeting without live coordinated work."""


class JobCancelled(RuntimeError):
    """Control-flow exception raised at a cooperative cancellation checkpoint."""


class CancellationToken:
    """Thread-safe cancellation flag passed to processing code."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def check(self) -> None:
        if self.cancelled:
            raise JobCancelled()

    def _cancel(self) -> None:
        self._event.set()


@dataclass
class _Job:
    meeting_id: int
    kind: JobKind
    phase: str
    work: Work
    progress: float | None = None
    state: JobState = "queued"
    token: CancellationToken = field(default_factory=CancellationToken)
    on_start: Callable[[], None] | None = None
    on_complete: Callable[[], None] | None = None
    on_cancel: Callable[[], None] | None = None
    on_error: Callable[[BaseException], None] | None = None
    follow_on: _Job | None = None


class JobContext:
    """Mutable, thread-safe view supplied to a job runner."""

    def __init__(self, coordinator: "JobCoordinator", job: _Job):
        self._coordinator = coordinator
        self._job = job

    @property
    def meeting_id(self) -> int:
        return self._job.meeting_id

    @property
    def kind(self) -> JobKind:
        return self._job.kind

    @property
    def token(self) -> CancellationToken:
        return self._job.token

    @property
    def cancelled(self) -> bool:
        return self._job.token.cancelled

    def check_cancelled(self) -> None:
        self._job.token.check()

    def set_phase(self, phase: str, progress: float | None = None) -> None:
        self.check_cancelled()
        self._coordinator._update(self._job, phase=phase, progress=progress)

    def set_progress(self, progress: float | None) -> None:
        self.check_cancelled()
        self._coordinator._update(self._job, progress=progress)

    def defer(
        self,
        kind: JobKind,
        work: Work,
        *,
        phase: str | None = None,
        on_start: Callable[[], None] | None = None,
        on_complete: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        """Append one same-meeting follow-on after this successful job.

        This is the hand-off for post-stop ``retranscribe -> auto-summary``: the second
        kind is not registered alongside the first (which would violate per-meeting
        exclusion), and it joins the tail of the global FIFO only after this job exits.
        """
        self.check_cancelled()
        self._coordinator._defer(
            self._job,
            kind,
            work,
            phase=phase,
            on_start=on_start,
            on_complete=on_complete,
            on_cancel=on_cancel,
            on_error=on_error,
        )


class JobCoordinator:
    """FIFO dispatcher with one global execution slot and per-meeting exclusion."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._queue: deque[_Job] = deque()
        self._jobs: dict[int, _Job] = {}
        self._running: _Job | None = None
        self._worker: threading.Thread | None = None
        self._stopping = False

    def submit(
        self,
        meeting_id: int,
        kind: JobKind,
        work: Work,
        *,
        phase: str | None = None,
        on_start: Callable[[], None] | None = None,
        on_complete: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> JobSnapshot:
        """Register work or return the existing same-kind job (idempotent).

        No lifecycle callback is invoked while the job is queued.  In particular, callers
        should persist ``running`` from ``on_start`` rather than before calling ``submit``.
        """
        if kind not in PHASES:
            raise ValueError(f"unsupported job kind: {kind}")
        if meeting_id <= 0:
            raise ValueError("meeting_id must be positive")

        with self._condition:
            current = self._jobs.get(meeting_id)
            if current is not None:
                snapshot = self._snapshot_locked(current)
                if current.kind == kind:
                    return snapshot
                raise JobConflictError(snapshot)
            if self._stopping:
                raise RuntimeError("job coordinator is stopped")

            job = _Job(
                meeting_id=meeting_id,
                kind=kind,
                phase=phase or PHASES[kind][0],
                work=work,
                on_start=on_start,
                on_complete=on_complete,
                on_cancel=on_cancel,
                on_error=on_error,
            )
            self._jobs[meeting_id] = job
            self._queue.append(job)
            self._ensure_worker_locked()
            snapshot = self._snapshot_locked(job)
            self._condition.notify_all()
            return snapshot

    def list_jobs(self) -> list[JobSnapshot]:
        """Return the running job first, then queued work in launch order."""
        with self._condition:
            ordered: list[_Job] = []
            if self._running is not None:
                ordered.append(self._running)
            ordered.extend(self._queue)
            return [self._snapshot_locked(job) for job in ordered]

    def get(self, meeting_id: int) -> JobSnapshot | None:
        with self._condition:
            job = self._jobs.get(meeting_id)
            return self._snapshot_locked(job) if job is not None else None

    def cancel(self, meeting_id: int) -> Literal["cancelled", "cancelling"]:
        """Drop queued work immediately or signal the currently running job."""
        with self._condition:
            job = self._jobs.get(meeting_id)
            if job is None:
                raise JobNotFoundError(meeting_id)
            if job is self._running:
                job.state = "cancelling"
                job.token._cancel()
                self._condition.notify_all()
                return "cancelling"

            # A queued job has never invoked on_start, so removal has no persistence cleanup.
            self._queue.remove(job)
            self._jobs.pop(meeting_id, None)
            job.token._cancel()
            self._condition.notify_all()
            return "cancelled"

    def wait_until_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._jobs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop this coordinator instance (primarily for isolated tests)."""
        with self._condition:
            self._stopping = True
            for job in self._queue:
                job.token._cancel()
            self._queue.clear()
            for meeting_id, job in list(self._jobs.items()):
                if job is not self._running:
                    self._jobs.pop(meeting_id, None)
            if self._running is not None:
                self._running.state = "cancelling"
                self._running.token._cancel()
            worker = self._worker
            self._condition.notify_all()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._dispatch,
            name="meeting-job-coordinator",
            daemon=True,
        )
        self._worker.start()

    def _dispatch(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait()
                if self._stopping and not self._queue:
                    return
                job = self._queue.popleft()
                if self._jobs.get(job.meeting_id) is not job:
                    continue
                self._running = job
                job.state = "running"
                self._condition.notify_all()

            error: BaseException | None = None
            try:
                self._invoke(job.on_start)
                job.token.check()
                job.work(JobContext(self, job))
                job.token.check()
            except JobCancelled:
                pass
            except BaseException as exc:
                error = exc

            cancelled = job.token.cancelled
            try:
                if cancelled:
                    self._invoke(job.on_cancel)
                elif error is not None:
                    if job.on_error is not None:
                        job.on_error(error)
                    else:
                        logger.error(
                            "processing job failed: meeting=%s kind=%s",
                            job.meeting_id,
                            job.kind,
                            exc_info=(type(error), error, error.__traceback__),
                        )
                else:
                    self._invoke(job.on_complete)
            except BaseException:
                logger.exception(
                    "processing job lifecycle callback failed: meeting=%s kind=%s",
                    job.meeting_id,
                    job.kind,
                )
            finally:
                with self._condition:
                    if self._jobs.get(job.meeting_id) is job:
                        self._jobs.pop(job.meeting_id, None)
                    if self._running is job:
                        self._running = None
                    if not cancelled and error is None and job.follow_on is not None:
                        follow_on = job.follow_on
                        self._jobs[follow_on.meeting_id] = follow_on
                        self._queue.append(follow_on)
                    self._condition.notify_all()

    @staticmethod
    def _invoke(callback: Callable[[], None] | None) -> None:
        if callback is not None:
            callback()

    def _update(
        self,
        job: _Job,
        *,
        phase: str | None = None,
        progress: float | None = None,
    ) -> None:
        with self._condition:
            if self._jobs.get(job.meeting_id) is not job or job is not self._running:
                return
            if phase is not None:
                job.phase = phase
            job.progress = progress
            self._condition.notify_all()

    def _defer(
        self,
        job: _Job,
        kind: JobKind,
        work: Work,
        *,
        phase: str | None,
        on_start: Callable[[], None] | None,
        on_complete: Callable[[], None] | None,
        on_cancel: Callable[[], None] | None,
        on_error: Callable[[BaseException], None] | None,
    ) -> None:
        if kind not in PHASES:
            raise ValueError(f"unsupported job kind: {kind}")
        with self._condition:
            if self._jobs.get(job.meeting_id) is not job or job is not self._running:
                raise RuntimeError("follow-on can only be deferred by the running job")
            if job.follow_on is not None:
                raise RuntimeError("a processing job already has a deferred follow-on")
            job.follow_on = _Job(
                meeting_id=job.meeting_id,
                kind=kind,
                phase=phase or PHASES[kind][0],
                work=work,
                on_start=on_start,
                on_complete=on_complete,
                on_cancel=on_cancel,
                on_error=on_error,
            )

    def _snapshot_locked(self, job: _Job) -> JobSnapshot:
        if job is self._running:
            queued_ahead = 0
        else:
            # The running job plus earlier queued jobs must finish before this one starts.
            queued_ahead = (1 if self._running is not None else 0) + list(self._queue).index(job)
        return {
            "meeting_id": job.meeting_id,
            "kind": job.kind,
            "phase": job.phase,
            "state": job.state,
            "queued_ahead": queued_ahead,
            "progress": job.progress,
        }


coordinator = JobCoordinator()
