"""Lightweight background task manager for dataset processing and model training."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


@dataclass
class TaskInfo:
    task_id: str
    task_type: str
    status: TaskStatus = TaskStatus.PENDING
    progress: float = 0.0
    start_time: Optional[datetime] = None
    completion_time: Optional[datetime] = None
    error_message: Optional[str] = None
    output_path: Optional[str] = None
    result: Any = None
    _future: Optional[Future] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status.value,
            "progress": round(self.progress, 2),
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "completion_time": self.completion_time.isoformat() if self.completion_time else None,
            "error_message": self.error_message,
            "output_path": self.output_path,
        }


class TaskManager:
    """ThreadPool-backed task manager for non-blocking API operations."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="neurawatt-task")
        self._tasks: Dict[str, TaskInfo] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        task_type: str,
        fn: Callable[..., Any],
        *args: Any,
        task_id: Optional[str] = None,
        **kwargs: Any,
    ) -> TaskInfo:
        """Submit a callable for background execution and return TaskInfo."""
        tid = task_id or f"task_{uuid.uuid4().hex[:12]}"
        info = TaskInfo(task_id=tid, task_type=task_type)
        with self._lock:
            self._tasks[tid] = info

        def _runner() -> Any:
            self.update(tid, status=TaskStatus.RUNNING, start_time=datetime.now(timezone.utc), progress=5.0)
            try:
                res = fn(lambda p: self.update(tid, progress=p), *args, **kwargs)
                output_path = res.get("output_path") if isinstance(res, dict) else None
                self.update(
                    tid,
                    status=TaskStatus.COMPLETED,
                    progress=100.0,
                    completion_time=datetime.now(timezone.utc),
                    output_path=output_path,
                    result=res,
                )
                return res
            except Exception as exc:
                logger.exception("Background task %s (%s) failed: %s", tid, task_type, exc)
                self.update(
                    tid,
                    status=TaskStatus.FAILED,
                    completion_time=datetime.now(timezone.utc),
                    error_message=str(exc),
                )
                raise

        info._future = self._executor.submit(_runner)
        return info

    def update(self, task_id: str, **fields: Any) -> None:
        with self._lock:
            info = self._tasks.get(task_id)
            if not info:
                return
            for k, v in fields.items():
                if hasattr(info, k):
                    setattr(info, k, v)

    def get(self, task_id: str) -> Optional[TaskInfo]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[Dict[str, Any]]:
        with self._lock:
            return [t.to_dict() for t in self._tasks.values()]

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            info = self._tasks.get(task_id)
            if not info or info._future is None:
                return False
            cancelled = info._future.cancel()
            if cancelled:
                info.status = TaskStatus.CANCELLED
                info.completion_time = datetime.now(timezone.utc)
            return cancelled


_task_manager: Optional[TaskManager] = None


def get_task_manager() -> TaskManager:
    """Return singleton TaskManager instance."""
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager
