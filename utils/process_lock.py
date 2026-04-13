"""Single-instance process lock helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


class ProcessAlreadyRunningError(RuntimeError):
    """Raised when another bot instance already owns the startup lock."""


class SingleInstanceLock:
    """Prevent multiple bot instances from running at the same time."""

    def __init__(self, name: str, lock_file: Path | None = None):
        self.name = name
        self.lock_file = Path(lock_file) if lock_file else None
        self._mutex_handle = None
        self._file_handle = None

    def acquire(self) -> None:
        if os.name == "nt":
            self._acquire_windows_mutex()
            return
        self._acquire_file_lock()

    def release(self) -> None:
        if os.name == "nt":
            self._release_windows_mutex()
            return
        self._release_file_lock()

    def _acquire_windows_mutex(self) -> None:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.GetLastError.restype = ctypes.c_ulong
        kernel32.ReleaseMutex.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        handle = kernel32.CreateMutexW(None, True, self.name)
        if not handle:
            raise OSError("Could not create process mutex")

        error_code = kernel32.GetLastError()
        if error_code == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(handle)
            raise ProcessAlreadyRunningError("Another bot instance is already running")

        self._mutex_handle = handle

    def _release_windows_mutex(self) -> None:
        if self._mutex_handle is None:
            return

        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.ReleaseMutex(self._mutex_handle)
        kernel32.CloseHandle(self._mutex_handle)
        self._mutex_handle = None

    def _acquire_file_lock(self) -> None:
        import fcntl

        if self.lock_file is None:
            raise ValueError("lock_file is required on non-Windows systems")

        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_file.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise ProcessAlreadyRunningError("Another bot instance is already running") from exc

        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self._file_handle = handle

    def _release_file_lock(self) -> None:
        if self._file_handle is None:
            return

        import fcntl

        try:
            fcntl.flock(self._file_handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._file_handle.close()
            self._file_handle = None


def build_instance_lock(project_root: Path) -> SingleInstanceLock:
    """Create a stable single-instance lock for the current project."""
    normalized_root = str(project_root.resolve()).lower()
    digest = hashlib.sha1(normalized_root.encode("utf-8")).hexdigest()[:16]
    mutex_name = f"Local\\HRAssistantBot_{digest}"
    lock_file = project_root / "data" / ".bot.instance.lock"
    return SingleInstanceLock(name=mutex_name, lock_file=lock_file)
