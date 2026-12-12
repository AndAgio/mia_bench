"""File locks, so that jobs running at the same time never write the same folder, and atomic file writes.

A lock is the operating system's lock on a file: POSIX record locks (fcntl) on Linux and macOS, msvcrt's on Windows.
The system releases it when its process ends, even a killed one, so a crashed job never leaves a lock behind. POSIX
record locks hold across the nodes of a cluster on NFS and GPFS, and on Lustre mounted with the flock option. The
lock files stay in the folders; they hold no lock once their job has ended.
"""
import os
import socket
import time
from typing import Callable, Dict, Optional

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

# Seconds between two attempts to take a lock that another process holds.
POLL_SECONDS = 5.0

# Locks this process holds, by path, with their count: taking a lock again in the same process only counts it. A POSIX
# lock never blocks its own process, and closing any of the process's descriptors of the file would release it.
_HELD: Dict[str, list] = {}


def _lock_descriptor(fd: int) -> None:
    """Lock the file of fd without waiting; raise OSError when another process holds it."""
    if fcntl is not None:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _unlock_descriptor(fd: int) -> None:
    """Unlock the file of fd."""
    if fcntl is not None:
        fcntl.lockf(fd, fcntl.LOCK_UN)
    else:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


class FileLock:
    """An exclusive lock on a file, shared by every process, on any machine, that locks the same path.

    Use it as a context manager, which waits for the lock, or with try_acquire and release.
    """

    def __init__(self, path: str):
        """Prepare the lock of the file at path, created when first locked."""
        self.path = os.path.abspath(str(path))
        self.held = False

    def try_acquire(self) -> bool:
        """Take the lock if no other process holds it, and return whether this process holds it now."""
        if self.held:
            return True
        if self.path in _HELD:
            _HELD[self.path][1] += 1
            self.held = True
            return True
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            _lock_descriptor(fd)
        except OSError:
            os.close(fd)
            return False
        _HELD[self.path] = [fd, 1]
        self.held = True
        # Who holds the lock, for the message of the processes that wait for it.
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, f'{socket.gethostname()}, process {os.getpid()}'.encode(), 0)
        except (OSError, AttributeError):
            pass
        return True

    def acquire(self, on_wait: Optional[Callable[[str], None]] = None) -> None:
        """Take the lock, waiting while another process holds it; before waiting, call on_wait with its holder."""
        if self.try_acquire():
            return
        if on_wait is not None:
            on_wait(self.holder())
        while not self.try_acquire():
            time.sleep(POLL_SECONDS)

    def release(self) -> None:
        """Release the lock, if this object holds it."""
        if not self.held:
            return
        self.held = False
        entry = _HELD[self.path]
        entry[1] -= 1
        if entry[1] == 0:
            del _HELD[self.path]
            try:
                _unlock_descriptor(entry[0])
            finally:
                os.close(entry[0])

    def holder(self) -> str:
        """Return who holds the lock, as its holder wrote it (machine and process), or 'unknown'."""
        try:
            with open(self.path) as file:
                return file.read().strip() or 'unknown'
        except OSError:
            return 'unknown'

    def __enter__(self) -> 'FileLock':
        """Take the lock, waiting for it."""
        self.acquire()
        return self

    def __exit__(self, *exc_info) -> None:
        """Release the lock."""
        self.release()


def replace_atomically(path: str, write: Callable[[str], None]) -> None:
    """Write a file through write(temporary_path), then rename it to path: readers see the old file or the new one,
    never half of one, and two processes writing it at once leave one whole file."""
    temporary = f'{path}.{socket.gethostname()}.{os.getpid()}.tmp'
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
