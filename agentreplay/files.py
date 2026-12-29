"""Advisory locks and atomic publication. Stdlib only; works on POSIX and Windows."""
import os, time
from contextlib import contextmanager
from pathlib import Path
try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

class LockBusy(OSError):
    pass

@contextmanager
def lock(path, timeout=10.0):
    """Exclusive lock on the sidecar PATH.lock. Only cooperating (agentreplay) processes honor it.
    The sidecar is left in place on purpose: deleting it would race with a waiter."""
    name = f"{path}.lock"
    deadline, f = time.monotonic() + timeout, None
    try:
        if fcntl or msvcrt:
            f = open(name, "a+b")
        while True:
            try:
                if fcntl:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                elif msvcrt:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:  # fallback: exclusive create (a crash leaves the file behind)
                    f = open(name, "x")
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise LockBusy(f"{path} is locked by another process")
                time.sleep(0.05)
        try:
            yield
        finally:
            if msvcrt and not fcntl:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            elif not fcntl:
                f.close()
                os.remove(name)
    finally:
        if f:
            f.close()

class AtomicFile:
    """Streams to PATH.partial and renames to PATH on close, so PATH is never half-written.
    A crash leaves the .partial as evidence. Never overwrites."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.partial = Path(f"{self.path}.partial")
        if not self.path.parent.is_dir():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = lock(self.path, timeout=0)
        self._lock.__enter__()
        try:
            if self.path.exists():
                raise FileExistsError(f"trace already exists: {self.path}")
            self.f = open(self.partial, "x", encoding="utf-8", newline="\n")
        except BaseException:
            self._lock.__exit__(None, None, None)
            raise

    def write(self, text):
        self.f.write(text)
        self.f.flush()

    def close(self):
        if self.f.closed:
            return
        try:
            os.fsync(self.f.fileno())
            self.f.close()
            os.replace(self.partial, self.path)
        finally:
            self._lock.__exit__(None, None, None)
