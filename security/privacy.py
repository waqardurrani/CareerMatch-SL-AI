"""Privacy notice text and temporary-file lifecycle management."""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

PRIVACY_NOTICE = """\
**Privacy notice — please read before submitting**

- CareerMatch AI does not use a database and does not permanently store your CV, job description or generated documents.
  Results are kept only in your current session and are discarded when you close or refresh the page.
- To generate results, the text you submit is **sent to an external AI model provider** (OpenRouter and the free
  model provider it routes to). Those providers have their own data-handling, logging and retention policies,
  which vary by model and may change. This application cannot guarantee confidentiality or zero retention by them.
- Free models may use submitted data to improve their services depending on the provider. Do not submit information
  you are not comfortable sharing (for example national ID numbers, bank details or health information).
- Downloaded Word files are generated in memory for your download and are not saved on the server.
- The app does not log the content of your CV or job description.
"""

ACK_LABEL = "I have read the privacy notice and consent to my text being sent to an external AI provider."


class TempFileManager:
    """Creates short-lived files in a private directory and deletes them automatically."""

    def __init__(self, ttl_seconds: int = 900, base_dir: str | None = None):
        self.ttl = ttl_seconds
        self.base = Path(base_dir or tempfile.mkdtemp(prefix="careermatch_"))
        self.base.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        atexit.register(self.cleanup_all)

    def write_bytes(self, filename: str, data: bytes) -> str:
        safe = "".join(c for c in filename if c.isalnum() or c in "._- ") or "document.docx"
        folder = self.base / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / safe
        path.write_bytes(data)
        os.chmod(path, 0o600)
        self.cleanup_expired()
        self._schedule()
        return str(path)

    def cleanup_expired(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        removed = 0
        with self._lock:
            for child in list(self.base.iterdir()):
                try:
                    if now - child.stat().st_mtime > self.ttl:
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
                except FileNotFoundError:
                    pass
        return removed

    def cleanup_all(self) -> None:
        shutil.rmtree(self.base, ignore_errors=True)

    def _schedule(self) -> None:
        with self._lock:
            if self._timer is None or not self._timer.is_alive():
                self._timer = threading.Timer(self.ttl + 5, self._tick)
                self._timer.daemon = True
                self._timer.start()

    def _tick(self) -> None:
        self.cleanup_expired()
        if any(self.base.iterdir()):
            self._schedule()

    def list_files(self) -> list[Path]:
        return [p for p in self.base.rglob("*") if p.is_file()]
