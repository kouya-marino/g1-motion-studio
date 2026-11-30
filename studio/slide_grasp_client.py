"""Editor side of the slide-grasp simulator: starts studio/slide_grasp/worker.py as a separate process and
talks to it (one JSON request / answer per line). The worker loads humanoid-g1's code with pinocchio / pink /
serial stand-ins and changes its working folder; none of that touches the editor's process.
"""
import json
import os
import subprocess
import sys
import threading
from typing import Optional

from core import config

WORKER = os.path.join(config.ROOT, "studio", "slide_grasp", "worker.py")
LOG = os.path.join(config.ROOT, "studio", "slide_grasp", "out", "worker.log")
G1_HUMANOID = os.path.join(os.path.expanduser("~"), "robot", "Workspace", "prashant", "g1_stack", "apps", "humanoid-g1")


class SimError(RuntimeError):
    """The simulator refused or failed a request (message from the worker)."""


def find_humanoid_repo() -> Optional[str]:
    """G1SIM_HUMANOID_REPO, else humanoid-g1 next to this repo, else the G1's copy through ~/robot (sshfs)."""
    for p in (os.environ.get("G1SIM_HUMANOID_REPO", "").strip(),
              os.path.join(os.path.dirname(config.ROOT), "humanoid-g1"), G1_HUMANOID):
        if p and os.path.isdir(os.path.join(p, "upper_body")):
            return os.path.abspath(p)
    return None


class SimWorker:
    def __init__(self, humanoid_repo: Optional[str] = None, python: str = sys.executable):
        self.repo = humanoid_repo or find_humanoid_repo()
        self.python = python
        self.proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next = 0

    @property
    def available(self) -> bool:
        return self.repo is not None

    def _start(self) -> None:
        if not self.available:
            raise SimError("no humanoid-g1 checkout: set G1SIM_HUMANOID_REPO (or mount ~/robot)")
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        env = dict(os.environ, G1SIM_HUMANOID_REPO=self.repo, PYTHONIOENCODING="utf-8")
        self._log = open(LOG, "a", encoding="utf-8")
        self.proc = subprocess.Popen([self.python, "-u", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self._log, text=True, encoding="utf-8", env=env, cwd=config.ROOT)

    def call(self, cmd: str, **args):
        """One request; returns its data or raises SimError. Starts the worker on first use (or after a crash)."""
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self._next += 1
            req = {"id": self._next, "cmd": cmd, "args": args}
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                self.proc = None
                raise SimError(f"the simulator stopped ({e}); see {LOG}")
            if not line:
                self.proc = None
                raise SimError(f"the simulator stopped; see {LOG}")
            msg = json.loads(line)
            if not msg.get("ok"):
                raise SimError(msg.get("error", "failed"))
            return msg.get("data")

    def close(self) -> None:
        with self._lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()
            self.proc = None
