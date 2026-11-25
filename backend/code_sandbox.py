"""Isolated code execution. Student code is NEVER run in the application process.

The only implemented sandbox is Docker: every run is a fresh, throw-away container with
  no network, no environment variables (so no secrets), a read-only root filesystem, a read-only bind mount holding
  only the source and input files, one small writable tmpfs, hard memory / CPU / process limits, all Linux
  capabilities dropped, and a wall-clock kill. If Docker is not available (for example on Hugging Face Spaces, or
  when CODE_EXECUTION=off) there is simply no sandbox: callers fall back to static analysis and AI review and must
  not claim that any test was run.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import Settings, settings as default_settings

log = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 10_000
MAX_CODE_CHARS = 20_000
COMPILE_TIMEOUT_S = 25
COMPILE_ERROR_EXIT = 125  # our own marker: the compile step failed
COMPILE_MARK = "__QG_COMPILE_ERROR__"

# language -> (source filename, compile command or None, run command). Paths are inside the container.
LANGUAGE_SPECS = {
    "python": ("main.py", None, "python /work/main.py"),
    "cpp": ("main.cpp", "g++ -O1 -std=c++17 -o /sandbox/prog /work/main.cpp", "/sandbox/prog"),
    "java": ("Main.java", "javac -d /sandbox /work/Main.java", "java -Xmx96m -cp /sandbox Main"),
}
_ENV_KEEP = ("PATH", "SYSTEMROOT", "DOCKER_HOST", "HOME", "USERPROFILE")


@dataclass
class RunResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    compile_error: bool = False
    duration_s: float = 0.0
    error: str = ""  # sandbox-level failure (not a program failure)


class Sandbox(ABC):
    @abstractmethod
    def available(self, language: str) -> bool: ...

    @abstractmethod
    def run(self, language: str, code: str, stdin: str, timeout_s: float = 5.0) -> RunResult: ...


def _image(language: str, cfg: Settings) -> str:
    return {"python": cfg.sandbox_image_python, "cpp": cfg.sandbox_image_cpp, "java": cfg.sandbox_image_java}[language]


def _clean_env() -> dict[str, str]:
    """Environment for the docker CLI only: PATH-like essentials, never API keys or other application secrets."""
    return {k: v for k, v in os.environ.items() if k in _ENV_KEEP}


def container_script(language: str, timeout_s: float) -> str:
    """Shell script executed inside the container: optional compile step, then the program under `timeout`."""
    _src, compile_cmd, run_cmd = LANGUAGE_SPECS[language]
    parts = []
    if compile_cmd:
        parts.append(f"if ! timeout {COMPILE_TIMEOUT_S} {compile_cmd}; then echo {COMPILE_MARK} >&2; exit {COMPILE_ERROR_EXIT}; fi")
    parts.append(f"timeout {int(max(1, timeout_s))} {run_cmd} < /work/input.txt")
    return "; ".join(parts)


def build_docker_command(language: str, container: str, workdir: str, timeout_s: float, cfg: Settings) -> list[str]:
    """The exact `docker run` argv (a list: no host shell involved). Pure, so the isolation flags are unit-testable."""
    return [
        "docker", "run", "--rm", "--name", container,
        "--network", "none",                                   # no network at all
        "--memory", f"{cfg.sandbox_memory_mb}m", "--memory-swap", f"{cfg.sandbox_memory_mb}m",  # hard memory cap, no swap
        "--cpus", "0.5", "--pids-limit", "64",                 # CPU share and fork-bomb limit
        "--read-only",                                         # immutable root filesystem
        "--tmpfs", "/sandbox:rw,exec,size=64m",                # the only writable place (compiler output); gone with the container
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--ulimit", "nofile=64:64", "--ulimit", "fsize=10000000",
        "--user", "65534:65534",                               # nobody
        "-v", f"{workdir}:/work:ro",                           # source + input only, read-only
        "-w", "/sandbox",
        _image(language, cfg), "sh", "-c", container_script(language, timeout_s),
    ]


class DockerSandbox(Sandbox):
    def __init__(self, cfg: Settings | None = None, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.cfg = cfg or default_settings
        self._run = runner
        self._daemon_ok: bool | None = None
        self._images: dict[str, bool] = {}

    def _docker(self, args: list[str], timeout: float = 15) -> subprocess.CompletedProcess:
        return self._run(["docker", *args], capture_output=True, text=True, timeout=timeout, env=_clean_env())

    def available(self, language: str) -> bool:
        if language not in LANGUAGE_SPECS:
            return False
        try:
            if self._daemon_ok is None:
                self._daemon_ok = self._docker(["version", "--format", "{{.Server.Version}}"]).returncode == 0
            if not self._daemon_ok:
                return False
            if language not in self._images:  # never pull images inside a request: a missing image means "unavailable"
                self._images[language] = self._docker(["image", "inspect", _image(language, self.cfg)]).returncode == 0
            return self._images[language]
        except (OSError, subprocess.SubprocessError):
            self._daemon_ok = False
            return False

    def run(self, language: str, code: str, stdin: str, timeout_s: float = 5.0) -> RunResult:
        if language not in LANGUAGE_SPECS or len(code) > MAX_CODE_CHARS:
            return RunResult(error="Unsupported language or code too large.")
        filename = LANGUAGE_SPECS[language][0]
        workdir = tempfile.mkdtemp(prefix="qg_sbx_")
        container = f"qg-sbx-{uuid.uuid4().hex[:12]}"
        start = time.time()
        try:
            Path(workdir, filename).write_text(code, encoding="utf-8")
            Path(workdir, "input.txt").write_text(stdin, encoding="utf-8")
            os.chmod(workdir, 0o755)  # readable by the unprivileged container user
            for f in Path(workdir).iterdir():
                os.chmod(f, 0o644)
            cmd = build_docker_command(language, container, workdir, timeout_s, self.cfg)
            try:
                proc = self._run(cmd, capture_output=True, text=True, timeout=timeout_s + COMPILE_TIMEOUT_S + 10, env=_clean_env())
            except subprocess.TimeoutExpired:
                try:
                    self._docker(["kill", container], timeout=10)
                except Exception:  # noqa: BLE001
                    log.warning("Could not kill container %s", container)
                return RunResult(timed_out=True, duration_s=time.time() - start)
            compile_error = proc.returncode == COMPILE_ERROR_EXIT
            return RunResult(stdout=proc.stdout[:MAX_OUTPUT_CHARS], stderr=proc.stderr.replace(COMPILE_MARK, "")[:MAX_OUTPUT_CHARS],
                             exit_code=proc.returncode, timed_out=proc.returncode == 124, compile_error=compile_error,
                             duration_s=time.time() - start)
        except OSError as exc:
            log.error("Sandbox run failed: %r", exc)
            return RunResult(error="The code sandbox could not be started.")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


def get_sandbox(cfg: Settings | None = None) -> Sandbox | None:
    """Return a Sandbox only when execution is allowed AND an isolated runtime exists; otherwise None (no execution at all)."""
    cfg = cfg or default_settings
    if cfg.code_execution == "off" or shutil.which("docker") is None:
        return None
    sandbox = DockerSandbox(cfg)
    return sandbox if any(sandbox.available(lang) for lang in LANGUAGE_SPECS) else None
