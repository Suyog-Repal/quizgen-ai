"""Server-side session store. Each browser session gets an isolated SessionData."""
from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from config import settings
from models.profile_models import LearnerProfile

log = logging.getLogger(__name__)
_SESSION_ID = re.compile(r"[0-9a-f]{32}")


@dataclass
class SessionData:
    session_id: str
    profile: LearnerProfile = field(default_factory=LearnerProfile)
    # Document state (kept separate from quiz state)
    documents: dict[str, Any] = field(default_factory=dict)  # doc_id -> processed document
    syllabus: list[dict] = field(default_factory=list)
    indexes: dict[str, Any] = field(default_factory=dict)  # doc_id -> vector index
    # Quiz state
    current_quiz: Any = None  # QuizAttempt (selected answers live inside it)
    quiz_results: list[Any] = field(default_factory=list)
    quiz_history: list[Any] = field(default_factory=list)  # every submitted QuizAttempt (originals and retries), kept intact
    current_problem: Any = None  # CodingWorkspace for the Coding Challenges page
    # Coding, assistant, analytics
    coding_progress: list[dict] = field(default_factory=list)  # one dict per code submission
    chat_history: list[Any] = field(default_factory=list)  # ChatMessage objects, this session only
    activity: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)

    def reset_quiz_state(self) -> None:
        self.current_quiz = None

    def reset_all(self) -> None:
        """Wipe everything (documents, indexes, results) but keep the session id."""
        self.__dict__.update(SessionData(self.session_id).__dict__)


class SessionStore:
    def __init__(self, ttl_minutes: int = 120, max_sessions: int = 300):
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_minutes * 60
        self._max = max(1, max_sessions)
        self.on_remove: list[Callable[[SessionData], None]] = []  # e.g. delete the session's exported files

    def _removed(self, sessions: list[SessionData]) -> None:
        for sess in sessions:
            for hook in self.on_remove:
                try:
                    hook(sess)
                except Exception:  # noqa: BLE001 - cleanup must not break a request
                    log.warning("Session cleanup hook failed", exc_info=True)

    def _add(self, sid: str) -> tuple[SessionData, list[SessionData]]:
        """Caller holds the lock. Evicts the least recently used sessions beyond the limit."""
        sess = self._sessions[sid] = SessionData(sid)
        evicted = []
        while len(self._sessions) > self._max:
            oldest = min((s for s in self._sessions.values() if s is not sess), key=lambda s: s.last_seen)
            evicted.append(self._sessions.pop(oldest.session_id))
        return sess, evicted

    def create(self) -> str:
        with self._lock:
            sess, evicted = self._add(uuid.uuid4().hex)
        self._removed(evicted)
        return sess.session_id

    def get(self, sid: str | None) -> SessionData:
        """Return the session for `sid`; unknown or expired ids get a new, empty session (never someone else's).

        Ids come only from server-held UI state, never from the browser, so an expired id is reused: the open tab then stays on
        one fresh session instead of getting a different one on every click.
        """
        self.cleanup()
        evicted: list[SessionData] = []
        with self._lock:
            sess = self._sessions.get(sid or "")
            if sess is None:
                sess, evicted = self._add(sid if sid and _SESSION_ID.fullmatch(sid) else uuid.uuid4().hex)
            sess.last_seen = time.time()
        self._removed(evicted)
        return sess

    def delete(self, sid: str | None) -> None:
        with self._lock:
            sess = self._sessions.pop(sid or "", None)
        if sess is not None:
            self._removed([sess])

    def cleanup(self) -> int:
        cutoff = time.time() - self._ttl
        with self._lock:
            stale = [self._sessions.pop(s) for s, d in list(self._sessions.items()) if d.last_seen < cutoff]
        self._removed(stale)
        return len(stale)

    def __len__(self) -> int:
        return len(self._sessions)


store = SessionStore(settings.session_ttl_minutes, settings.max_sessions)
