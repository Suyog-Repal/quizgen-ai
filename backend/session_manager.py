"""Server-side session store. Each browser session gets an isolated SessionData."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from config import settings
from models.profile_models import LearnerProfile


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
    def __init__(self, ttl_minutes: int = 120):
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_minutes * 60

    def create(self) -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self._sessions[sid] = SessionData(sid)
        return sid

    def get(self, sid: str | None) -> SessionData:
        """Return the session for `sid`; unknown/expired ids get a *new* session (never someone else's)."""
        self.cleanup()
        with self._lock:
            sess = self._sessions.get(sid or "")
            if sess is None:
                sess = SessionData(uuid.uuid4().hex)
                self._sessions[sess.session_id] = sess
            sess.last_seen = time.time()
            return sess

    def delete(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def cleanup(self) -> int:
        cutoff = time.time() - self._ttl
        with self._lock:
            stale = [s for s, d in self._sessions.items() if d.last_seen < cutoff]
            for s in stale:
                del self._sessions[s]
        return len(stale)

    def __len__(self) -> int:
        return len(self._sessions)


store = SessionStore(settings.session_ttl_minutes)
