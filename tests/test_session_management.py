import time

import pytest

from backend.profile_manager import update_profile
from backend.session_manager import SessionStore
from models.profile_models import LearnerProfile


def test_sessions_are_isolated():
    s = SessionStore()
    a, b = s.get(s.create()), s.get(s.create())
    a.documents["x"] = "secret"
    assert b.documents == {}
    assert a.session_id != b.session_id


def test_unknown_id_gets_fresh_session_not_existing_one():
    s = SessionStore()
    a = s.get(s.create())
    a.documents["x"] = 1
    other = s.get("not-a-real-id")
    assert other.session_id != a.session_id and other.documents == {}


def test_ttl_cleanup():
    s = SessionStore(ttl_minutes=1)
    sess = s.get(s.create())
    sess.last_seen = time.time() - 3600
    assert s.cleanup() == 1 and len(s) == 0


def test_reset_all_keeps_id_clears_data():
    s = SessionStore()
    sess = s.get(s.create())
    sid = sess.session_id
    sess.documents["d"] = 1
    sess.chat_history.append({"role": "user", "content": "hi"})
    sess.reset_all()
    assert sess.session_id == sid and not sess.documents and not sess.chat_history


def test_profile_update_and_validation():
    p = update_profile(LearnerProfile(), level="Advanced", name="  Asha  ")
    assert p.level == "Advanced" and p.name == "Asha"
    assert update_profile(p, name="   ").name == "Student"
    with pytest.raises(ValueError):
        update_profile(p, level="Wizard")
