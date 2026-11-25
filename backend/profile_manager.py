from __future__ import annotations

from pydantic import ValidationError

from models.profile_models import LearnerProfile


def update_profile(current: LearnerProfile, **fields) -> LearnerProfile:
    """Return a validated updated profile; raise ValueError with a readable message on bad input."""
    data = current.model_dump()
    data.update({k: v for k, v in fields.items() if v is not None})
    if isinstance(data.get("name"), str):
        data["name"] = data["name"].strip()[:40] or "Student"
    try:
        return LearnerProfile(**data)
    except ValidationError as exc:
        raise ValueError("; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())) from exc
