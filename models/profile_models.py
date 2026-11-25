from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Level = Literal["Beginner", "Intermediate", "Advanced"]
Difficulty = Literal["Easy", "Medium", "Hard", "Mixed"]
Goal = Literal["University Exams", "Competitive Exams", "Interview Preparation", "General Learning"]
ExplanationStyle = Literal["Short", "Detailed", "Step-by-step"]
QuestionFormat = Literal["MCQ", "True / False", "Fill in the Blanks", "Short Answer", "Mixed"]


class LearnerProfile(BaseModel):
    name: str = "Student"
    level: Level = "Intermediate"
    language: str = "English"
    difficulty: Difficulty = "Mixed"
    question_format: QuestionFormat = "MCQ"
    goal: Goal = "University Exams"
    explanation_style: ExplanationStyle = "Short"
    subject: str = ""

    def to_prompt_text(self) -> str:
        """Compact description injected into LLM prompts."""
        return (
            f"Learner level: {self.level}. Language: {self.language}. Goal: {self.goal}. "
            f"Explanation style: {self.explanation_style}. Preferred difficulty: {self.difficulty}."
            + (f" Subject focus: {self.subject}." if self.subject else "")
        )
