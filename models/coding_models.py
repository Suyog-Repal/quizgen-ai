from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field

LANGUAGES = ["Python", "C++", "Java"]
LANG_KEY = {"Python": "python", "C++": "cpp", "Java": "java"}  # sandbox / editor keys
EDITOR_LANG = {"Python": "python", "C++": "cpp", "Java": "c"}  # gr.Code has no Java mode; C-style highlighting is the closest
TOPICS = ["Arrays", "Strings", "Linked Lists", "Stacks and Queues", "Trees", "Graphs", "Sorting and Searching", "Recursion",
          "Greedy Algorithms", "Dynamic Programming", "Hashing"]
BLANK = "___BLANK___"  # marks the missing code in code-completion challenges

MISTAKE_TAGS = ["off_by_one", "missing_base_case", "wrong_loop_bounds", "unhandled_edge_case", "inefficient_algorithm",
                "wrong_data_structure", "incorrect_logic", "syntax_error", "input_output_format", "integer_overflow",
                "uninitialized_variable", "infinite_loop", "other"]


class IOCase(BaseModel):
    """One test case: stdin text and the exact stdout expected."""
    input: str
    expected_output: str
    hidden: bool = True  # hidden cases are never shown to the student, not even their expected output


class CodingProblem(BaseModel):
    problem_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    kind: Literal["problem", "completion"]
    language: str  # language the problem was generated for
    title: str
    statement: str
    input_format: str = ""
    output_format: str = ""
    constraints: str = ""
    sample_input: str = ""
    sample_output: str = ""
    explanation: str = ""
    difficulty: Literal["Easy", "Medium", "Hard"]
    topic: str
    tests: list[IOCase]
    solution: str  # reference solution: stored on the server and revealed only after a submission
    starter_code: dict[str, str] = Field(default_factory=dict)  # language name -> starter template
    accepted_completions: list[str] = Field(default_factory=list)  # completion kind only
    verification: Literal["executed", "ai_traced", "unverified"] = "unverified"
    warnings: list[str] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    created_at: float = Field(default_factory=time.time)

    def public_view(self) -> dict:
        """Everything the student may see before submitting: no solution and no hidden test data."""
        return {"title": self.title, "statement": self.statement, "input_format": self.input_format,
                "output_format": self.output_format, "constraints": self.constraints, "sample_input": self.sample_input,
                "sample_output": self.sample_output, "difficulty": self.difficulty, "topic": self.topic, "kind": self.kind,
                "n_tests": len(self.tests), "n_hidden": sum(t.hidden for t in self.tests)}


class TestOutcome(BaseModel):
    index: int
    hidden: bool
    status: Literal["passed", "failed", "timeout", "error", "not_run"]
    actual: str = ""  # shown only for visible cases
    expected: str = ""  # shown only for visible cases
    detail: str = ""
    time_s: float = 0.0


class StaticReport(BaseModel):
    syntax_ok: bool | None = None  # None = could not be checked for this language
    syntax_error: str = ""
    issues: list[str] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)  # e.g. "nested loops (depth 2)"
    risky: list[str] = Field(default_factory=list)  # constructs that would be blocked in a sandbox


class AIReview(BaseModel):
    verdict: Literal["likely_correct", "likely_incorrect", "uncertain"] = "uncertain"
    summary: str = ""
    time_complexity: str = ""
    space_complexity: str = ""
    logic_issues: list[str] = Field(default_factory=list)
    edge_cases_missed: list[str] = Field(default_factory=list)
    readability: str = ""
    suggestions: list[str] = Field(default_factory=list)
    mistake_tags: list[str] = Field(default_factory=list)


class CodingEvaluation(BaseModel):
    mode: Literal["sandbox", "ai_review"]
    executed: bool
    tests: list[TestOutcome] = Field(default_factory=list)
    passed: int = 0
    total: int = 0
    verdict: Literal["passed", "failed", "error", "matches_reference", "likely_correct", "likely_incorrect", "uncertain"]
    completed_verified: bool = False  # all tests actually executed and passed
    completed_ai: bool = False  # judged likely correct WITHOUT execution (unverified)
    static: StaticReport = Field(default_factory=StaticReport)
    ai: AIReview | None = None
    ai_note: str = ""
    exact_match: bool = False  # completion kind: matches a reference completion after whitespace normalisation
    notes: list[str] = Field(default_factory=list)


class CodingWorkspace(BaseModel):
    """Server-side state of the coding problem a student is working on."""
    problem: CodingProblem
    language: str
    drafts: dict[str, str] = Field(default_factory=dict)  # language name -> latest code
    attempts: int = 0
    last: CodingEvaluation | None = None
    last_code: str = ""  # the code that produced `last`
    solution_unlocked: bool = False  # becomes True after the first submission
