# QuizGen AI — Cycle 5 audit (25 Nov 2026, before changes)

Scope: all 53 application modules, prompts, tests, configuration, a running local instance, and the Hugging Face account.

## Healthy
- No missing files, no broken imports, no top-level import cycles.
- Only one unreferenced function (`text_chunker.estimate_tokens`, used by tests).
- `.env` is git-ignored and no tracked or committable file contains a configured key.
- A running app refused every attempt to fetch `.env`, source files, git config, system files and temp files; no key appeared in any
  response or in the server log.
- Offline suite at the start of the cycle: 403 passed, 1 skipped.

## Findings to fix

| # | Area | Finding | Severity |
|---|---|---|---|
| Q1 | Quiz | One bad question fails the whole attempt; the repair asks for the full quiz again | High |
| Q2 | Quiz | 10+ questions are requested in one call, too large for Groq's free per-minute limit | High |
| Q3 | Quiz | The AI reviewer sees only the first 1800 characters of a passage, so later facts look unsupported | High |
| Q4 | Quiz | Exact-word support checks reject plurals, paraphrases and "which is NOT" questions | Medium |
| A1 | Assistant | Citation labels are checked for existence only, not against the passage wording | Medium |
| A2 | Assistant | Follow-ups and quiz/code requests are recognised in English only | Medium |
| A3 | Assistant | "Material only" can still answer from general knowledge when a quiz or code record is attached | Medium |
| A4 | Assistant | Instruction-like text in a PDF reaches the model (it produced a quiz topic from an injected page) | Medium |
| A5 | Assistant | During a retry, the assistant can still look up the answers of the quiz being taken | Low |
| C1 | Analytics | Hindi/Marathi text prints as `?` in the PDF | Medium |
| D1 | Coding | The AI review is sent hidden test cases and its text is shown to the student | High |
| D2 | Coding | With a sandbox, error output from a hidden test is shown, so student code can print hidden inputs | High |
| D3 | Coding | Execution defaults to `auto`, although the sandbox has never been tested | Medium |
| E1 | Sessions | After a session expires, an open tab gets a new empty session on every click | Medium |
| E2 | Sessions | Closed tabs keep documents in memory for the full lifetime; unlimited sessions and documents | Medium |
| E3 | Files | Uploaded PDFs stay on disk until the cache purge | Low |
| E4 | Server | `/monitoring` is enabled; no upload size limit at the server; no log redaction | Medium |
| U1 | UI | Saved profile changes do not reach an already opened quiz form; reset leaves old settings on screen | Low |
| P1 | Deploy | No Space metadata, unpinned dependencies, test tools in production requirements, thin `.gitignore` | High |
| P2 | Deploy | Free CPU hosting is **not available**: see below | Blocker (platform) |

## Hosting constraint (checked 25 Nov 2026)
- The account is a free personal account (not PRO).
- Hugging Face docs: creating a Gradio Space that runs on compute, including CPU Basic, requires a paid plan. Free accounts in good
  standing may host up to 2 Gradio Spaces on ZeroGPU.
- A public Space `quizgen-ai` already exists on ZeroGPU. It still holds the chatbot template and fails with
  `No @spaces.GPU function detected during startup`.
- Sources: <https://huggingface.co/docs/hub/spaces-overview>, <https://huggingface.co/docs/hub/spaces-gpus>,
  <https://huggingface.co/docs/hub/spaces-zerogpu>

## Outcome (end of Cycle 5)

| Finding | Result | Evidence |
|---|---|---|
| Q1–Q4 | Fixed | `tests/test_quiz_reliability.py`; live Groq: 10 of 10 questions from two PDFs |
| A1 | Improved (wording check, not proof of meaning) | `tests/test_assistant.py`; live and browser citation checks |
| A2 | Improved (word lists for six further languages/variants) | tests; live Hindi follow-up on Groq |
| A3, A5 | Fixed | tests; browser material-only refusal |
| A4 | Reduced (common English phrasings only) | tests |
| C1 | Fixed for display; copying Devanagari from the PDF can be imperfect | tests, rendered pages |
| D1–D3 | Fixed; the sandbox itself remains untested | `tests/test_deployment.py` |
| E1–E4 | Fixed | `tests/test_deployment.py`, running-server probes |
| U1 | Fixed | browser |
| P1 | Fixed | clean Linux install (Python 3.12) and test run |
| P2 | Open: needs the owner's decision | see README section 10 |

Found during browser testing and fixed:
- The quiz form stayed on "General knowledge" after material was uploaded.
- A short titled section was filed under the next section's topic and page range, so citations could name the wrong section.
- An exhausted daily quota told the student to "wait a moment".

Not verified: Gemini text generation on the final code (daily quota exhausted), code execution (no Docker), and an actual
Hugging Face deployment (nothing was pushed).
