# QuizGen AI

Personalised AI quiz generator and study assistant (Gradio + RAG). Built in cycles; see status below.

## Status
| Phase | Feature | State |
|---|---|---|
| 1 | Config, Groq/Gemini providers, sessions, UI shell, settings | done |
| 2 | PDF upload/cleaning/chunking, syllabus editor | done |
| 3 | Gemini embeddings, FAISS index, retrieval, source/page references | done (live Gemini call untested - no key yet) |
| 4 | Quiz generation (Groq/Gemini), structured JSON, Pydantic validation, bounded repair, RAG-grounded + source refs | done, verified live |
| 5 | Quiz UI: config form, one-at-a-time and all-questions views, navigation, mark for review, timer, confirm + submit, answer-key protection | done, verified in a real browser |
| 6 | Results dashboard, retry-incorrect with original preserved, improvement tracking, rule-based feedback, AI consistency review, AI-assisted short-answer grading | done, verified live (Groq) |
| 7 | Coding challenges: coding quizzes, problems, code completion, workspace, static analysis + AI review, optional Docker sandbox, coding analytics | done; sandbox execution unverified here (no Docker) |
| 8-10 | Analytics page + charts + exports, AI study assistant, deployment polish | pending (Analytics and Assistant are hidden from the sidebar until built) |

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # add GROQ_API_KEY and/or GEMINI_API_KEY (Gemini is required for embeddings)
                          # model IDs change: Settings > Test connection lists the models your key can use
python app.py             # http://localhost:7860 (honours $PORT)
python -m pytest tests -q
```

## How the RAG pipeline works
PDF (PyMuPDF) -> clean (headers/footers, hyphenation, page numbers) -> unit/topic detection (PDF outline or headings)
-> overlapping chunks (~`CHUNK_SIZE` tokens, `CHUNK_OVERLAP` overlap; ~4 chars/token estimate)
-> Gemini embeddings (`EMBEDDING_DIM`, cached per session) -> session FAISS index (cosine) -> filtered top-k retrieval
-> labelled context `[S1] file, p.N, unit, topic` with a character budget.

## Limits
- Session-only: documents, indexes and results live in memory and are lost on restart / after `SESSION_TTL_MINUTES`.
- Scanned (image-only) PDFs are rejected; OCR is not supported.
- Hugging Face Spaces: set keys as Space secrets; the app binds to `$PORT` and sends no telemetry.

## Quiz generation
`QuizGenerator` selects grounded context (RAG, or evenly sampled scope chunks when no objective is given) -> renders `prompts/` templates
-> calls the active provider in JSON mode -> `quiz_validator` checks every field (types, 4 distinct MCQ options, valid answer, explanation,
difficulty, marks, duplicates, cited source exists, content overlaps its source, fill-blank answer appears in source) -> on failure sends the exact
errors back for a repair (at most `MAX_LLM_RETRIES`). A quiz that never validates is **not shown**. Question ids, topic, unit and page come from
retrieval metadata, never from the model.

Answer-key protection: correct answers and explanations live only in server-side session state; the quiz page renders question text and options
until the quiz is submitted (or the timer expires). Scoring is plain Python (`quiz_evaluator`); short answers use keyword match and are labelled approximate.

## Known limitations
- The validator checks structure and grounding, not factual quality: a model can still write a weak or subtly wrong question. Review explanations.
- Gemini quiz generation takes ~20 s; Groq ~3 s.
- Live tests (`tests/test_live_integration.py`) call the real APIs and are skipped when keys are missing.

## Evaluation and quality (Cycle 3)
- **Consistency review.** After structural validation, an AI second opinion checks answer-vs-source, explanation-vs-key and ambiguity; flagged questions are
  repaired, or removed on the last attempt (the quiz shows a warning). Deterministic checks also catch ambiguous options ("all of the above"), explanations
  that describe a different option than the key, and keyed answers whose distinguishing words are absent from the cited source. This lowers, but cannot
  eliminate, wrong questions. Set `QUIZ_REVIEW=false` to skip the extra model call.
- **Short answers.** Keyword matching (with stemming) is exact and deterministic. Only answers it cannot settle go to an AI grader (`AI_SHORT_ANSWER_GRADING`);
  those results are labelled "AI-assisted - approximate", give at most half marks for partial credit, and never count as "fully correct".
- **Retry.** "Retry incorrect questions" starts a new attempt (options reshuffled) from the wrong ones. The original attempt and score are kept untouched.

## Coding challenges and code execution
Student code is **never** run in the application process. Execution happens only in a separate, throw-away Docker container (no network, no env vars/secrets,
read-only filesystem, memory/CPU/PID/time limits, all capabilities dropped, non-root). It is enabled automatically when Docker and the images
(`SANDBOX_IMAGE_*`) are present. Without Docker (e.g. Hugging Face Spaces) the app uses static analysis + an AI review, says so on every result, shows every
test as "Not run", and never reports a pass. Reference solutions and hidden tests stay on the server; the solution is sent to the browser only on request.
