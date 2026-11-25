# QuizGen AI

Personalised AI quiz generator and study assistant (Gradio + RAG). Built in cycles; see status below.

## Status
| Phase | Feature | State |
|---|---|---|
| 1 | Config, Groq/Gemini providers, sessions, UI shell, settings | done |
| 2 | PDF upload/cleaning/chunking, syllabus editor | done |
| 3 | Gemini embeddings, FAISS index, retrieval, source/page references | done, verified live |
| 4 | Quiz generation (Groq/Gemini), structured JSON, Pydantic validation, bounded repair, RAG-grounded + source refs | done, verified live |
| 5 | Quiz UI: config form, one-at-a-time and all-questions views, navigation, mark for review, timer, confirm + submit, answer-key protection | done, verified in a real browser |
| 6 | Results dashboard, retry-incorrect with original preserved, improvement tracking, rule-based feedback, AI consistency review, AI-assisted short-answer grading | done, verified live |
| 7 | Coding challenges: coding quizzes, problems, code completion, workspace, static analysis + AI review, optional Docker sandbox, coding analytics | done; sandbox execution unverified here (no Docker) |
| 8 | Performance analytics: dashboard, Plotly charts, topic analysis, learning progress, CSV and PDF export | done, verified in a real browser |
| 9 | AI Study Assistant: chat over your material with citations, follow-ups, quiz and coding help | done, verified live (Groq and Gemini) and in a real browser |
| 10 | Deployment polish | pending |

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # add GROQ_API_KEY and/or GEMINI_API_KEY (Gemini is required for embeddings)
                          # model IDs change: Settings > Test connection lists the models your key can use
python app.py             # http://localhost:7860 (honours $PORT)
python -m pytest tests -q --ignore=tests/test_live_integration.py   # offline tests
python -m pytest tests/test_live_integration.py -q -rs              # real API calls (uses your quota)
```

## How the RAG pipeline works
PDF (PyMuPDF) -> clean (headers/footers, hyphenation, page numbers) -> unit/topic detection (PDF outline or headings)
-> overlapping chunks (~`CHUNK_SIZE` tokens, `CHUNK_OVERLAP` overlap; ~4 chars/token estimate)
-> Gemini embeddings (`EMBEDDING_DIM`, cached per session) -> session FAISS index (cosine) -> filtered top-k retrieval
-> labelled context `[S1] file, p.N, unit, topic` with a character budget.

## Quiz generation
`QuizGenerator` selects grounded context (RAG, or evenly sampled scope chunks when no objective is given) -> renders `prompts/` templates
-> calls the active provider in JSON mode -> `quiz_validator` checks every field (types, 4 distinct MCQ options, valid answer, explanation,
difficulty, marks, duplicates, cited source exists, content overlaps its source, fill-blank answer appears in source) -> on failure sends the exact
errors back for a repair (at most `MAX_LLM_RETRIES`). A quiz that never validates is **not shown**. Question ids, topic, unit and page come from
retrieval metadata, never from the model.

Answer-key protection: correct answers and explanations live only in server-side session state; the quiz page renders question text and options
until the quiz is submitted (or the timer expires). Scoring is plain Python (`quiz_evaluator`); short answers use keyword match and are labelled approximate.

## Evaluation and quality
- **Consistency review.** After structural validation, an AI second opinion checks answer-vs-source, explanation-vs-key and ambiguity; flagged questions are
  repaired, or removed on the last attempt (the quiz shows a warning). This lowers, but cannot eliminate, wrong questions. Set `QUIZ_REVIEW=false` to skip it.
- **Short answers.** Keyword matching (with stemming) is exact and deterministic. Only answers it cannot settle go to an AI grader (`AI_SHORT_ANSWER_GRADING`);
  those results are labelled "AI-assisted - approximate", give at most half marks for partial credit, and never count as "fully correct".
- **Retry.** "Retry incorrect questions" starts a new attempt (options reshuffled) from the wrong ones. The original attempt and score are kept untouched.

## Coding challenges and code execution
Student code is **never** run in the application process. Execution happens only in a separate, throw-away Docker container (no network, no env vars/secrets,
read-only filesystem, memory/CPU/PID/time limits, all capabilities dropped, non-root). It is enabled automatically when Docker and the images
(`SANDBOX_IMAGE_*`) are present. Without Docker (e.g. Hugging Face Spaces) the app uses static analysis + an AI review, says so on every result, shows every
test as "Not run", and never reports a pass. Reference solutions and hidden tests stay on the server; the solution is sent to the browser only on request.

## Performance analytics
Computed in plain Python from the session's submitted quizzes and code submissions (`backend/analytics.py`); no model calls.
- Headline numbers and charts use **original** attempts only. Retries are shown separately (improvement, questions fixed).
- Accuracy = correct / answered. Quiz score = marks obtained / total marks. Skipped questions do not make a topic weak.
- A topic is *strong* (80%+) or *weak* (below 60%) only after 2 or more answered questions or coding problems.
- Trend charts need at least 2 quizzes; until then the page says so instead of drawing them.
- "Verified" coding results mean every test really ran and passed. AI-assessed results are always shown separately.
- Exports: quiz history, coding performance and topic performance as CSV (UTF-8; formula-like cells are neutralised) and a PDF report.
  The PDF uses a built-in Latin font, so Devanagari and other non-Latin text appears as `?` there (the report says so); CSVs keep it.

## AI Study Assistant
Flow per message: detect follow-up / quiz / coding intent -> choose passages (FAISS retrieval with Gemini embeddings, or the passages of the
previous answer for "explain that again") -> build a bounded prompt (learner profile, recent history, passages, quiz or coding record)
-> Groq or Gemini -> check the answer.
- Every answer carries a label: from your material / partly / not source-verified / not found / general knowledge / based on your record.
  Document name, page, unit and topic come from retrieval metadata; citation labels that do not exist are deleted. If the model forgets to cite,
  it is asked once more; labels are never added by the app.
- A citation shows which passage the model *says* supports a statement. Open the source to check it; the app cannot prove it.
- Only the last `CHAT_HISTORY_MESSAGES` messages (within `CHAT_HISTORY_CHARS`) are sent to the model.
- Only submitted quizzes are shared with it. Hidden tests are never shared; the reference solution only after you reveal it. While hinting,
  long code blocks are withheld.
- Uploaded text is marked as untrusted data, and answers are stripped of images, raw HTML and clickable links, with API keys redacted.
  This reduces prompt-injection risk but cannot rule it out.
- Chat history lives only in the browser session and is removed by "Clear chat" or "Reset session data".

## Limits
- Session-only: documents, indexes, results and chat live in memory and are lost on restart / after `SESSION_TTL_MINUTES`.
- Scanned (image-only) PDFs are rejected; OCR is not supported.
- Free API tiers have per-minute token limits (e.g. Groq 8,000 TPM for `openai/gpt-oss-120b`): rapid use shows a "rate limit" message; wait and retry.
- The quiz validator checks structure and grounding, not factual quality. Generation can occasionally fail all repair attempts; generate again.
- Hugging Face Spaces: set keys as Space secrets; the app binds to `$PORT` and sends no telemetry.
