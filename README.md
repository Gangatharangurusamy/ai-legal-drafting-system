# Pearson Specter Litt — Document Workflow

A small internal tool for a litigation team: drop in messy legal documents, get back an editable
draft case memo that's grounded in those documents. Operators can edit the draft; the system
quietly learns from those edits so the next memo needs fewer corrections.

The draft we generate is an **Internal Case Memo** with six sections — Parties, Key Facts,
Timeline, Issues, Risks, Recommendations. Every factual sentence carries an inline citation back
to the document page and chunk it came from. If the model writes something the retrieved evidence
doesn't actually support, we drop the sentence rather than ship a confident-sounding lie.

Built against the AI Engineer take-home rubric.

## Running it

You need Python 3.11+, Node 20+, and Tesseract on PATH (`brew install tesseract` on macOS,
`apt-get install tesseract-ocr` on Debian/Ubuntu). And a Gemini API key from
https://aistudio.google.com/app/apikey — if your project happens to be 403'd, create the key in a
brand new project, that fixes it.

```bash
# backend
cd backend
cp .env.example .env             # paste GEMINI_API_KEY
uv sync                          # or: pip install -e ".[dev]"
make seed                        # writes 8 sample legal docs + ground truth, ingests them
make dev                         # FastAPI on :8000

# frontend (new shell)
cd frontend
cp .env.example .env.local
npm install --legacy-peer-deps
npm run dev                      # picks :3000, falls back to :3001 if busy
```

Docker compose works too: `GEMINI_API_KEY=... docker compose up --build`.

## Architecture

```
┌──────────┐    ┌──────────────────────────┐    ┌───────────────┐    ┌───────────────┐
│ Upload   │───▶│ Ingestion router         │───▶│ Chunking +    │───▶│ Retrieval     │
│ (Next.js)│SSE │ PDF text → OpenCV +      │    │ index (Chroma │    │ (vec + BM25 + │
└──────────┘    │ Tesseract → Gemini       │    │ + BM25)       │    │ RRF + rerank) │
                │ Vision (escalates on low │    └───────────────┘    └──────┬────────┘
                │ confidence OR garbled)   │                                │
                └──────────────────────────┘                                ▼
                                                ┌─────────────────────────────────────┐
                                                │ Agentic drafter                     │
                                                │  Planner (Gemini Pro Latest)        │
                                                │  ├─ Executor (tool loop)            │
                                                │  ├─ Section drafter (Gemini)        │
                                                │  └─ cite_check → grounded markdown  │
                                                └────────────┬────────────────────────┘
                                                             ▼
                                                ┌────────────────────────┐
                                                │ Operator edits draft   │
                                                └────────────┬───────────┘
                                                             ▼
                                                ┌───────────────────────────────────┐
                                                │ Feedback loop                     │
                                                │  ├─ Section diff (rapidfuzz)      │
                                                │  ├─ Classify edit (Gemini Flash)  │
                                                │  ├─ Mine rules + few-shots        │
                                                │  └─ Playbook upsert (support++)   │
                                                └────────────┬──────────────────────┘
                                                             ▼
                                                     Next draft prompt
                                                     injects style rules
                                                     + nearest few-shots
```

A walkthrough of each box:

**Ingestion.** Every uploaded file goes through a router that picks the cheapest extractor that
actually works. PDFs first try PyMuPDF's text layer. If the page is mostly image or the text is
garbage (low density, weird non-alpha ratio), we render it to 400 dpi, run it through an OpenCV
preprocessing pass (grayscale → upscale to 1600 px wide → `fastNlMeansDenoising` → deskew via
`minAreaRect` → adaptive threshold), then hand it to Tesseract. If Tesseract is low-confidence,
or trips a handwriting heuristic, or returns text that *looks* okay by confidence but is full of
single-character fragments (the `_looks_garbled` check), the page gets sent to Gemini Vision for
a verbatim transcription with `[???]` for illegible parts. Per-page confidence and `source_method`
ride through to the chunks so the UI can warn on low-confidence citations.

After OCR we run a structured extractor on the concatenated text — `response_schema` is a Pydantic
`ExtractedFields` and Gemini gives us parties, dates, amounts, doc_type, and a short summary in one
call.

**Retrieval.** Chunks are hierarchical (page → section heading → sentence-window of ~400 tokens
with 50 overlap). They go into a persistent Chroma collection (Gemini embeddings, falls back to
local `bge-small-en` via fastembed if the API is blocked) and a `rank-bm25` index. A
hybrid_search call runs both, fuses with RRF, then reranks with a local MiniLM cross-encoder. If
that model fails to load we fall back to letting Gemini Flash score candidates.

**Agentic drafting.** A Gemini Pro planner decomposes a memo into per-section sub-questions and
required structured fields. An executor runs each sub-question through the tool registry
(`hybrid_search`, `get_structured_field`, `get_document_metadata`). The collected evidence per
section goes into a section-specific Jinja prompt, the LLM writes the section with inline
`[doc:<doc_id>:p<page>:<chunk_id>]` markers, and a postprocess walks the result sentence by
sentence: every factual claim has to pass `cite_check` against its cited chunks (or be re-grounded
in one retry), otherwise it gets stripped to the audit log. Audit drops show up in the metrics —
they're how you know the safety net is working.

**Feedback loop.** When an operator submits edits, we diff section-by-section, ask Gemini Flash
to classify each section's delta as `tone | terminology | factual | structural | citation`, and
mine the deltas for transferable rules. Terminology subs ("the other party" → "Counterparty")
become token-level rules. Structural changes get a one-line instruction. Tone and citation
changes get a Flash-suggested instruction. Factual edits are deliberately *not* converted to
rules — they're a retrieval-quality signal, not a transferable pattern, and the UI says so
directly when an operator submits a purely factual change. Every rule has a `support_count` and
a scope (draft_type / section / doc_type). When support hits the threshold the rule's confidence
crosses 0.5 and it starts being injected into the drafter prompt for matching contexts. We also
embed every (before, after) pair as a few-shot and pull the top-k nearest into the next prompt.

## Models

| Where | Model | Notes |
|---|---|---|
| Planner, drafter, Vision OCR, LLM-judge | `gemini-pro-latest` | Rolling alias to the current Pro. |
| Edit classifier, cite_check, chunk glosses | `gemini-flash-latest` | Fast/cheap for short structured calls. |
| Embeddings | `gemini-embedding-001` (768d) | Auto-falls back to `BAAI/bge-small-en-v1.5` via fastembed (384d) on 403 / 404 / 429. |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (fastembed cross-encoder) | LLM-judge fallback if the model fails to load. |

Override anything in `backend/.env`. `USE_LOCAL_EMBEDDINGS=1` skips the embedding API entirely.

## Storage

It's all local. SQLite via SQLAlchemy async (with WAL + `busy_timeout=30000` + `synchronous=NORMAL`
pragmas on every connection so concurrent ingest / draft / edit don't trip "database is locked"),
ChromaDB with a persistent client at `data/chroma/`, and a pickled BM25 index on disk. Tables are:
documents, pages, extracted_fields, chunks, drafts, draft_versions, edits, playbook_rules,
few_shot_examples, eval_runs, eval_metrics, stage_events. If you swap SQLite for Postgres and
Chroma for pgvector or Qdrant, the changes are confined to `db/base.py` and
`retrieval/vector_store.py`.

The Makefile target `make dev` runs uvicorn with a single worker on purpose — SQLite hates
concurrent writers, even with WAL. Multi-worker is a Postgres-deployment problem, not something
we want to fight in dev.

## Repository layout

```
backend/app/
  ingestion/
    router.py            # OCR decision tree (PDF text → Tesseract → Vision)
    preprocess.py        # OpenCV pipeline (grayscale, upscale, denoise, deskew, threshold)
    quality.py           # text-density + handwriting heuristics
    ocr_tesseract.py     # Tesseract wrapper with per-word confidence
    ocr_vision.py        # Gemini Vision fallback
    extractor.py         # Gemini structured-output field extraction
    pipeline.py          # async orchestrator, emits SSE events per stage
    pdf_text.py, docx_loader.py, image_loader.py
  retrieval/
    vector_store.py, bm25_index.py, hybrid.py, rerank.py
  agents/
    planner.py, executor.py, tools.py, cite_check.py
  generation/
    drafter.py, postprocess.py, citations.py
    prompts/memo_section.j2
  feedback/
    differ.py, classifier.py, miner.py, playbook.py, apply.py
  evaluation/
    ingestion_eval.py, extraction_eval.py, retrieval_eval.py,
    generation_eval.py, feedback_eval.py, runner.py
  api/
    documents.py, drafts.py, playbook.py, metrics.py, eval.py
  db/{base.py, models.py}
  llm/{base.py, gemini.py, embeddings.py, registry.py}
  scripts/seed_samples.py
  workers/events.py      # in-process pub/sub for SSE

frontend/src/
  app/
    upload/page.tsx        # drag-drop + SSE status pills
    library/page.tsx       # multi-select + per-doc delete
    docs/[id]/page.tsx     # per-doc detail (extracted text + entities)
    drafts/page.tsx        # all memos with inline citation previews
    draft/[id]/page.tsx    # workspace: sections ↔ Evidence/Source viewer
    playbook/page.tsx      # toggleable rule cards
    metrics/page.tsx       # stage charts + eval scorecards
  components/{ui, upload, draft}/...
  lib/{api.ts, utils.ts}   # fetch wrapper + timezone-safe ISO parsing
  hooks/useIngestStatus.ts # SSE consumer
```

## API

```
POST   /documents                 multipart upload, returns doc_id, ingest runs in background
GET    /documents                 list with status
GET    /documents/{id}            detail + extracted fields
DELETE /documents/{id}            removes doc, its chunks, vector entries, rebuilds BM25
GET    /documents/{id}/raw        inline-disposition file (renders in <iframe>/<img>)
GET    /documents/{id}/status     SSE stream of stage events
GET    /drafts                    all memos newest first
POST   /drafts                    {draft_type, doc_ids} → triggers the planner
GET    /drafts/{id}               current version with sections + citations
GET    /drafts/{id}/evidence?q=…  what hybrid_search returns for an arbitrary query
PUT    /drafts/{id}               submit edits → runs the feedback loop
GET    /playbook                  learned rules
PATCH  /playbook/{id}             {enabled: bool}
GET    /metrics/summary           routing distribution, latency p50/p95, counts
GET    /metrics/edit-distance     per-submission edit-distance series
GET    /metrics/runs              persisted eval runs + their metric rows
POST   /eval/run                  kicks off the full eval suite in the background
```

## Samples and how to drive a quick demo

`make seed` writes 8 synthetic legal docs designed to exercise every routing branch:

| File | Path |
|---|---|
| `nda.docx` | DOCX loader |
| `complaint.pdf` | Clean PDF text |
| `settlement.pdf` | Clean PDF text (monetary extraction) |
| `notice_letter.pdf` | Rendered-image PDF + noise → escalates to Vision via the garbled-output trip |
| `service_contract.pdf` | Clean PDF text (multi-party) |
| `exhibit_photo.png` | Image with overlay caption → Tesseract |
| `witness_handwritten.png` | Handwriting-style font → Vision |
| `affidavit_lowres.pdf` | Low-res scan; even after OpenCV preproc the text is too noisy → Vision |

Ground truth — parties, dates, amounts, doc_type, plus a 10-pair retrieval set — lives in
`backend/data/eval_set/ground_truth.json`.

To see the full loop:

1. Library at `http://localhost:3000/library`, pick 3–4 docs that are about the same matter
   (e.g. `complaint.pdf` + `settlement.pdf` + `affidavit_lowres.pdf` are all the Holloway case),
   hit "Create memo". One-doc memos tend to score lower because there isn't enough variety to
   populate all six sections; mash all 8 together and groundedness drops to zero because the
   planner asks generic questions across unrelated matters and `cite_check` correctly refuses.
2. On the draft page, click any citation pill — the right pane flips to "Source documents",
   loads the right PDF, jumps to the cited page. Toggle "Extracted" to see the text the agent
   actually consumed, which is useful when the original is a low-res scan.
3. Double-click any section body to edit. Try a terminology swap ("the other party" →
   "Counterparty"). Hit ⌘↵, submit. The dialog shows a word-level diff, the classification of
   each section's change, and any patterns that got learned. Factual additions trip an amber
   note saying nothing was learned — that's intentional; factual edits aren't transferable.
4. Make another memo on a different doc set. The "Style rules applied" banner shows the rule
   you just taught the system. Check `/playbook` and `support_count` has bumped.

## Evaluation

`make eval` runs five evaluators and writes results to `eval_runs` / `eval_metrics`:

- **Ingestion** — character error rate against ground-truth transcripts, plus method
  distribution (how many pages went each route) and per-stage latency.
- **Extraction** — precision/recall/F1 per field on the labeled corpus.
- **Retrieval** — P@5, R@10, MRR, NDCG@10 on the 10-pair query set, treating a chunk as
  relevant if it contains the gold snippet substring (cheap labels).
- **Generation** — groundedness (supported claims / total claims, from the postprocess audit
  count), structure completeness, citation density, latency.
- **Feedback** — edit-distance trend, total edits, rules learned, rule activation rate.

Numbers wobble run-to-run because Gemini's outputs aren't deterministic. On a fresh seed pass we
typically see CER around 0.05–0.08 mean (clean docs ~0, Vision-routed scans 0.05–0.10),
extraction F1 above 0.85 for parties and amounts, dates closer to 0.68 (narrative dates like
"last Thursday" trip the resolver), retrieval R@10 around 0.9, generation groundedness around
0.85 on a coherent corpus.

## What we deliberately didn't do

- No auth. Single-tenant. Add an API-key dependency in `app/deps.py` if you need it.
- No Celery / Redis. `BackgroundTasks` is fine for a local demo; for real multi-user it'd be
  the next thing to add.
- No claim decomposition before `cite_check` — we verify at the sentence level. Multi-claim
  sentences are treated as one unit. For a take-home that's the right trade.
- Real legal docs are paywalled or PII-laden so the samples are synthetic. Drop your own files
  into `backend/data/samples/` (or just upload via the UI) to evaluate on a held-out set.

## A note on timestamps

Backend stores `datetime.now(timezone.utc)`. Older rows that pre-date this change (if you're
re-running an existing DB) lack the timezone marker, so the frontend defensively appends `Z`
when parsing. Without that, IST users get "5h ago" on documents created seconds before.

## If you have five minutes, read these files in order

1. `backend/app/ingestion/router.py` and `preprocess.py` — the OCR decision tree and the
   OpenCV pipeline.
2. `backend/app/agents/executor.py` → `generation/drafter.py` → `generation/postprocess.py` —
   grounded drafting end to end.
3. `backend/app/feedback/miner.py` and `apply.py` — what gets mined from an edit and how it's
   injected into the next prompt.
4. `backend/app/evaluation/runner.py` — how every stage is scored.
5. `frontend/src/app/draft/[id]/page.tsx` + `components/draft/SourceViewer.tsx` +
   `EditSubmitDialog.tsx` — the workspace, the side-by-side source viewer, and the
   patterns-learned dialog.

## Make targets

| Target | Effect |
|---|---|
| `make install` | `uv sync` (falls back to `pip install -e .[dev]`) |
| `make dev` | FastAPI on :8000, single worker |
| `make seed` | Write the 8 sample docs, ingest them |
| `make eval` | Run the full eval suite, persist + print a table |
| `make test` | `pytest -q` |
| `make clean` | Wipe local index + uploads + sqlite |
