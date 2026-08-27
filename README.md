# Study Assistant — RAG over your own course notes

Ask questions about your lecture PDFs and get answers **with page citations**,
drawn only from your own material. Runs on a normal laptop, no GPU.

The retrieval half runs locally and free (embeddings on CPU, vector store on
disk). The answering half uses a free Gemini API key.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Get a free API key from https://aistudio.google.com/apikey, then:

```bash
cp .env.example .env
# open .env and paste your key into GEMINI_API_KEY
```

## Run it

```bash
# 1. drop your lecture PDFs into data/pdfs/
# 2. build the index (first run downloads the ~80MB embedding model)
python ingest.py

# 3. ask, either way:
streamlit run app.py             # web UI
python ask.py "what is overfitting"   # terminal
```

## How it works

```
PDFs ──> pages ──> overlapping chunks ──> embeddings ──> Chroma (on disk)
                                                            │
question ──> embedding ──> nearest 5 chunks ────────────────┘
                                │
                                └──> prompt with numbered sources ──> LLM ──> answer + [1][2]
```

| File | What it does |
|---|---|
| `config.py` | every setting — chunk size, model, backend |
| `src/pdf_loader.py` | PDF → text, one entry per page (so citations can name a page) |
| `src/chunking.py` | text → overlapping word windows |
| `src/store.py` | embedding + Chroma vector store |
| `src/llm.py` | thin wrapper over the LLM backend |
| `src/qa.py` | the prompt that forces citations, and the retrieve→answer flow |
| `eval/evaluate.py` | measures retrieval quality and sweeps chunk size |

The model is told to answer *only* from the retrieved sources and to say
"That isn't covered in these notes" otherwise — that instruction is in
`src/qa.py` and is what keeps it from hallucinating around gaps.

## Evaluation — do this part, it's what makes it a project

A working demo isn't a result. The evaluation gives you numbers and a plot.

```bash
cp eval/questions.example.json eval/questions.json
# write 30-50 questions from your own notes, each tagged with the source
# PDF and the page that actually answers it
python eval/evaluate.py
```

It reports, for several chunk sizes:

- **recall@k** — how often the correct page makes it into the retrieved chunks
- **MRR** — mean reciprocal rank, so ranking quality counts, not just presence

and writes `eval/results/chunk_sweep.csv` and `chunk_sweep.png`.

Expect a curve, not a straight line: chunks that are too small lose the context
that makes a passage match, and chunks that are too big dilute the embedding so
the relevant sentence gets averaged away. Finding and *explaining* that middle
is the core result of the report.

### Things worth writing up
- The recall/MRR vs chunk-size curve, with your explanation of the shape.
- Failure cases: pick 3 questions it gets wrong and say why (image-only slides
  produce no text, questions whose answer is split across two pages, etc.).
- What `top_k` costs you — more chunks means better recall but a longer prompt.

## Tests

```bash
python tests/test_chunking.py
```

## Switching to a local offline model (optional)

If you'd rather not use an API at all — 16GB RAM is enough:

```bash
ollama pull llama3.2:3b
LLM_BACKEND=ollama streamlit run app.py
```

Any other provider is a ~10-line function in `src/llm.py` alongside the two
that are already there.

## Known limits
- Scanned or image-only PDFs produce no text — they'd need OCR first.
- Answers are only as good as retrieval; if the right chunk isn't fetched, the
  model correctly says it doesn't know.
