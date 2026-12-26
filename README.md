# 🔍 RAG Document Intelligence

Ask questions about your documents and get answers with their sources. It is a retrieval-augmented generation (RAG) system: it finds the relevant passages first, then a language model answers from those passages only.

It combines keyword and meaning-based search, re-sorts the results with a reranking model, says so when the documents don't cover a question, and comes with an accuracy test you can repeat.

## How it works

```
question ─┬─ keyword search (BM25) ───────────┐
          └─ meaning search (embeddings) ─────┴─ merge ranks ─ reranker ─┬─ too weak ── "not in the documents"
                                                                         └─ top passages ── LLM ── answer + sources
```

| Step | What it uses |
|---|---|
| Splitting | 512-character chunks, 64 overlap, each carrying its document's title |
| Meaning search | `BAAI/bge-small-en-v1.5` in ChromaDB |
| Keyword search | BM25, in memory |
| Merging | Reciprocal rank fusion: compares positions, so the two kinds of score never have to match |
| Reranking | `Alibaba-NLP/gte-reranker-modernbert-base`, compressed to int8, on the best 10 |
| Answer | Groq (`openai/gpt-oss-20b`), or any local Ollama model |
| App | FastAPI and Streamlit |

The search models are free and run on your machine. Only Groq needs a key.

## Accuracy

80 questions over 3,385 passages from 51 Python Enhancement Proposals (PEPs). A question counts as a hit when the sentence that answers it is inside the passages found.

| Search | First result | Top 3 | Top 5 | MRR | Typical time |
|---|---|---|---|---|---|
| Meaning search only | 52% | 70% | 75% | 0.61 | 14 ms |
| Keyword search only | 61% | 70% | 72% | 0.66 | 7 ms |
| Both combined | 55% | 78% | 81% | 0.66 | 23 ms |
| Both + reranking | 75% | 88% | 88% | 0.81 | 790 ms |

MRR is the mean reciprocal rank: 1.0 would mean the evidence is always in the first result. Times are for search only, on a 12-thread laptop CPU without a graphics card.

It stopped 15 of 20 questions that the documents can't answer before they reached the LLM, and wrongly stopped 0 of 80 that they can. The cut-off was chosen on these same questions, so expect somewhat worse on others.

**Limits of this test:** a small local model wrote the questions, so a difference of 2 or 3 questions is noise. It measures search only, not how good the written answers are.

Repeat it with `python scripts/run_eval.py`.

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/Warcraft3012/rag-doc-intelligence.git
cd rag-doc-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Choose what writes the answers in `.env`:

- **Groq:** set `GROQ_API_KEY` (free key at [console.groq.com](https://console.groq.com)).
- **Ollama:** set `OLLAMA_MODEL` to a model you have pulled. No key needed. Small models that think first can be slow: `qwen3:4b` took 8 to 30 seconds on a laptop and sometimes gave no answer.
- **Neither:** search still works and shows the matching passages.

Then load the sample documents and start both parts, each in its own terminal:

```bash
python scripts/fetch_peps.py     # download 51 PEPs
python scripts/run_ingest.py     # index them: about 2 minutes on a laptop CPU
uvicorn src.api.main:app         # API: http://localhost:8000/docs
streamlit run streamlit_app/app.py   # app: http://localhost:8501
```

### With Docker

```bash
docker compose up --build
docker compose exec api python scripts/fetch_peps.py
docker compose exec api python scripts/run_ingest.py
docker compose restart api
```

## API

| Route | Purpose |
|---|---|
| `POST /query` | `{"question": "...", "top_k": 5, "use_reranking": true, "filter_doc_id": null}` |
| `POST /ingest/files` | Upload PDF, TXT, MD or RST files |
| `POST /ingest/urls` | Add public web pages: `{"urls": ["https://..."]}` |
| `GET /evaluate` | The saved accuracy report |
| `GET /health` | Status, index size and models |

`/query` returns the answer, its sources with scores, the time each step took, and a `status`: `answered`, `no_evidence` or `llm_unavailable`.

## Safety

- Web pages are fetched only from public addresses, checked again on every redirect, so the server can't be used to reach a private network.
- There is no login or rate limit. Run it on your own computer, or add both before opening it to others.

## Development

```bash
pytest
ruff check .
mypy src configs
```

## License

MIT
