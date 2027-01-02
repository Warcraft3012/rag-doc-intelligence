# 🔍 RAG Document Intelligence

[![CI](https://github.com/Warcraft3012/rag-doc-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Warcraft3012/rag-doc-intelligence/actions/workflows/ci.yml)

Ask questions about your documents and get answers with their sources. It is a retrieval-augmented generation (RAG) system: it finds the relevant passages first, then a language model answers from those passages only.

It combines keyword and meaning-based search, re-sorts the results with a reranking model, says so when the documents don't cover a question, checks each sentence of its answers against the sources, and comes with an accuracy test you can repeat.

![The Accuracy page: five versions of the search compared, and how often it refuses questions the documents cannot answer](docs/accuracy.png)

## How it works

```
question ─┬─ keyword search (BM25) ───────────┐
          └─ meaning search (embeddings) ─────┴─ merge ranks ─ reranker ─┬─ too weak ── "not in the documents"
                                                                         └─ top passages ── LLM ── answer ── check ── answer + sources
```

| Step | What it uses |
|---|---|
| Splitting | 512-character chunks, 64 overlap, each carrying its document's title |
| Meaning search | `BAAI/bge-small-en-v1.5` in ChromaDB |
| Keyword search | BM25, in memory |
| Merging | Reciprocal rank fusion: compares positions, so the two kinds of score never have to match |
| Reranking | `Alibaba-NLP/gte-reranker-modernbert-base`, compressed to int8, on the best 10 |
| Answer | Groq (`openai/gpt-oss-20b`), or any local Ollama model |
| Answer check | `cross-encoder/nli-deberta-v3-small` asks whether a source supports each sentence |
| App | FastAPI and Streamlit |

The search models are free and run on your machine. Only Groq needs a key.

## Accuracy

80 questions over 3,385 passages from 51 Python Enhancement Proposals (PEPs). A question counts as a hit when the sentence that answers it is inside the passages found.

| Search | First result | Top 3 | Top 5 | MRR | Typical time |
|---|---|---|---|---|---|
| Meaning search only | 52% | 70% | 75% | 0.61 | 18 ms |
| Keyword search only | 61% | 70% | 72% | 0.66 | 9 ms |
| Keyword + reranking | 68% | 76% | 76% | 0.71 | 800 ms |
| Both combined | 55% | 78% | 81% | 0.66 | 33 ms |
| Both + reranking | 75% | 88% | 88% | 0.81 | 930 ms |

MRR is the mean reciprocal rank: 1.0 would mean the evidence is always in the first result. Times are for search only, on a 12-thread laptop CPU without a graphics card.

Questions the documents can't answer should be stopped before they reach the LLM:

| Tested on | Unanswerable, stopped | Answerable, wrongly stopped |
|---|---|---|
| The questions used to choose the cut-off | 15 of 20 | 0 of 80 |
| Fresh questions, written afterwards | 18 of 25 | 0 of 25 |

The LLM is told to refuse the rest. With reranking switched off there is no cut-off, so only the LLM can refuse.

### Answer check

| Tested on | Supported sentences passed | Unsupported sentences flagged |
|---|---|---|
| 30 true sentences, and the same 30 with one fact changed | 19 of 30 | 27 of 30 |
| 17 sentences from real `qwen3:4b` answers, judged by hand | 12 of 15 | 2 of 2 |

It takes about 0.2 seconds per sentence. Treat a warning as "look at the source", not as "this is wrong": about a third of the true sentences were flagged. One cause is that the check doesn't see document titles, so it can't confirm a sentence like "PEP 678 adds…".

**Limits of the search test:** a small local model wrote the questions, so a difference of 2 or 3 questions is noise. The fresh questions and the true and altered sentences were written by Claude, and are small sets too.

Repeat all of this, except the sentences judged by hand, with `python scripts/run_eval.py`. It takes about 9 minutes.

## Run it

You need Python 3.11 or newer. The first start takes about 10 minutes: it installs the libraries into `.venv`, downloads the search models and indexes 51 sample documents. Later starts skip all that.

```bash
git clone https://github.com/Warcraft3012/rag-doc-intelligence.git
cd rag-doc-intelligence
python run.py                    # Windows: or double-click start.bat
```

The app opens at http://localhost:8501. It shows each search step as it finishes, with its time and results.

Without any setup it finds and shows the matching passages. To get written answers, copy `.env.example` to `.env`, choose a model there and start again:

- **Groq:** set `GROQ_API_KEY` (free key at [console.groq.com](https://console.groq.com)).
- **Ollama:** set `OLLAMA_MODEL` to a model you have pulled. No key needed. Small models that think first can be slow: `qwen3:4b` took 16 to 80 seconds on a laptop, and 2 of 12 questions got no answer.

### In your browser, free

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Warcraft3012/rag-doc-intelligence)

GitHub Codespaces runs your own private copy, so you install nothing. Create the codespace and wait for the first start; the app then opens beside the code. If it doesn't, open port 8501 in the **Ports** tab.

- A free GitHub account includes about 60 hours a month on the 2-core machine. Stop or delete the codespace when you finish.
- For written answers, add a [Codespaces secret](https://github.com/settings/codespaces) named `GROQ_API_KEY` for this repository.

### With Docker

```bash
docker compose up --build        # app: http://localhost:8501
```

### On a public server

The app needs about 2.5 GB of memory, which is more than most free hosts give. On a Linux server with at least 4 GB, Docker and a domain name:

1. Clone the project, add your key to `.env`, and run `docker compose up -d --build`. The app is then reachable from that server only.
2. Put a password and HTTPS in front with [Caddy](https://caddyserver.com). Run `caddy hash-password`, then use this `Caddyfile`:

```
your-domain.com {
    basic_auth {
        yourname <the hash>
    }
    reverse_proxy 127.0.0.1:8501
}
```

Everyone with the password shares the same documents and your key's usage limit.

## API

| Route | Purpose |
|---|---|
| `POST /query` | `{"question": "...", "top_k": 5, "use_reranking": true, "filter_doc_id": null}` |
| `POST /query/stream` | The same, live: one JSON object per line for each step and piece of the answer |
| `POST /ingest/files` | Upload PDF, TXT, MD or RST files. Files with the same name but different text are both kept, so an edited file does not replace its old version |
| `POST /ingest/urls` | Add public web pages: `{"urls": ["https://..."]}` |
| `GET /evaluate` | The saved accuracy report |
| `GET /health` | Status, index size and models |

`/query` returns the answer, its sources with scores, the time each step took, a check of each sentence, and a `status`: `answered`, `no_evidence` or `llm_unavailable`.

## Safety

- Web pages are fetched only from public addresses, checked again on every redirect, so the server can't be used to reach a private network.
- The API refuses requests from other websites, so a page open in your browser can't read or change your documents.
- There is no login or rate limit. Run it on your own computer, or add both before opening it to others.

## Development

```bash
pytest
ruff check .
mypy src configs
```

## License

MIT
