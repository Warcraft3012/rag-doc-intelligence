"""
streamlit_app/app.py

Production-style Streamlit UI for the RAG Document Intelligence Platform.
Connects to the FastAPI backend via HTTP.
"""

import html
import os

import httpx
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Doc Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }

    .metric-card {
        background: #1a1d29;
        border: 1px solid #2d3145;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #7c6bff;
    }
    .metric-label {
        font-size: 12px;
        color: #8b90a8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .citation-card {
        background: #1a1d29;
        border-left: 3px solid #7c6bff;
        border-radius: 4px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 13px;
    }
    .citation-title {
        font-weight: 600;
        color: #e0e4ff;
        margin-bottom: 4px;
    }
    .citation-excerpt {
        color: #8b90a8;
        font-style: italic;
        line-height: 1.5;
    }
    .citation-score {
        font-size: 11px;
        color: #7c6bff;
        margin-top: 6px;
    }

    .latency-badge {
        display: inline-block;
        background: #7c6bff22;
        border: 1px solid #7c6bff44;
        color: #7c6bff;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 600;
    }

    .status-ok { color: #4ade80; }
    .status-error { color: #f87171; }

    div[data-testid="stMarkdownContainer"] p { color: #c9cde0; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_health() -> dict | None:
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5.0)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def error_text(error: httpx.HTTPError) -> str:
    if not isinstance(error, httpx.HTTPStatusError):
        return "The API could not be reached. Is it running?"
    try:
        detail = error.response.json()["detail"]
    except (ValueError, KeyError):
        detail = None
    return detail if isinstance(detail, str) else f"The API answered {error.response.status_code}."


def show_ingest_result(result: dict) -> None:
    st.success(f"{result['message']} in {result['elapsed_seconds']}s")
    for problem in result["errors"]:
        st.warning(problem)


def query_api(question: str, top_k: int, use_reranking: bool) -> dict | None:
    try:
        r = httpx.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": top_k, "use_reranking": use_reranking},
            timeout=180.0,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(error_text(e))
    return None


def ingest_urls_api(urls: list[str]) -> dict | None:
    try:
        r = httpx.post(
            f"{API_BASE}/ingest/urls",
            json={"urls": urls},
            timeout=120.0,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(error_text(e))
    return None


def get_eval_results() -> dict | None:
    try:
        r = httpx.get(f"{API_BASE}/evaluate", timeout=10.0)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(error_text(e))
    return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔍 RAG Intelligence")
    st.markdown("---")

    health = get_health()
    if health:
        st.markdown('<span class="status-ok">● API Online</span>', unsafe_allow_html=True)
        st.caption(f"📚 {health['collection_size']} chunks indexed")
        st.caption(f"🔤 BM25: {health['bm25_indexed']} docs")
        if health["llm_model"] == "none":
            st.caption("🤖 No answer model: search only")
        else:
            st.caption(f"🤖 {health['llm_model']}")
    else:
        st.markdown('<span class="status-error">● API Offline</span>', unsafe_allow_html=True)
        st.warning("Start the FastAPI backend:\n```\nuvicorn src.api.main:app --reload\n```")

    st.markdown("---")
    st.markdown("### ⚙️ Retrieval Settings")
    top_k = st.slider("Top-K results", 1, 10, 5)
    use_reranking = st.toggle("Cross-encoder reranking", value=True)

    if use_reranking:
        st.caption(f"✓ Using `{health['reranker_model']}`" if health else "")
    else:
        st.caption("Using RRF fusion only (faster)")

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["💬 Q&A", "📥 Ingest", "📊 Evaluation"],
        label_visibility="collapsed",
    )


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "💬 Q&A":
    st.title("💬 Ask Your Documents")
    st.caption("Powered by hybrid BM25 + dense retrieval · cross-encoder reranking")

    # Example queries
    st.markdown("**Example queries:**")
    examples = [
        "What does PEP 572 introduce?",
        "How do Python dataclasses work?",
        "Explain structural pattern matching with examples",
        "What are protocols vs ABCs in Python typing?",
        "How does yield from work?",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["prefill"] = ex

    question = st.text_area(
        "Your question",
        value=st.session_state.get("prefill", ""),
        height=80,
        placeholder="Ask anything about the ingested documents...",
    )

    if st.button("🔍 Search & Answer", type="primary", width="stretch"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving and generating..."):
                result = query_api(question.strip(), top_k, use_reranking)

            if result:
                # ── Answer ────────────────────────────────────────────────────
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown("### Answer")
                    # Plain markdown: text from a document or the model must never run as HTML
                    with st.container(border=True):
                        if result["status"] == "answered":
                            st.markdown(result["answer"])
                        else:
                            st.info(result["answer"])
                    st.markdown(
                        f'<span class="latency-badge">⚡ {result["latency_ms"]:.0f}ms end-to-end</span>',
                        unsafe_allow_html=True,
                    )

                # ── Sources ───────────────────────────────────────────────────
                with col2:
                    st.markdown("### Sources")
                    for src in result["sources"]:
                        score_display = (
                            f"Rerank: {src['rerank_score']:.3f}"
                            if src.get("rerank_score") is not None
                            else f"Score: {src['score']:.3f}"
                        )
                        st.markdown(f"""
<div class="citation-card">
    <div class="citation-title">📄 {html.escape(src['document'])}</div>
    <div class="citation-excerpt">{html.escape(' '.join(src['excerpt'].split())[:180])}...</div>
    <div class="citation-score">{score_display}</div>
</div>""", unsafe_allow_html=True)

                # ── Retrieval debug ───────────────────────────────────────────
                if result.get("retrieval_debug"):
                    with st.expander("🔬 Retrieval diagnostics"):
                        debug = result["retrieval_debug"]
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("BM25 candidates", debug["bm25_candidates"])
                        c2.metric("Dense candidates", debug["dense_candidates"])
                        c3.metric("After RRF", debug["rrf_candidates"])
                        c4.metric("Reranked", result["retrieval_debug"]["reranking_used"])

                        st.markdown("**Component latencies (ms):**")
                        for comp, lat in debug["component_latencies"].items():
                            st.progress(
                                min(lat / 500, 1.0),
                                text=f"{comp}: {lat:.1f}ms",
                            )

elif page == "📥 Ingest":
    st.title("📥 Ingest Documents")

    tab1, tab2 = st.tabs(["🔗 From URLs", "📁 Upload Files"])

    with tab1:
        st.markdown("Paste URLs (one per line) to ingest documents:")
        urls_input = st.text_area(
            "URLs",
            height=150,
            placeholder="https://peps.python.org/pep-0572/\nhttps://peps.python.org/pep-0634/",
        )

        if st.button("📥 Ingest URLs", type="primary"):
            urls = [u.strip() for u in urls_input.strip().splitlines() if u.strip()]
            if not urls:
                st.warning("Please enter at least one URL.")
            else:
                with st.spinner(f"Ingesting {len(urls)} URLs..."):
                    result = ingest_urls_api(urls)
                if result:
                    show_ingest_result(result)

    with tab2:
        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("📤 Upload & Ingest", type="primary"):
            with st.spinner("Processing files..."):
                files = [("files", (f.name, f.read(), f.type)) for f in uploaded]
                try:
                    r = httpx.post(f"{API_BASE}/ingest/files", files=files, timeout=120.0)
                    r.raise_for_status()
                    show_ingest_result(r.json())
                except httpx.HTTPError as e:
                    st.error(error_text(e))

elif page == "📊 Evaluation":
    st.title("📊 Accuracy and Speed")
    report = get_eval_results()
    if report:
        st.caption(
            f"{report['num_questions']} questions over {report['corpus_chunks']} passages, "
            f"measured {report['created'][:10]}. Repeat it with `python scripts/run_eval.py`."
        )
        st.markdown("### How often is the answer among the passages found?")
        st.table([
            {
                "Search": name,
                "First result": f"{m['hit@1']:.0%}",
                "Top 3": f"{m['hit@3']:.0%}",
                "Top 5": f"{m['hit@5']:.0%}",
                "Typical time": f"{m['median_ms']:.0f} ms",
            }
            for name, m in report["modes"].items()
        ])
        refusal = report["refusal"]
        st.markdown("### Does it admit when the documents don't have the answer?")
        c1, c2 = st.columns(2)
        c1.metric(
            "Unanswerable, refused",
            f"{refusal['unanswerable_refused']} of {refusal['unanswerable_total']}",
        )
        c2.metric(
            "Answerable, refused",
            f"{refusal['answerable_wrongly_refused']} of {report['num_questions']}",
        )
        with st.expander("Full report"):
            st.json(report)
