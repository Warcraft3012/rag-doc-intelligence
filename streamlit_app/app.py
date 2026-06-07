"""
streamlit_app/app.py

Production-style Streamlit UI for the RAG Document Intelligence Platform.
Connects to the FastAPI backend via HTTP.
"""

import time
import streamlit as st
import httpx

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Doc Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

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
    
    .answer-box {
        background: #1a1d29;
        border: 1px solid #2d3145;
        border-radius: 8px;
        padding: 20px;
        line-height: 1.7;
        color: #e0e4ff;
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


def query_api(question: str, top_k: int, use_reranking: bool) -> dict | None:
    try:
        r = httpx.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": top_k, "use_reranking": use_reranking},
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
    except Exception as e:
        st.error(f"Connection error: {e}")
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
    except Exception as e:
        st.error(f"Ingestion error: {e}")
    return None


def get_eval_results() -> dict | None:
    try:
        r = httpx.get(f"{API_BASE}/evaluate", timeout=300.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Eval error: {e}")
    return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔍 RAG Intelligence")
    st.markdown("---")

    health = get_health()
    if health:
        st.markdown(f'<span class="status-ok">● API Online</span>', unsafe_allow_html=True)
        st.caption(f"📚 {health['collection_size']} chunks indexed")
        st.caption(f"🔤 BM25: {health['bm25_indexed']} docs")
        st.caption(f"🤖 {health['llm_model']}")
    else:
        st.markdown('<span class="status-error">● API Offline</span>', unsafe_allow_html=True)
        st.warning("Start the FastAPI backend:\n```\nuvicorn src.api.main:app --reload\n```")

    st.markdown("---")
    st.markdown("### ⚙️ Retrieval Settings")
    top_k = st.slider("Top-K results", 1, 10, 5)
    use_reranking = st.toggle("Cross-encoder reranking", value=True)

    if use_reranking:
        st.caption("✓ Using `ms-marco-MiniLM-L-6-v2`")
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
    st.caption("Powered by hybrid BM25 + dense retrieval · cross-encoder reranking · Llama 3.1")

    # Example queries
    st.markdown("**Example queries:**")
    examples = [
        "What does PEP 572 introduce?",
        "How do Python dataclasses work?",
        "Explain structural pattern matching with examples",
        "What are protocols vs ABCs in Python typing?",
        "How does yield from work?",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex[:30] + "…", use_container_width=True, key=ex):
            st.session_state["prefill"] = ex

    question = st.text_area(
        "Your question",
        value=st.session_state.get("prefill", ""),
        height=80,
        placeholder="Ask anything about the ingested documents...",
    )

    if st.button("🔍 Search & Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving and generating..."):
                t0 = time.time()
                result = query_api(question.strip(), top_k, use_reranking)
                elapsed = (time.time() - t0) * 1000

            if result:
                # ── Answer ────────────────────────────────────────────────────
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown("### Answer")
                    st.markdown(
                        f'<div class="answer-box">{result["answer"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<span class="latency-badge">⚡ {result["latency_ms"]:.0f}ms end-to-end</span>',
                        unsafe_allow_html=True,
                    )

                # ── Sources ───────────────────────────────────────────────────
                with col2:
                    st.markdown("### Sources")
                    for i, src in enumerate(result["sources"], 1):
                        score_display = (
                            f"Rerank: {src['rerank_score']:.3f}"
                            if src.get("rerank_score") is not None
                            else f"Score: {src['score']:.3f}"
                        )
                        st.markdown(f"""
<div class="citation-card">
    <div class="citation-title">📄 {src['document']}</div>
    <div class="citation-excerpt">{src['excerpt'][:180]}...</div>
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
                    st.success(result["message"])
                    st.json({
                        "documents": result["doc_ids"],
                        "chunks": result["total_chunks"],
                        "time_s": result["elapsed_seconds"],
                    })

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
                    result = r.json()
                    st.success(result["message"])
                except Exception as e:
                    st.error(f"Upload failed: {e}")

elif page == "📊 Evaluation":
    st.title("📊 Evaluation Dashboard")
    st.caption("Baseline (dense-only) vs Hybrid (BM25 + dense + cross-encoder rerank)")

    if st.button("▶ Run Evaluation Pipeline", type="primary"):
        with st.spinner("Running evaluation — this takes 1–3 minutes..."):
            result = get_eval_results()

        if result:
            st.session_state["eval_result"] = result
            st.success("Evaluation complete!")

    if "eval_result" in st.session_state:
        result = st.session_state["eval_result"]
        delta = result.get("delta", {})

        st.markdown("### Retrieval Quality: Hybrid vs Baseline")
        k_values = [1, 3, 5]
        cols = st.columns(len(k_values))

        for col, k in zip(cols, k_values):
            p_key = f"precision@{k}"
            n_key = f"ndcg@{k}"
            if p_key in delta:
                d = delta[p_key]
                col.metric(
                    f"Precision@{k}",
                    f"{d['hybrid']:.3f}",
                    delta=f"+{d['pct_gain']:.1f}% vs baseline",
                )
            if n_key in delta:
                d = delta[n_key]
                col.metric(
                    f"NDCG@{k}",
                    f"{d['hybrid']:.3f}",
                    delta=f"+{d['pct_gain']:.1f}% vs baseline",
                )

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Generation Quality")
            gen = result.get("generation", {}).get("bert_score", {})
            st.metric("BERTScore F1", f"{gen.get('f1', 0):.3f}")
            st.metric("BERTScore Precision", f"{gen.get('precision', 0):.3f}")
            st.metric("BERTScore Recall", f"{gen.get('recall', 0):.3f}")

        with col2:
            st.markdown("### Latency")
            lat = result.get("latency", {})
            st.metric("Avg Latency", f"{lat.get('avg_ms', 0):.0f}ms")
            st.metric("P95 Latency", f"{lat.get('p95_ms', 0):.0f}ms")
            target = "✅ Under 2s SLA" if lat.get("avg_ms", 9999) < 2000 else "❌ Over 2s SLA"
            st.markdown(f"**Target:** {target}")

        with st.expander("📋 Full metrics JSON"):
            st.json(result)
