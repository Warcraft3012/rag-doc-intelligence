"""
streamlit_app/app.py

Production-style Streamlit UI for the RAG Document Intelligence Platform.
Connects to the FastAPI backend via HTTP.
"""

import html
import json
import os
import re
from collections.abc import Iterator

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
    .steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    @media (min-width: 1500px) { .steps { grid-template-columns: repeat(6, 1fr); } }
    @media (max-width: 500px) { .steps { grid-template-columns: repeat(2, 1fr); } }
    .step { background: #1a1d29; border: 1px solid #2d3145; border-radius: 8px; padding: 12px; }
    .step.active { border-color: #7c6bff; }
    .step.waiting, .step.skipped { opacity: 0.55; }
    .step-name { font-weight: 600; font-size: 14px; }
    .step-time { font-size: 22px; font-weight: 700; color: #a99cff; }
    .step-note { font-size: 12px; color: #a3a8c2; }

    .source { background: #1a1d29; border-left: 3px solid #7c6bff; border-radius: 4px;
              padding: 12px 16px; margin-bottom: 8px; font-size: 14px; }
    .source-title { font-weight: 600; }
    .source-text { color: #a3a8c2; margin: 4px 0; overflow-wrap: anywhere; }
    .source-rank { font-size: 12px; color: #a99cff; }

    .status-ok { color: #4ade80; }
    .status-error { color: #f87171; }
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


def ask_live(question: str, top_k: int, use_reranking: bool) -> Iterator[dict]:
    """Events from the API as they happen: step, token, answer, or error."""
    body = {"question": question, "top_k": top_k, "use_reranking": use_reranking}
    try:
        with httpx.stream("POST", f"{API_BASE}/query/stream", json=body, timeout=180.0) as r:
            if r.is_error:
                r.read()
            r.raise_for_status()
            for line in r.iter_lines():
                yield json.loads(line)
    except httpx.HTTPError as e:
        yield {"event": "error", "detail": error_text(e)}


# ── Showing one question ──────────────────────────────────────────────────────

STEPS = {
    "keyword": ("Keyword search", "same words"),
    "meaning": ("Meaning search", "same idea"),
    "merge": ("Merge", "combine both lists"),
    "rerank": ("Rerank", "read the best closely"),
    "answer": ("Write answer", "from the top passages"),
    "check": ("Check answer", "sentence by sentence"),
}


def format_ms(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms" if ms >= 1 else "<1 ms"


def show_steps(times: dict[str, float], notes: dict[str, str], finished: bool) -> None:
    cards = []
    active_shown = finished
    for key, (name, meaning) in STEPS.items():
        if key in times:
            state, value = "done", f"✓ {format_ms(times[key])}"
        elif finished:
            state, value = "skipped", "skipped"
        elif not active_shown:
            state, value, active_shown = "active", "working…", True
        else:
            state, value = "waiting", "waiting"
        cards.append(
            f'<div class="step {state}"><div class="step-name">{name}</div>'
            f'<div class="step-time">{value}</div>'
            f'<div class="step-note">{html.escape(notes.get(key, meaning))}</div></div>'
        )
    st.markdown(f'<div class="steps" role="status">{"".join(cards)}</div>', unsafe_allow_html=True)


def no_images(text: str) -> str:
    """An image planted in a document could send the answer to another site, so show a link."""
    return re.sub(r"!+\[", "[", text)


def show_checks(result: dict) -> None:
    checks = result["checks"]
    if not checks:
        return
    backed = sum(c["supported"] for c in checks)
    summary = f"{backed} of {len(checks)} sentences are backed by a source"
    if backed == len(checks):
        st.success(summary, icon="✅")
    else:
        st.warning(f"{summary}. Read the others with care.", icon="⚠️")
    with st.expander("See the check for each sentence", expanded=backed < len(checks)):
        for c in checks:
            label = f"✅ Source {c['source']}" if c["supported"] else "⚠️ Not clearly supported"
            st.markdown(f"**{label}** · {no_images(c['text'])}")


def show_sources(sources: list[dict]) -> None:
    for i, src in enumerate(sources, 1):
        ranks = [
            f"{name} #{src[key] + 1}" if src[key] is not None else f"{name} missed it"
            for name, key in (("Keyword", "bm25_rank"), ("Meaning", "dense_rank"))
        ]
        if src["rerank_score"] is not None:
            ranks.append(f"now #{i}, relevance {src['rerank_score']:.2f}")
        text = " ".join(src["excerpt"].split())
        st.markdown(
            f'<div class="source"><div class="source-title">[{i}] {html.escape(src["document"])}</div>'
            f'<div class="source-text">{html.escape(text)}</div>'
            f'<div class="source-rank">{" → ".join(ranks)}</div></div>',
            unsafe_allow_html=True,
        )


def show_rankings(steps: list[dict]) -> None:
    with st.expander("See how each step ranked the passages"):
        for column, step in zip(st.columns(len(steps)), steps, strict=True):
            with column:
                st.markdown(f"**{STEPS[step['name']][0]}**")
                for i, item in enumerate(step["top"], 1):
                    st.text(f"{i}. {item['document']}\n{item['chunk_id'].rsplit('__', 1)[-1]}")


def show_question(events: Iterator[dict]) -> list[dict]:
    """Draw a question's progress and result from its events. Returns the events."""
    seen: list[dict] = []
    steps: list[dict] = []
    times: dict[str, float] = {}
    notes: dict[str, str] = {}
    text = ""
    bar = st.empty()
    body = st.empty()
    with bar:
        show_steps(times, notes, finished=False)
    for event in events:
        seen.append(event)
        if event["event"] == "step":
            steps.append(event)
            times[event["name"]] = event["ms"]
            notes[event["name"]] = f"{event['found']} passages"
        elif event["event"] == "token":
            text += event["text"]
            with body.container(border=True):
                st.markdown(no_images(text) + " ▌")
            continue
        elif event["event"] == "error":
            bar.empty()
            body.error(event["detail"])
            return seen
        else:
            result = event["response"]
            latencies = result["retrieval_debug"]["component_latencies"]
            for key in ("answer", "check"):
                if f"{key}_ms" in latencies:
                    times[key] = latencies[f"{key}_ms"]
            with bar:
                show_steps(times, notes, finished=True)
            with body.container():
                show_result(result, steps)
            return seen
        with bar:
            show_steps(times, notes, finished=False)
    body.error("The connection closed before the answer was finished.")
    return seen


def show_result(result: dict, steps: list[dict]) -> None:
    st.caption(f"{format_ms(result['latency_ms'])} in total · answer model: {result['model']}")
    st.markdown("### Answer")
    if result["status"] == "answered":
        with st.container(border=True):
            st.markdown(no_images(result["answer"]))
    else:
        st.info(no_images(result["answer"]))
    show_checks(result)
    if result["sources"]:
        st.markdown("### Sources")
        show_sources(result["sources"])
    show_rankings(steps)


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
    page = st.radio(
        "Navigation",
        ["💬 Ask", "📥 Add documents", "📊 Accuracy"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    health = get_health()
    if health:
        st.markdown('<span class="status-ok">● Search server running</span>', unsafe_allow_html=True)
        st.caption(f"📚 {health['collection_size']:,} passages ready")
        if health["llm_model"] == "none":
            st.caption("🤖 No answer model: search only")
        else:
            st.caption(f"🤖 {health['llm_model']}")
    else:
        st.markdown('<span class="status-error">● Search server not running</span>', unsafe_allow_html=True)
        st.warning("Start the app with `python run.py`.")

    st.markdown("---")
    st.markdown("### Search settings")
    top_k = st.slider("Passages to answer from", 1, 10, 5)
    use_reranking = st.toggle("Rerank results", value=True)

    if use_reranking:
        st.caption(f"✓ Using `{health['reranker_model']}`" if health else "")
    else:
        st.caption("Faster, but less accurate, and it can't tell when a question is off-topic.")



# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "💬 Ask":
    st.title("💬 Ask Your Documents")
    st.caption("Watch each step find, rank and check the answer.")

    example = st.pills(
        "Try one of these, or type your own",
        [
            "What does PEP 572 introduce?",
            "How do Python dataclasses work?",
            "What is the maximum line length in PEP 8?",
            "How are protocols different from ABCs?",
            "Who won the 2018 World Cup?",
        ],
    )
    with st.form("ask", border=False):
        typed = st.text_input("Your question", value=example or "", max_chars=1000)
        asked = st.form_submit_button("Ask", type="primary")

    if asked and len(typed.strip()) < 3:
        st.warning("Please type a question.")
    elif asked:
        st.session_state["events"] = show_question(ask_live(typed.strip(), top_k, use_reranking))
    elif "events" in st.session_state:
        show_question(iter(st.session_state["events"]))

elif page == "📥 Add documents":
    st.title("📥 Add Documents")

    tab1, tab2 = st.tabs(["🔗 Web pages", "📁 Files"])

    with tab1:
        st.markdown("Paste the addresses of public web pages, one per line:")
        urls_input = st.text_area(
            "Web addresses",
            height=150,
            placeholder="https://peps.python.org/pep-0572/\nhttps://peps.python.org/pep-0634/",
        )

        if st.button("📥 Add pages", type="primary"):
            urls = [u.strip() for u in urls_input.strip().splitlines() if u.strip()]
            if not urls:
                st.warning("Please enter at least one address.")
            else:
                with st.spinner(f"Reading {len(urls)} pages..."):
                    result = ingest_urls_api(urls)
                if result:
                    show_ingest_result(result)

    with tab2:
        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("📤 Add files", type="primary"):
            with st.spinner("Processing files..."):
                files = [("files", (f.name, f.read(), f.type)) for f in uploaded]
                try:
                    r = httpx.post(f"{API_BASE}/ingest/files", files=files, timeout=120.0)
                    r.raise_for_status()
                    show_ingest_result(r.json())
                except httpx.HTTPError as e:
                    st.error(error_text(e))

elif page == "📊 Accuracy":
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
        refusal = report["refusal_fresh"]
        st.markdown("### Does it admit when the documents don't have the answer?")
        c1, c2 = st.columns(2)
        c1.metric(
            "Unanswerable, refused",
            f"{refusal['unanswerable_refused']} of {refusal['unanswerable_total']}",
        )
        c2.metric(
            "Answerable, refused",
            f"{refusal['answerable_wrongly_refused']} of {refusal['answerable_total']}",
        )
        st.caption("Measured on fresh questions, not the ones used to choose the cut-off.")
        with st.expander("Full report"):
            st.json(report)
