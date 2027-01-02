"""
tests/test_api.py

The real routes and error handling, with the search and answer models faked.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from configs.settings import Settings
from src.api.main import create_app
from src.generation.checker import SentenceCheck
from src.generation.generator import LLMUnavailable, RAGGenerator, create_llm
from src.generation.prompt_templates import REFUSAL
from src.ingestion.loader import DocumentLoader, _public_ip, html_title, html_to_text
from src.ingestion.pipeline import IngestionResult
from src.retrieval.hybrid_retriever import RetrievalDebugInfo, RetrievalResult, SearchStep


def found(score):
    result = RetrievalResult("a_1", "A\nText.", score, {"title": "A", "doc_id": "a"}, rerank_score=score)
    return [result], RetrievalDebugInfo(1, 1, 1, True, 5.0)


def fake_search(results, debug):
    def steps(*args):
        yield SearchStep("keyword", 1.0, results)
        return results, debug
    return steps


@pytest.fixture
def client(tmp_path):
    app = create_app()  # used without "with", so the real models are never loaded
    app.state.settings = Settings(
        _env_file=None, min_rerank_score=0.5, max_upload_mb=1, eval_report_path=str(tmp_path / "none.json")
    )
    app.state.bm25_index = SimpleNamespace(corpus_size=3)
    app.state.hybrid_retriever = MagicMock()
    app.state.hybrid_retriever.retrieve_steps.side_effect = fake_search(*found(0.9))
    app.state.generator = MagicMock(model_name="fake")
    app.state.generator.stream.side_effect = lambda q, chunks: iter(["An ", "answer."])
    app.state.checker = MagicMock()
    app.state.checker.check.return_value = [SentenceCheck("An answer.", True, 0.9, 1)]
    app.state.ingestion_pipeline = MagicMock(loader=DocumentLoader())
    app.state.ingestion_pipeline.collection.count.return_value = 3
    app.state.ingestion_pipeline.ingest_documents.side_effect = lambda docs: IngestionResult(
        [d["doc_id"] for d in docs], len(docs), 0.1, []
    )
    return TestClient(app, base_url="http://localhost:8000", raise_server_exceptions=False)


class TestQuery:

    def ask(self, client, **extra):
        return client.post("/query", json={"question": "What is A?", **extra})

    def test_answer_with_sources(self, client):
        body = self.ask(client, filter_doc_id="a").json()
        assert (body["status"], body["answer"], body["sources"][0]["excerpt"]) == ("answered", "An answer.", "Text.")
        assert body["checks"] == [{"text": "An answer.", "supported": True, "score": 0.9, "source": 1}]
        assert client.app.state.hybrid_retriever.retrieve_steps.call_args.args[3] == "a"

    def test_live_answer_sends_each_event(self, client):
        response = client.post("/query/stream", json={"question": "What is A?"})
        events = [json.loads(line) for line in response.text.splitlines()]
        assert [e["event"] for e in events] == ["step", "token", "token", "answer"]
        assert events[0]["top"][0]["document"] == "A"
        assert events[-1]["response"]["answer"] == "An answer."

    def test_live_failures_arrive_as_events(self, client):
        search = client.app.state.hybrid_retriever.retrieve_steps
        for failure, detail in ((fake_search([], found(0)[1]), "No documents"), (RuntimeError("secret"), "Something")):
            search.side_effect = failure
            last = json.loads(client.post("/query/stream", json={"question": "What?"}).text.splitlines()[-1])
            assert last["event"] == "error" and last["detail"].startswith(detail)

    def test_refusal_by_the_llm_is_not_an_answer(self, client):
        client.app.state.generator.stream.side_effect = lambda q, chunks: iter([REFUSAL])
        assert self.ask(client).json()["status"] == "no_evidence"
        client.app.state.checker.check.assert_not_called()

    def test_weak_evidence_is_refused_without_calling_the_llm(self, client):
        client.app.state.hybrid_retriever.retrieve_steps.side_effect = fake_search(*found(0.2))
        body = self.ask(client).json()
        assert body["status"] == "no_evidence" and body["sources"] == []
        client.app.state.generator.stream.assert_not_called()

    def test_passages_still_come_back_when_the_llm_is_down(self, client):
        client.app.state.generator.stream.side_effect = LLMUnavailable("it is down")
        body = self.ask(client).json()
        assert body["status"] == "llm_unavailable" and len(body["sources"]) == 1

    def test_no_documents_is_a_clear_404(self, client):
        client.app.state.hybrid_retriever.retrieve_steps.side_effect = fake_search([], found(0)[1])
        assert self.ask(client).status_code == 404

    def test_internal_errors_are_not_shown(self, client):
        client.app.state.hybrid_retriever.retrieve_steps.side_effect = RuntimeError("secret path")
        response = self.ask(client)
        assert response.status_code == 500 and "secret" not in response.text


class TestOtherRoutes:

    def test_health(self, client):
        body = client.get("/health").json()
        assert (body["status"], body["bm25_indexed"], body["llm_model"]) == ("ok", 3, "fake")

    def test_missing_report_is_a_404(self, client):
        assert client.get("/evaluate").status_code == 404

    def test_upload_reports_each_bad_file(self, client):
        files = [
            ("files", ("good.txt", b"# A title\nText")),
            ("files", ("../../plain.txt", b"Text")),
            ("files", ("virus.exe", b"x")),
            ("files", ("big.txt", b"x" * (1024 * 1024 + 1))),
            ("files", ("broken.pdf", b"not a pdf")),
        ]
        body = client.post("/ingest/files", files=files).json()
        assert [d.rsplit("-", 1)[0] for d in body["doc_ids"]] == ["good", "plain"]
        assert [e.split(":")[0] for e in body["errors"]] == ["virus.exe", "big.txt", "broken.pdf"]
        docs = client.app.state.ingestion_pipeline.ingest_documents.call_args.args[0]
        assert [d["metadata"]["title"] for d in docs] == ["A title", "plain"]

    def test_same_name_different_text_are_two_documents(self, client):
        def upload(text):
            files = [("files", ("report.txt", text))]
            return client.post("/ingest/files", files=files).json()["doc_ids"]
        assert upload(b"One") == upload(b"One") != upload(b"Two")

    @pytest.mark.parametrize("headers, status", [
        ({}, 200),
        ({"Origin": "http://localhost:8000"}, 200),
        ({"Host": "api:8000"}, 200),
        ({"Origin": "https://evil.example"}, 403),
        ({"Origin": "null"}, 403),
        ({"Host": "evil.example"}, 403),
        ({"Host": "evil.example", "Origin": "http://evil.example"}, 403),
    ])
    def test_other_websites_are_refused(self, client, headers, status):
        files = [("files", ("a.txt", b"Text"))]
        assert client.post("/ingest/files", files=files, headers=headers).status_code == status
        assert client.app.state.ingestion_pipeline.ingest_documents.called == (status == 200)

    def test_nothing_added_is_an_error(self, client):
        response = client.post("/ingest/files", files=[("files", ("a.exe", b"x"))])
        assert response.status_code == 400 and "a.exe" in response.json()["detail"]


class TestAnswerModelChoice:

    def test_groq_then_ollama_then_none(self):
        assert create_llm(Settings(_env_file=None, groq_api_key="x", ollama_model="y"))[1] == "openai/gpt-oss-20b"
        assert create_llm(Settings(_env_file=None, groq_api_key="", ollama_model="y"))[1] == "y"
        assert create_llm(Settings(_env_file=None, groq_api_key="", ollama_model="")) == (None, "none")

    def test_no_model_is_reported_not_crashed(self):
        with pytest.raises(LLMUnavailable):
            next(RAGGenerator(None).stream("q", []))


class TestQuerySchema:
    """Test Pydantic schema validation without hitting the model."""

    def test_query_request_valid(self):
        from src.api.schemas import QueryRequest
        req = QueryRequest(question="What is PEP 572?", top_k=5, use_reranking=True)
        assert req.question == "What is PEP 572?"

    def test_query_request_strips_whitespace(self):
        from src.api.schemas import QueryRequest
        req = QueryRequest(question="  hello  ")
        assert req.question == "hello"

    def test_query_request_empty_raises(self):
        from pydantic import ValidationError

        from src.api.schemas import QueryRequest
        with pytest.raises(ValidationError):
            QueryRequest(question="   ")

    def test_query_request_top_k_bounds(self):
        from pydantic import ValidationError

        from src.api.schemas import QueryRequest
        with pytest.raises(ValidationError):
            QueryRequest(question="valid", top_k=0)
        with pytest.raises(ValidationError):
            QueryRequest(question="valid", top_k=21)

    def test_ingest_request_requires_urls(self):
        from pydantic import ValidationError

        from src.api.schemas import IngestURLsRequest
        with pytest.raises(ValidationError):
            IngestURLsRequest(urls=[])


class TestLoaderUnit:

    def test_html_to_text(self):
        page = """<head><title>My page | Site</title></head><nav>Menu</nav><main><h1>Title</h1>
        <p>Hello &amp; <b>world</b></p><pre><span>def</span> f():\n    <i>return</i> 1</pre></main><footer>End</footer>"""
        text = html_to_text(page)
        assert "Hello & world" in text and "def f():\n    return 1" in text
        assert not any(x in text for x in ("<", "Menu", "End", "My page"))
        assert html_title(page) == "My page"

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "10.0.0.5", "192.168.1.1", "169.254.169.254", "0.0.0.0"])
    def test_private_addresses_are_refused(self, host):
        docs, errors = DocumentLoader().load_urls([f"http://{host}:8000/health"])
        assert docs == [] and "not on the public internet" in errors[0]

    def test_other_schemes_are_refused(self):
        assert "only http" in DocumentLoader().load_urls(["file:///etc/passwd"])[1][0]

    def test_redirect_to_a_private_address_is_refused(self, monkeypatch):
        monkeypatch.setattr("src.ingestion.loader._public_ip", lambda h: "93.184.216.34" if h == "ok.test" else _public_ip(h))
        redirect = httpx.MockTransport(lambda r: httpx.Response(302, headers={"location": "http://127.0.0.1/x"}))
        real_client = httpx.Client
        monkeypatch.setattr("src.ingestion.loader.httpx.Client", lambda **kw: real_client(transport=redirect))
        assert "not on the public internet" in DocumentLoader().load_urls(["http://ok.test/"])[1][0]
