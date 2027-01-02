"""
tests/test_app.py

The Streamlit page, with the API faked.
"""

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("status", ["answered", "no_evidence"])
def test_images_planted_in_an_answer_are_not_loaded(monkeypatch, status):
    monkeypatch.setenv("API_BASE", "http://127.0.0.1:1")  # nothing is running there
    planted = "Text ![a](http://evil.example) !![b](http://evil.example)"
    check = {"text": planted, "supported": True, "score": 1.0, "source": 1}
    app = AppTest.from_file("../streamlit_app/app.py")
    app.session_state["events"] = [{"event": "answer", "response": {
        "status": status, "answer": planted, "checks": [check], "sources": [], "latency_ms": 1,
        "model": "fake", "retrieval_debug": {"component_latencies": {}},
    }}, ]
    app.run(timeout=30)
    shown = [m.value for m in (*app.markdown, *app.info)]
    assert sum("evil.example" in text for text in shown) == 2
    assert not any("![" in text for text in shown)
