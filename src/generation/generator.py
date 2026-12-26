"""
src/generation/generator.py

LLM generation layer (Groq or a local Ollama model) on LangChain.
Handles prompt assembly, streaming, and output with citations.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from pydantic import SecretStr

from configs.settings import Settings
from src.generation.prompt_templates import RAG_PROMPT, format_context
from src.retrieval.hybrid_retriever import RetrievalResult

logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """No answer model is configured, or the configured one did not answer."""


def _thinks(settings: Settings) -> bool:
    """Whether the Ollama model reasons before answering. Asking others to is an error."""
    import ollama

    try:
        info = ollama.Client(settings.ollama_base_url, timeout=5).show(settings.ollama_model)
    except (ollama.ResponseError, httpx.HTTPError, OSError):
        logger.warning("Ollama did not describe %s. Is it running?", settings.ollama_model)
        return False
    return "thinking" in (info.capabilities or [])


def create_llm(settings: Settings) -> tuple[BaseChatModel | None, str]:
    """The answer model and its name: Groq with a key, else Ollama if named, else none."""
    if settings.groq_api_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            api_key=SecretStr(settings.groq_api_key),
            model=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            timeout=30,
            # gpt-oss models think before answering, and that uses up the token limit
            reasoning_effort="low" if settings.groq_model.startswith("openai/gpt-oss") else None,
        ), settings.groq_model
    if settings.ollama_model:
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.groq_temperature,
            num_predict=4096,
            num_ctx=8192,
            reasoning=_thinks(settings) or None,  # keeps the thinking out of the answer
            client_kwargs={"timeout": 120},
        ), settings.ollama_model
    return None, "none"


@dataclass
class GenerationResult:
    answer: str
    sources: list[dict[str, Any]]
    latency_ms: float = 0.0
    model: str = ""


class RAGGenerator:
    """
    Orchestrates the RAG generation step:
      retrieved chunks → prompt → LLM → answer with citations

    Parameters
    ----------
    llm        : Any LangChain chat model, or None to run search only.
    model_name : Name shown with each answer.
    """

    def __init__(self, llm: BaseChatModel | None, model_name: str = "none"):
        self.model_name = model_name
        self._chain = RAG_PROMPT | llm | StrOutputParser() if llm else None

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievalResult],
    ) -> GenerationResult:
        """
        Generate an answer from retrieved chunks.

        Parameters
        ----------
        question         : User's question.
        retrieved_chunks : Ordered list of retrieved context chunks.

        Returns
        -------
        GenerationResult with answer text and source citations.
        """
        if self._chain is None:
            raise LLMUnavailable("no answer model is set up")
        t0 = time.perf_counter()

        # Format context for prompt injection
        chunks_as_dicts = [
            {
                "chunk_id": r.chunk_id,
                "text": r.text,
                "metadata": r.metadata,
            }
            for r in retrieved_chunks
        ]
        context_str = format_context(chunks_as_dicts)

        # Invoke the chain
        try:
            answer = self._chain.invoke({"context": context_str, "question": question})
        except Exception as exc:
            logger.exception("LLM generation failed")
            raise LLMUnavailable("the answer model did not respond") from exc
        if not answer.strip():
            raise LLMUnavailable("the answer model returned nothing")

        latency_ms = (time.perf_counter() - t0) * 1000

        # Build source citations from retrieved chunks
        sources = [r.to_citation() for r in retrieved_chunks]

        logger.info(
            "Generation complete: %.0fms | answer_len=%d | sources=%d",
            latency_ms,
            len(answer),
            len(sources),
        )

        return GenerationResult(
            answer=answer,
            sources=sources,
            latency_ms=latency_ms,
            model=self.model_name,
        )

    async def astream(
        self,
        question: str,
        retrieved_chunks: list[RetrievalResult],
    ) -> AsyncIterator[str]:
        """
        Async streaming generation — yields tokens as they arrive.
        Use with FastAPI StreamingResponse for real-time UI updates.
        """
        if self._chain is None:
            raise LLMUnavailable("no answer model is set up")
        chunks_as_dicts = [
            {"chunk_id": r.chunk_id, "text": r.text, "metadata": r.metadata}
            for r in retrieved_chunks
        ]
        context_str = format_context(chunks_as_dicts)

        async for token in self._chain.astream(
            {"context": context_str, "question": question}
        ):
            yield token
