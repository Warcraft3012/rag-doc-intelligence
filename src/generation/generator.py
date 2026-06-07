"""
src/generation/generator.py

LLM generation layer using Groq + LangChain.
Handles prompt assembly, streaming, and structured output with citations.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.generation.prompt_templates import RAG_PROMPT, format_context
from src.retrieval.hybrid_retriever import RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    answer: str
    sources: list[dict[str, Any]]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""


class RAGGenerator:
    """
    Orchestrates the RAG generation step:
      retrieved chunks → prompt → LLM → answer with citations

    Parameters
    ----------
    groq_api_key  : Groq API key.
    model         : Groq model identifier.
    temperature   : Sampling temperature (low = more deterministic/factual).
    max_tokens    : Maximum tokens in the LLM response.
    """

    def __init__(
        self,
        groq_api_key: str,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.model_name = model
        self._llm = ChatGroq(
            api_key=groq_api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # LangChain chain: prompt | llm | output_parser
        self._chain = RAG_PROMPT | self._llm | StrOutputParser()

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
            response = self._chain.invoke(
                {"context": context_str, "question": question}
            )
            answer = response
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            raise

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
        chunks_as_dicts = [
            {"chunk_id": r.chunk_id, "text": r.text, "metadata": r.metadata}
            for r in retrieved_chunks
        ]
        context_str = format_context(chunks_as_dicts)

        async for token in self._chain.astream(
            {"context": context_str, "question": question}
        ):
            yield token
