#!/usr/bin/env python3
"""
scripts/generate_eval_dataset.py

Auto-generates ground-truth Q&A pairs for evaluation.
Uses Groq to generate question-answer pairs from PEP chunks,
then saves them to data/eval_dataset.json.

Run this AFTER ingestion to generate chunk-grounded eval pairs.

Usage:
    python scripts/generate_eval_dataset.py --num-pairs 20
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


QA_GENERATION_PROMPT = """You are creating an evaluation dataset for a RAG system.

Given this document chunk, generate ONE question-answer pair where:
1. The question requires understanding the specific technical content in this chunk.
2. The answer is fully grounded in this chunk (no external knowledge needed).
3. The question is specific enough to distinguish this chunk from others.

Document: {title}
Chunk ID: {chunk_id}

Content:
{text}

Respond ONLY with a JSON object, no preamble:
{{
  "question": "...",
  "answer": "..."
}}
"""


def generate_qa_pairs(
    num_pairs: int,
    output_path: str,
    groq_api_key: str,
) -> None:
    import chromadb
    from groq import Groq

    from configs.settings import get_settings

    settings = get_settings()
    client = Groq(api_key=groq_api_key)

    # Fetch random chunks from ChromaDB
    chroma = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = chroma.get_or_create_collection(settings.chroma_collection_name)

    total = collection.count()
    if total == 0:
        logger.error("ChromaDB collection is empty. Run scripts/run_ingest.py first.")
        sys.exit(1)

    logger.info("Collection has %d chunks. Sampling %d for eval.", total, num_pairs)

    # Sample evenly spaced chunks
    all_data = collection.get(include=["documents", "metadatas"], limit=min(total, num_pairs * 10))
    chunks_pool = list(zip(all_data["ids"], all_data["documents"], all_data["metadatas"]))

    import random
    random.seed(42)
    sampled = random.sample(chunks_pool, min(num_pairs, len(chunks_pool)))

    eval_pairs = []
    for i, (chunk_id, text, meta) in enumerate(sampled):
        if len(text.strip()) < 100:
            continue

        title = meta.get("title", meta.get("doc_id", "Unknown"))
        prompt = QA_GENERATION_PROMPT.format(
            title=title, chunk_id=chunk_id, text=text[:1500]
        )

        try:
            response = client.chat.completions.create(
                model=settings.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip().rstrip("```").strip()

            qa = json.loads(raw)
            eval_pairs.append({
                "query_id": f"auto_{i:04d}",
                "question": qa["question"],
                "relevant_chunk_ids": [chunk_id],
                "reference_answer": qa["answer"],
            })
            logger.info("[%d/%d] Generated: %s", i + 1, num_pairs, qa["question"][:60])

        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON for chunk %s", chunk_id)
        except Exception as exc:
            logger.warning("Error for chunk %s: %s", chunk_id, exc)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(eval_pairs, f, indent=2)

    logger.info("Saved %d eval pairs to %s", len(eval_pairs), output_path)


def main():
    parser = argparse.ArgumentParser(description="Auto-generate eval dataset")
    parser.add_argument("--num-pairs", type=int, default=20)
    parser.add_argument("--output", default="data/eval_dataset.json")
    args = parser.parse_args()

    from configs.settings import get_settings
    settings = get_settings()

    if not settings.groq_api_key:
        logger.error("GROQ_API_KEY not set in .env")
        sys.exit(1)

    generate_qa_pairs(
        num_pairs=args.num_pairs,
        output_path=args.output,
        groq_api_key=settings.groq_api_key,
    )


if __name__ == "__main__":
    main()
