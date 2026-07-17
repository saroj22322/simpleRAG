"""Simple Retrieval-Augmented Generation (RAG) system built from scratch.

Pipeline:
    1. load and chunk a text file (one non-empty line = one chunk);
    2. embed every chunk and store it in an in-memory vector store;
    3. retrieve the chunks most similar to a query via cosine similarity;
    4. build a grounded prompt from the retrieved chunks; and
    5. generate and stream an answer with a local Ollama model.

Retrieval is implemented by hand (no vector-database library) so that the
similarity search stays transparent and inspectable.

Usage:
    python demo.py                       # defaults to cat-facts.txt, top_n=3
    python demo.py --kb cat-db-fiction-confusing.txt --top-n 5
    python demo.py --test                # run the built-in cosine-similarity tests
"""

from __future__ import annotations

import argparse
import math

import ollama

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

# The in-memory vector store: a list of (chunk_text, embedding) pairs.
VECTOR_DB: list[tuple[str, list[float]]] = []


# --------------------------------------------------------------------------- #
# Step 1: Load and chunk the knowledge base
# --------------------------------------------------------------------------- #
def load_dataset(path: str) -> list[str]:
    """Read a text file into a list of chunks (one non-empty line per chunk)."""
    with open(path, "r", encoding="utf-8") as file:
        dataset = [line.strip() for line in file if line.strip()]
    return dataset


# --------------------------------------------------------------------------- #
# Step 2: Build the in-memory vector store
# --------------------------------------------------------------------------- #
def add_chunk_to_database(chunk: str) -> None:
    """Embed a single chunk and append (chunk, embedding) to VECTOR_DB."""
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
    VECTOR_DB.append((chunk, embedding))


def build_database(dataset: list[str]) -> None:
    """Clear the store and (re)build it from a list of chunks."""
    VECTOR_DB.clear()
    for index, chunk in enumerate(dataset, start=1):
        add_chunk_to_database(chunk)
        print(f"  embedded chunk {index}/{len(dataset)}", end="\r", flush=True)
    print()


# --------------------------------------------------------------------------- #
# Step 3: Cosine similarity (implemented by hand)
# --------------------------------------------------------------------------- #
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity between vectors a and b.

    cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

    A zero-length vector has no direction, so similarity is undefined; we return
    0.0 in that case to avoid a division by zero and to treat the pair as
    "unrelated" rather than crashing the pipeline.
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# --------------------------------------------------------------------------- #
# Step 4: Retrieve relevant chunks
# --------------------------------------------------------------------------- #
def retrieve(query: str, top_n: int = 3) -> list[tuple[str, float]]:
    """Return the top_n (chunk, similarity) pairs most similar to the query."""
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]

    similarities: list[tuple[str, float]] = []
    for chunk, embedding in VECTOR_DB:
        score = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, score))

    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]


# --------------------------------------------------------------------------- #
# Step 5 + 6: Grounded prompt and streamed generation
# --------------------------------------------------------------------------- #
def build_instruction_prompt(retrieved_knowledge: list[tuple[str, float]]) -> str:
    """Assemble a grounded system prompt from the retrieved chunks."""
    context = "\n".join(f"- {chunk}" for chunk, _similarity in retrieved_knowledge)
    return (
        "You are a grounded question-answering assistant.\n"
        "Use only the context below to answer the user's question.\n"
        "If the context does not contain enough evidence, say that the answer is "
        "not in the knowledge base.\n"
        "When records conflict, prefer a clearly dated newer record and explain "
        "the update briefly.\n\n"
        f"Context:\n{context}\n"
    )


def generate_answer(instruction_prompt: str, query: str) -> None:
    """Stream a grounded answer, printing tokens as they arrive."""
    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": query},
        ],
        stream=True,
    )
    print("\nAnswer:")
    for response_chunk in stream:
        print(response_chunk["message"]["content"], end="", flush=True)
    print()


# --------------------------------------------------------------------------- #
# Step 7: Full pipeline
# --------------------------------------------------------------------------- #
def answer_query(query: str, top_n: int) -> None:
    """Retrieve, display the evidence, then generate a grounded answer."""
    retrieved_knowledge = retrieve(query, top_n=top_n)

    print("\nRetrieved knowledge:")
    for chunk, similarity in retrieved_knowledge:
        print(f"- ({similarity:.3f}) {chunk}")

    instruction_prompt = build_instruction_prompt(retrieved_knowledge)
    generate_answer(instruction_prompt, query)


# --------------------------------------------------------------------------- #
# Step 3 (tests): hand-checkable cosine-similarity tests
# --------------------------------------------------------------------------- #
def run_self_tests() -> None:
    """Two small tests whose results can be verified by hand."""
    # Identical direction -> cosine similarity 1.0.
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0, abs_tol=1e-9)
    # Orthogonal vectors -> cosine similarity 0.0.
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-9)
    # Opposite direction -> cosine similarity -1.0.
    assert math.isclose(cosine_similarity([1.0, 1.0], [-1.0, -1.0]), -1.0, abs_tol=1e-9)
    # Zero-length vector -> defined as 0.0 (no division by zero).
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    print("All cosine_similarity tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG from scratch.")
    parser.add_argument(
        "--kb",
        default="cat-facts.txt",
        help="Knowledge-base file to load (one chunk per non-empty line).",
    )
    parser.add_argument("--top-n", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--query",
        default=None,
        help="Run a single query non-interactively (useful for evaluation).",
    )
    parser.add_argument("--test", action="store_true", help="Run cosine-similarity tests and exit.")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return

    dataset = load_dataset(args.kb)
    print(f"Loaded {len(dataset)} chunks from {args.kb}.")
    print("First two chunks:")
    for chunk in dataset[:2]:
        print(f"  - {chunk}")

    print("\nBuilding the in-memory vector store...")
    build_database(dataset)
    assert len(VECTOR_DB) == len(dataset), "Every chunk should have an embedding."
    print(f"Vector store ready: {len(VECTOR_DB)} chunks embedded.")

    if args.query is not None:
        print(f"\nQuestion: {args.query}")
        answer_query(args.query, top_n=args.top_n)
        return

    while True:
        try:
            query = input("\nAsk a question (or press Enter to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break
        answer_query(query, top_n=args.top_n)


if __name__ == "__main__":
    main()
