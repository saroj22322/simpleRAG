# Simple RAG from Scratch

A minimal Retrieval-Augmented Generation (RAG) pipeline built without a vector
database. It loads a text knowledge base, embeds each line, retrieves the most
similar lines to a question by hand-written cosine similarity, grounds a prompt
in those lines, and streams an answer from a local Ollama model.

Pipeline (all in `demo.py`):

1. **Load & chunk** — read a `.txt` file, one non-empty line = one chunk.
2. **Embed** — `ollama.embed()` every chunk into an in-memory `VECTOR_DB`.
3. **Retrieve** — cosine similarity between the query and every chunk, sorted.
4. **Ground** — build a system prompt that forces the model to answer *only*
   from the retrieved context and to fall back to "not in the knowledge base".
5. **Generate** — stream the answer with the language model.

## Files

| File | Purpose |
|------|---------|
| `demo.py` | The complete RAG pipeline (interactive + `--query`/`--test` modes). |
| `run_eval.py` | Helper that runs the four required evaluation questions in one pass. |
| `cat-facts.txt` | Knowledge base A (general cat facts). |
| `cat-db-fiction-confusing.txt` | Knowledge base B (fictional, distractor-heavy records). |
| `requirements.txt` | Python dependency (`ollama`). |

## Setup

Install [Ollama](https://ollama.com), then pull the two models used here:

```bash
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

Create a virtual environment and install the Python client:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running

```bash
# Interactive: asks for a question, uses cat-facts.txt, top_n=3
python demo.py

# Single question against a chosen knowledge base
python demo.py --kb cat-facts.txt --top-n 3 \
  --query "What additional organ allows a cat to smell besides its nose?"

# Switch to the second (fictional) knowledge base with top_n=5
python demo.py --kb cat-db-fiction-confusing.txt --top-n 5 \
  --query "Which Luna needs rabbit-based food, and what color collar does she wear?"

# Run the hand-checkable cosine-similarity tests
python demo.py --test

# Reproduce all four evaluation questions at once
python run_eval.py
```

The program always prints the **retrieved chunks and their similarity scores
before** the generated answer, so a wrong output can be traced to retrieval vs.
generation.

## Cosine similarity

Implemented from scratch in `cosine_similarity(a, b)` as
`dot(a, b) / (norm(a) * norm(b))`. A zero-length vector has no direction, so the
function returns `0.0` in that case instead of dividing by zero. `python demo.py
--test` checks identical, orthogonal, opposite, and zero-vector cases whose
values can be verified by hand.

## Evaluation (Section 8)

Models: embeddings `bge-base-en-v1.5`, generator `Llama-3.2-1B-Instruct`.
Part A uses `cat-facts.txt` with `top_n=3`; Part B uses
`cat-db-fiction-confusing.txt` with `top_n=5` (as in the assignment's reporting
table). Answers below are transcribed from an actual run.

| File used | Question no. | `top_n` | Generated answer | Correct? | If incorrect, how could it be fixed? |
| --- | ---: | ---: | --- | --- | --- |
| `cat-facts.txt` | 1 | 3 | "The Jacobson's organ … is located within the nasal cavity of the upper surface of the mouth … allows a cat to detect pheromones …" | **Yes** | — (correct chunk retrieved at score 0.864; answer names the organ and its location). |
| `cat-facts.txt` | 2 | 3 | "It's only been three years of its life as a nine-year-old cat." | **Yes** | — (the exact supporting fact was retrieved at score 0.827). |
| `cat-db-fiction-confusing.txt` | 3 | 5 | "Luna at Riverside must eat rabbit-based food … However, I don't have any information about which Luna needs rabbit-based food or which color of collar she wears." | **No** | Retrieval was correct (the yellow-collar chunk was rank 2, score 0.647), so this is a *generation* failure: the 1B model contradicted itself and never stated "yellow". Fix: strengthen the prompt to force the model to combine the retrieved facts, or use a larger generator. |
| `cat-db-fiction-confusing.txt` | 4 | 5 | Surfaces the correct evidence (vet note of 2026-05-01, 7-day rest) but also drags in an unrelated "Rowan" record and ends ambiguously with "the answer is: Not in the knowledge base." | **No** | Retrieval found the two key Juniper chunks, but at `top_n=5` two irrelevant distractor chunks (Rowan) were also pulled in and confused the small model's multi-hop reasoning. Fix: lower `top_n` to 3 to drop the distractors, or tighten the prompt so the model reasons only over the dated Juniper records; the correct answer is **No, Juniper cannot attend** (the 7-day rest from 2026-05-01 covers 2026-05-02). |

### Takeaways / failure modes

* **Easy single-fact questions (1, 2)** work well: the right chunk is retrieved
  with a high margin and the tiny model just copies it.
* **Multi-hop / distractor questions (3, 4)** expose the classic RAG split:
  **retrieval succeeded** in both cases, but the **1B generator** failed to
  *combine* facts (Q3) or was **distracted by extra retrieved chunks** (Q4).
  Because we print retrieved chunks first, we can see the fault is in
  generation, not retrieval — the recommended fixes are prompt tightening,
  a smaller `top_n` to cut distractors, or a stronger generation model.

> Reproducibility note: `Llama-3.2-1B-Instruct` is a small quantized model, so
> exact wording varies between runs; the retrieved chunks and their scores are
> stable.
