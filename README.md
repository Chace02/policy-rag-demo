# Policy RAG Demo

Ask plain-English questions about a set of documents and get answers **based on those documents**, with the sources shown. Everything runs **locally** with [Ollama](https://ollama.com) and a [ChromaDB](https://www.trychroma.com) vector database, so no document text leaves your computer.

This pattern is called **RAG** (Retrieval-Augmented Generation).

> All documents in `sample_docs/` are fictional policies written for this demo.

## How it works

```
INGEST (run once)
  documents ──► cut into chunks ──► embeddings (Ollama) ──► vector database (ChromaDB)

ASK (any time)
  question ──► embedding ──► find closest chunks in the database ──► language model
                                                                    answers using ONLY those chunks
                                                                              │
                                                              answer + sources (from the database)
```

1. **Chunking:** each document is cut into small pieces of about 300 characters, never mid-sentence. Each chunk starts with its document title so it still makes sense on its own.
2. **Embeddings:** an embedding model turns each chunk into a list of numbers that captures its meaning. Chunks with similar meaning get similar numbers.
3. **Vector database:** ChromaDB stores the chunks and their embeddings and can quickly find the ones closest to a question.
4. **Answering:** only the closest chunks are given to the language model, with instructions to answer from them alone, or say it can't find the answer.
5. **Sources:** the "Retrieved from" list comes from the database, not from the model, so the model cannot invent a citation.

## Quick start (Mac)

You need Python 3 and Ollama installed.

```bash
# 1. Get the code
git clone https://github.com/Chace02/policy-rag-demo.git
cd policy-rag-demo

# 2. Create an isolated Python environment and install the library
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Download the two models (one-time)
ollama pull nomic-embed-text      # small embedding model
ollama pull llama3.2              # answers questions (skip if you already have it)

# 4. Read the sample documents into the database
python3 rag_demo.py ingest

# 5. Ask a question
python3 rag_demo.py ask "How long can a guest park?"
```

The next time you open a new Terminal window, run `source .venv/bin/activate` inside the project folder before using it.

### Questions to try

| Question | Where the answer is |
|----------|---------------------|
| How long can a guest park? | `parking_policy.md` (48 hours) |
| What is the pet registration fee? | `pet_policy.md` ($25 per pet) |
| Do I need a receipt for a $20 purchase? | `expense_reimbursement.md` (no, a short written note is enough) |
| How many members make a quorum on a 5-member board? | `meeting_procedures.md` (3) |
| How long are financial records kept? | `records_retention.md` (7 years) |
| How much is the clubhouse deposit, and when is it returned? | `clubhouse_rental.md` ($200, within 14 days) |
| What is the late fee? | `dues_and_late_fees.md` ($15 after 10 days) |
| What are the pool hours? | Not in the documents: it should say it couldn't find the answer |

### Options

| Option | What it does |
|--------|--------------|
| `--no-llm` | Show only the retrieved chunks (skips the answer step). Good for checking retrieval on its own |
| `--top-k 5` | Retrieve more chunks per question |
| `--model qwen2.5` | Use a different Ollama model to write the answer |
| `--embed-model NAME` | Use a different embedding model (use the same one for `ingest` and `ask`) |
| `--db-dir PATH` | Store the database somewhere else |

### Use your own documents

Put `.md` or `.txt` files in a folder, then run `python3 rag_demo.py ingest path/to/folder`. Re-running `ingest` rebuilds the database from scratch, so it never creates duplicates.

## Run the tests

```bash
python3 -m pytest
```

The tests use a fake embedding function (word counting) so they need no Ollama, but they use the **real ChromaDB** in a temporary folder. They check chunking, ingestion (including that re-ingesting doesn't duplicate), retrieval of the right document for seven questions, and the full pipeline.

## Project structure

```
policy-rag-demo/
├── rag_demo.py            # the whole tool: chunk, embed, store, retrieve, answer
├── sample_docs/           # 7 fictional policy documents
├── tests/
│   └── test_rag_demo.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Test results

Run on a MacBook with `nomic-embed-text` (embeddings) and Llama 3.2 3B (answers), using the sample documents:

| Question | Result |
|----------|--------|
| How long can a guest park? | Correct: "Up to 48 hours." The right chunk was the closest match (distance 0.151). |
| What are the pool hours? (not in the documents) | Correct: "I couldn't find that in the documents." |
| How many members make a quorum on a 5-member board? | Correct: "3 members must be present to hold a valid meeting." The right chunk was the closest match (distance 0.214). |
| Do I need a receipt for a $20 purchase? | **Wrong.** It answered "I couldn't find that," even though the right chunk was retrieved first. |

**What the miss shows:** retrieval worked, so the problem was in the answer step. The document says a receipt is required for expenses *over $25*, and the small model did not connect "$20" to that rule. It failed safely (it said it couldn't find the answer instead of inventing one), but it was still wrong. Because the tool has `--no-llm` mode and shows its sources, the cause was easy to find.

Also note that unrelated chunks still appear as the 2nd and 3rd results, because the database always returns the closest chunks even when none is very close.

Next step: compare a larger model on the same four questions.

## Design choices

- **Local first.** Both models run in Ollama and ChromaDB's usage statistics are turned off, so nothing is sent anywhere.
- **Our own embeddings.** The code supplies embeddings from Ollama instead of letting ChromaDB download its own model, so it's clear which model does what.
- **Citations from code, not the model.** Sources are read from the database. A small model can't make up a source.
- **A "not found" instruction.** The prompt tells the model to say so when the excerpts don't contain the answer, instead of guessing.
- **`--no-llm` mode.** Retrieval and answering can be checked separately. If an answer is wrong, you can tell whether the wrong chunk was found or the model misread the right one.
- **Swappable pieces.** The embedding and chat steps are passed in as functions, which makes testing easy and lets you swap providers.

## Limitations and next steps

- Chunking is simple (by size and paragraph). Documents with tables or complex layouts would need smarter splitting.
- No reranking and no similarity cutoff: the closest chunks are always returned, even if none is very close.
- Small local models can misread the retrieved text or miss simple comparisons (see the receipt example above). Always check the sources.
- Only `.md` and `.txt` files are supported. Next: PDF input, a similarity cutoff, and comparing embedding models on a set of test questions.

## License

MIT
