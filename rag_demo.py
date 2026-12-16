"""
rag_demo.py
===========
A small "ask questions about your documents" tool. This pattern is called
RAG (Retrieval-Augmented Generation). It runs fully on your own computer.

How it works, in plain words:
  1. INGEST (once): cut each document into small pieces ("chunks"), turn each
     chunk into a list of numbers that captures its meaning (an "embedding"),
     and save them in a vector database (ChromaDB).
  2. ASK (any time): turn your question into an embedding too, ask the
     database for the chunks whose meaning is closest, then give ONLY those
     chunks to a language model and ask it to answer from them.

Why bother? The model answers from your documents, not from memory, and the
sources shown come from the database, so you can check every answer.

Usage:
    python3 rag_demo.py ingest
    python3 rag_demo.py ask "How long can a guest park?"
    python3 rag_demo.py ask "How long can a guest park?" --no-llm
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
from chromadb.config import Settings

# ---------------------------------------------------------------------------
# Settings you might want to change
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"   # turns text into numbers (embeddings)
CHAT_MODEL = "llama3.2"            # writes the final answer
DB_DIR = "vector_db"               # where the database is saved (a folder)
COLLECTION = "policies"            # the name of our collection inside the database
MAX_CHARS = 300                    # roughly how big each chunk is
TOP_K = 3                          # how many chunks to retrieve per question

NOT_FOUND = "I couldn't find that in the documents."


# ---------------------------------------------------------------------------
# Talking to Ollama (both models run locally)
# ---------------------------------------------------------------------------
def _post_json(url, payload):
    """Send JSON to a web address and return the JSON reply."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError("HTTP %s from %s: %s" % (err.code, url, detail))
    except urllib.error.URLError as err:
        raise RuntimeError("Could not reach %s (%s). Is Ollama running?" % (url, err.reason))


def ollama_embed(texts, model=EMBED_MODEL, host=OLLAMA_URL):
    """Turn a list of texts into a list of embeddings (lists of numbers)."""
    vectors = []
    for start in range(0, len(texts), 16):          # send 16 texts at a time
        batch = texts[start:start + 16]
        data = _post_json(host + "/api/embed", {"model": model, "input": batch})
        vectors.extend(data["embeddings"])
    return vectors


def ollama_chat(prompt, model=CHAT_MODEL, host=OLLAMA_URL):
    """Ask a local model a question and return its reply as text."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},   # 0 = most consistent answers
    }
    return _post_json(host + "/api/chat", payload)["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Step 1: load documents and cut them into chunks
# ---------------------------------------------------------------------------
def load_documents(docs_dir):
    """Read every .md and .txt file in a folder. Returns a list of dictionaries."""
    documents = []
    for path in sorted(Path(docs_dir).iterdir()):
        if path.suffix.lower() not in (".md", ".txt") or not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        title = path.stem.replace("_", " ").title()        # fallback title
        if lines and lines[0].startswith("# "):            # use the "# Heading" if present
            title = lines[0][2:].strip()
            lines = lines[1:]
        documents.append({"source": path.name, "title": title, "text": "\n".join(lines).strip()})
    return documents


def chunk_text(text, max_chars=MAX_CHARS):
    """Split text into chunks of roughly `max_chars` characters.

    We never cut in the middle of a sentence, and we keep paragraphs
    together when they fit.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # First, break any paragraph that is too long into sentences.
    pieces = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = (current + " " + sentence).strip()
        if current:
            pieces.append(current)

    # Then pack the pieces together until a chunk is full.
    chunks = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = (current + "\n\n" + piece) if current else piece
    if current:
        chunks.append(current)
    return chunks


def build_chunks(documents, max_chars=MAX_CHARS):
    """Turn documents into chunk records. Each chunk starts with its document's title,
    so a chunk still makes sense on its own."""
    records = []
    for doc in documents:
        for number, chunk in enumerate(chunk_text(doc["text"], max_chars)):
            records.append({
                "id": "%s-%d" % (doc["source"], number),
                "source": doc["source"],
                "chunk": number,
                "text": doc["title"] + "\n" + chunk,
            })
    return records


# ---------------------------------------------------------------------------
# Step 2: the vector database
# `embed_fn` is any function that turns a list of texts into embeddings.
# In real use it is ollama_embed. In tests it is a fake, so tests run fast.
# ---------------------------------------------------------------------------
def open_database(db_dir):
    # anonymized_telemetry=False: don't send any usage statistics anywhere.
    return chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))


def ingest_documents(docs_dir, db_dir, embed_fn, max_chars=MAX_CHARS):
    """Read documents, embed the chunks, and store them. Returns (documents, chunks)."""
    documents = load_documents(docs_dir)
    records = build_chunks(documents, max_chars)
    if not records:
        raise ValueError("No .md or .txt documents found in %s" % docs_dir)

    # The embedding model works best when told what each text is for.
    vectors = embed_fn(["search_document: " + r["text"] for r in records])

    client = open_database(db_dir)
    try:
        client.delete_collection(COLLECTION)     # start fresh so re-running never duplicates
    except Exception:
        pass                                     # (nothing to delete the first time)
    collection = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"},       # compare meaning using cosine distance
        embedding_function=None,                 # we supply our own embeddings
    )
    collection.add(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        embeddings=vectors,
        metadatas=[{"source": r["source"], "chunk": r["chunk"]} for r in records],
    )
    return len(documents), len(records)


def retrieve(question, db_dir, embed_fn, top_k=TOP_K):
    """Find the chunks closest in meaning to the question.

    Returns a list of dictionaries (closest first), each with source, text, distance.
    Smaller distance = closer match.
    """
    client = open_database(db_dir)
    try:
        collection = client.get_collection(COLLECTION, embedding_function=None)
    except Exception:
        raise ValueError("No database found. Run `python3 rag_demo.py ingest` first.")

    question_vector = embed_fn(["search_query: " + question])[0]
    found = collection.query(
        query_embeddings=[question_vector],
        n_results=min(top_k, collection.count()),
    )
    return [
        {"source": meta["source"], "text": text, "distance": distance}
        for text, meta, distance in zip(
            found["documents"][0], found["metadatas"][0], found["distances"][0]
        )
    ]


# ---------------------------------------------------------------------------
# Step 3: ask the language model, using only the retrieved chunks
# ---------------------------------------------------------------------------
def build_prompt(question, chunks):
    """Put the retrieved chunks and the question into one prompt."""
    excerpts = "\n\n".join(
        "[Excerpt %d, from %s]\n%s" % (number, chunk["source"], chunk["text"])
        for number, chunk in enumerate(chunks, start=1)
    )
    return (
        "Answer the question using ONLY the excerpts below.\n"
        "Be brief and direct. If the excerpts do not contain the answer, reply exactly: "
        '"%s"\n\n%s\n\nQUESTION: %s\nANSWER:' % (NOT_FOUND, excerpts, question)
    )


def answer_question(question, db_dir, embed_fn, chat_fn, top_k=TOP_K):
    """The whole pipeline. Returns (answer_text, retrieved_chunks).

    The sources come from the database, not from the model, so the model
    cannot invent a citation.
    """
    chunks = retrieve(question, db_dir, embed_fn, top_k)
    return chat_fn(build_prompt(question, chunks)), chunks


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def main():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--db-dir", default=DB_DIR, help="folder for the database (default: %s)" % DB_DIR)
    shared.add_argument("--embed-model", default=EMBED_MODEL, help="Ollama embedding model")

    parser = argparse.ArgumentParser(description="Ask questions about your documents (local RAG demo).")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", parents=[shared], help="read documents into the database")
    ingest.add_argument("docs_dir", nargs="?", default="sample_docs", help="folder of .md/.txt files")

    ask = commands.add_parser("ask", parents=[shared], help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--model", default=CHAT_MODEL, help="Ollama model that writes the answer")
    ask.add_argument("--top-k", type=int, default=TOP_K, help="how many chunks to retrieve")
    ask.add_argument("--no-llm", action="store_true",
                     help="only show the retrieved chunks (skips the answer step)")
    args = parser.parse_args()

    embed_fn = lambda texts: ollama_embed(texts, args.embed_model)
    try:
        if args.command == "ingest":
            if not Path(args.docs_dir).is_dir():
                sys.exit("Error: folder not found: %s" % args.docs_dir)
            docs, chunks = ingest_documents(args.docs_dir, args.db_dir, embed_fn)
            print("Stored %d chunks from %d documents in %s/" % (chunks, docs, args.db_dir))
            return

        if args.no_llm:
            chunks = retrieve(args.question, args.db_dir, embed_fn, args.top_k)
            answer = None
        else:
            chat_fn = lambda prompt: ollama_chat(prompt, args.model)
            answer, chunks = answer_question(args.question, args.db_dir, embed_fn, chat_fn, args.top_k)
    except (RuntimeError, ValueError) as err:
        sys.exit("Error: %s" % err)

    if answer is not None:
        print("\nAnswer: %s" % answer)
    print("\nRetrieved from (closest first):")
    for chunk in chunks:
        preview = chunk["text"].replace("\n", " ")[:90]
        print("  - %s  (distance %.3f)  %s..." % (chunk["source"], chunk["distance"], preview))


if __name__ == "__main__":
    main()
