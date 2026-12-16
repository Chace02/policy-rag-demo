"""
Tests for rag_demo.py.   Run them with:  python3 -m pytest

They need no Ollama. We use a FAKE embedding function: it turns a text into
numbers by counting words, which is crude but works for tests (texts that
share words end up close together). The real vector database (ChromaDB) is
still used, in a temporary folder that pytest deletes afterwards.
"""

import re
import zlib
from pathlib import Path

import pytest

from rag_demo import (
    NOT_FOUND,
    answer_question,
    build_chunks,
    build_prompt,
    chunk_text,
    ingest_documents,
    load_documents,
    retrieve,
)

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"
DIMENSIONS = 256


def fake_embed(texts):
    """Word-counting 'embeddings': each word adds 1 to one of 256 slots."""
    vectors = []
    for text in texts:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
        length = sum(v * v for v in vector) ** 0.5 or 1.0
        vectors.append([v / length for v in vector])
    return vectors


# --- chunking ------------------------------------------------------------------

def test_short_text_is_one_chunk():
    assert chunk_text("Hello there.", max_chars=100) == ["Hello there."]


def test_long_text_is_split_without_losing_words():
    text = " ".join("Sentence number %d is here." % n for n in range(40))
    chunks = chunk_text(text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    assert " ".join(chunks).split() == text.split()       # nothing lost or repeated


def test_paragraphs_are_kept_together_when_they_fit():
    text = "First paragraph.\n\nSecond paragraph."
    assert chunk_text(text, max_chars=200) == ["First paragraph.\n\nSecond paragraph."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n ") == []


# --- loading documents -----------------------------------------------------------

def test_load_documents_reads_titles_and_skips_other_files(tmp_path):
    (tmp_path / "a.md").write_text("# Alpha Policy\n\nBody text.")
    (tmp_path / "notes.csv").write_text("ignore,me")
    documents = load_documents(tmp_path)
    assert [d["source"] for d in documents] == ["a.md"]
    assert documents[0]["title"] == "Alpha Policy"
    assert documents[0]["text"] == "Body text."


def test_sample_docs_exist():
    assert len(load_documents(SAMPLE_DOCS)) == 7


def test_every_chunk_starts_with_its_document_title():
    records = build_chunks(load_documents(SAMPLE_DOCS))
    assert all(r["text"].startswith(("Parking Policy", "Pet Policy", "Expense Reimbursement",
                                     "Meeting Procedures", "Records Retention", "Clubhouse Rental",
                                     "Dues and Late Fees")) for r in records)


# --- the database: ingest and retrieve ---------------------------------------------

@pytest.fixture
def db(tmp_path):
    path = tmp_path / "db"
    ingest_documents(SAMPLE_DOCS, path, fake_embed)
    return path


def test_ingest_reports_counts(tmp_path):
    documents, chunks = ingest_documents(SAMPLE_DOCS, tmp_path / "db", fake_embed)
    assert documents == 7
    assert chunks >= 7


def test_ingest_twice_does_not_duplicate(tmp_path):
    path = tmp_path / "db"
    first = ingest_documents(SAMPLE_DOCS, path, fake_embed)
    second = ingest_documents(SAMPLE_DOCS, path, fake_embed)
    assert first == second
    assert len(retrieve("parking", path, fake_embed, top_k=1000)) == first[1]


@pytest.mark.parametrize("question, expected_source", [
    ("How long can a guest park?", "parking_policy.md"),
    ("What is the pet registration fee?", "pet_policy.md"),
    ("Do I need a receipt for an expense?", "expense_reimbursement.md"),
    ("How many members make a quorum?", "meeting_procedures.md"),
    ("How long are financial records kept?", "records_retention.md"),
    ("How much is the clubhouse rental deposit?", "clubhouse_rental.md"),
    ("What is the late fee?", "dues_and_late_fees.md"),
])
def test_retrieval_finds_the_right_document(db, question, expected_source):
    results = retrieve(question, db, fake_embed, top_k=3)
    assert results[0]["source"] == expected_source


def test_results_are_sorted_closest_first(db):
    distances = [r["distance"] for r in retrieve("guest parking", db, fake_embed, top_k=5)]
    assert distances == sorted(distances)


def test_retrieving_before_ingesting_gives_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="ingest"):
        retrieve("anything", tmp_path / "empty_db", fake_embed)


# --- the prompt and the full pipeline -------------------------------------------------

def test_prompt_contains_question_excerpts_and_the_rules():
    chunks = [{"source": "pet_policy.md", "text": "Pets must be leashed.", "distance": 0.1}]
    prompt = build_prompt("Do dogs need leashes?", chunks)
    assert "Do dogs need leashes?" in prompt
    assert "Pets must be leashed." in prompt
    assert "pet_policy.md" in prompt
    assert "ONLY" in prompt
    assert NOT_FOUND in prompt


def test_full_pipeline_returns_answer_and_sources_from_the_database(db):
    seen = []

    def fake_chat(prompt):
        seen.append(prompt)
        return "Up to 48 hours."

    answer, chunks = answer_question("How long can a guest park?", db, fake_embed, fake_chat)

    assert answer == "Up to 48 hours."
    assert chunks[0]["source"] == "parking_policy.md"
    assert "48 hours" in seen[0]        # the retrieved text really was given to the model
