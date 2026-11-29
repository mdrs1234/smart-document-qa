import pytest

from retrieval import (
    build_index,
    chunk_documents,
    chunk_text,
    create_embeddings,
    in_reading_order,
    retrieve_chunks,
    select_within_budget,
)


RECORDS = [
    {"text": "word " * 500, "source": "a.pdf", "page": 3},
    {"text": "short note about cats and dogs", "source": "b.png", "page": None},
]


def test_metadata_kept():
    chunks = chunk_documents(RECORDS)

    a = [chunk for chunk in chunks if chunk["source"] == "a.pdf"]
    b = [chunk for chunk in chunks if chunk["source"] == "b.png"]

    assert len(a) > 1
    assert all(chunk["page"] == 3 for chunk in a)
    assert len(b) == 1
    assert b[0]["page"] is None
    assert all("chunk_index" in chunk for chunk in chunks)


def test_chunk_size_limit():
    chunks = chunk_documents(RECORDS)

    assert all(len(chunk["text"]) <= 800 for chunk in chunks)


def test_no_mid_word_start():
    text = " ".join(f"token{i}" for i in range(300))
    chunks = chunk_text(text)

    assert len(chunks) > 1
    assert all(chunk.startswith("token") for chunk in chunks)


def test_chunk_text_empty_input():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=0)

    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=100)


def test_create_embeddings_shape_and_type():
    embeddings = create_embeddings([
        "The company's annual revenue was 500 crore.",
        "The capital of France is Paris.",
    ])

    assert embeddings.shape == (2, 384)
    assert str(embeddings.dtype) == "float32"


def test_build_index_and_retrieve_relevant_chunk():
    chunks = [
        {
            "text": "The company's annual revenue was 500 crore.",
            "source": "annual_report.pdf",
            "page": 12,
            "chunk_index": 0,
        },
        {
            "text": "The capital of France is Paris.",
            "source": "geography.pdf",
            "page": 2,
            "chunk_index": 0,
        },
        {
            "text": "Revenue increased compared with the previous year.",
            "source": "annual_report.pdf",
            "page": 13,
            "chunk_index": 1,
        },
    ]

    index = build_index(chunks)

    results = retrieve_chunks(
        "What was the company's annual revenue?",
        index,
        chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["source"] == "annual_report.pdf"
    assert results[0]["page"] == 12
    assert isinstance(results[0]["score"], float)


def test_retrieve_rejects_empty_question():
    chunks = [
        {
            "text": "A small test passage.",
            "source": "test.pdf",
            "page": 1,
        }
    ]

    index = build_index(chunks)

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retrieve_chunks("", index, chunks)


def test_retrieve_rejects_mismatched_index_and_chunks():
    chunks = [
        {
            "text": "A small test passage.",
            "source": "test.pdf",
            "page": 1,
        }
    ]

    index = build_index(chunks)

    with pytest.raises(ValueError, match="Index and chunks do not match"):
        retrieve_chunks("What is this about?", index, [])
        
def test_all_caps_text_not_lost():
    chunks = chunk_text("ACME CORPORATION\nINVOICE NUMBER\nTOTAL AMOUNT DUE")
    assert chunks and "TOTAL AMOUNT DUE" in chunks[0]


def test_short_lines_are_not_dropped():
    text = "John Smith\nNew Delhi India\n12 Main Street\nData Analyst"
    joined = " ".join(chunk_text(text))
    assert all(word in joined for word in text.split())


def test_no_words_dropped():
    words = [f"w{i}" for i in range(1000)]
    joined = " ".join(chunk_text(" ".join(words)))
    assert set(words) <= set(joined.split())


def test_unbroken_text_respects_size():
    chunks = chunk_text("x" * 2000)
    assert all(len(c) <= 800 for c in chunks)
    assert sum(len(c) for c in chunks) >= 2000


def test_sentences_with_overlap_respect_size():
    sentences = [("alpha " * 24 + "end.").capitalize(), ("beta " * 140 + "end.").capitalize()]
    chunks = chunk_text(" ".join(sentences * 6))
    assert all(len(c) <= 800 for c in chunks)        
    
def test_select_within_budget_keeps_rank_order_and_stops():
    results = [{"text": "a" * 100}, {"text": "b" * 100}, {"text": "c" * 100}]
    picked = select_within_budget(results, 250)
    assert [r["text"][0] for r in picked] == ["a", "b"]


def test_select_within_budget_always_returns_the_best_result():
    assert len(select_within_budget([{"text": "x" * 500}, {"text": "y" * 500}], 100)) == 1
    assert select_within_budget([], 100) == []    
    
def test_select_within_budget_rejects_a_non_positive_budget():
    with pytest.raises(ValueError):
        select_within_budget([{"text": "a"}], 0)   
        
def test_in_reading_order_sorts_by_source_page_and_chunk():
    chunks = [
        {"source": "a.pdf", "page": 2, "chunk_index": 0},
        {"source": "a.pdf", "page": 1, "chunk_index": 1},
        {"source": "a.pdf", "page": 1, "chunk_index": 0},
    ]
    assert [(c["page"], c["chunk_index"]) for c in in_reading_order(chunks)] == [(1, 0), (1, 1), (2, 0)]         