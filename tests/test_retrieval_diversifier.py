
import pytest

from app.retrieval.retrieval_diversifier import (
    diversify_retrieved_chunks
)


def create_dataset():
    return [
        {
            "id": "Q001",
            "question": "How is scientific research shared?",
            "document_id": "test_doc_0",
            "answerable": True,
            "relevant_pages": [1, 2],
            "expected_answer": "Through research papers.",
            "expected_facts": ["Research papers"]
        },
        {
            "id": "Q002",
            "question": "What is the capital of Canada?",
            "document_id": "test_doc_0",
            "answerable": False,
            "relevant_pages": [],
            "expected_answer": None,
            "expected_facts": []
        }
    ]


def create_chunks(count):
    return [
        {
            "chunk_id": f"chunk_{i}",
            "text": f"Chunk content {i}",
            "metadata": {
                "page_number": i + 1
            },
            "distance": 1.0 + i
        }
        for i in range(count)
    ]


def create_chunk(chunk_id, page_number):
    return {
        "chunk_id": chunk_id,
        "text": f"Content from page {page_number}",
        "metadata": {
            "page_number": page_number
        },
        "distance": 1.0
    }


def test_diversify_retrieved_chunks_removes_duplicate_pages():
    retrieved_chunks = [
        create_chunk("chunk_1", 2),
        create_chunk("chunk_2", 1),
        create_chunk("chunk_3", 2),
        create_chunk("chunk_4", 2),
        create_chunk("chunk_5", 4),
        create_chunk("chunk_6", 3)
    ]

    result = diversify_retrieved_chunks(retrieved_chunks, top_k=5)

    assert [chunk["metadata"]["page_number"] for chunk in result] == [
        2, 1, 4, 3
    ]


def test_diversify_retrieved_chunks_respects_top_k():
    retrieved_chunks = [
        create_chunk("chunk_1", 1),
        create_chunk("chunk_2", 2),
        create_chunk("chunk_3", 3),
        create_chunk("chunk_4", 4)
    ]

    result = diversify_retrieved_chunks(retrieved_chunks, top_k=2)

    assert len(result) == 2


def test_diversify_retrieved_chunks_preserves_original_order():
    retrieved_chunks = [
        create_chunk("chunk_1", 3),
        create_chunk("chunk_2", 1),
        create_chunk("chunk_3", 2)
    ]

    result = diversify_retrieved_chunks(retrieved_chunks, top_k=3)

    assert [chunk["chunk_id"] for chunk in result] == [
        "chunk_1", "chunk_2", "chunk_3"
    ]


def test_diversify_retrieved_chunks_returns_empty_list():
    result = diversify_retrieved_chunks([], top_k=5)

    assert result == []


def test_diversify_retrieved_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        diversify_retrieved_chunks([], top_k=0)

