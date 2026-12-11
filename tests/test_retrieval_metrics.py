import pytest

from evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
)


@pytest.fixture
def retrieved_chunks():
    pages = [1, 3, 1, 2, 5]

    return [
        {
            "chunk_id": f"chunk_{i}",
            "text": f"Sample chunk {i}",
            "metadata": {"page_number": page},
            "distance": 0.5 + i,
        }
        for i, page in enumerate(pages)
    ]


def test_precision_at_k(retrieved_chunks):
    result = precision_at_k(
        retrieved_chunks,
        relevant_pages=[1, 2],
        k=5,
    )

    assert result == 0.5


def test_recall_at_k(retrieved_chunks):
    result = recall_at_k(
        retrieved_chunks,
        relevant_pages=[1, 2],
        k=5,
    )

    assert result == 1.0


def test_precision_at_k_with_duplicate_pages(retrieved_chunks):
    result = precision_at_k(
        retrieved_chunks,
        relevant_pages=[1],
        k=3,
    )

    # Top 3 chunks represent pages 1 and 3.
    assert result == 0.5


def test_recall_at_k_with_duplicate_pages(retrieved_chunks):
    result = recall_at_k(
        retrieved_chunks,
        relevant_pages=[1, 2],
        k=3,
    )

    # Page 1 is retrieved, but page 2 is not.
    assert result == 0.5


def test_precision_at_k_with_empty_results():
    result = precision_at_k(
        [],
        relevant_pages=[1],
        k=5,
    )

    assert result == 0.0


def test_recall_at_k_with_empty_results():
    result = recall_at_k(
        [],
        relevant_pages=[1, 2],
        k=5,
    )

    assert result == 0.0


def test_precision_at_k_invalid_k(retrieved_chunks):
    with pytest.raises(ValueError):
        precision_at_k(
            retrieved_chunks,
            relevant_pages=[1],
            k=0,
        )


def test_recall_at_k_invalid_k(retrieved_chunks):
    with pytest.raises(ValueError):
        recall_at_k(
            retrieved_chunks,
            relevant_pages=[1],
            k=-1,
        )


def test_precision_at_k_without_relevant_pages(retrieved_chunks):
    with pytest.raises(ValueError):
        precision_at_k(
            retrieved_chunks,
            relevant_pages=[],
            k=5,
        )
