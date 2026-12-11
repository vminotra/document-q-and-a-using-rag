
import pytest

from app.retrieval.relevance_filter import (
    filter_relevant_chunks
)


@pytest.fixture
def retrieved_chunks():
    return [
        {"chunk_id": "chunk_1", "distance": 0.9444},
        {"chunk_id": "chunk_2", "distance": 1.3908},
        {"chunk_id": "chunk_3", "distance": 1.5688},
        {"chunk_id": "chunk_4", "distance": 1.7463},
        {"chunk_id": "chunk_5", "distance": 1.8114}
    ]


def test_filter_relevant_chunks(retrieved_chunks):

    result = filter_relevant_chunks(
        retrieved_chunks,
        distance_threshold=1.65
    )

    assert len(result) == 3

    assert [chunk["chunk_id"] for chunk in result] == [
        "chunk_1",
        "chunk_2",
        "chunk_3"
    ]


def test_filter_relevant_chunks_empty_results():

    result = filter_relevant_chunks(
        [],
        distance_threshold=1.65
    )

    assert result == []


def test_filter_relevant_chunks_no_matches(retrieved_chunks):

    result = filter_relevant_chunks(
        retrieved_chunks,
        distance_threshold=0.5
    )

    assert result == []


def test_filter_relevant_chunks_includes_boundary():

    chunks = [
        {"chunk_id": "chunk_1", "distance": 1.65}
    ]

    result = filter_relevant_chunks(
        chunks,
        distance_threshold=1.65
    )

    assert len(result) == 1


def test_filter_relevant_chunks_invalid_threshold(retrieved_chunks):

    with pytest.raises(ValueError):
        filter_relevant_chunks(
            retrieved_chunks,
            distance_threshold=-1
        )
