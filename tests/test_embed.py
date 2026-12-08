from types import SimpleNamespace

import numpy as np
import pytest

from app.ingestion import embed


class MockCohereClient:

    def __init__(self):
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)

        texts = kwargs["texts"]

        # Return a deterministic 3-dimensional vector per text
        vectors = [
            [0.1, 0.2, 0.3]
            for _ in texts
        ]

        return SimpleNamespace(
            embeddings=SimpleNamespace(
                float_=vectors
            )
        )


@pytest.fixture
def mock_cohere(monkeypatch):

    mock_client = MockCohereClient()

    # Assumes embed.py exposes a module-level client named 'co',
    # as in your original Phase 1 implementation.
    monkeypatch.setattr(embed, "co", mock_client)

    return mock_client


def test_generate_chunk_embeddings(mock_cohere):

    chunks = [
        "First technical document chunk",
        "Second technical document chunk",
        "Third technical document chunk"
    ]

    embeddings = embed.generate_chunk_embeddings(
        all_chunks=chunks,
        batch_size=2,
        wait_time=0
    )

    # One embedding should be generated per chunk
    assert embeddings.shape == (3, 3)

    # Verify batching: 2 chunks + 1 chunk
    assert len(mock_cohere.calls) == 2
    assert len(mock_cohere.calls[0]["texts"]) == 2
    assert len(mock_cohere.calls[1]["texts"]) == 1

    # Verify Cohere embedding parameters
    for call in mock_cohere.calls:
        assert call["model"] == "embed-v4.0"
        assert call["input_type"] == "search_document"
        assert call["embedding_types"] == ["float"]


def test_generate_query_embedding(mock_cohere):

    query = "How does network function registration work?"

    embedding = embed.generate_query_embedding(query)

    assert len(embedding) == 3

    assert len(mock_cohere.calls) == 1

    call = mock_cohere.calls[0]

    assert call["texts"] == [query]
    assert call["model"] == "embed-v4.0"
    assert call["input_type"] == "search_query"
    assert call["embedding_types"] == ["float"]


def test_generate_chunk_embeddings_empty_input(mock_cohere):

    embeddings = embed.generate_chunk_embeddings(
        all_chunks=[],
        batch_size=2,
        wait_time=0
    )

    assert len(embeddings) == 0
    assert len(mock_cohere.calls) == 0


def test_document_and_query_embedding_dimensions(
    mock_cohere
):

    chunks = [
        "5G core network architecture",
        "Network function registration"
    ]

    document_embeddings = embed.generate_chunk_embeddings(
        all_chunks=chunks,
        batch_size=2,
        wait_time=0
    )

    query_embedding = embed.generate_query_embedding(
        "Explain 5G core network architecture"
    )

    assert document_embeddings.shape[1] == len(query_embedding)
