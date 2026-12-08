import numpy as np
import pytest

from app.retrieval.retriever import retrieve_relevant_chunks


@pytest.fixture
def populated_collection(chroma_collection):

    chroma_collection.upsert(
        ids=[
            "nokia_5g_chunk_0",
            "nokia_5g_chunk_1",
            "nokia_4g_chunk_0",
            "nokia_cloud_chunk_0",
            "nokia_5g_chunk_2"
        ],
        documents=[
            "5G network function registration",
            "5G service-based architecture",
            "4G network architecture",
            "Cloud native deployment architecture",
            "5G network function discovery"
        ],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.8, 0.2, 0.0]
        ],
        metadatas=[
            {
                "document_id": "nokia_5g",
                "document_name": "5G_Core.pdf",
                "page_number": 1,
                "strategy": "fixed_token"
            },
            {
                "document_id": "nokia_5g",
                "document_name": "5G_Core.pdf",
                "page_number": 2,
                "strategy": "fixed_token"
            },
            {
                "document_id": "nokia_4g",
                "document_name": "4G_Core.pdf",
                "page_number": 3,
                "strategy": "sentence"
            },
            {
                "document_id": "nokia_cloud",
                "document_name": "Cloud_Architecture.pdf",
                "page_number": 4,
                "strategy": "fixed_token"
            },
            {
                "document_id": "nokia_5g",
                "document_name": "5G_Core.pdf",
                "page_number": 5,
                "strategy": "sentence"
            }
        ]
    )

    return chroma_collection


@pytest.fixture
def mock_query_embedding(monkeypatch):

    def fake_generate_query_embedding(query):
        return np.array([1.0, 0.0, 0.0])

    # Patch the function where it is imported and used
    monkeypatch.setattr(
        "app.retrieval.retriever.generate_query_embedding",
        fake_generate_query_embedding
    )


def test_basic_retrieval(
    populated_collection,
    mock_query_embedding
):

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="How does 5G registration work?",
        top_k=3
    )

    assert len(results) == 3

    # The closest vectors should belong to the 5G document
    assert results[0]["metadata"]["document_id"] == "nokia_5g"


def test_top_k_limit(
    populated_collection,
    mock_query_embedding
):

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="Explain network architecture",
        top_k=2
    )

    assert len(results) == 2


def test_single_document_filter(
    populated_collection,
    mock_query_embedding
):

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="Explain 5G architecture",
        top_k=5,
        document_id_list=["nokia_5g"]
    )

    assert len(results) == 3

    assert all(
        result["metadata"]["document_id"] == "nokia_5g"
        for result in results
    )


def test_multiple_document_filter(
    populated_collection,
    mock_query_embedding
):

    selected_documents = ["nokia_5g", "nokia_4g"]

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="Explain network architecture",
        top_k=5,
        document_id_list=selected_documents
    )

    returned_document_ids = {
        result["metadata"]["document_id"]
        for result in results
    }

    assert returned_document_ids == set(selected_documents)

    assert all(
        result["metadata"]["document_id"] in selected_documents
        for result in results
    )


def test_metadata_preservation(
    populated_collection,
    mock_query_embedding
):

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="Explain 5G registration",
        top_k=1
    )

    result = results[0]

    assert result["chunk_id"] == "nokia_5g_chunk_0"
    assert result["metadata"]["document_id"] == "nokia_5g"
    assert result["metadata"]["document_name"] == "5G_Core.pdf"
    assert result["metadata"]["page_number"] == 1
    assert result["metadata"]["strategy"] == "fixed_token"
    assert isinstance(result["distance"], float)


def test_no_matching_documents(
    populated_collection,
    mock_query_embedding
):

    results = retrieve_relevant_chunks(
        collection=populated_collection,
        query="Explain network architecture",
        top_k=5,
        document_id_list=["unknown_document"]
    )

    assert results == []


def test_empty_query(populated_collection):

    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            collection=populated_collection,
            query="   "
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(populated_collection, top_k):

    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            collection=populated_collection,
            query="Explain network architecture",
            top_k=top_k
        )
