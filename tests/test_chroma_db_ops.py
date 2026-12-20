import pytest
import chromadb
from unittest.mock import patch
from app.database.chroma_db_ops import reset_collection, get_or_create_collection, get_collection, delete_collection
from app.database.document_management import (
    list_indexed_documents,
    get_document_stats,
    delete_document
)


@pytest.fixture
def test_data_set():

    return {
            "ids": [
                "nokia_5g_chunk_0",
                "nokia_5g_chunk_1",
                "nokia_5g_chunk_2",
                "nokia_4g_chunk_0"
            ],
            "documents": [
                "5G network architecture",
                "Network function registration",
                "5G service-based architecture",
                "4G network architecture"
            ],
            "embeddings": [
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
                [0.5, 0.6, 0.7]
            ],
            "metadatas": [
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
                    "document_id": "nokia_5g",
                    "document_name": "5G_Core.pdf",
                    "page_number": 2,
                    "strategy": "sentence"
                },
                {
                    "document_id": "nokia_4g",
                    "document_name": "4G_Core.pdf",
                    "page_number": 1,
                    "strategy": "fixed_token"
                }
            ]
    }


@pytest.fixture
def populated_collection(chroma_collection, test_data_set):

    chroma_collection.upsert(**test_data_set)

    return chroma_collection


def test_list_indexed_documents(populated_collection):

    documents = list_indexed_documents(populated_collection)

    assert len(documents) == 2

    document_ids = {
        doc["document_id"] for doc in documents
    }

    assert document_ids == {"nokia_5g", "nokia_4g"}


def test_get_document_stats(populated_collection):

    stats = get_document_stats(
        populated_collection,
        "nokia_5g"
    )

    assert stats["document_id"] == "nokia_5g"
    assert stats["document_name"] == "5G_Core.pdf"
    assert stats["chunk_count"] == 3
    assert stats["indexed_page_count"] == 2
    assert stats["page_numbers"] == [1, 2]

    assert set(stats["chunking_strategies"]) == {
        "fixed_token",
        "sentence"
    }


def test_get_stats_for_nonexistent_document(
    populated_collection
):

    stats = get_document_stats(
        populated_collection,
        "unknown_document"
    )

    assert stats is None


def test_delete_document(populated_collection):

    result = delete_document(
        populated_collection,
        "nokia_5g"
    )

    assert result["deleted"] is True
    assert result["deleted_chunks"] == 3

    # Confirm that Nokia 5G chunks are gone
    remaining = populated_collection.get(
        where={"document_id": "nokia_5g"}
    )

    assert len(remaining["ids"]) == 0

    # Confirm that Nokia 4G chunks remain
    other_document = populated_collection.get(
        where={"document_id": "nokia_4g"}
    )

    assert len(other_document["ids"]) == 1


def test_delete_nonexistent_document(populated_collection):

    result = delete_document(
        populated_collection,
        "unknown_document"
    )

    assert result["deleted"] is False
    assert result["deleted_chunks"] == 0


def test_reset_collection(test_data_set):

    collection = get_or_create_collection(collection_name="test-collection-1", metadata_dict=None)
    collection.upsert(**test_data_set)
    results = collection.count()
    assert results == 4

    collection = reset_collection(collection_name="test-collection-1", metadata_dict={"type": "pdf"})
    results = collection.count()
    assert results == 0
    assert collection.metadata == {"type": "pdf"}


def test_reset_nonexistent_collection():

    delete_collection(collection_name="test-collection-for-nonexistent-reset")
    with pytest.raises(chromadb.errors.NotFoundError):
        get_collection(collection_name="test-collection-for-nonexistent-reset")

    collection = reset_collection(collection_name="test-collection-for-nonexistent-reset")
    results = collection.count()
    assert results == 0
    delete_collection(collection_name="test-collection-for-nonexistent-reset")


def test_reset_collection_propagates_unexpected_error():
    with patch(
            "app.database.chroma_db_ops.client.delete_collection",
            side_effect=RuntimeError("Unexpected database error")
    ):
        with pytest.raises(RuntimeError, match="Unexpected database error"):
            reset_collection(
                collection_name="test-collection-error"
            )


def test_reset_collection_with_empty_metadata():

    collection = reset_collection(
        collection_name="test-empty-metadata",
        metadata_dict={}
    )

    assert collection.metadata is None

    delete_collection("test-empty-metadata")


def test_reset_collection_with_none_metadata():

    collection = reset_collection(
        collection_name="test-none-metadata",
        metadata_dict=None
    )

    assert collection.metadata is None

    delete_collection("test-none-metadata")
