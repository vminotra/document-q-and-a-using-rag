import pytest
from unittest.mock import patch, MagicMock
from chromadb.errors import NotFoundError
from app.database import chroma_db_ops
from app.database.chroma_db_ops import *
from app.database.document_management import (
    list_indexed_documents,
    get_document_stats,
    delete_document
)
import numpy as np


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


def create_chunks(number_of_chunks):
    all_chunks = [
        {
            "text": f"Test document content for chunk {i}",
            "chunk_id": f"chunk_{i}",
            "page_number": i + 1,
            "strategy": "fixed_token"
        }
        for i in range(number_of_chunks)
    ]

    embeddings_array = np.array([
        [0.1 + i * 0.01, 0.2, 0.3]
        for i in range(number_of_chunks)
    ])

    chunk_metadata = [
        {
            "chunk_id": f"chunk_{i}",
            "page_number": i + 1,
            "strategy": "fixed_token"
        }
        for i in range(number_of_chunks)
    ]

    return all_chunks, embeddings_array, chunk_metadata


def test_insert_chunks(chroma_collection):
    all_chunks, embeddings, metadata = create_chunks(3)

    insert_chunks(
        collection=chroma_collection,
        document_id="test_document",
        document_name="test.pdf",
        all_chunks=all_chunks,
        embeddings_array=embeddings,
        chunk_metadata=metadata
    )

    results = chroma_collection.get(
        where={"document_id": "test_document"},
        include=["documents", "metadatas"]
    )

    assert len(results["ids"]) == 3
    assert set(results["ids"]) == {
        "test_document_chunk_0",
        "test_document_chunk_1",
        "test_document_chunk_2"
    }

    assert all(
        metadata["document_id"] == "test_document"
        for metadata in results["metadatas"]
    )

    assert all(
        metadata["document_name"] == "test.pdf"
        for metadata in results["metadatas"]
    )


def test_insert_chunks_with_mismatched_lengths(chroma_collection):
    all_chunks, embeddings, metadata = create_chunks(3)

    with pytest.raises(
        ValueError,
        match="Chunks, embeddings, and metadata counts must match"
    ):
        insert_chunks(
            collection=chroma_collection,
            document_id="test_document",
            document_name="test.pdf",
            all_chunks=all_chunks,
            embeddings_array=embeddings[:2],
            chunk_metadata=metadata
        )

    assert chroma_collection.count() == 0


def test_insert_chunks_with_empty_input(chroma_collection):
    insert_chunks(
        collection=chroma_collection,
        document_id="test_document",
        document_name="test.pdf",
        all_chunks=[],
        embeddings_array=np.array([]),
        chunk_metadata=[]
    )

    assert chroma_collection.count() == 0


def test_reingest_document_with_fewer_chunks(chroma_collection):
    # First ingestion: five chunks
    all_chunks, embeddings, metadata = create_chunks(5)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    assert chroma_collection.count() == 5

    # Second ingestion: only three chunks
    all_chunks, embeddings, metadata = create_chunks(3)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    results = chroma_collection.get(
        where={"document_id": "test_document"}
    )

    assert len(results["ids"]) == 3

    assert set(results["ids"]) == {
        "test_document_chunk_0",
        "test_document_chunk_1",
        "test_document_chunk_2"
    }


def test_reingest_document_with_more_chunks(chroma_collection):
    # First ingestion: three chunks
    all_chunks, embeddings, metadata = create_chunks(3)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    # Second ingestion: five chunks
    all_chunks, embeddings, metadata = create_chunks(5)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    results = chroma_collection.get(
        where={"document_id": "test_document"}
    )

    assert len(results["ids"]) == 5


def test_reingest_document_with_same_number_of_chunks(chroma_collection):
    all_chunks, embeddings, metadata = create_chunks(3)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    updated_chunks = [
        {
            **chunk,
            "text": f"Updated content for chunk {i}"
        }
        for i, chunk in enumerate(all_chunks)
    ]

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        updated_chunks,
        embeddings,
        metadata
    )

    results = chroma_collection.get(
        where={"document_id": "test_document"},
        include=["documents"]
    )

    assert len(results["ids"]) == 3
    assert set(results["documents"]) == {
        "Updated content for chunk 0",
        "Updated content for chunk 1",
        "Updated content for chunk 2"
    }


def test_existing_chunks_preserved_when_upsert_fails(
    chroma_collection,
    monkeypatch
):
    # First ingestion: five chunks
    all_chunks, embeddings, metadata = create_chunks(5)

    insert_chunks(
        chroma_collection,
        "test_document",
        "test.pdf",
        all_chunks,
        embeddings,
        metadata
    )

    original_results = chroma_collection.get(
        where={"document_id": "test_document"},
        include=["documents"]
    )

    original_ids = set(original_results["ids"])

    # Prepare second ingestion with fewer chunks
    all_chunks, embeddings, metadata = create_chunks(3)

    # Simulate database upsert failure
    monkeypatch.setattr(
        chroma_collection,
        "upsert",
        MagicMock(
            side_effect=RuntimeError("Upsert failed")
        )
    )

    with pytest.raises(RuntimeError, match="Upsert failed"):
        insert_chunks(
            chroma_collection,
            "test_document",
            "test.pdf",
            all_chunks,
            embeddings,
            metadata
        )

    # Verify original chunks remain
    remaining_results = chroma_collection.get(
        where={"document_id": "test_document"},
        include=["documents"]
    )

    assert set(remaining_results["ids"]) == original_ids
    assert len(remaining_results["ids"]) == 5


def test_create_chroma_client_local(monkeypatch):
    monkeypatch.setattr(
        chroma_db_ops,
        "CHROMA_MODE",
        "local"
    )

    with patch(
        "app.database.chroma_db_ops.chromadb.PersistentClient"
    ) as mock_client:

        chroma_db_ops.create_chroma_client()

        mock_client.assert_called_once_with(
            path=chroma_db_ops.CHROMA_PERSIST_DIRECTORY
        )


def test_create_chroma_client_http(monkeypatch):
    monkeypatch.setattr(
        chroma_db_ops,
        "CHROMA_MODE",
        "server"
    )

    with patch(
        "app.database.chroma_db_ops.chromadb.HttpClient"
    ) as mock_client:

        chroma_db_ops.create_chroma_client()

        mock_client.assert_called_once_with(
            host=chroma_db_ops.CHROMA_HOST,
            port=chroma_db_ops.CHROMA_PORT
        )


def test_create_chroma_client_unsupported(monkeypatch):
    monkeypatch.setattr(
        chroma_db_ops,
        "CHROMA_MODE",
        "invalid_mode"
    )

    with pytest.raises(ValueError, match="Unsupported ChromaDB mode: invalid_mode"):
        create_chroma_client()
