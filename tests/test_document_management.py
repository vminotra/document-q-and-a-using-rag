
from unittest.mock import MagicMock

import pytest

from app.database.document_management import (
    list_indexed_documents,
    get_document_stats,
    delete_document
)


# -----------------------------
# list_indexed_documents tests
# -----------------------------

def test_list_indexed_documents_returns_documents():
    collection = MagicMock()
    collection.get.return_value = {
        "metadatas": [
            {
                "document_id": "doc1",
                "document_name": "research.pdf"
            },
            {
                "document_id": "doc1",
                "document_name": "research.pdf"
            },
            {
                "document_id": "doc2",
                "document_name": "physics.pdf"
            }
        ]
    }

    result = list_indexed_documents(collection)

    assert len(result) == 2
    assert result[0] == {
        "document_id": "doc1",
        "document_name": "research.pdf",
        "chunk_count": 2
    }
    assert result[1] == {
        "document_id": "doc2",
        "document_name": "physics.pdf",
        "chunk_count": 1
    }

    collection.get.assert_called_once_with(include=["metadatas"])


def test_list_indexed_documents_skips_missing_document_ids():
    collection = MagicMock()
    collection.get.return_value = {
        "metadatas": [
            {"document_id": "doc1", "document_name": "research.pdf"},
            {"document_name": "unknown.pdf"},
            None
        ]
    }

    result = list_indexed_documents(collection)

    assert result == [
        {
            "document_id": "doc1",
            "document_name": "research.pdf",
            "chunk_count": 1
        }
    ]


def test_list_indexed_documents_returns_empty_list():
    collection = MagicMock()
    collection.get.return_value = {"metadatas": []}

    result = list_indexed_documents(collection)

    assert result == []


# -----------------------------
# get_document_stats tests
# -----------------------------

def test_get_document_stats_returns_document_statistics():
    collection = MagicMock()
    collection.get.return_value = {
        "metadatas": [
            {
                "document_id": "doc1",
                "document_name": "research.pdf",
                "page_number": 1,
                "strategy": "fixed_token"
            },
            {
                "document_id": "doc1",
                "document_name": "research.pdf",
                "page_number": 1,
                "strategy": "fixed_token"
            },
            {
                "document_id": "doc1",
                "document_name": "research.pdf",
                "page_number": 2,
                "strategy": "sentence"
            }
        ]
    }

    result = get_document_stats(collection, "doc1")

    assert result == {
        "document_id": "doc1",
        "document_name": "research.pdf",
        "chunk_count": 3,
        "indexed_page_count": 2,
        "page_numbers": [1, 2],
        "chunking_strategies": ["fixed_token", "sentence"]
    }

    collection.get.assert_called_once_with(
        where={"document_id": "doc1"},
        include=["metadatas"]
    )


def test_get_document_stats_returns_none_when_document_not_found():
    collection = MagicMock()
    collection.get.return_value = {"metadatas": []}

    result = get_document_stats(collection, "unknown")

    assert result is None


@pytest.mark.parametrize("document_id", ["", " ", None])
def test_get_document_stats_rejects_empty_document_id(document_id):
    collection = MagicMock()

    with pytest.raises(ValueError, match="document_id cannot be empty"):
        get_document_stats(collection, document_id)

    collection.get.assert_not_called()


def test_get_document_stats_handles_missing_page_and_strategy_metadata():
    collection = MagicMock()
    collection.get.return_value = {
        "metadatas": [
            {
                "document_id": "doc1",
                "document_name": "research.pdf",
                "page_number": 1,
                "strategy": "fixed_token"
            },
            {
                "document_id": "doc1",
                "document_name": "research.pdf",
                "page_number": None,
                "strategy": None
            }
        ]
    }

    result = get_document_stats(collection, "doc1")

    assert result["chunk_count"] == 2
    assert result["indexed_page_count"] == 1
    assert result["page_numbers"] == [1]
    assert result["chunking_strategies"] == ["fixed_token"]


# -----------------------------
# delete_document tests
# -----------------------------

def test_delete_document_successfully_deletes_document():
    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["doc1_chunk_0", "doc1_chunk_1"],
        "metadatas": [{}, {}]
    }

    result = delete_document(collection, "doc1")

    assert result == {
        "document_id": "doc1",
        "deleted": True,
        "deleted_chunks": 2,
        "message": "Document deleted successfully"
    }

    collection.get.assert_called_once_with(
        where={"document_id": "doc1"},
        include=["metadatas"]
    )
    collection.delete.assert_called_once_with(
        where={"document_id": "doc1"}
    )


def test_delete_document_returns_not_found_when_document_does_not_exist():
    collection = MagicMock()
    collection.get.return_value = {
        "ids": [],
        "metadatas": []
    }

    result = delete_document(collection, "unknown")

    assert result == {
        "document_id": "unknown",
        "deleted": False,
        "deleted_chunks": 0,
        "message": "Document not found"
    }

    collection.delete.assert_not_called()


@pytest.mark.parametrize("document_id", ["", " ", None])
def test_delete_document_rejects_empty_document_id(document_id):
    collection = MagicMock()

    with pytest.raises(ValueError, match="document_id cannot be empty"):
        delete_document(collection, document_id)

    collection.get.assert_not_called()
    collection.delete.assert_not_called()
