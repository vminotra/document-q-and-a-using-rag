from fastapi.testclient import TestClient
from services.ingestion_service.main import app
from pathlib import Path
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from services.ingestion_service.main import app
import services.ingestion_service.main as ingestion_api
import pytest
from unittest.mock import MagicMock
from chromadb.errors import NotFoundError

client = TestClient(app)


def test_health_check_returns_200():
    response = client.get("/health")

    assert response.status_code == 200


def test_health_check_returns_healthy_status():
    response = client.get("/health")

    assert response.json() == {"status": "healthy"}


def test_ingest_pdf_success(monkeypatch):

    mock_collection = MagicMock()

    mock_get_collection = MagicMock(return_value=mock_collection)

    expected_result = {
        "document_id": "doc_001",
        "document_name": "sample.pdf",
        "page_count": 2,
        "chunk_count": 5
    }

    mock_ingest = MagicMock(return_value=expected_result)

    monkeypatch.setattr(
        ingestion_api,
        "get_or_create_collection",
        mock_get_collection
    )

    monkeypatch.setattr(
        ingestion_api,
        "ingest_document",
        mock_ingest
    )

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("sample.pdf", b"%PDF-test-content", "application/pdf")
        },
        data={
            "document_id": "doc_001",
            "collection_name": "research",
            "strategy": "fixed_token",
            "chunk_size": 256,
            "overlap": 50,
            "target_words": 200,
            "min_words": 50
        }
    )

    assert response.status_code == 200
    assert response.json() == expected_result

    mock_get_collection.assert_called_once_with(
        "research",
        metadata_dict=None
    )

    mock_ingest.assert_called_once()

    call_args = mock_ingest.call_args.kwargs

    assert call_args["document_id"] == "doc_001"
    assert call_args["collection"] == mock_collection
    assert call_args["strategy"] == "fixed_token"
    assert call_args["chunk_size"] == 256
    assert call_args["overlap"] == 50
    assert call_args["target_words"] == 200
    assert call_args["min_words"] == 50

    # Verify the temporary PDF was removed.
    assert not Path(call_args["pdf_path"]).exists()


def test_ingest_pdf_rejects_invalid_file_extension(monkeypatch):

    mock_ingest = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "ingest_document",
        mock_ingest
    )

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("sample.txt", b"Some text", "text/plain")
        },
        data={
            "document_id": "doc_001",
            "collection_name": "research"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are supported."

    mock_ingest.assert_not_called()


def test_ingest_pdf_rejects_empty_file(monkeypatch):

    mock_ingest = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "ingest_document",
        mock_ingest
    )

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("empty.pdf", b"", "application/pdf")
        },
        data={
            "document_id": "doc_001",
            "collection_name": "research"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded PDF is empty."

    mock_ingest.assert_not_called()


@pytest.mark.parametrize(
    "data",
    [
        {
            "document_id": "doc_001",
            "collection_name": "research",
            "strategy": "invalid_strategy"
        },
        {
            "document_id": "doc_001",
            "collection_name": "research",
            "chunk_size": 100,
            "overlap": 100
        },
        {
            "document_id": "doc_001",
            "collection_name": "research",
            "target_words": 100,
            "min_words": 200
        },
        {
            "document_id": " ",
            "collection_name": "research"
        }
    ]
)
def test_ingest_pdf_rejects_invalid_request_parameters(data):

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("sample.pdf", b"%PDF-test-content", "application/pdf")
        },
        data=data
    )

    assert response.status_code == 422


def test_ingest_pdf_handles_value_error(monkeypatch):

    monkeypatch.setattr(
        ingestion_api,
        "get_or_create_collection",
        MagicMock(return_value=MagicMock())
    )

    monkeypatch.setattr(
        ingestion_api,
        "ingest_document",
        MagicMock(side_effect=ValueError("No text chunks were extracted"))
    )

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("sample.pdf", b"%PDF-test-content", "application/pdf")
        },
        data={
            "document_id": "doc_001",
            "collection_name": "research"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "No text chunks were extracted"
    
    
def test_ingest_pdf_handles_unexpected_exception(monkeypatch):

    monkeypatch.setattr(
        ingestion_api,
        "get_or_create_collection",
        MagicMock(side_effect=RuntimeError("Database unavailable"))
    )

    response = client.post(
        "/documents/ingest",
        files={
            "file": ("sample.pdf", b"%PDF-test-content", "application/pdf")
        },
        data={
            "document_id": "doc_001",
            "collection_name": "research"
        }
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "An internal error occurred while processing the PDF."
    )


# -----------------------------
# GET /documents tests
# -----------------------------

def test_get_documents_returns_indexed_documents(monkeypatch):
    mock_collection = MagicMock()

    expected_documents = [
        {
            "document_id": "doc1",
            "document_name": "research.pdf",
            "chunk_count": 12
        },
        {
            "document_id": "doc2",
            "document_name": "physics.pdf",
            "chunk_count": 8
        }
    ]

    mock_get_collection = MagicMock(return_value=mock_collection)
    mock_list_documents = MagicMock(return_value=expected_documents)

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "list_indexed_documents",
        mock_list_documents
    )

    response = client.get(
        "/documents",
        params={"collection_name": "research"}
    )

    assert response.status_code == 200
    assert response.json() == expected_documents

    mock_get_collection.assert_called_once_with("research")
    mock_list_documents.assert_called_once_with(mock_collection)


def test_get_documents_returns_empty_list(monkeypatch):
    mock_collection = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(return_value=mock_collection)
    )
    monkeypatch.setattr(
        ingestion_api,
        "list_indexed_documents",
        MagicMock(return_value=[])
    )

    response = client.get(
        "/documents",
        params={"collection_name": "research"}
    )

    assert response.status_code == 200
    assert response.json() == []


def test_get_documents_returns_404_when_collection_not_found(monkeypatch):
    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(side_effect=NotFoundError("Collection not found"))
    )

    response = client.get(
        "/documents",
        params={"collection_name": "unknown"}
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Collection not found."
    }


def test_get_documents_returns_500_on_unexpected_error(monkeypatch):
    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(side_effect=RuntimeError("Database unavailable"))
    )

    response = client.get(
        "/documents",
        params={"collection_name": "research"}
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "An internal error occurred while retrieving documents."
    }

# --------------------------------
# GET /documents/{document_id} tests
# --------------------------------


def test_get_document_details_returns_statistics(monkeypatch):
    mock_collection = MagicMock()

    expected_stats = {
        "document_id": "doc1",
        "document_name": "research.pdf",
        "chunk_count": 12,
        "indexed_page_count": 7,
        "page_numbers": [1, 2, 3, 4, 5, 6, 7],
        "chunking_strategies": ["fixed_token"]
    }

    mock_get_collection = MagicMock(return_value=mock_collection)
    mock_get_stats = MagicMock(return_value=expected_stats)

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "get_document_stats",
        mock_get_stats
    )

    response = client.get(
        "/documents/doc1",
        params={"collection_name": "research"}
    )

    assert response.status_code == 200
    assert response.json() == expected_stats

    mock_get_collection.assert_called_once_with("research")
    mock_get_stats.assert_called_once_with(mock_collection, "doc1")


def test_get_document_details_returns_404_when_document_not_found(monkeypatch):
    mock_collection = MagicMock()
    mock_get_collection = MagicMock(return_value=mock_collection)
    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "get_document_stats",
        MagicMock(return_value=None)
    )

    response = client.get(
        "/documents/unknown",
        params={"collection_name": "research"}
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Document not found."
    }


def test_get_document_details_returns_404_when_collection_not_found(monkeypatch):
    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(side_effect=NotFoundError("Collection not found"))
    )

    response = client.get(
        "/documents/doc1",
        params={"collection_name": "unknown"}
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Collection not found."
    }


def test_get_document_details_returns_400_for_invalid_document_id(monkeypatch):
    mock_collection = MagicMock()
    mock_get_collection = MagicMock(return_value=mock_collection)

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "get_document_stats",
        MagicMock(side_effect=ValueError("document_id cannot be empty"))
    )

    response = client.get(
        "/documents/%20",
        params={"collection_name": "research"}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "document_id cannot be empty"
    }


def test_get_document_details_returns_500_on_unexpected_error(monkeypatch):
    mock_collection = MagicMock()
    mock_get_collection = MagicMock(return_value=mock_collection)

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "get_document_stats",
        MagicMock(side_effect=RuntimeError("Database unavailable"))
    )

    response = client.get(
        "/documents/doc1",
        params={"collection_name": "research"}
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": (
            "An internal error occurred while retrieving document statistics."
        )
    }

# --------------------------------
# DELETE /documents/{document_id} tests
# --------------------------------


def test_remove_document_successfully_deletes_document(monkeypatch):
    mock_collection = MagicMock()

    expected_result = {
        "document_id": "doc1",
        "deleted": True,
        "deleted_chunks": 12,
        "message": "Document deleted successfully"
    }

    mock_get_collection = MagicMock(return_value=mock_collection)
    mock_delete_document = MagicMock(return_value=expected_result)

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        mock_get_collection
    )
    monkeypatch.setattr(
        ingestion_api,
        "delete_document",
        mock_delete_document
    )

    response = client.delete(
        "/documents/doc1",
        params={"collection_name": "research"}
    )

    assert response.status_code == 200
    assert response.json() == expected_result

    mock_get_collection.assert_called_once_with("research")
    mock_delete_document.assert_called_once_with(
        mock_collection,
        "doc1"
    )


def test_remove_document_returns_404_when_document_not_found(monkeypatch):
    mock_collection = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(return_value=mock_collection)
    )
    monkeypatch.setattr(
        ingestion_api,
        "delete_document",
        MagicMock(return_value={
            "document_id": "unknown",
            "deleted": False,
            "deleted_chunks": 0,
            "message": "Document not found"
        })
    )

    response = client.delete(
        "/documents/unknown",
        params={"collection_name": "research"}
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Document not found."
    }


def test_remove_document_returns_404_when_collection_not_found(monkeypatch):
    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(side_effect=NotFoundError("Collection not found"))
    )

    response = client.delete(
        "/documents/doc1",
        params={"collection_name": "unknown"}
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Collection not found."
    }


def test_remove_document_returns_400_for_invalid_document_id(monkeypatch):
    mock_collection = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(return_value=mock_collection)
    )
    monkeypatch.setattr(
        ingestion_api,
        "delete_document",
        MagicMock(side_effect=ValueError("document_id cannot be empty"))
    )

    response = client.delete(
        "/documents/%20",
        params={"collection_name": "research"}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "document_id cannot be empty"
    }


def test_remove_document_returns_500_on_unexpected_error(monkeypatch):
    mock_collection = MagicMock()

    monkeypatch.setattr(
        ingestion_api,
        "get_collection",
        MagicMock(return_value=mock_collection)
    )
    monkeypatch.setattr(
        ingestion_api,
        "delete_document",
        MagicMock(side_effect=RuntimeError("Database unavailable"))
    )

    response = client.delete(
        "/documents/doc1",
        params={"collection_name": "research"}
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": (
            "An internal error occurred while deleting the document."
        )
    }
