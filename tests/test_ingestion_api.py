from fastapi.testclient import TestClient
from services.ingestion_service.main import app
from pathlib import Path
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from services.ingestion_service.main import app
import services.ingestion_service.main as ingestion_api
import pytest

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


