import chromadb
import fitz
import numpy as np
import pytest

from app.ingestion import ingestion_service
from app.retrieval import retriever
from unittest.mock import MagicMock
from app.database.chroma_db_ops import insert_chunks


@pytest.fixture
def test_collection():
    """Create an isolated in-memory ChromaDB collection."""
    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="test_ingestion_collection"
    )

    yield collection

    client.delete_collection(
        name="test_ingestion_collection"
    )


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary PDF containing test technical content."""
    pdf_path = tmp_path / "sample_5g_document.pdf"

    doc = fitz.open()
    page = doc.new_page()

    page.insert_text(
        (72, 72),
        "5G Core Network Architecture. "
        "The 5G core network manages registration, "
        "authentication, and session management."
    )

    doc.save(pdf_path)
    doc.close()

    return str(pdf_path)


def test_ingest_and_retrieve_document(
    sample_pdf,
    test_collection,
    monkeypatch
):
    document_id = "test_5g_document"

    # Mock document embedding generation.
    # Each generated chunk receives the same deterministic vector.
    def mock_generate_chunk_embeddings(texts, *args, **kwargs):
        return np.tile(
            np.array([1.0, 0.0, 0.0]),
            (len(texts), 1)
        )

    monkeypatch.setattr(
        ingestion_service,
        "generate_chunk_embeddings",
        mock_generate_chunk_embeddings
    )

    # Step 1: Ingest the PDF
    ingestion_service.ingest_document(
        pdf_path=sample_pdf,
        document_id=document_id,
        collection=test_collection
    )

    # Step 2: Verify that chunks were inserted into ChromaDB
    stored_data = test_collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"]
    )

    assert len(stored_data["ids"]) > 0

    stored_text = " ".join(stored_data["documents"])

    assert "5G Core Network Architecture" in stored_text
    assert "authentication" in stored_text

    # Verify document metadata
    for metadata in stored_data["metadatas"]:
        assert metadata["document_id"] == document_id
        assert metadata["document_name"] == "sample_5g_document.pdf"
        assert metadata["page_number"] == 1

    # Step 3: Mock query embedding generation
    def mock_generate_query_embedding(query):
        return np.array([1.0, 0.0, 0.0])

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        mock_generate_query_embedding
    )

    # Step 4: Retrieve the relevant chunks
    retrieved_chunks = retriever.retrieve_relevant_chunks(
        collection=test_collection,
        query="How does the 5G core network handle authentication?",
        top_k=3,
        document_id_list=[document_id]
    )

    # Step 5: Verify retrieval results
    assert len(retrieved_chunks) > 0

    retrieved_text = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    assert "authentication" in retrieved_text

    for chunk in retrieved_chunks:
        assert chunk["metadata"]["document_id"] == document_id


def test_ingest_document_fixed_token_parameters(monkeypatch):

    mock_extract = MagicMock(
        return_value={
            "pages": [{"page_number": 1, "text": "Sample content"}],
            "page_count": 1
        }
    )

    mock_chunk = MagicMock(
        return_value=[
            {
                "chunk_id": "chunk_1",
                "text": "Sample content",
                "page_number": 1,
                "strategy": "fixed_token"
            }
        ]
    )

    monkeypatch.setattr(
        ingestion_service, "extract_pdf_text", mock_extract
    )
    monkeypatch.setattr(
        ingestion_service, "chunk_pdf_pages", mock_chunk
    )
    monkeypatch.setattr(
        ingestion_service,
        "generate_chunk_embeddings",
        MagicMock(return_value=[[0.1, 0.2]])
    )
    monkeypatch.setattr(
        ingestion_service, "insert_chunks", MagicMock()
    )

    ingestion_service.ingest_document(
        pdf_path="sample.pdf",
        document_id="doc_001",
        collection=MagicMock(),
        strategy="fixed_token",
        chunk_size=256,
        overlap=50
    )

    mock_chunk.assert_called_once_with(
        mock_extract.return_value["pages"],
        strategy="fixed_token",
        chunk_size=256,
        overlap=50
    )


def test_ingest_document_sentence_parameters(monkeypatch):

    mock_extract = MagicMock(
        return_value={
            "pages": [{"page_number": 1, "text": "Sample content"}],
            "page_count": 1
        }
    )

    mock_chunk = MagicMock(
        return_value=[
            {
                "chunk_id": "chunk_1",
                "text": "Sample content",
                "page_number": 1,
                "strategy": "sentence"
            }
        ]
    )

    monkeypatch.setattr(
        ingestion_service, "extract_pdf_text", mock_extract
    )
    monkeypatch.setattr(
        ingestion_service, "chunk_pdf_pages", mock_chunk
    )
    monkeypatch.setattr(
        ingestion_service,
        "generate_chunk_embeddings",
        MagicMock(return_value=[[0.1, 0.2]])
    )
    monkeypatch.setattr(
        ingestion_service, "insert_chunks", MagicMock()
    )

    ingestion_service.ingest_document(
        pdf_path="sample.pdf",
        document_id="doc_002",
        collection=MagicMock(),
        strategy="sentence",
        target_words=200,
        min_words=50
    )

    mock_chunk.assert_called_once_with(
        mock_extract.return_value["pages"],
        strategy="sentence",
        target_words=200,
        min_words=50
    )


def test_ingest_document_no_chunks(monkeypatch):

    mock_extract = MagicMock(
        return_value={
            "pages": [],
            "page_count": 0
        }
    )

    mock_chunk = MagicMock(return_value=[])
    mock_embed = MagicMock()
    mock_insert = MagicMock()

    monkeypatch.setattr(
        ingestion_service, "extract_pdf_text", mock_extract
    )
    monkeypatch.setattr(
        ingestion_service, "chunk_pdf_pages", mock_chunk
    )
    monkeypatch.setattr(
        ingestion_service, "generate_chunk_embeddings", mock_embed
    )
    monkeypatch.setattr(
        ingestion_service, "insert_chunks", mock_insert
    )

    with pytest.raises(ValueError, match="No text chunks"):
        ingestion_service.ingest_document(
            pdf_path="sample.pdf",
            document_id="doc_003",
            collection=MagicMock()
        )

    mock_embed.assert_not_called()
    mock_insert.assert_not_called()


def test_ingest_document_embedding_failure(monkeypatch):

    mock_extract = MagicMock(
        return_value={
            "pages": [{"page_number": 1, "text": "Sample content"}],
            "page_count": 1
        }
    )

    mock_chunk = MagicMock(
        return_value=[
            {
                "chunk_id": "chunk_1",
                "text": "Sample content",
                "page_number": 1,
                "strategy": "fixed_token"
            }
        ]
    )

    mock_embed = MagicMock(
        side_effect=RuntimeError("Embedding generation failed")
    )

    mock_insert = MagicMock()

    monkeypatch.setattr(
        ingestion_service, "extract_pdf_text", mock_extract
    )
    monkeypatch.setattr(
        ingestion_service, "chunk_pdf_pages", mock_chunk
    )
    monkeypatch.setattr(
        ingestion_service, "generate_chunk_embeddings", mock_embed
    )
    monkeypatch.setattr(
        ingestion_service, "insert_chunks", mock_insert
    )

    with pytest.raises(
        RuntimeError, match="Embedding generation failed"
    ):
        ingestion_service.ingest_document(
            pdf_path="sample.pdf",
            document_id="doc_004",
            collection=MagicMock()
        )

    mock_insert.assert_not_called()


def test_ingest_document_insertion_failure(monkeypatch):

    mock_extract = MagicMock(
        return_value={
            "pages": [{"page_number": 1, "text": "Sample content"}],
            "page_count": 1
        }
    )

    mock_chunk = MagicMock(
        return_value=[
            {
                "chunk_id": "chunk_1",
                "text": "Sample content",
                "page_number": 1,
                "strategy": "fixed_token"
            }
        ]
    )

    mock_insert = MagicMock(
        side_effect=RuntimeError("Database insertion failed")
    )

    monkeypatch.setattr(
        ingestion_service, "extract_pdf_text", mock_extract
    )
    monkeypatch.setattr(
        ingestion_service, "chunk_pdf_pages", mock_chunk
    )
    monkeypatch.setattr(
        ingestion_service, "generate_chunk_embeddings",
        MagicMock(return_value=[[0.1, 0.2]])
    )
    monkeypatch.setattr(
        ingestion_service, "insert_chunks", mock_insert
    )

    with pytest.raises(
        RuntimeError, match="Database insertion failed"
    ):
        ingestion_service.ingest_document(
            pdf_path="sample.pdf",
            document_id="doc_005",
            collection=MagicMock()
        )

    mock_insert.assert_called_once()

    call_kwargs = mock_insert.call_args.kwargs

    assert call_kwargs["document_id"] == "doc_005"
    assert call_kwargs["document_name"] == "sample.pdf"
    assert call_kwargs["collection"] is not None
