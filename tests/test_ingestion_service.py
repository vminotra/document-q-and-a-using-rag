import chromadb
import fitz
import numpy as np
import pytest

from app.ingestion import ingestion_service
from app.retrieval import retriever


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
