import pymupdf
import pytest

from ingestion.pdf_extraction import extract_pdf_text
from ingestion.chunk_adapter import chunk_pdf_pages
from ingestion.embed import generate_chunk_embeddings, generate_query_embedding


def create_sample_pdf(pdf_path):
    """Create a simple PDF for testing."""

    document = pymupdf.open()

    page = document.new_page()

    page.insert_text(
        (72, 72),
        "This is a sample technical document."
    )

    page.insert_text(
        (72, 100),
        "It contains information about network architecture."
    )

    document.save(pdf_path)
    document.close()


def test_extract_pdf_text_successfully(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    create_sample_pdf(pdf_path)

    result = extract_pdf_text(pdf_path)

    assert result["document_name"] == "sample.pdf"
    assert result["page_count"] == 1

    assert len(result["pages"]) == 1

    assert "network architecture" in (
        result["pages"][0]["text"]
    )

    assert result["pages"][0]["page_number"] == 1


def test_extract_pdf_file_not_found():

    with pytest.raises(FileNotFoundError):
        extract_pdf_text("missing.pdf")


def test_extract_non_pdf_file(tmp_path):

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a PDF")

    with pytest.raises(ValueError):
        extract_pdf_text(file_path)


def test_extract_empty_pdf_page(tmp_path):

    pdf_path = tmp_path / "empty.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    result = extract_pdf_text(pdf_path)

    assert result["page_count"] == 1
    assert result["pages"][0]["has_text"] is False


def test_ingest_pdf(tmp_path):

    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    pdf_text = extract_pdf_text(pdf_path)
    all_chunks = chunk_pdf_pages(pdf_text["pages"])
    chunk_text = []
    for chunk in all_chunks:
        chunk_text.append(chunk["text"])

    doc_embeddings = generate_chunk_embeddings(chunk_text)
    query = "what kind of info is in this doc"
    query_embedding = generate_query_embedding(query)

    print("Doc embeddings: ", len(doc_embeddings[0]))
    print("Query embeddings: ", len(query_embedding))

    assert len(doc_embeddings[0]) == len(query_embedding)

