import fitz
import pytest

from app.ingestion.pdf_extraction import extract_pdf_text


@pytest.fixture
def sample_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    doc = fitz.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "This is page one of the technical document."
    )

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "This is page two containing network architecture."
    )

    doc.new_page()  # Empty page

    doc.save(pdf_path)
    doc.close()

    return pdf_path


def test_process_pdf(sample_pdf):

    result = extract_pdf_text(sample_pdf)

    assert result["document_name"] == "sample.pdf"
    assert result["page_count"] == 3
    assert len(result["pages"]) == 3

    assert result["pages"][0]["page_number"] == 1
    assert "page one" in result["pages"][0]["text"]

    assert result["pages"][1]["page_number"] == 2
    assert "network architecture" in result["pages"][1]["text"]

    assert result["pages"][2]["page_number"] == 3
    assert result["pages"][2]["has_text"] is False


def test_process_nonexistent_pdf(tmp_path):

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises((FileNotFoundError, RuntimeError)):
        extract_pdf_text(pdf_path)
