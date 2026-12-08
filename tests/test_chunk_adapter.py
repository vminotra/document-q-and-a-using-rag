import pytest
from app.ingestion.chunk_adapter import chunk_pdf_pages


@pytest.fixture
def sample_pages():
    return [
        {
            "page_number": 1,
            "text": (
                "Network functions communicate through "
                "standardized interfaces. " * 50
            )
        },
        {
            "page_number": 2,
            "text": (
                "The 5G core uses a service-based architecture. " * 50
            )
        },
        {
            "page_number": 3,
            "text": ""
        }
    ]


def test_fixed_token_chunking_preserves_page_numbers(
    sample_pages
):

    chunks = chunk_pdf_pages(
        sample_pages,
        strategy="fixed_token",
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 0

    assert all("text" in chunk for chunk in chunks)
    assert all("chunk_id" in chunk for chunk in chunks)
    assert all("page_number" in chunk for chunk in chunks)

    page_numbers = {
        chunk["page_number"] for chunk in chunks
    }

    assert page_numbers == {1, 2}


def test_chunk_ids_are_unique(sample_pages):

    chunks = chunk_pdf_pages(
        sample_pages,
        strategy="fixed_token",
        chunk_size=100,
        overlap=20
    )

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_unsupported_chunking_strategy(sample_pages):

    import pytest

    with pytest.raises(ValueError):
        chunk_pdf_pages(
            sample_pages,
            strategy="unsupported"
        )
