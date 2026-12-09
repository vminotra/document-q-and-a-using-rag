import pytest

from app.generation.context_builder import build_context


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "chunk_id": "doc_1_chunk_0",
            "text": "The 5G core network manages registration.",
            "metadata": {
                "document_id": "doc_1",
                "document_name": "5G_Architecture.pdf",
                "page_number": 1,
                "strategy": "fixed_token"
            },
            "distance": 0.25
        },
        {
            "chunk_id": "doc_1_chunk_1",
            "text": "The AMF handles access and mobility management.",
            "metadata": {
                "document_id": "doc_1",
                "document_name": "5G_Architecture.pdf",
                "page_number": 2,
                "strategy": "fixed_token"
            },
            "distance": 0.35
        }
    ]


def test_build_context_with_multiple_chunks(retrieved_chunks):
    context = build_context(retrieved_chunks)

    assert "Source 1" in context
    assert "Source 2" in context

    assert "5G_Architecture.pdf" in context
    assert "Page: 1" in context
    assert "Page: 2" in context

    assert "registration" in context
    assert "access and mobility management" in context


def test_build_context_with_empty_chunks():
    context = build_context([])

    assert context == ""


def test_build_context_with_missing_metadata():
    chunks = [
        {
            "text": "The AMF handles mobility management.",
            "metadata": {}
        }
    ]

    context = build_context(chunks)

    assert "Document: Unknown" in context
    assert "Page: Unknown" in context
    assert "mobility management" in context
