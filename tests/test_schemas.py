import pytest
from pydantic import ValidationError

from app.schemas import QARequest, QAResponse, Source


def test_qa_request_with_valid_data():
    request = QARequest(
        question="What is scientific research?",
        collection_name="test-collection",
        document_id_list=["scientific_method"],
        top_k=5
    )

    assert request.question == "What is scientific research?"
    assert request.collection_name == "test-collection"
    assert request.document_id_list == ["scientific_method"]
    assert request.top_k == 5


def test_qa_request_uses_default_values():
    request = QARequest(question="What is physics?",
                        collection_name="test-collection",
                        )

    assert request.document_id_list is None
    assert request.collection_name == "test-collection"
    assert request.top_k == 5


@pytest.mark.parametrize("question", ["", " ", "   ", "\t\n"])
def test_qa_request_rejects_empty_or_whitespace_question(question):
    with pytest.raises(ValidationError):
        QARequest(question=question)


@pytest.mark.parametrize("top_k", [0, -1])
def test_qa_request_rejects_invalid_top_k(top_k):
    with pytest.raises(ValidationError):
        QARequest(question="What is physics?", top_k=top_k)


def test_qa_response_with_sources():
    response = QAResponse(
        question="What is physics?",
        answer="Physics is the study of nature.",
        sources=[
            Source(
                document_id="physics",
                document_name="physics.pdf",
                page_number=1,
                chunk_id="physics_chunk_0"
            )
        ]
    )

    assert response.question == "What is physics?"
    assert len(response.sources) == 1
    assert response.sources[0].page_number == 1


def test_qa_response_without_sources():
    response = QAResponse(
        question="What is physics?",
        answer="The documentation does not contain enough information.",
        sources=[]
    )

    assert response.sources == []
