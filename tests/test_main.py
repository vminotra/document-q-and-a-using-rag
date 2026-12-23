from fastapi.testclient import TestClient
from services.qa_service.main import app
from unittest.mock import patch
import chromadb
from app.generation.qa_service import answer_question

client = TestClient(app)


def test_health_check_returns_200():
    response = client.get("/health")

    assert response.status_code == 200


def test_health_check_returns_healthy_status():
    response = client.get("/health")

    assert response.json() == {"status": "healthy"}


def test_qa_endpoint_returns_generated_answer():
    mock_result = {
        "question": "How is scientific research shared?",
        "answer": "Through writing scientific papers.",
        "sources": [
            {
                "document_id": "scientific_method",
                "document_name": "scientific_method.pdf",
                "page_number": 1,
                "chunk_id": "scientific_method_chunk_0",
                "passages": ["Through writing scientific papers"]
            }
        ]
    }

    with patch(
        "services.qa_service.main.get_collection"
    ) as mock_get_collection, patch(
        "services.qa_service.main.answer_question",
        return_value=mock_result
    ) as mock_answer_question:

        mock_get_collection.return_value = "mock_collection"

        response = client.post(
            "/qa",
            json={
                "question": "How is scientific research shared?",
                "collection_name": "research_fixed_token",
                "document_id_list": ["scientific_method"],
                "top_k": 5
            }
        )

    assert response.status_code == 200
    assert response.json() == mock_result

    mock_get_collection.assert_called_once_with(
        "research_fixed_token"
    )

    mock_answer_question.assert_called_once_with(
        collection="mock_collection",
        question="How is scientific research shared?",
        document_id_list=["scientific_method"],
        top_k=5
    )


def test_qa_endpoint_returns_response_without_sources():
    mock_result = {
        "question": "What is an unrelated topic?",
        "answer": (
            "The provided documentation does not contain "
            "enough information to answer the question"
        ),
        "sources": []
    }

    with patch(
        "services.qa_service.main.get_collection",
        return_value="mock_collection"
    ), patch(
        "services.qa_service.main.answer_question",
        return_value=mock_result
    ):

        response = client.post(
            "/qa",
            json={
                "question": "What is an unrelated topic?",
                "collection_name": "research_fixed_token"
            }
        )

    assert response.status_code == 200
    assert response.json() == mock_result
    assert response.json()["sources"] == []


def test_qa_endpoint_rejects_invalid_question():
    with patch("services.qa_service.main.get_collection") as mock_get_collection, \
         patch("services.qa_service.main.answer_question") as mock_answer_question:

        response = client.post(
            "/qa",
            json={
                "question": "   ",
                "collection_name": "research_fixed_token"
            }
        )

    assert response.status_code == 422
    mock_get_collection.assert_not_called()
    mock_answer_question.assert_not_called()


def test_qa_endpoint_rejects_invalid_top_k():
    with patch("services.qa_service.main.get_collection") as mock_get_collection, \
         patch("services.qa_service.main.answer_question") as mock_answer_question:
        response = client.post(
            "/qa",
            json={
                "question": "What is physics?",
                "collection_name": "research_fixed_token",
                "top_k": 0
            }
        )

    assert response.status_code == 422
    mock_get_collection.assert_not_called()
    mock_answer_question.assert_not_called()


def test_qa_endpoint_requires_collection_name():
    with patch("services.qa_service.main.get_collection") as mock_get_collection, \
         patch("services.qa_service.main.answer_question") as mock_answer_question:
        response = client.post(
            "/qa",
            json={
                "question": "What is physics?"
            }
        )

    assert response.status_code == 422
    mock_get_collection.assert_not_called()
    mock_answer_question.assert_not_called()


def test_qa_endpoint_handles_internal_error():
    with patch(
        "services.qa_service.main.get_collection",
        return_value="mock_collection"
    ), patch(
        "services.qa_service.main.answer_question",
        side_effect=RuntimeError("Cohere API failure")
    ):
        response = client.post(
            "/qa",
            json={
                "question": "What is physics?",
                "collection_name": "research_fixed_token"
            }
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": (
            "An internal error occurred while processing your question."
        )
    }


def test_qa_endpoint_returns_404_for_nonexistent_collection():

    with patch(
        "services.qa_service.main.get_collection",
        side_effect=chromadb.errors.NotFoundError("Collection not found")
    ) as mock_get_collection, \
         patch("services.qa_service.main.answer_question") as mock_answer_question:

        response = client.post(
            "/qa",
            json={
                "question": "What is physics?",
                "collection_name": "nonexistent_collection"
            }
        )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Collection not found."
    }

    mock_get_collection.assert_called_once_with(
        "nonexistent_collection"
    )
    mock_answer_question.assert_not_called()

def test_answer_question_groups_passages_by_page():
    def chunk(chunk_id, page, text):
        return {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": {
                "document_id": "doc",
                "document_name": "doc.pdf",
                "page_number": page,
            },
        }

    chunks = [chunk("c0", 1, "first"), chunk("c1", 1, "second"), chunk("c2", 2, "third")]
    module = "app.generation.qa_service"

    with patch(f"{module}.retrieve_relevant_chunks", return_value=chunks), \
         patch(f"{module}.filter_relevant_chunks", return_value=chunks), \
         patch(f"{module}.build_context", return_value="context"), \
         patch(f"{module}.build_prompt", return_value={}), \
         patch(f"{module}.generate_answer", return_value="answer"):
        result = answer_question(collection=None, question="Question?")

    assert [s["page_number"] for s in result["sources"]] == [1, 2]
    assert result["sources"][0]["passages"] == ["first", "second"]
