
import pytest

from app.generation import qa_service


@pytest.fixture
def sample_retrieved_chunks():
    return [
        {
            "chunk_id": "doc_1_chunk_0",
            "text": "The AMF handles access and mobility management.",
            "metadata": {
                "document_id": "doc_1",
                "document_name": "5G_Architecture.pdf",
                "page_number": 12,
                "strategy": "fixed_token"
            },
            "distance": 0.25
        },
        {
            "chunk_id": "doc_1_chunk_1",
            "text": "The AMF also manages registration.",
            "metadata": {
                "document_id": "doc_1",
                "document_name": "5G_Architecture.pdf",
                "page_number": 13,
                "strategy": "fixed_token"
            },
            "distance": 0.30
        }
    ]


@pytest.fixture
def mock_pipeline(monkeypatch, sample_retrieved_chunks):

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: sample_retrieved_chunks
    )

    monkeypatch.setattr(
        qa_service,
        "build_context",
        lambda chunks: "AMF handles access and mobility management."
    )

    monkeypatch.setattr(
        qa_service,
        "build_prompt",
        lambda question, context: {
            "system_prompt": "You are a technical assistant.",
            "user_prompt": f"Question: {question}\nContext: {context}"
        }
    )

    monkeypatch.setattr(
        qa_service,
        "generate_answer",
        lambda system_prompt, user_prompt: (
            "The AMF handles access and mobility management."
        )
    )


def test_answer_question_success(mock_pipeline):

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert result["question"] == "What does the AMF do?"

    assert "access and mobility management" in result["answer"]

    assert len(result["sources"]) == 2

    assert result["sources"][0]["document_name"] == (
        "5G_Architecture.pdf"
    )

    assert result["sources"][0]["page_number"] == 12


def test_answer_question_with_empty_retrieval(monkeypatch):

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: []
    )

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert result["sources"] == []
    assert "does not contain enough information" in result["answer"]


def test_answer_question_with_empty_context(
    monkeypatch,
    sample_retrieved_chunks
):

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: sample_retrieved_chunks
    )

    monkeypatch.setattr(
        qa_service,
        "build_context",
        lambda chunks: ""
    )

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert result["sources"] == []
    assert "does not contain enough information" in result["answer"]


def test_answer_question_preserves_document_filter(
    mock_pipeline,
    monkeypatch
):

    captured_args = {}

    def mock_retrieve(**kwargs):
        captured_args.update(kwargs)
        return [
            {
                "chunk_id": "doc_1_chunk_0",
                "text": "AMF manages mobility.",
                "metadata": {
                    "document_id": "doc_1",
                    "document_name": "5G_Architecture.pdf",
                    "page_number": 12
                },
                "distance": 1.60
            }
        ]

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        mock_retrieve
    )

    qa_service.answer_question(
        question="What does the AMF do?",
        collection=None,
        document_id_list=["doc_1"],
        top_k=3
    )

    assert captured_args["document_id_list"] == ["doc_1"]
    assert captured_args["top_k"] == 3


def test_answer_question_deduplicates_sources(
    monkeypatch,
    sample_retrieved_chunks
):

    # Both chunks are from the same document and page.
    duplicate_chunks = [
        sample_retrieved_chunks[0],
        {
            **sample_retrieved_chunks[1],
            "metadata": {
                **sample_retrieved_chunks[1]["metadata"],
                "page_number": 12
            }
        }
    ]

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: duplicate_chunks
    )

    monkeypatch.setattr(
        qa_service,
        "build_context",
        lambda chunks: "AMF manages mobility."
    )

    monkeypatch.setattr(
        qa_service,
        "build_prompt",
        lambda question, context: {
            "system_prompt": "System",
            "user_prompt": "User"
        }
    )

    monkeypatch.setattr(
        qa_service,
        "generate_answer",
        lambda **kwargs: "AMF manages mobility."
    )

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert len(result["sources"]) == 1


@pytest.mark.parametrize("question", ["", "   ", None])
def test_answer_question_with_invalid_question(question):

    with pytest.raises(ValueError):
        qa_service.answer_question(
            question=question,
            collection=None
        )


def test_answer_question_with_no_relevant_chunks(
    monkeypatch,
    sample_retrieved_chunks
):

    # Return chunks, but all have distances above threshold
    irrelevant_chunks = [
        {
            **chunk,
            "distance": 1.80
        }
        for chunk in sample_retrieved_chunks
    ]

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: irrelevant_chunks
    )

    # Ensure the LLM is never called
    def fail_if_called(**kwargs):
        pytest.fail("LLM should not be called")

    monkeypatch.setattr(
        qa_service,
        "generate_answer",
        fail_if_called
    )

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert result["sources"] == []
    assert "does not contain enough information" in result["answer"]


def test_answer_question_filters_irrelevant_chunks(
    monkeypatch,
    sample_retrieved_chunks
):

    chunks = [
        {**sample_retrieved_chunks[0], "distance": 1.20},
        {**sample_retrieved_chunks[1], "distance": 1.80}
    ]

    monkeypatch.setattr(
        qa_service,
        "retrieve_relevant_chunks",
        lambda **kwargs: chunks
    )

    # monkeypatch.setattr(
    #     qa_service,
    #     "filter_relevant_chunks",
    #     lambda results, distance_threshold: (chunks, 1.65)
    # )

    monkeypatch.setattr(
        qa_service,
        "build_context",
        lambda retrieved: (
            "AMF handles access and mobility management."
        )
    )

    monkeypatch.setattr(
        qa_service,
        "build_prompt",
        lambda question, context: {
            "system_prompt": "System",
            "user_prompt": "User"
        }
    )

    monkeypatch.setattr(
        qa_service,
        "generate_answer",
        lambda **kwargs: "AMF handles mobility management."
    )

    result = qa_service.answer_question(
        question="What does the AMF do?",
        collection=None
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["page_number"] == 12

