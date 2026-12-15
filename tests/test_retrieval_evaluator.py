import pytest
from unittest.mock import patch
from evaluation import retrieval_evaluator
from evaluation.retrieval_evaluator import evaluate_retrieval


def create_dataset():
    return [
        {
            "id": "Q001",
            "question": "How is scientific research shared?",
            "document_id": "test_doc_0",
            "answerable": True,
            "relevant_pages": [1, 2],
            "expected_answer": "Through research papers.",
            "expected_facts": ["Research papers"]
        },
        {
            "id": "Q002",
            "question": "What is the capital of Canada?",
            "document_id": "test_doc_0",
            "answerable": False,
            "relevant_pages": [],
            "expected_answer": None,
            "expected_facts": []
        }
    ]


def create_chunks(count):
    return [
        {
            "chunk_id": f"chunk_{i}",
            "text": f"Chunk content {i}",
            "metadata": {
                "page_number": i + 1
            },
            "distance": 1.0 + i
        }
        for i in range(count)
    ]


@pytest.fixture
def sample_dataset():
    return [
        {
            "id": "Q001",
            "question": "How is scientific research shared?",
            "answerable": True,
            "document_id": "test_doc_0",
            "relevant_pages": [1],
            "expected_answer": "Through scientific papers.",
            "expected_facts": [
                "Scientific research is shared through scientific papers."
            ],
        },
        {
            "id": "Q002",
            "question": "What should the introduction explain?",
            "answerable": True,
            "document_id": "test_doc_0",
            "relevant_pages": [1, 2],
            "expected_answer": "Goals, methods and results.",
            "expected_facts": [
                "The introduction explains goals, methods and results."
            ],
        },
        {
            "id": "Q003",
            "question": "What is the capital of Canada?",
            "answerable": False,
            "document_id": "test_doc_0",
            "relevant_pages": [],
            "expected_answer": None,
            "expected_facts": [],
        },
    ]


@pytest.fixture
def mock_retrieved_chunks():
    return [
        {
            "chunk_id": "chunk_1",
            "text": "Sample text from page 1",
            "metadata": {"page_number": 1},
            "distance": 0.5,
        },
        {
            "chunk_id": "chunk_2",
            "text": "Sample text from page 3",
            "metadata": {"page_number": 3},
            "distance": 0.8,
        },
        {
            "chunk_id": "chunk_3",
            "text": "Another chunk from page 1",
            "metadata": {"page_number": 1},
            "distance": 0.9,
        },
    ]


def test_evaluate_retrieval_success(
    monkeypatch,
    tmp_path,
    sample_dataset,
    mock_retrieved_chunks,
):
    monkeypatch.setattr(
        retrieval_evaluator,
        "load_qa_dataset",
        lambda path: sample_dataset,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "retrieve_relevant_chunks",
        lambda **kwargs: mock_retrieved_chunks,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "precision_at_k",
        lambda **kwargs: 0.5,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "recall_at_k",
        lambda **kwargs: 1.0,
    )

    result = retrieval_evaluator.evaluate_retrieval(
        dataset_path=tmp_path / "qa_dataset.json",
        collection=object(),
        k=3,
    )

    assert result["k"] == 3
    assert result["evaluated_questions"] == 2
    assert result["skipped_unanswerable_questions"] == 1
    assert result["average_precision_at_k"] == 0.5
    assert result["average_recall_at_k"] == 1.0
    assert len(result["per_question_results"]) == 2


def test_evaluate_retrieval_passes_document_id(
    monkeypatch,
    tmp_path,
    sample_dataset,
    mock_retrieved_chunks,
):
    monkeypatch.setattr(
        retrieval_evaluator,
        "load_qa_dataset",
        lambda path: sample_dataset,
    )

    received_calls = []

    def mock_retriever(**kwargs):
        received_calls.append(kwargs)
        return mock_retrieved_chunks

    monkeypatch.setattr(
        retrieval_evaluator,
        "retrieve_relevant_chunks",
        mock_retriever,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "precision_at_k",
        lambda **kwargs: 0.5,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "recall_at_k",
        lambda **kwargs: 1.0,
    )

    retrieval_evaluator.evaluate_retrieval(
        dataset_path=tmp_path / "qa_dataset.json",
        collection=object(),
        k=3,
    )

    assert len(received_calls) == 2

    for call in received_calls:
        assert call["document_id_list"] == ["test_doc_0"]
        assert call["top_k"] == 3


def test_evaluate_retrieval_skips_unanswerable_questions(
    monkeypatch,
    tmp_path,
    sample_dataset,
    mock_retrieved_chunks,
):
    monkeypatch.setattr(
        retrieval_evaluator,
        "load_qa_dataset",
        lambda path: sample_dataset,
    )

    retrieved_questions = []

    def mock_retriever(**kwargs):
        retrieved_questions.append(kwargs["query"])
        return mock_retrieved_chunks

    monkeypatch.setattr(
        retrieval_evaluator,
        "retrieve_relevant_chunks",
        mock_retriever,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "precision_at_k",
        lambda **kwargs: 0.5,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "recall_at_k",
        lambda **kwargs: 1.0,
    )

    retrieval_evaluator.evaluate_retrieval(
        dataset_path=tmp_path / "qa_dataset.json",
        collection=object(),
        k=3,
    )

    assert len(retrieved_questions) == 2
    assert "What is the capital of Canada?" not in retrieved_questions


def test_evaluate_retrieval_calculates_averages(
    monkeypatch,
    tmp_path,
    sample_dataset,
    mock_retrieved_chunks,
):
    monkeypatch.setattr(
        retrieval_evaluator,
        "load_qa_dataset",
        lambda path: sample_dataset,
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "retrieve_relevant_chunks",
        lambda **kwargs: mock_retrieved_chunks,
    )

    precision_scores = iter([0.5, 1.0])
    recall_scores = iter([1.0, 0.5])

    monkeypatch.setattr(
        retrieval_evaluator,
        "precision_at_k",
        lambda **kwargs: next(precision_scores),
    )

    monkeypatch.setattr(
        retrieval_evaluator,
        "recall_at_k",
        lambda **kwargs: next(recall_scores),
    )

    result = retrieval_evaluator.evaluate_retrieval(
        dataset_path=tmp_path / "qa_dataset.json",
        collection=object(),
        k=3,
    )

    assert result["average_precision_at_k"] == 0.75
    assert result["average_recall_at_k"] == 0.75


def test_evaluate_retrieval_invalid_k(tmp_path):
    with pytest.raises(ValueError, match="K must be a positive integer"):
        retrieval_evaluator.evaluate_retrieval(
            dataset_path=tmp_path / "qa_dataset.json",
            collection=object(),
            k=0,
        )


def test_evaluate_retrieval_all_questions_unanswerable(
    monkeypatch,
    tmp_path,
):
    dataset = [
        {
            "id": "Q001",
            "question": "What is the capital of Canada?",
            "answerable": False,
            "document_id": "test_doc_0",
            "relevant_pages": [],
            "expected_answer": None,
            "expected_facts": [],
        }
    ]

    monkeypatch.setattr(
        retrieval_evaluator,
        "load_qa_dataset",
        lambda path: dataset,
    )

    def unexpected_retrieval(**kwargs):
        pytest.fail("Retriever should not be called.")

    monkeypatch.setattr(
        retrieval_evaluator,
        "retrieve_relevant_chunks",
        unexpected_retrieval,
    )

    result = retrieval_evaluator.evaluate_retrieval(
        dataset_path=tmp_path / "qa_dataset.json",
        collection=object(),
        k=5,
    )

    assert result["evaluated_questions"] == 0
    assert result["skipped_unanswerable_questions"] == 1
    assert result["average_precision_at_k"] is None
    assert result["average_recall_at_k"] is None
    assert result["per_question_results"] == []



@patch("evaluation.retrieval_evaluator.diversify_retrieved_chunks")
@patch("evaluation.retrieval_evaluator.recall_at_k")
@patch("evaluation.retrieval_evaluator.precision_at_k")
@patch("evaluation.retrieval_evaluator.retrieve_relevant_chunks")
@patch("evaluation.retrieval_evaluator.load_qa_dataset")
def test_evaluate_retrieval_without_diversification(
    mock_loader,
    mock_retriever,
    mock_precision,
    mock_recall,
    mock_diversifier
):
    mock_loader.return_value = create_dataset()
    mock_retriever.return_value = create_chunks(5)
    mock_precision.return_value = 0.5
    mock_recall.return_value = 1.0

    result = evaluate_retrieval(
        dataset_path="dummy.json",
        collection="dummy_collection",
        k=5,
        diversify=False
    )

    mock_retriever.assert_called_once()
    assert mock_retriever.call_args.kwargs["top_k"] == 5

    mock_diversifier.assert_not_called()

    assert result["diversify"] is False
    assert result["retrieval_k"] == 5
    assert result["evaluated_questions"] == 1
    assert result["skipped_unanswerable_questions"] == 1


@patch("evaluation.retrieval_evaluator.diversify_retrieved_chunks")
@patch("evaluation.retrieval_evaluator.recall_at_k")
@patch("evaluation.retrieval_evaluator.precision_at_k")
@patch("evaluation.retrieval_evaluator.retrieve_relevant_chunks")
@patch("evaluation.retrieval_evaluator.load_qa_dataset")
def test_evaluate_retrieval_with_diversification(
    mock_loader,
    mock_retriever,
    mock_precision,
    mock_recall,
    mock_diversifier
):
    mock_loader.return_value = create_dataset()

    retrieved_chunks = create_chunks(10)
    diversified_chunks = create_chunks(5)

    mock_retriever.return_value = retrieved_chunks
    mock_diversifier.return_value = diversified_chunks

    mock_precision.return_value = 0.8
    mock_recall.return_value = 1.0

    result = evaluate_retrieval(
        dataset_path="dummy.json",
        collection="dummy_collection",
        k=5,
        diversify=True,
        retrieval_multiplier=2
    )

    mock_retriever.assert_called_once()
    assert mock_retriever.call_args.kwargs["top_k"] == 10

    mock_diversifier.assert_called_once_with(
        retrieved_chunks=retrieved_chunks,
        top_k=5
    )

    assert result["diversify"] is True
    assert result["retrieval_k"] == 10
    assert result["per_question_results"][0]["precision_at_k"] == 0.8
    assert result["per_question_results"][0]["recall_at_k"] == 1.0


@patch("evaluation.retrieval_evaluator.diversify_retrieved_chunks")
@patch("evaluation.retrieval_evaluator.recall_at_k")
@patch("evaluation.retrieval_evaluator.precision_at_k")
@patch("evaluation.retrieval_evaluator.retrieve_relevant_chunks")
@patch("evaluation.retrieval_evaluator.load_qa_dataset")
def test_metrics_use_diversified_chunks(
    mock_loader,
    mock_retriever,
    mock_precision,
    mock_recall,
    mock_diversifier
):
    mock_loader.return_value = create_dataset()

    retrieved_chunks = create_chunks(10)
    diversified_chunks = create_chunks(5)

    mock_retriever.return_value = retrieved_chunks
    mock_diversifier.return_value = diversified_chunks

    evaluate_retrieval(
        dataset_path="dummy.json",
        collection="dummy_collection",
        k=5,
        diversify=True
    )

    mock_precision.assert_called_once_with(
        retrieved_chunks=diversified_chunks, relevant_pages=[1, 2], k=5
    )

    mock_recall.assert_called_once_with(
        retrieved_chunks=diversified_chunks, relevant_pages=[1, 2], k=5
    )


@pytest.mark.parametrize("multiplier", [0, -1, 1.5, True, "2"])
def test_evaluate_retrieval_rejects_invalid_multiplier(multiplier):

    with pytest.raises(ValueError):
        evaluate_retrieval(
            dataset_path="dummy.json",
            collection="dummy_collection",
            k=5,
            diversify=True,
            retrieval_multiplier=multiplier
        )

