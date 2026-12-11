
import pytest

from evaluation.dataset_loader import (
    load_qa_dataset,
    validate_qa_dataset,
)


@pytest.fixture
def valid_dataset():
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
            "question": "What is the capital of Canada?",
            "answerable": False,
            "document_id": "test_doc_0",
            "relevant_pages": [],
            "expected_answer": None,
            "expected_facts": [],
        },
    ]


def test_validate_qa_dataset_success(valid_dataset):
    result = validate_qa_dataset(valid_dataset)

    assert result == valid_dataset


def test_validate_qa_dataset_empty():
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_qa_dataset([])


def test_validate_qa_dataset_duplicate_ids(valid_dataset):
    valid_dataset[1]["id"] = "Q001"

    with pytest.raises(ValueError, match="Duplicate question ID"):
        validate_qa_dataset(valid_dataset)


def test_validate_qa_dataset_missing_field(valid_dataset):
    del valid_dataset[0]["expected_answer"]

    with pytest.raises(ValueError, match="missing fields"):
        validate_qa_dataset(valid_dataset)


def test_validate_qa_dataset_invalid_page_number(valid_dataset):
    valid_dataset[0]["relevant_pages"] = [0]

    with pytest.raises(ValueError, match="positive integers"):
        validate_qa_dataset(valid_dataset)


def test_validate_qa_dataset_invalid_answerable_type(valid_dataset):
    valid_dataset[0]["answerable"] = "true"

    with pytest.raises(ValueError, match="must be a boolean"):
        validate_qa_dataset(valid_dataset)


def test_validate_qa_dataset_unanswerable_with_expected_answer(
    valid_dataset
):
    valid_dataset[1]["expected_answer"] = "Ottawa"

    with pytest.raises(ValueError, match="expected_answer set to None"):
        validate_qa_dataset(valid_dataset)


def test_load_qa_dataset(tmp_path, valid_dataset):
    import json

    dataset_file = tmp_path / "qa_dataset.json"

    dataset_file.write_text(
        json.dumps(valid_dataset),
        encoding="utf-8",
    )

    result = load_qa_dataset(dataset_file)

    assert result == valid_dataset
