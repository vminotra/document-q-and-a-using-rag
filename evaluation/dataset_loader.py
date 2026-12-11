import json
from pathlib import Path


def validate_qa_dataset(dataset):
    """Validate the structure and contents of a RAG QA dataset."""

    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a list.")

    if not dataset:
        raise ValueError("Dataset cannot be empty.")

    required_fields = {
        "id",
        "question",
        "answerable",
        "document_id",
        "relevant_pages",
        "expected_answer",
        "expected_facts",
    }

    seen_ids = set()

    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(
                f"Question at index {index} must be a dictionary."
            )

        missing_fields = required_fields - item.keys()

        if missing_fields:
            raise ValueError(
                f"Question at index {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        question_id = item["id"]

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(
                f"Question at index {index} has an invalid ID."
            )

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        seen_ids.add(question_id)

        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(
                f"{question_id}: question must be a non-empty string."
            )

        if not isinstance(item["document_id"], str) or not item["document_id"].strip():
            raise ValueError(
                f"{question_id}: document_id must be a non-empty string."
            )

        if type(item["answerable"]) is not bool:
            raise ValueError(
                f"{question_id}: answerable must be a boolean."
            )

        pages = item["relevant_pages"]

        if not isinstance(pages, list):
            raise ValueError(
                f"{question_id}: relevant_pages must be a list."
            )

        if any(type(page) is not int or page < 1 for page in pages):
            raise ValueError(
                f"{question_id}: page numbers must be positive integers."
            )

        if len(pages) != len(set(pages)):
            raise ValueError(
                f"{question_id}: relevant_pages cannot contain duplicates."
            )

        expected_answer = item["expected_answer"]
        expected_facts = item["expected_facts"]

        if not isinstance(expected_facts, list) or any(
            not isinstance(fact, str) or not fact.strip()
            for fact in expected_facts
        ):
            raise ValueError(
                f"{question_id}: expected_facts must be a list "
                "of non-empty strings."
            )

        if item["answerable"]:
            if not isinstance(expected_answer, str) or not expected_answer.strip():
                raise ValueError(
                    f"{question_id}: answerable questions must have "
                    "a non-empty expected_answer."
                )

            if not pages:
                raise ValueError(
                    f"{question_id}: answerable questions must have "
                    "at least one relevant page."
                )

            if not expected_facts:
                raise ValueError(
                    f"{question_id}: answerable questions must have "
                    "at least one expected fact."
                )

        else:
            if expected_answer is not None:
                raise ValueError(
                    f"{question_id}: unanswerable questions must have "
                    "expected_answer set to None."
                )

            if pages or expected_facts:
                raise ValueError(
                    f"{question_id}: unanswerable questions must have "
                    "empty relevant_pages and expected_facts."
                )

    return dataset


def load_qa_dataset(dataset_path):
    """Load and validate a QA evaluation dataset from a JSON file."""

    dataset_path = Path(dataset_path)

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    return validate_qa_dataset(dataset)
