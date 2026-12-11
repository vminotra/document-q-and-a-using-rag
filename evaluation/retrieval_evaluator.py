
from app.retrieval.retriever import retrieve_relevant_chunks

from evaluation.dataset_loader import load_qa_dataset

from evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
)


def evaluate_retrieval(dataset_path, collection, k=5):
    """
    Evaluate retrieval performance using a QA evaluation dataset.

    Unanswerable questions are excluded from Precision@K
    and Recall@K calculations.
    """

    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer.")

    dataset = load_qa_dataset(dataset_path)

    per_question_results = []

    for item in dataset:

        # Skip questions that cannot be answered
        # using the indexed document.
        if not item["answerable"]:
            continue

        retrieved_chunks = retrieve_relevant_chunks(
            collection=collection,
            query=item["question"],
            top_k=k,
            document_id_list=[item["document_id"]],
        )

        precision = precision_at_k(
            retrieved_chunks=retrieved_chunks,
            relevant_pages=item["relevant_pages"],
            k=k,
        )

        recall = recall_at_k(
            retrieved_chunks=retrieved_chunks,
            relevant_pages=item["relevant_pages"],
            k=k,
        )

        retrieved_pages = [
            chunk["metadata"]["page_number"]
            for chunk in retrieved_chunks
        ]

        per_question_results.append({
            "question_id": item["id"],
            "question": item["question"],
            "retrieved_pages": retrieved_pages,
            "relevant_pages": item["relevant_pages"],
            "precision_at_k": precision,
            "recall_at_k": recall,
        })

    evaluated_count = len(per_question_results)

    if evaluated_count:
        average_precision = sum(
            result["precision_at_k"]
            for result in per_question_results
        ) / evaluated_count

        average_recall = sum(
            result["recall_at_k"]
            for result in per_question_results
        ) / evaluated_count
    else:
        average_precision = None
        average_recall = None

    return {
        "k": k,
        "evaluated_questions": evaluated_count,
        "skipped_unanswerable_questions": sum(
            not item["answerable"] for item in dataset
        ),
        "average_precision_at_k": average_precision,
        "average_recall_at_k": average_recall,
        "per_question_results": per_question_results,
    }
