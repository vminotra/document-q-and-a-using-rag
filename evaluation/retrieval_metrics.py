
def _get_retrieved_pages(retrieved_chunks, k):
    """Return unique page numbers from the top K retrieved chunks."""

    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer.")

    return {
        chunk["metadata"]["page_number"]
        for chunk in retrieved_chunks[:k]
    }


def precision_at_k(retrieved_chunks, relevant_pages, k):
    """
    Calculate page-level Precision@K.

    Measures the proportion of distinct retrieved pages
    that are relevant.
    """

    relevant_pages = set(relevant_pages)

    if not relevant_pages:
        raise ValueError(
            "Relevant pages cannot be empty for answerable questions."
        )

    retrieved_pages = _get_retrieved_pages(retrieved_chunks, k)

    if not retrieved_pages:
        return 0.0

    relevant_retrieved_pages = retrieved_pages.intersection(
        relevant_pages
    )

    return len(relevant_retrieved_pages) / len(retrieved_pages)


def recall_at_k(retrieved_chunks, relevant_pages, k):
    """
    Calculate page-level Recall@K.

    Measures the proportion of expected relevant pages
    found in the top K retrieved chunks.
    """

    relevant_pages = set(relevant_pages)

    if not relevant_pages:
        raise ValueError(
            "Relevant pages cannot be empty for answerable questions."
        )

    retrieved_pages = _get_retrieved_pages(retrieved_chunks, k)

    relevant_retrieved_pages = retrieved_pages.intersection(
        relevant_pages
    )

    return len(relevant_retrieved_pages) / len(relevant_pages)
