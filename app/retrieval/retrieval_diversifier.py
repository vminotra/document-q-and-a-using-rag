
def diversify_retrieved_chunks(retrieved_chunks, top_k=5):
    if top_k <= 0:
        raise ValueError("Top K needs to be greater than zero")

    diversified_chunks = []
    seen_pages = set()

    for chunk in retrieved_chunks:
        page_number = chunk["metadata"]["page_number"]

        if page_number not in seen_pages:
            diversified_chunks.append(chunk)
            seen_pages.add(page_number)

        if len(diversified_chunks) == top_k:
            break

    return diversified_chunks
