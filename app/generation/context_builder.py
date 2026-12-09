def build_context(retrieved_chunks):
    """
    Format retrieved document chunks into context for an LLM.

    Args:
        retrieved_chunks: List of chunks returned by
                          retrieve_relevant_chunks().

    Returns:
        A formatted context string.
    """

    if not retrieved_chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk["metadata"]

        source = (
            f"Source {index}\n"
            f"Document: {metadata.get('document_name', 'Unknown')}\n"
            f"Page: {metadata.get('page_number', 'Unknown')}\n\n"
            f"{chunk['text']}"
        )

        context_parts.append(source)

    return "\n\n---\n\n".join(context_parts)
