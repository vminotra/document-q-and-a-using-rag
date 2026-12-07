from app.ingestion.chunk import (
    chunk_text_fixed_tokens,
    chunk_text_by_sentences
)


def chunk_pdf_pages(
    pages,
    strategy="fixed_token",
    chunk_size=512,
    overlap=100,
    target_words=400,
    min_words=100
):
    """
    Chunk PDF pages while preserving page-level metadata.
    """

    all_chunks = []
    chunk_index = 0

    for page in pages:
        page_text = page["text"].strip()
        if not page_text:
            continue

        if strategy == "fixed_token":
            page_chunks = chunk_text_fixed_tokens(
                page_text,
                chunk_size=chunk_size,
                overlap=overlap
            )

        elif strategy == "sentence":

            page_chunks = chunk_text_by_sentences(
                page_text,
                target_words=target_words,
                min_words=min_words
            )

        else:
            raise ValueError(
                f"Unsupported chunking strategy: {strategy}"
            )

        for text in page_chunks:
            all_chunks.append({
                "text": text,
                "chunk_id": chunk_index,
                "page_number": page["page_number"],
                "strategy": strategy
            })

            chunk_index += 1

    return all_chunks
