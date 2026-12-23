from pathlib import Path
from app.database.chroma_db_ops import insert_chunks
from app.ingestion.pdf_extraction import extract_pdf_text
from app.ingestion.chunk_adapter import chunk_pdf_pages
from app.ingestion.embed import generate_chunk_embeddings


def ingest_document(pdf_path,
                    document_id,
                    collection,
                    strategy="fixed_token",
                    chunk_size=512,
                    overlap=100,
                    target_words=400,
                    min_words=100
                    ):

    document_name = Path(pdf_path).name
    pdf_text = extract_pdf_text(pdf_path)
    if strategy == "fixed_token":
        pdf_chunks = chunk_pdf_pages(pdf_text["pages"],
                                     strategy=strategy,
                                     chunk_size=chunk_size,
                                     overlap=overlap)
    else:
        pdf_chunks = chunk_pdf_pages(pdf_text["pages"],
                                     strategy=strategy,
                                     target_words=target_words,
                                     min_words=min_words)

    if not pdf_chunks:
        raise ValueError("No text chunks were extracted from the PDF.")

    chunk_text = []
    chunk_metadata = []
    for chunk in pdf_chunks:
        chunk_text.append(chunk["text"])
        chunk_metadata.append({"chunk_id": chunk["chunk_id"],
                               "page_number": chunk["page_number"],
                               "strategy": chunk["strategy"]})

    pdf_embeddings = generate_chunk_embeddings(chunk_text, chunking_strategy=strategy)

    insert_chunks(collection=collection,
                  document_id=document_id,
                  document_name=document_name,
                  all_chunks=pdf_chunks,
                  embeddings_array=pdf_embeddings,
                  chunk_metadata=chunk_metadata)

    return {
        "document_id": document_id,
        "document_name": document_name,
        "page_count": pdf_text["page_count"],
        "chunk_count": len(pdf_chunks)
    }

