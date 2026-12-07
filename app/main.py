from database.chroma_db_ops import get_or_create_collection, insert_chunks
from ingestion.pdf_extraction import extract_pdf_text
from ingestion.chunk_adapter import chunk_pdf_pages
from ingestion.embed import generate_chunk_embeddings, generate_query_embedding
from retrieval.retriever import retrieve_relevant_chunks

pdf_path = "C:\\Users\\vik20\\Desktop\\rag-project\\rag-project-repo\\sample-paper.pdf"
question = "what are the findings of the copper penny experiment"

pdf_text = extract_pdf_text(pdf_path)
pdf_chunks = chunk_pdf_pages(pdf_text["pages"])
chunk_text = []
chunk_metadata = []
for chunk in pdf_chunks:
    chunk_text.append(chunk["text"])
    chunk_metadata.append({"chunk_id": chunk["chunk_id"], "page_number": chunk["page_number"], "strategy":chunk["strategy"]})

pdf_embeddings = generate_chunk_embeddings(chunk_text)

collection = get_or_create_collection(collection_name="technical-document", metadata_dict={"type": "pdf"})
insert_chunks(collection, "test_doc_1", pdf_chunks, pdf_embeddings, chunk_metadata)

results = retrieve_relevant_chunks(
    collection=collection,
    query=question,
    top_k=5
)

for result in results:
    print("\nPage:", result["metadata"]["page_number"])
    print("Distance:", result["distance"])
    print("Content:", result["text"][:500])

