from app.retrieval.retriever import retrieve_relevant_chunks
from app.database.chroma_db_ops import  get_or_create_collection

collection = get_or_create_collection(collection_name="technical_documents")
question = "what is assignment 6 about"

results = retrieve_relevant_chunks(
    collection=collection,
    query=question,
    top_k=5
)

for result in results:
    print("\nPage:", result["metadata"]["page_number"])
    print("Distance:", result["distance"])
    print("Content:", result["text"][:500])