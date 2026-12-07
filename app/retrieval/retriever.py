from app.ingestion.embed import generate_query_embedding


def retrieve_relevant_chunks(collection, query, top_k=5, document_id_list=None):

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("Top K needs to be greater than zero")

    query_embedding = generate_query_embedding(query)

    where_filter = {
        "document_id": {
            "$in": document_id_list
        }
    }

    # chatgpt said to use [query_embedding.tolist()]
    # but while running we get an error saying list object has no tolist attr
    # so query_embedding is already a list type

    # Apply document filter only when requested
    query_params = {
        "query_embeddings": query_embedding,
        "n_results": top_k,
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if document_id_list:
        query_params["where"] = where_filter

    results = collection.query(**query_params)

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):

        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks
