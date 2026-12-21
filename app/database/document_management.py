

def list_indexed_documents(collection):

    results = collection.get(include=["metadatas"])

    documents = {}

    for metadata in results["metadatas"]:

        if not metadata:
            continue

        document_id = metadata.get("document_id")
        if not document_id:
            continue

        if document_id not in documents:
            documents[document_id] = {
                "document_id": document_id,
                "document_name": metadata.get("document_name", document_id),
                "chunk_count": 0
            }

        documents[document_id]["chunk_count"] += 1

    return list(documents.values())


def get_document_stats(collection, document_id):

    if not document_id or not document_id.strip():
        raise ValueError("document_id cannot be empty")

    results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )
    metadatas = results["metadatas"]
    if not metadatas:
        return None

    pages = {
        metadata.get("page_number")
        for metadata in metadatas
        if metadata.get("page_number") is not None
    }

    chunking_strategies = {
        metadata.get("strategy")
        for metadata in metadatas
        if metadata.get("strategy") is not None
    }

    document_name = next(
        (
            metadata.get("document_name")
            for metadata in metadatas
            if metadata.get("document_name")
        ),
        document_id
    )

    return {
        "document_id": document_id,
        "document_name": document_name,
        "chunk_count": len(metadatas),
        "indexed_page_count": len(pages),
        "page_numbers": sorted(pages),
        "chunking_strategies": sorted(chunking_strategies)
    }


def delete_document(collection, document_id):
    if not document_id or not document_id.strip():
        raise ValueError("document_id cannot be empty")

    # Check whether the document exists
    existing_chunks = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    chunk_count = len(existing_chunks["ids"])

    if chunk_count == 0:
        return {
            "document_id": document_id,
            "deleted": False,
            "deleted_chunks": 0,
            "message": "Document not found"
        }

    # Delete all chunks belonging to this document
    collection.delete(
        where={"document_id": document_id}
    )

    return {
        "document_id": document_id,
        "deleted": True,
        "deleted_chunks": chunk_count,
        "message": "Document deleted successfully"
    }
