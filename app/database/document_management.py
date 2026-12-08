

def list_indexed_documents(collection):

    results = collection.get(include=["metadatas"])

    documents = {}

    for metadata in results["metadatas"]:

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

    document_stats = {
        "document_id": document_id,
        "document_name": None,
        "chunk_count": len(metadatas),
        "indexed_page_count": 0,
        "page_numbers": [],
        "chunking_strategies": []
    }

    pages = set()
    chunk_count = 0
    chunking_strategies = set()
    for metadata in metadatas:

        # print(metadata)
        pages.add(metadata.get("page_number"))
        chunking_strategies.add(metadata.get("strategy"))
        document_stats["document_name"] = metadata.get("document_name")

    document_stats["indexed_page_count"] = len(pages)
    document_stats["page_numbers"] = sorted(pages)
    document_stats["chunking_strategies"] = sorted(chunking_strategies)

    return document_stats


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
