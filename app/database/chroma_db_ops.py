import chromadb
from app.config import (
    CHROMA_MODE,
    CHROMA_PERSIST_DIRECTORY,
    CHROMA_HOST,
    CHROMA_PORT
)


def create_chroma_client():
    if CHROMA_MODE == "local":
        return chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIRECTORY
        )

    elif CHROMA_MODE == "server":
        return chromadb.HttpClient(
            host=CHROMA_HOST,
            port=CHROMA_PORT
        )

    else:
        raise ValueError(
            f"Unsupported ChromaDB mode: {CHROMA_MODE}"
        )


# Initialize ChromaDB client
client = create_chroma_client()


def get_collection(collection_name):

    collection = client.get_collection(name=collection_name)
    return collection


def delete_collection(collection_name):

    try:
        client.delete_collection(name=collection_name)
        print(f"Deleted existing collection: {collection_name}")

    except chromadb.errors.NotFoundError:
        print(f"Collection does not exist: {collection_name}")


def get_or_create_collection(collection_name, metadata_dict):

    # Create fresh collection or get existing collection
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata=metadata_dict
    )
    return collection


def reset_collection(collection_name, metadata_dict=None):
    try:
        client.delete_collection(name=collection_name)
        print(f"Deleted existing collection: {collection_name}")

    except chromadb.errors.NotFoundError:
        print(f"Collection does not exist: {collection_name}")

    metadata = (
        None
        if not metadata_dict
        else metadata_dict
    )

    return client.create_collection(
        name=collection_name,
        metadata=metadata
    )


def insert_chunks(
    collection,
    document_id,
    document_name,
    all_chunks,
    embeddings_array,
    chunk_metadata
):

    if not (
        len(all_chunks)
        == len(embeddings_array)
        == len(chunk_metadata)
    ):
        raise ValueError(
            "Chunks, embeddings, and metadata counts must match"
        )

    if not all_chunks:
        return

    # Retrieve existing chunk IDs for this document
    existing_chunks = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    existing_ids = set(existing_chunks["ids"])

    # Generate IDs for the new chunks
    ids = [
        f"{document_id}_chunk_{i}"
        for i in range(len(all_chunks))
    ]

    new_ids = set(ids)

    documents = [
        chunk["text"] for chunk in all_chunks
    ]

    metadatas = [
        {
            **metadata,
            "document_id": document_id,
            "document_name": document_name
        }
        for metadata in chunk_metadata
    ]

    # Insert or update the new chunks
    collection.upsert(
        ids=ids,
        embeddings=embeddings_array.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    # Remove chunks that no longer exist in the new version
    stale_ids = existing_ids - new_ids

    if stale_ids:
        collection.delete(ids=list(stale_ids))

    print(
        f"Collection contains {collection.count()} chunks"
    )


def list_collection_names():
    return sorted(collection.name for collection in client.list_collections())
