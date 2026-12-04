import chromadb
from config import *

# Initialize ChromaDB client
db_path = CHROMA_PERSIST_DIRECTORY
client = chromadb.PersistentClient(path=db_path)


def create_collection():
    try:
        client.delete_collection(name="fixed_token_chunks")
        print("Deleted existing collection")
    except Exception:
        pass  # Collection didn't exist, that's fine

    # Create fresh collection
    collection = client.create_collection(
        name="fixed_token_chunks",
        metadata={
            "description": "20 arXiv papers chunked with fixed token windows",
            "chunking_strategy": "fixed_token_windows",
            "chunk_size": 512,
            "overlap": 100
        }
    )
    return collection


def insert_chunks(collection, all_chunks, embeddings_array, chunk_metadata):

    # Prepare data for insertion
    ids = [f"chunk_{i}" for i in range(len(all_chunks))]

    print(f"Inserting {len(all_chunks)} chunks into ChromaDB...")

    collection.add(
        ids=ids,
        embeddings=embeddings_array.tolist(),
        documents=all_chunks,
        metadatas=chunk_metadata
    )

    print(f"✓ Collection contains {collection.count()} chunks")
