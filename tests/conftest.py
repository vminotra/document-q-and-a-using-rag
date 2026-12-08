import pytest
import chromadb


@pytest.fixture
def chroma_collection(tmp_path):
    """
    Create an isolated persistent ChromaDB collection
    for each test.
    """
    client = chromadb.PersistentClient(
        path=str(tmp_path / "test_chroma_db")
    )

    collection = client.get_or_create_collection(
        name="test_documents"
    )

    yield collection

    client.delete_collection("test_documents")
