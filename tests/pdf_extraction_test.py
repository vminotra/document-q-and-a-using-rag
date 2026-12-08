import pymupdf
import pytest

from app.ingestion.pdf_extraction import extract_pdf_text
from app.ingestion.chunk_adapter import chunk_pdf_pages
from app.ingestion.embed import generate_chunk_embeddings, generate_query_embedding
from app.database.chroma_db_ops import get_or_create_collection, insert_chunks, reset_collection
# from app.retrieval.retriever import retrieve_relevant_chunks
from app.database.document_management import delete_document, list_indexed_documents


def create_sample_pdf(pdf_path):
    """Create a simple PDF for testing."""

    document = pymupdf.open()

    page = document.new_page()

    page.insert_text(
        (72, 72),
        "This is a sample technical document."
    )

    page.insert_text(
        (72, 100),
        "It contains information about network architecture."
    )

    document.save(pdf_path)
    document.close()


def test_extract_pdf_text_successfully(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    create_sample_pdf(pdf_path)

    result = extract_pdf_text(pdf_path)

    assert result["document_name"] == "sample.pdf"
    assert result["page_count"] == 1

    assert len(result["pages"]) == 1

    assert "network architecture" in (
        result["pages"][0]["text"]
    )

    assert result["pages"][0]["page_number"] == 1


def test_extract_pdf_file_not_found():

    with pytest.raises(FileNotFoundError):
        extract_pdf_text("missing.pdf")


def test_extract_non_pdf_file(tmp_path):

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a PDF")

    with pytest.raises(ValueError):
        extract_pdf_text(file_path)


def test_extract_empty_pdf_page(tmp_path):

    pdf_path = tmp_path / "empty.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    result = extract_pdf_text(pdf_path)

    assert result["page_count"] == 1
    assert result["pages"][0]["has_text"] is False


def test_ingest_pdf(tmp_path):

    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    pdf_text = extract_pdf_text(pdf_path)
    all_chunks = chunk_pdf_pages(pdf_text["pages"])
    chunk_text = []
    for chunk in all_chunks:
        chunk_text.append(chunk["text"])

    doc_embeddings = generate_chunk_embeddings(chunk_text)
    query = "what kind of info is in this doc"
    query_embedding = generate_query_embedding(query)

    print("Doc embeddings: ", len(doc_embeddings[0]))
    print("Query embeddings: ", len(query_embedding))

    assert len(doc_embeddings[0]) == len(query_embedding)


def test_delete_document():

    pdf_path = "C:\\Users\\vik20\\Desktop\\rag-project\\rag-project-repo\\sample-paper.pdf"
    pdf_path2 = "C:\\Users\\vik20\\Desktop\\rag-project\\rag-project-repo\\sample-paper2.pdf"
    question = "what are the findings of the copper penny experiment"

    for ind, path in enumerate([pdf_path, pdf_path2]):
        pdf_text = extract_pdf_text(path)
        pdf_chunks = chunk_pdf_pages(pdf_text["pages"])
        chunk_text = []
        chunk_metadata = []
        for chunk in pdf_chunks:
            chunk_text.append(chunk["text"])
            chunk_metadata.append({"chunk_id": chunk["chunk_id"],
                                   "page_number": chunk["page_number"],
                                   "strategy": chunk["strategy"]})

        pdf_embeddings = generate_chunk_embeddings(chunk_text)
        # reset_collection("test-collection")
        collection = get_or_create_collection(collection_name="test-collection", metadata_dict={"type": "pdf"})
        insert_chunks(collection=collection,
                      document_id=f"test_doc_{ind}",
                      document_name=path.split("\\")[-1],
                      all_chunks=pdf_chunks,
                      embeddings_array=pdf_embeddings,
                      chunk_metadata=chunk_metadata)

    result = delete_document(
        collection,
        document_id="test_doc_1"
    )

    assert result["deleted"]
    assert result["message"] == "Document deleted successfully"

    result = delete_document(
        collection,
        document_id="unknown_document"
    )
    assert result["deleted"] is False
    assert result["message"] == "Document not found"
    documents = list_indexed_documents(collection)

    for document in documents:
        assert document["document_id"] != "test_doc_1"
        assert document["document_id"] == "test_doc_0"

    # results = retrieve_relevant_chunks(
    #     collection=collection,
    #     query=question,
    #     top_k=5,
    #     document_id_list=["test_doc_1", "test_doc_2"]
    # )
    #
    # for result in results:
    #     print("\nDocument id:", result["metadata"]["document_id"])
    #     print("Page:", result["metadata"]["page_number"])
    #     print("Distance:", result["distance"])
    #     print("Content:", result["text"][:500])

    # results = list_indexed_documents(collection)
    # print(results)

