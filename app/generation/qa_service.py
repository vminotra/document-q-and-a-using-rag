from app.retrieval.retriever import retrieve_relevant_chunks
from app.generation.context_builder import build_context
from app.generation.prompt_builder import build_prompt
from app.generation.answer_generator import generate_answer
from app.retrieval.relevance_filter import filter_relevant_chunks

DISTANCE_THRESHOLD = 1.65


def answer_question(collection, question, document_id_list=None, top_k=5):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    results = retrieve_relevant_chunks(
        collection=collection,
        query=question,
        top_k=top_k,
        document_id_list=document_id_list
    )

    if not results:
        return {
            "question": question,
            "answer": (
                "The provided documentation does not contain "
                "enough information to answer the question"
            ),
            "sources": []
        }

    results_filtered_by_relevance = filter_relevant_chunks(results, DISTANCE_THRESHOLD)

    if not results_filtered_by_relevance:
        return {
            "question": question,
            "answer": (
                "The provided documentation does not contain "
                "enough information to answer the question"
            ),
            "sources": []
        }

    context = build_context(results_filtered_by_relevance)

    if not context.strip():
        return {
            "question": question,
            "answer": (
                "The provided documentation does not contain "
                "enough information to answer the question"
            ),
            "sources": []
        }

    prompt = build_prompt(question, context)

    answer = generate_answer(**prompt)

    sources_by_page = {}

    for chunk in results_filtered_by_relevance:
        metadata = chunk["metadata"]
        key = (metadata.get("document_id"), metadata.get("page_number"))

        source = sources_by_page.setdefault(key, {
            "document_id": metadata.get("document_id"),
            "document_name": metadata.get("document_name"),
            "page_number": metadata.get("page_number"),
            "chunk_id": chunk.get("chunk_id"),
            "passages": []
        })
        source["passages"].append(chunk["text"])

    return {
        "question": question,
        "answer": answer,
        "sources": list(sources_by_page.values())
    }
