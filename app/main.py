from app.schemas import QARequest, QAResponse
from app.generation.qa_service import answer_question
from app.database.chroma_db_ops import get_or_create_collection
import logging
from fastapi import FastAPI, HTTPException

logger = logging.getLogger(__name__)
app = FastAPI(
    title="Document Q&A using RAG",
    description="A document question-answering API powered by RAG",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/qa", response_model=QAResponse)
def ask_question(request: QARequest):

    try:
        collection = get_or_create_collection(
            request.collection_name,
            {"source_data_type": "pdf",
             "chunking_strategy": "fixed token",
             "purpose": "extended dataset evaluation"}
        )
        print("Collection name:", collection.name)
        print("Collection count:", collection.count())
        print("Collection metadata:", collection.metadata)
        print("Document IDs:", request.document_id_list)

        result = answer_question(
            collection=collection,
            question=request.question,
            document_id_list=request.document_id_list,
            top_k=request.top_k
        )

        return result

    except Exception:
        logger.exception("Error processing QA request")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question."
        )
