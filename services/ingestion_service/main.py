from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from services.ingestion_service.schemas import IngestionRequest
from app.ingestion.ingestion_service import ingest_document
from app.database.chroma_db_ops import get_or_create_collection
from typing import Annotated
import os
import shutil
import logging
import tempfile

app = FastAPI(
    title="Document Ingestion API",
    description="API for uploading, indexing and managing documents",
    version="1.0.0"
)
logger = logging.getLogger(__name__)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/documents/ingest")
def ingest_pdf(
    ingestion_request: Annotated[IngestionRequest, Form()],
    file: UploadFile = File(...),

):
    temp_file_path = None

    try:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported."
            )

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp_file:
            temp_file_path = temp_file.name
            shutil.copyfileobj(file.file, temp_file)

        if os.path.getsize(temp_file_path) == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        collection = get_or_create_collection(
            ingestion_request.collection_name,
            metadata_dict=None
        )

        result = ingest_document(
            pdf_path=temp_file_path,
            document_id=ingestion_request.document_id,
            collection=collection,
            strategy=ingestion_request.strategy,
            chunk_size=ingestion_request.chunk_size,
            overlap=ingestion_request.overlap,
            target_words=ingestion_request.target_words,
            min_words=ingestion_request.min_words
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception("Error processing PDF ingestion request")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the PDF."
        )

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

        file.file.close()
