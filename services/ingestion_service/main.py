from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from services.ingestion_service.schemas import (IngestionRequest, IngestionResponse, CollectionList,
                                                DocumentSummary, DocumentStats, DeleteResponse)
from app.ingestion.ingestion_service import ingest_document
from app.database.chroma_db_ops import get_or_create_collection, get_collection, list_collection_names
from app.database.document_management import list_indexed_documents, get_document_stats, delete_document
from chromadb.errors import NotFoundError, InvalidArgumentError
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
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/documents/ingest", response_model=IngestionResponse)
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

        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller.")

        header = file.file.read(5)
        file.file.seek(0)  # rewind so the whole file gets copied
        if header and header != b"%PDF-":
            raise HTTPException(status_code=400, detail="File is not a valid PDF.")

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

    except InvalidArgumentError as error:
        raise HTTPException(status_code=400, detail=str(error))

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


@app.get("/documents", response_model=list[DocumentSummary])
def get_documents(collection_name: str):
    try:
        collection = get_collection(collection_name)

        return list_indexed_documents(collection)

    except NotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Collection not found."
        )

    except Exception:
        logger.exception("Error retrieving indexed documents")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while retrieving documents."
        )


@app.get("/documents/{document_id}", response_model=DocumentStats)
def get_document_details(document_id: str, collection_name: str):
    try:
        collection = get_collection(collection_name)

        document_stats = get_document_stats(
            collection,
            document_id
        )

        if document_stats is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        return document_stats

    except NotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Collection not found."
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Error retrieving document statistics")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while retrieving document statistics."
        )


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
def remove_document(document_id: str, collection_name: str):
    try:
        collection = get_collection(collection_name)

        result = delete_document(
            collection,
            document_id
        )

        if not result["deleted"]:
            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        return result

    except NotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Collection not found."
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Error deleting document")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while deleting the document."
        )


@app.get("/collections", response_model=CollectionList)
def get_collections():
    try:
        return {"collections": list_collection_names()}
    except Exception:
        logger.exception("Error listing collections")
        raise HTTPException(status_code=500, detail="Could not list collections.")
