import pytest
from pydantic import ValidationError

from services.ingestion_service.schemas import IngestionRequest


def test_ingest_request_with_valid_data():
    request = IngestionRequest(
        document_id="scientific_method",
        collection_name="fixed_token_research_expanded",
        strategy="fixed_token",
        chunk_size=512,
        overlap=100,
        target_words=400,
        min_words=100
    )

    assert request.document_id == "scientific_method"
    assert request.collection_name == "fixed_token_research_expanded"
    assert request.strategy == "fixed_token"
    assert request.chunk_size == 512
    assert request.overlap == 100
    assert request.target_words == 400
    assert request.min_words == 100


def test_ingest_request_uses_default_values():
    request = IngestionRequest(
        document_id="scientific_method",
        collection_name="fixed_token_research_expanded",
    )

    assert request.chunk_size == 512
    assert request.overlap == 100
    assert request.target_words == 400
    assert request.min_words == 100
    assert request.strategy == "fixed_token"


@pytest.mark.parametrize("invalid_value", [0, -1])
def test_ingest_request_rejects_invalid_chunk_and_target(invalid_value):

    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name="fixed_token_research_expanded",
            strategy="fixed_token",
            chunk_size=invalid_value
        )
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name="fixed_token_research_expanded",
            strategy="fixed_token",
            target_words=invalid_value
        )

@pytest.mark.parametrize("invalid_value", [-1])
def test_ingest_request_rejects_invalid_overlap_minwords(invalid_value):


    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name="fixed_token_research_expanded",
            strategy="fixed_token",
            overlap=invalid_value
        )

    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name="fixed_token_research_expanded",
            strategy="fixed_token",
            min_words=invalid_value
        )


@pytest.mark.parametrize("whitespace", ["", " ", "   ", "\t\n"])
def test_ingestion_request_rejects_empty_or_whitespace_docid(whitespace):

    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id=whitespace,
            collection_name="fixed_token_research_expanded",
            strategy="fixed_token"
        )
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name=whitespace,
            strategy="fixed_token"
        )
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="scientific_method",
            collection_name="fixed_token_research_expanded",
            strategy=whitespace
        )


def test_ingestion_request_rejects_unsupported_strategy():
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="doc_001",
            collection_name="research",
            strategy="invalid_strategy"
        )


def test_ingestion_request_rejects_min_words_greater_than_target_words():
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="doc_001",
            collection_name="research",
            target_words=200,
            min_words=300
        )


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (100, 100),
        (100, 150)
    ]
)
def test_ingestion_request_rejects_invalid_overlap(chunk_size, overlap):
    with pytest.raises(ValidationError):
        IngestionRequest(
            document_id="doc_001",
            collection_name="research",
            chunk_size=chunk_size,
            overlap=overlap
        )


def test_ingestion_request_accepts_zero_overlap():
    request = IngestionRequest(
        document_id="doc_001",
        collection_name="research",
        overlap=0
    )

    assert request.overlap == 0


