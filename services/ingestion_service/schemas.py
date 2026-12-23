from pydantic import BaseModel, Field, field_validator, model_validator


class IngestionRequest(BaseModel):
    document_id: str = Field(min_length=1, pattern=r"^[^/]+$")
    collection_name: str = Field(min_length=1)
    strategy: str = "fixed_token"
    chunk_size: int = Field(default=512, gt=0)
    overlap: int = Field(default=100, ge=0)
    target_words: int = Field(default=400, gt=0)
    min_words: int = Field(default=100, gt=0)

    @field_validator("document_id", "collection_name", "strategy", mode="before")
    @classmethod
    def validate_non_empty_strings(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Value cannot be empty")
        return value

    @field_validator("min_words")
    @classmethod
    def validate_min_words(cls, value, info):
        target_words = info.data.get("target_words")

        if target_words is not None and value > target_words:
            raise ValueError(
                "min_words cannot be greater than target_words"
            )

        return value

    @model_validator(mode="after")
    def validate_chunk_configuration(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(
                "overlap must be smaller than chunk_size"
            )

        return self

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, value):
        supported_strategies = {"fixed_token", "sentence"}

        if value not in supported_strategies:
            raise ValueError(
                f"Unsupported chunking strategy: {value}"
            )

        return value


class IngestionResponse(BaseModel):
    document_id: str
    document_name: str
    page_count: int
    chunk_count: int


class CollectionList(BaseModel):
    collections: list[str]


class DocumentSummary(BaseModel):
    document_id: str
    document_name: str
    chunk_count: int


class DocumentStats(DocumentSummary):
    indexed_page_count: int
    page_numbers: list[int]
    chunking_strategies: list[str]


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    deleted_chunks: int
    message: str
