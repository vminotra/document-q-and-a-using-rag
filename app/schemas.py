from pydantic import BaseModel, Field, field_validator


class QARequest(BaseModel):

    question: str = Field(min_length=1, max_length=2000)
    collection_name: str = Field(min_length=1)
    document_id_list: list[str] | None = None
    top_k: int = Field(default=5, gt=0, le=20)

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Question cannot be empty")
        return value

    @field_validator("question", "collection_name", mode="before")
    @classmethod
    def validate_non_empty_strings(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Value cannot be empty")
        return value

    @field_validator("collection_name", mode="before")
    @classmethod
    def validate_collection_name(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Value cannot be empty")
        return value

    @field_validator("document_id_list")
    @classmethod
    def empty_list_means_all(cls, value):
        return value or None


class Source(BaseModel):
    document_id: str | None = None
    document_name: str | None = None
    page_number: int | None = None
    chunk_id: str | None = None
    passages: list[str] = Field(default_factory=list)


class QAResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
