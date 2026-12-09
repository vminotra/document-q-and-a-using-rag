import pytest

from app.generation.prompt_builder import (
    build_prompt,
    SYSTEM_PROMPT
)


def test_build_prompt_with_valid_inputs():
    question = "What does the AMF do?"
    context = (
        "Document: 5G_Architecture.pdf\n"
        "Page: 1\n"
        "The AMF handles access and mobility management."
    )

    result = build_prompt(question, context)

    assert result["system_prompt"] == SYSTEM_PROMPT.strip()
    assert question in result["user_prompt"]
    assert context in result["user_prompt"]


def test_build_prompt_with_empty_question():
    with pytest.raises(ValueError):
        build_prompt("", "Some context")


def test_build_prompt_with_whitespace_question():
    with pytest.raises(ValueError):
        build_prompt("   ", "Some context")


def test_build_prompt_with_empty_context():
    with pytest.raises(ValueError):
        build_prompt("What does the AMF do?", "")


def test_build_prompt_with_whitespace_context():
    with pytest.raises(ValueError):
        build_prompt("What does the AMF do?", "   ")


def test_system_prompt_contains_source_citation_instruction():
    assert "[Source: document_name, Page: page_number]" in SYSTEM_PROMPT


def test_system_prompt_restricts_answers_to_context():
    assert "only information explicitly available" in SYSTEM_PROMPT
