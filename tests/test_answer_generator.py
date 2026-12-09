from types import SimpleNamespace
import pytest
from app.generation import answer_generator


class MockCohereClient:

    def __init__(self, response=None):
        self.response = response
        self.received_model = None
        self.received_messages = None

    def chat(self, model, messages):
        self.received_model = model
        self.received_messages = messages
        return self.response


@pytest.fixture
def mock_response():
    return SimpleNamespace(
        message=SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="text",
                    text="The AMF handles access and mobility management."
                )
            ]
        )
    )


def test_generate_answer(mock_response, monkeypatch):

    mock_client = MockCohereClient(mock_response)

    monkeypatch.setattr(
        answer_generator,
        "_get_client",
        lambda: mock_client
    )

    result = answer_generator.generate_answer(
        system_prompt="You are a technical assistant.",
        user_prompt="What does the AMF do?"
    )

    assert result == (
        "The AMF handles access and mobility management."
    )

    assert mock_client.received_messages[0]["role"] == "system"
    assert mock_client.received_messages[1]["role"] == "user"


def test_generate_answer_with_empty_system_prompt():

    with pytest.raises(ValueError):
        answer_generator.generate_answer(
            system_prompt="",
            user_prompt="What does the AMF do?"
        )


def test_generate_answer_with_empty_user_prompt():

    with pytest.raises(ValueError):
        answer_generator.generate_answer(
            system_prompt="You are a technical assistant.",
            user_prompt=""
        )


def test_generate_answer_with_empty_response(monkeypatch):

    empty_response = SimpleNamespace(
        message=SimpleNamespace(content=[])
    )

    mock_client = MockCohereClient(empty_response)

    monkeypatch.setattr(
        answer_generator,
        "_get_client",
        lambda: mock_client
    )

    with pytest.raises(ValueError, match="empty response"):
        answer_generator.generate_answer(
            system_prompt="You are a technical assistant.",
            user_prompt="What does the AMF do?"
        )


def test_generate_answer_with_whitespace_response(monkeypatch):

    empty_response = SimpleNamespace(
        message=SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="   ")
            ]
        )
    )

    mock_client = MockCohereClient(empty_response)

    monkeypatch.setattr(
        answer_generator,
        "_get_client",
        lambda: mock_client
    )

    with pytest.raises(ValueError, match="empty response"):
        answer_generator.generate_answer(
            system_prompt="You are a technical assistant.",
            user_prompt="What does the AMF do?"
        )
