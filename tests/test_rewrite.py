import pytest
from google.genai import errors, types

import answer_generator
from answer_generator import build_prompt, parse_citations, rewrite_question

HISTORY = [
    {"role": "user", "content": "How many projects are listed?"},
    {"role": "assistant", "content": "There are 3 projects [1]."},
]


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.prompts = []
        self.models = self

    def generate_content(self, **kwargs):
        self.prompts.append(kwargs["contents"])
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def use(monkeypatch, *outcomes):
    fake = FakeClient(outcomes)
    monkeypatch.setattr(answer_generator.genai, "Client", lambda **kwargs: fake)
    monkeypatch.setattr(answer_generator.time, "sleep", lambda seconds: None)
    return fake


def reply(text):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=types.FinishReason.STOP)]
    )


def test_citations_are_found_in_brackets():
    assert parse_citations("Revenue grew [1] and costs fell [2, 3], not [9].", 3) == ([1, 2, 3], [9])
    assert parse_citations("no citations", 3) == ([], [])


def test_rewrite_without_history_makes_no_call(monkeypatch):
    fake = use(monkeypatch, reply("unused"))
    assert rewrite_question("  What is his GPA? ", [], "key", "model") == "What is his GPA?"
    assert fake.prompts == []


def test_rewrite_returns_the_standalone_question(monkeypatch):
    fake = use(monkeypatch, reply('"What technologies does the second project use?"'))
    assert rewrite_question("What does it use?", HISTORY, "key", "model") == "What technologies does the second project use?"
    assert len(fake.prompts) == 1 and "There are 3 projects" in fake.prompts[0]


def test_rewrite_failure_falls_back_to_the_original(monkeypatch):
    error = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    use(monkeypatch, error)
    assert rewrite_question("What does it use?", HISTORY, "key", "model") == "What does it use?"


@pytest.mark.parametrize("bad", ["", "Here is the answer:\nIt uses Python.", "x" * 400])
def test_rewrite_rejects_empty_or_runaway_output(monkeypatch, bad):
    use(monkeypatch, reply(bad))
    assert rewrite_question("What does it use?", HISTORY, "key", "model") == "What does it use?"


def test_rewrite_needs_key_and_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake = use(monkeypatch, reply("unused"))
    assert rewrite_question("Q?", HISTORY, None, "model") == "Q?"
    assert rewrite_question("Q?", HISTORY, "key", None) == "Q?"
    assert fake.prompts == []


def test_rewrite_uses_only_recent_messages_and_truncates(monkeypatch):
    fake = use(monkeypatch, reply("Standalone question?"))
    history = [{"role": "user", "content": f"message {i} " + "x" * 3000} for i in range(12)]
    rewrite_question("And then?", history, "key", "model")
    prompt = fake.prompts[0]
    assert "message 3 " not in prompt and "message 4 " in prompt
    assert "x" * 1501 not in prompt


def test_prompt_header_for_the_whole_document():
    chunks = [{"text": "a", "source": "a.pdf", "page": 1}]
    assert "all 1 chunks" in build_prompt("Q?", chunks, total=1)


class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


def test_transport_errors_are_network_errors_whatever_the_library():
    from answer_generator import error_status

    assert error_status(ConnectError("no route")) == "network_error"
    assert error_status(TimeoutError("slow")) == "network_error"
    assert error_status(ValueError("other")) == "generation_error"