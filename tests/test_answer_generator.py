import pytest
from google.genai import errors, types

import answer_generator
from answer_generator import NO_ANSWER, build_prompt, generate_answer, parse_citations

class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


class ReadTimeout(TransportError):
    pass

CHUNKS = [
    {"text": "Revenue was 500 crore.", "source": "report.pdf", "page": 12},
    {"text": "Text from a photo.", "source": "scan.png", "page": None},
]


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def use(monkeypatch, *outcomes):
    fake = FakeClient(outcomes)
    monkeypatch.setattr(answer_generator.genai, "Client", lambda **kwargs: fake)
    monkeypatch.setattr(answer_generator.time, "sleep", lambda seconds: None)
    return fake


def reply(text, finish=types.FinishReason.STOP):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=finish)]
    )


def api_error(cls, code, status, message):
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


def ask():
    return generate_answer("What was revenue?", CHUNKS, "key", "model")


def test_prompt_has_numbered_passages_and_metadata():
    prompt = build_prompt("What was revenue?", CHUNKS)
    assert "[1] (report.pdf, page 12)" in prompt
    assert "[2] (scan.png, image)" in prompt
    assert "Question: What was revenue?" in prompt


def test_parse_citations_splits_valid_and_invalid():
    assert parse_citations("A [1] and B [2, 3], not [9] or [0].", 3) == ([1, 2, 3], [0, 9])
    assert parse_citations("no citations here", 3) == ([], [])


def test_answered_with_citations(monkeypatch):
    use(monkeypatch, reply("Revenue was 500 crore [1]."))
    result = ask()
    assert result["status"] == "answered"
    assert result["cited"] == [1] and result["invalid_citations"] == []


def test_invalid_citation_is_flagged(monkeypatch):
    use(monkeypatch, reply("Revenue was 500 crore [1][7]."))
    result = ask()
    assert result["status"] == "answered"
    assert result["cited"] == [1] and result["invalid_citations"] == [7]


def test_insufficient_evidence(monkeypatch):
    use(monkeypatch, reply(NO_ANSWER))
    result = ask()
    assert result["status"] == "insufficient_evidence" and result["cited"] == []


def test_no_chunks_skips_the_api_call(monkeypatch):
    use(monkeypatch)
    result = generate_answer("Anything?", [], "key", "model")
    assert result["status"] == "insufficient_evidence"


def test_empty_question_is_invalid_input(monkeypatch):
    fake = use(monkeypatch)
    assert generate_answer("  ", CHUNKS, "key", "model")["status"] == "invalid_input"
    assert fake.calls == 0

def test_missing_key_or_model_is_a_configuration_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert generate_answer("Q?", CHUNKS, None, "model")["status"] == "configuration_error"
    assert generate_answer("Q?", CHUNKS, "key", None)["status"] == "configuration_error"


@pytest.mark.parametrize(
    "error, status",
    [
        (api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED", "quota exceeded"), "rate_limited"),
        (api_error(errors.ClientError, 401, "UNAUTHENTICATED", "bad credentials"), "authentication_error"),
        (api_error(errors.ClientError, 403, "PERMISSION_DENIED", "denied"), "authentication_error"),
        (api_error(errors.ClientError, 400, "INVALID_ARGUMENT", "API key not valid."), "authentication_error"),
        (api_error(errors.ClientError, 404, "NOT_FOUND", "model not found"), "configuration_error"),
        (api_error(errors.ClientError, 400, "INVALID_ARGUMENT", "bad request"), "generation_error"),
        (ValueError("unexpected"), "generation_error"),
    ],
)
def test_errors_map_to_status_without_retry(monkeypatch, error, status):
    fake = use(monkeypatch, error)
    assert ask()["status"] == status
    assert fake.calls == 1


@pytest.mark.parametrize(
    "error, status",
    [
        (api_error(errors.ServerError, 503, "UNAVAILABLE", "overloaded"), "service_error"),
        (ConnectError("no route"), "network_error"),
        (ReadTimeout("slow"), "network_error"),
    ],
)
def test_temporary_errors_retry_once_then_report(monkeypatch, error, status):
    fake = use(monkeypatch, error, error)
    assert ask()["status"] == status
    assert fake.calls == 2


def test_temporary_error_then_success(monkeypatch):
    fake = use(
        monkeypatch,
        api_error(errors.ServerError, 503, "UNAVAILABLE", "overloaded"),
        reply("Revenue was 500 crore [1]."),
    )
    assert ask()["status"] == "answered"
    assert fake.calls == 2


def test_safety_blocks(monkeypatch):
    blocked_prompt = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(
            block_reason=types.BlockedReason.SAFETY
        )
    )
    use(monkeypatch, blocked_prompt)
    assert ask()["status"] == "safety_blocked"
    use(monkeypatch, types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason=types.FinishReason.SAFETY)]
    ))
    assert ask()["status"] == "safety_blocked"


def test_empty_response_is_a_generation_error(monkeypatch):
    use(monkeypatch, reply(""))
    assert ask()["status"] == "generation_error"


def test_api_key_never_logged(monkeypatch, caplog):
    secret = "AIza-secret-key-123"
    use(monkeypatch, ValueError(f"request failed for key {secret}"))
    generate_answer("Q?", CHUNKS, secret, "model")
    assert secret not in caplog.text and "failed" in caplog.text
    
def test_prompt_header_says_how_much_of_the_document_is_shown():
    assert build_prompt("Q?", CHUNKS).startswith("Retrieved passages:\n\n")
    assert "2 of 7 chunks" in build_prompt("Q?", CHUNKS, total=7).splitlines()[0]
    assert "all 2 chunks" in build_prompt("Q?", CHUNKS, total=2).splitlines()[0]


def test_total_smaller_than_retrieved_is_rejected():
    with pytest.raises(ValueError):
        build_prompt("Q?", CHUNKS, total=1)


def test_inconsistent_total_becomes_a_generation_error(monkeypatch):
    fake = use(monkeypatch)
    result = generate_answer("Q?", CHUNKS, "key", "model", total_chunks=1)
    assert result["status"] == "generation_error" and fake.calls == 0