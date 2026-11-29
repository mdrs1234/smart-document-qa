import pytest
from google.genai import errors, types

import summarizer
from summarizer import MAX_BATCHES, split_records, summarise_document

SMALL = [{"text": "Revenue grew 20 percent in 2025.", "source": "report.pdf", "page": 3}]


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
    monkeypatch.setattr(summarizer.genai, "Client", lambda **kwargs: fake)
    monkeypatch.setattr(summarizer.time, "sleep", lambda seconds: None)
    return fake


def reply(text):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=types.FinishReason.STOP)]
    )


def api_error(cls, code, status, message):
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


def big_records(count, chars=40000):
    return [{"text": "word " * (chars // 5), "source": "big.pdf", "page": n} for n in range(1, count + 1)]


def run(records=SMALL, **kwargs):
    return summarise_document(records, "key", "model", **kwargs)


def test_split_records_labels_every_piece_and_respects_size():
    records = [
        {"text": "word " * 30, "source": "a.pdf", "page": 7},
        {"text": "hello", "source": "p.png", "page": None},
    ]
    pieces = [p for batch in split_records(records, max_chars=100) for p in batch]
    assert all(len(p) <= 100 for p in pieces)
    assert pieces[0].startswith("[a.pdf, page 7]") and pieces[-1].startswith("[p.png, image]")
    assert all(p.startswith("[") for p in pieces)
    assert sum(p.count("word") for p in pieces) == 30


def test_empty_input_is_reported():
    assert run([])["status"] == "empty_document"
    assert run([{"text": "   ", "source": "a.pdf", "page": 1}])["status"] == "empty_document"


def test_unknown_style_rejected():
    with pytest.raises(ValueError):
        run(style="poem")


def test_single_batch_is_one_call_and_uses_the_style(monkeypatch):
    fake = use(monkeypatch, reply("- Revenue grew (page 3)"))
    result = run(style="brief")
    assert result["status"] == "success" and result["batch_count"] == 1
    assert len(fake.prompts) == 1 and "at most 5 bullet points" in fake.prompts[0]
    assert "[report.pdf, page 3]" in fake.prompts[0]


def test_several_batches_are_noted_then_combined(monkeypatch):
    fake = use(monkeypatch, reply("notes"))
    result = run(big_records(3), style="detailed")
    assert result["status"] == "success" and result["batch_count"] == 3
    assert len(fake.prompts) == 4
    assert "Notes on part 3" in fake.prompts[-1] and "detailed summary" in fake.prompts[-1]


def test_progress_is_reported(monkeypatch):
    use(monkeypatch, reply("notes"))
    steps = []
    run(big_records(3), on_progress=lambda done, total: steps.append((done, total)))
    assert steps == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_too_large_makes_no_api_call(monkeypatch):
    fake = use(monkeypatch, reply("notes"))
    result = run(big_records(MAX_BATCHES + 1, chars=59000))
    assert result["status"] == "too_large" and fake.prompts == []


def test_missing_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert summarise_document(SMALL)["status"] == "configuration_error"


@pytest.mark.parametrize(
    "error, status",
    [
        (api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED", "quota exceeded for project 123"), "rate_limited"),
        (api_error(errors.ClientError, 401, "UNAUTHENTICATED", "bad credentials"), "authentication_error"),
    ],
)
def test_errors_map_to_status_without_retry_or_raw_text(monkeypatch, error, status):
    fake = use(monkeypatch, error)
    result = run()
    assert result["status"] == status and len(fake.prompts) == 1
    assert "123" not in str(result)


def test_temporary_errors_retry_then_report(monkeypatch):
    error = api_error(errors.ServerError, 503, "UNAVAILABLE", "overloaded")
    fake = use(monkeypatch, error)
    assert run()["status"] == "service_error" and len(fake.prompts) == 3


def test_temporary_error_then_success(monkeypatch):
    error = api_error(errors.ServerError, 503, "UNAVAILABLE", "overloaded")
    fake = use(monkeypatch, error, reply("Summary"))
    assert run()["status"] == "success" and len(fake.prompts) == 2


def test_failure_midway_returns_no_partial_summary(monkeypatch):
    error = api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED", "quota")
    use(monkeypatch, reply("notes"), error)
    result = run(big_records(3))
    assert result["status"] == "rate_limited" and result["summary"] == ""


def test_safety_block_and_empty_reply(monkeypatch):
    blocked = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY)
    )
    use(monkeypatch, blocked)
    assert run()["status"] == "safety_blocked"
    use(monkeypatch, reply(""))
    assert run()["status"] == "generation_error"