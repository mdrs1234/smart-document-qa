import json
import random

import pytest

import evaluation
from evaluation import (
    KS,
    check_question,
    evaluate,
    evidence_ranks,
    evidence_recall,
    fmt,
    hit_rate_at_k,
    is_correct,
    load_eval_set,
    matches,
    next_error_count,
    precision_at_k,
    reciprocal_rank,
    should_stop,
    summarise,
)

CHUNKS = [{"text": "GPA 3.9/4 at DePaul"}, {"text": "Built with  AWS\nBedrock"}]
PAGED = [
    {"text": "GPA 3.9/4", "source": "a.pdf", "page": 1},
    {"text": "GPA 3.3/4", "source": "a.pdf", "page": 2},
    {"text": "GPA 3.9/4", "source": "b.pdf", "page": 1},
]
HISTORY = [
    {"role": "user", "content": "Who runs the Boston office?"},
    {"role": "assistant", "content": "Carol runs it [1]."},
]
CORPUS = {
    "chunks": [{"text": "Carol built a FastAPI service", "source": "a.pdf", "page": 1, "chunk_index": 0, "score": 0.9}],
    "index": None,
}


def metric(value):
    return {k: value for k in KS}


def row(**kwargs):
    base = {
        "id": "q", "type": "direct", "answerable": True, "top_score": 0.5,
        "recall": metric(1.0), "precision": metric(1.0), "hit_rate": metric(1.0),
        "recall_app": 1.0, "evidence_mrr": 1.0, "retrieval_s": 0.1,
    }
    return {**base, **kwargs}


def question(**kwargs):
    base = {"id": "x", "type": "direct", "question": "q", "answerable": False, "document": "a.pdf"}
    return {**base, **kwargs}


def write_set(tmp_path, questions, documents=("a.pdf",)):
    for name in documents:
        (tmp_path / name).write_bytes(b"")
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"documents": list(documents), "questions": questions}))
    return path


def followup_item(**kwargs):
    base = {
        "id": "f", "type": "followup", "question": "What did she build?", "answerable": True,
        "history": HISTORY, "evidence": [{"text": "FastAPI", "page": 1}], "facts": [["FastAPI"]],
    }
    return {**base, **kwargs}


def test_recall_counts_the_evidence_phrases_found():
    assert evidence_recall(CHUNKS[:1], ["GPA 3.9/4", "AWS Bedrock"]) == 0.5
    assert evidence_recall(CHUNKS, ["GPA 3.9/4", "aws bedrock"]) == 1.0
    assert evidence_recall(CHUNKS, []) is None


def test_recall_checks_page_and_document():
    assert evidence_recall(PAGED, [{"text": "GPA 3.3/4", "page": 2}], "a.pdf") == 1.0
    assert evidence_recall(PAGED, [{"text": "GPA 3.3/4", "page": 1}], "a.pdf") == 0.0
    assert evidence_recall(PAGED[:2], [{"text": "GPA 3.9/4"}], "b.pdf") == 0.0
    assert evidence_recall(PAGED, [{"text": "GPA 3.9/4", "source": "b.pdf"}], "a.pdf") == 1.0


def test_evidence_can_span_neighbouring_chunks_on_one_page():
    chunks = [{"text": "built a RAG", "source": "a.pdf", "page": 1},
              {"text": "pipeline on AWS", "source": "a.pdf", "page": 1}]
    assert evidence_recall(chunks, [{"text": "RAG pipeline", "page": 1}], "a.pdf") == 1.0


def test_binary_search_ranks_match_a_plain_scan():
    random.seed(4)
    words = [f"w{i}" for i in range(60)]
    for _ in range(50):
        ranked = [{"text": " ".join(random.choices(words, k=6)), "source": "a.pdf", "page": random.choice([1, 2])}
                  for _ in range(random.randint(1, 25))]
        evidence = [{"text": " ".join(random.choices(words, k=2)), "page": random.choice([1, 2])} for _ in range(4)]
        expected = []
        for item in evidence:
            rank = None
            for position in range(1, len(ranked) + 1):
                if evidence_recall(ranked[:position], [item], "a.pdf") == 1.0:
                    rank = position
                    break
            expected.append(rank)
        assert evidence_ranks(ranked, evidence, "a.pdf") == expected


def test_reciprocal_rank():
    assert reciprocal_rank([]) is None
    assert reciprocal_rank([4, 2]) == 0.5
    assert reciprocal_rank([None]) == 0.0


def test_precision_divides_by_the_chunks_returned_and_hit_rate_is_binary():
    ranked = [{"text": "alpha beta", "source": "a.pdf", "page": 1}, {"text": "gamma", "source": "a.pdf", "page": 1}]
    evidence = [{"text": "alpha", "page": 1}]
    assert precision_at_k(ranked, evidence, 1, "a.pdf") == 1.0
    assert precision_at_k(ranked, evidence, 8, "a.pdf") == 0.5
    assert precision_at_k(ranked, [], 3) is None
    assert hit_rate_at_k(ranked, evidence, 1, "a.pdf") == 1.0
    assert hit_rate_at_k(ranked[1:], evidence, 1, "a.pdf") == 0.0


def test_matches_plain_text_and_regex():
    pattern = "re:\\b(3|three)\\b[^.\\n]{0,30}project"
    assert matches("The GPA was 3.9/4", "3.9")
    assert matches("There are three projects", pattern)
    assert not matches("There are 30 projects", pattern)


def test_is_correct_needs_every_fact():
    facts = [["NexAI"], ["MediQuery", "Medi Query"]]
    assert is_correct("NexAI and MediQuery", facts)
    assert not is_correct("Only NexAI", facts)


@pytest.mark.parametrize(
    "problem, message",
    [
        (question(answerable=True, facts=[["a"]]), "answerable questions need evidence"),
        (question(answerable=True, evidence=["e"]), "answerable questions need facts"),
        (question(type="weird"), "invalid question type"),
        (question(document="b.pdf"), "is not listed"),
        (question(answerable=True, evidence=[{"page": 1}], facts=[["a"]]), "needs text"),
        (question(answerable=True, evidence=["e"], facts=[["re:("]]), "invalid regular expression"),
        (question(type="absent", answerable=True, evidence=["e"], facts=[["a"]]), "answerable=false"),
        (question(type="followup"), "require conversation history"),
        (question(type="followup", history=[{"role": "system", "content": "x"}]), "role of user or assistant"),
        (question(standalone_question=5), "standalone_question must be a string"),
    ],
)
def test_eval_set_validation(tmp_path, problem, message):
    with pytest.raises(ValueError, match=message):
        load_eval_set(write_set(tmp_path, [problem]))


def test_a_question_must_be_a_dictionary():
    with pytest.raises(ValueError, match="must be a dictionary"):
        check_question("not a dict", {"a.pdf": "a.pdf"}, set())


def test_eval_set_needs_a_document_when_several_are_given(tmp_path):
    path = write_set(tmp_path, [question(document=None)], documents=("a.pdf", "b.pdf"))
    with pytest.raises(ValueError, match="document is required"):
        load_eval_set(path)


def test_eval_set_rejects_duplicate_ids_and_loads_a_good_set(tmp_path):
    with pytest.raises(ValueError, match="Duplicate question"):
        load_eval_set(write_set(tmp_path, [question(), question()]))
    good = followup_item(document="a.pdf", standalone_question="What did Carol build?")
    data = load_eval_set(write_set(tmp_path, [good]))
    assert list(data["_resolved_documents"]) == ["a.pdf"]


def test_followup_without_answers_uses_the_hand_written_standalone_question(monkeypatch):
    seen = {}

    def fake_retrieve(question, index, chunks, top_k):
        seen["question"] = question
        return chunks

    monkeypatch.setattr(evaluation, "retrieve_chunks", fake_retrieve)
    result = evaluate(followup_item(standalone_question="What did Carol build?"), CORPUS, "a.pdf")
    assert seen["question"] == "What did Carol build?"
    assert result["rewrite_s"] is None and result["recall"][1] == 1.0


def test_followup_with_answers_uses_the_rewriter_for_search_and_answer(monkeypatch):
    seen = {}

    def fake_retrieve(question, index, chunks, top_k):
        seen["retrieve"] = question
        return chunks

    def fake_generate(question, passages, *args, **kwargs):
        seen["generate"] = question
        return {"status": "answered", "answer": "A FastAPI service [1]", "cited": [1], "invalid_citations": []}

    monkeypatch.setattr(evaluation, "retrieve_chunks", fake_retrieve)
    monkeypatch.setattr(evaluation, "rewrite_question", lambda q, h, k, m: "Rewritten?")
    monkeypatch.setattr(evaluation, "generate_answer", fake_generate)
    result = evaluate(followup_item(standalone_question="Hand written?"), CORPUS, "a.pdf", answers=True, api_key="k", model="m")
    assert seen == {"retrieve": "Rewritten?", "generate": "Rewritten?"}
    assert result["retrieval_question"] == "Rewritten?" and result["standalone_question"] == "Hand written?"
    assert result["rewrite_s"] is not None and result["correct"] is True


def test_a_retrieval_failure_becomes_a_row_not_a_crash(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("index broken")

    monkeypatch.setattr(evaluation, "retrieve_chunks", boom)
    result = evaluate(followup_item(), CORPUS, "a.pdf")
    assert result["status"] == "retrieval_error" and result["correct"] is None
    summary = summarise([row(), result])
    assert summary["questions"] == 2 and "answers" not in summary


def test_summary_reports_score_ranges_correctness_and_abstention():
    rows = [
        row(id="a", answer="x [1]", status="answered", cited=[1], invalid_citations=[], correct=True,
            fact_coverage=1.0, generation_s=1.0, total_query_s=1.1),
        row(id="b", type="absent", answerable=False, top_score=0.4, recall=metric(None), precision=metric(None),
            hit_rate=metric(None), recall_app=None, evidence_mrr=None, answer="x", status="answered",
            cited=[], invalid_citations=[7, 8], correct=False, generation_s=1.0, total_query_s=1.1),
    ]
    summary = summarise(rows)
    answers = summary["answers"]
    assert answers["answerable_correct"] == [1, 1] and answers["unanswerable_refused"] == [0, 1]
    assert answers["false_answers"] == 1 and answers["answered_without_citation"] == 1
    assert answers["answers_with_invalid_citations"] == 1 and answers["total_invalid_citations"] == 2
    assert summary["precision"]["all"]["@1"] == 1.0 and summary["top_score"]["unanswerable"][2] == 0.4


def test_retrieval_only_summary_has_no_answer_section_and_rewrite_only_counts_followups():
    summary = summarise([row(), row(id="f", type="followup", rewrite_s=2.0)])
    assert "answers" not in summary and "generation_s" not in summary
    assert summary["rewrite_s"] == (2.0, 2.0, 2.0)
    assert summary["recall"]["followup"]["n"] == 1


def test_run_stops_after_quota_errors_or_three_transient_errors_in_a_row():
    assert should_stop("rate_limited", 0) and should_stop("authentication_error", 0)
    count = 0
    for _ in range(2):
        count = next_error_count("service_error", count)
    assert not should_stop("service_error", count)
    assert should_stop("network_error", next_error_count("network_error", count))
    assert next_error_count("answered", 2) == 0


def test_fmt_keeps_three_decimals_and_alignment():
    assert fmt(0.5143, digits=3) == "   0.514"
    assert fmt(None) == "     n/a"
    assert fmt(None, width=0) == "n/a" and fmt(0.666, width=0) == "0.67"