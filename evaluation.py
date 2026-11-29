import argparse
import json
import logging
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from answer_generator import generate_answer, rewrite_question
from config import MAX_CONTEXT_CHARS
from document_processor import process_file
from retrieval import (
    MODEL_NAME,
    build_index,
    chunk_documents,
    get_embedding_model,
    in_reading_order,
    retrieve_chunks,
    select_within_budget,
)

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger(__name__)

KS = (1, 3, 5, 8)
TYPES = ("direct", "multi", "confusable", "absent", "followup")
STOP_STATUSES = {"rate_limited", "authentication_error", "configuration_error"}
TRANSIENT_STATUSES = {"network_error", "service_error"}
MAX_TRANSIENT_IN_A_ROW = 3
ERROR_STATUSES = STOP_STATUSES | TRANSIENT_STATUSES | {
    "generation_error", "safety_blocked", "invalid_input", "retrieval_error",
}


class LocalFile:
    def __init__(self, path):
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self.data = f.read()

    def getvalue(self):
        return self.data


def secret(name):
    try:
        import streamlit as st

        return st.secrets.get(name) or os.getenv(name)
    except Exception:
        return os.getenv(name)


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def normalize_source(source):
    return os.path.basename(str(source)).lower() if source else None


def evidence_groups(chunks):
    groups = defaultdict(list)
    for chunk in chunks:
        key = (normalize_source(chunk.get("source")), chunk.get("page"))
        groups[key].append(chunk.get("text", ""))
    return {key: norm(" ".join(texts)) for key, texts in groups.items()}


def evidence_found(chunks, evidence, default_source=None):
    if isinstance(evidence, str):
        evidence = {"text": evidence}
    if not isinstance(evidence, dict):
        return False
    needle = norm(evidence.get("text"))
    if not needle:
        return False
    page = evidence.get("page")
    source = evidence.get("source") or default_source
    for (group_source, group_page), text in evidence_groups(chunks).items():
        if source is not None and group_source != normalize_source(source):
            continue
        if page is not None and str(group_page) != str(page):
            continue
        if needle in text:
            return True
    return False


def evidence_recall(chunks, evidence, source=None):
    if not evidence:
        return None
    return sum(evidence_found(chunks, item, source) for item in evidence) / len(evidence)


def evidence_ranks(ranked, evidence, source=None):
    # finding evidence never gets harder as more chunks are added, so binary search works
    ranks = []
    for item in evidence or []:
        if not evidence_found(ranked, item, source):
            ranks.append(None)
            continue
        low, high = 1, len(ranked)
        while low < high:
            middle = (low + high) // 2
            if evidence_found(ranked[:middle], item, source):
                high = middle
            else:
                low = middle + 1
        ranks.append(low)
    return ranks


def reciprocal_rank(ranks):
    if not ranks:
        return None
    found = [rank for rank in ranks if rank is not None]
    return 1.0 / min(found) if found else 0.0


def relevant_chunk(chunk, evidence, source=None):
    return any(evidence_found([chunk], item, source) for item in evidence or [])


def precision_at_k(ranked, evidence, k, source=None):
    if not evidence:
        return None
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(relevant_chunk(chunk, evidence, source) for chunk in top) / len(top)


def hit_rate_at_k(ranked, evidence, k, source=None):
    if not evidence:
        return None
    return float(evidence_recall(ranked[:k], evidence, source) > 0)


def retrieval_metrics(ranked, evidence, source=None):
    ranks = evidence_ranks(ranked, evidence, source)
    return {
        "recall": {k: evidence_recall(ranked[:k], evidence, source) for k in KS},
        "precision": {k: precision_at_k(ranked, evidence, k, source) for k in KS},
        "hit_rate": {k: hit_rate_at_k(ranked, evidence, k, source) for k in KS},
        "evidence_ranks": ranks,
        "mrr": reciprocal_rank(ranks),
    }


def matches(answer, alternative):
    answer, alternative = str(answer or ""), str(alternative or "")
    if alternative.startswith("re:"):
        try:
            return re.search(alternative[3:], answer, re.IGNORECASE) is not None
        except re.error:
            return False
    return norm(alternative) in norm(answer)


def fact_coverage(answer, facts):
    if not facts:
        return None
    covered = sum(any(matches(answer, alt) for alt in group) for group in facts)
    return covered / len(facts)


def is_correct(answer, facts):
    return bool(facts) and fact_coverage(answer, facts) == 1.0


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def span(values):
    values = [v for v in values if v is not None]
    return (min(values), mean(values), max(values)) if values else None


def resolve_document_path(path, eval_directory):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Document path must be a non-empty string.")
    path = Path(path).expanduser()
    for candidate in (path, eval_directory / path):
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(f"Document not found: {path} (checked the current directory and {eval_directory})")


def validate_evidence(evidence, name):
    if not isinstance(evidence, list):
        raise ValueError(f"{name}: evidence must be a list.")
    for item in evidence:
        text = item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{name}: each evidence item needs text.")
        if isinstance(item, dict):
            if item.get("source") is not None and not isinstance(item["source"], str):
                raise ValueError(f"{name}: evidence source must be a string.")
            if item.get("page") is not None and not isinstance(item["page"], (str, int)):
                raise ValueError(f"{name}: evidence page must be a string or integer.")


def validate_facts(facts, name):
    if not isinstance(facts, list):
        raise ValueError(f"{name}: facts must be a list.")
    for group in facts:
        if not isinstance(group, list) or not group:
            raise ValueError(f"{name}: each fact group must be a non-empty list.")
        for alternative in group:
            if not isinstance(alternative, str) or not alternative.strip():
                raise ValueError(f"{name}: fact alternatives must be non-empty strings.")
            if alternative.startswith("re:"):
                try:
                    re.compile(alternative[3:])
                except re.error as exc:
                    raise ValueError(f"{name}: invalid regular expression: {exc}")


def validate_history(history, name):
    if not isinstance(history, list):
        raise ValueError(f"{name}: history must be a list.")
    for message in history:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            raise ValueError(f"{name}: each history entry needs a role of user or assistant.")
        if not isinstance(message.get("content"), str):
            raise ValueError(f"{name}: history content must be a string.")


def check_question(item, documents, ids):
    if not isinstance(item, dict):
        raise ValueError("Each question must be a dictionary.")
    name = item.get("id", "?")
    for key in ("id", "type", "question", "answerable"):
        if key not in item:
            raise ValueError(f"{name}: missing '{key}'.")
    if not isinstance(item["id"], str) or not item["id"].strip():
        raise ValueError("Question IDs must be non-empty strings.")
    if item["id"] in ids:
        raise ValueError(f"Duplicate question ID: {name}")
    if item["type"] not in TYPES:
        raise ValueError(f"{name}: invalid question type.")
    if not isinstance(item["question"], str) or not item["question"].strip():
        raise ValueError(f"{name}: question must be a non-empty string.")
    if not isinstance(item["answerable"], bool):
        raise ValueError(f"{name}: answerable must be true or false.")
    if item["type"] == "absent" and item["answerable"]:
        raise ValueError(f"{name}: absent questions must have answerable=false.")
    if item["type"] == "followup" and not item.get("history"):
        raise ValueError(f"{name}: followup questions require conversation history.")
    if item.get("standalone_question") is not None and not isinstance(item["standalone_question"], str):
        raise ValueError(f"{name}: standalone_question must be a string.")

    document = item.get("document")
    if document is not None and document not in documents:
        raise ValueError(f"{name}: document '{document}' is not listed in documents.")
    if document is None and len(documents) > 1:
        raise ValueError(f"{name}: document is required when several documents are supplied.")

    evidence, facts, history = item.get("evidence", []), item.get("facts", []), item.get("history", [])
    validate_evidence(evidence, name)
    validate_facts(facts, name)
    validate_history(history, name)
    if item["answerable"] and not evidence:
        raise ValueError(f"{name}: answerable questions need evidence.")
    if item["answerable"] and not facts:
        raise ValueError(f"{name}: answerable questions need facts.")


def load_eval_set(path):
    path = Path(path).expanduser().resolve()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list) or not isinstance(data.get("questions"), list):
        raise ValueError("The dataset must be an object with 'documents' and 'questions' lists.")
    if not data["documents"] or not data["questions"]:
        raise ValueError("The dataset needs at least one document and one question.")

    documents = {}
    for document in data["documents"]:
        resolved = resolve_document_path(document, path.parent)
        name = os.path.basename(resolved)
        if name in documents:
            raise ValueError(f"Duplicate document filename: {name}")
        documents[name] = resolved

    ids = set()
    for item in data["questions"]:
        check_question(item, documents, ids)
        ids.add(item["id"])
    data["_resolved_documents"] = documents
    return data


def prepare_corpus(paths, combined=True):
    started = time.perf_counter()
    get_embedding_model()
    model_load = time.perf_counter() - started

    started = time.perf_counter()
    records = {}
    for name, path in paths.items():
        print(f"Processing document: {name}")
        records[name] = process_file(LocalFile(path))
        if not records[name]:
            raise ValueError(f"No readable text found in {name}.")

    if combined:
        chunks = chunk_documents([r for recs in records.values() for r in recs])
        if not chunks:
            raise ValueError("No chunks were created.")
        corpus = {"chunks": chunks, "index": build_index(chunks)}
        corpora = {name: corpus for name in paths}
        total_chunks = len(chunks)
    else:
        corpora, total_chunks = {}, 0
        for name, recs in records.items():
            chunks = chunk_documents(recs)
            if not chunks:
                raise ValueError(f"No chunks were created from {name}.")
            corpora[name] = {"chunks": chunks, "index": build_index(chunks)}
            total_chunks += len(chunks)

    return corpora, model_load, time.perf_counter() - started, total_chunks


def evaluate(item, corpus, document, answers=False, api_key=None, model=None):
    chunks, question = corpus["chunks"], item["question"]
    evidence, history = item.get("evidence", []), item.get("history", [])

    # follow-ups are rewritten by the real rewriter with --answers,
    # and use the hand-written standalone question without it
    retrieval_question, rewrite_s = question, None
    if history:
        if answers:
            started = time.perf_counter()
            retrieval_question = rewrite_question(question, history, api_key, model)
            rewrite_s = time.perf_counter() - started
        else:
            retrieval_question = item.get("standalone_question") or question

    started = time.perf_counter()
    try:
        ranked = retrieve_chunks(retrieval_question, corpus["index"], chunks, top_k=len(chunks)) or []
    except Exception:
        log.exception("Retrieval failed for question %s", item["id"])
        return {
            "id": item["id"], "type": item["type"], "question": question,
            "answerable": item["answerable"], "status": "retrieval_error", "correct": None,
            "retrieval_s": time.perf_counter() - started,
        }
    retrieval_s = time.perf_counter() - started

    selected = in_reading_order(select_within_budget(ranked, MAX_CONTEXT_CHARS) or [])
    metrics = retrieval_metrics(ranked, evidence, document)
    row = {
        "id": item["id"],
        "type": item["type"],
        "difficulty": item.get("difficulty"),
        "document": document,
        "question": question,
        "standalone_question": item.get("standalone_question"),
        "retrieval_question": retrieval_question,
        "answerable": item["answerable"],
        "top_score": ranked[0]["score"] if ranked else None,
        "retrieved_chunks": len(ranked),
        "context_chunks": len(selected),
        "evidence_in_document": evidence_recall(chunks, evidence, document),
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "hit_rate": metrics["hit_rate"],
        "recall_app": evidence_recall(selected, evidence, document),
        "evidence_ranks": metrics["evidence_ranks"],
        "evidence_mrr": metrics["mrr"],
        "retrieval_s": retrieval_s,
        "rewrite_s": rewrite_s,
    }
    if not answers:
        return row

    started = time.perf_counter()
    result = generate_answer(retrieval_question, selected, api_key, model, total_chunks=len(chunks))
    generation_s = time.perf_counter() - started
    row.update(
        status=result["status"],
        answer=result["answer"],
        cited=result["cited"],
        invalid_citations=result["invalid_citations"],
        cited_text=[selected[n - 1]["text"] for n in result["cited"] if 1 <= n <= len(selected)],
        generation_s=generation_s,
        total_query_s=(rewrite_s or 0) + retrieval_s + generation_s,
    )

    if result["status"] == "answered":
        if item["answerable"]:
            row["fact_coverage"] = fact_coverage(result["answer"], item["facts"])
            row["correct"] = row["fact_coverage"] == 1.0
        else:
            row["correct"] = False
    elif result["status"] == "insufficient_evidence":
        row["correct"] = not item["answerable"]
    else:
        row["correct"] = None
    return row


def summarise(rows):
    answerable = [r for r in rows if r.get("answerable")]
    unanswerable = [r for r in rows if r.get("answerable") is False and "recall" in r]
    summary = {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall": {}, "precision": {}, "hit_rate": {},
    }

    for group in ("all",) + TYPES:
        subset = [r for r in answerable if "recall" in r and (group == "all" or r["type"] == group)]
        if not subset:
            continue
        for name in ("recall", "precision", "hit_rate"):
            summary[name][group] = {f"@{k}": mean([r[name][k] for r in subset]) for k in KS}
        summary["recall"][group]["app"] = mean([r["recall_app"] for r in subset])
        summary["recall"][group]["mrr"] = mean([r["evidence_mrr"] for r in subset])
        summary["recall"][group]["n"] = len(subset)

    summary["top_score"] = {
        "answerable": span([r.get("top_score") for r in answerable]),
        "unanswerable": span([r.get("top_score") for r in unanswerable]),
    }
    summary["retrieval_s"] = span([r.get("retrieval_s") for r in rows])
    summary["rewrite_s"] = span([r.get("rewrite_s") for r in rows])
    if not any("answer" in r for r in rows):
        return summary

    judged = [r for r in rows if isinstance(r.get("correct"), bool)]
    ans = [r for r in judged if r["answerable"]]
    absent = [r for r in judged if not r["answerable"]]
    answered = [r for r in rows if r.get("status") == "answered"]
    summary["answers"] = {
        "judged_questions": len(judged),
        "correct": sum(r["correct"] for r in judged),
        "answerable_correct": [sum(r["correct"] for r in ans), len(ans)],
        "unanswerable_refused": [sum(r["correct"] for r in absent), len(absent)],
        "false_refusals": sum(r.get("status") == "insufficient_evidence" for r in ans),
        "false_answers": sum(r.get("status") == "answered" for r in absent),
        "fact_coverage": mean([r.get("fact_coverage") for r in rows]),
        "answered_without_citation": sum(not r["cited"] for r in answered),
        "answers_with_invalid_citations": sum(bool(r["invalid_citations"]) for r in answered),
        "total_invalid_citations": sum(len(r["invalid_citations"]) for r in answered),
        "request_errors": sum(r.get("status") in ERROR_STATUSES for r in rows),
        "by_type": {
            t: {
                "correct": sum(r["correct"] for r in judged if r["type"] == t),
                "total": sum(1 for r in judged if r["type"] == t),
            }
            for t in TYPES
            if any(r["type"] == t for r in judged)
        },
    }
    summary["generation_s"] = span([r.get("generation_s") for r in rows])
    summary["total_query_s"] = span([r.get("total_query_s") for r in rows])
    return summary


def next_error_count(status, count):
    return count + 1 if status in TRANSIENT_STATUSES else 0


def should_stop(status, count):
    return status in STOP_STATUSES or count >= MAX_TRANSIENT_IN_A_ROW


def fmt(value, width=8, digits=2):
    return f"{'n/a':>{width}}" if value is None else f"{value:{width}.{digits}f}"


def print_metric_table(title, table):
    print(f"\n{title}")
    print(f"{'group':12}" + "".join(f"{'@' + str(k):>8}" for k in KS))
    for group, values in table.items():
        print(f"{group:12}" + "".join(fmt(values[f'@{k}']) for k in KS))


def print_report(rows, summary, timing):
    print(f"\n{'id':10}{'type':12}{'top':>8}" + "".join(f"{'R@' + str(k):>8}" for k in KS) + f"{'mrr':>8}{'app':>8}")
    for row in rows:
        if "recall" not in row:
            print(f"{row['id']:10}{row.get('type', ''):12}RETRIEVAL ERROR")
            continue
        line = f"{row['id']:10}{row['type']:12}{fmt(row['top_score'], digits=3)}"
        line += "".join(fmt(row["recall"][k]) for k in KS) + fmt(row["evidence_mrr"]) + fmt(row["recall_app"])
        print(line)
        if row["evidence_in_document"] is not None and row["evidence_in_document"] < 1:
            print(f"  WARNING {row['id']}: expected evidence was not fully found in the processed documents (check text, page and document)")

    print("\nRecall by question type (answerable questions)")
    print(f"{'group':12}{'n':>4}" + "".join(f"{'@' + str(k):>8}" for k in KS) + f"{'app':>8}{'mrr':>8}")
    for group, e in summary["recall"].items():
        print(f"{group:12}{e['n']:>4}" + "".join(fmt(e[f'@{k}']) for k in KS) + fmt(e["app"]) + fmt(e["mrr"]))
    print_metric_table("Precision@K (share of the top K chunks that hold evidence)", summary["precision"])
    print_metric_table("Hit rate@K (at least one evidence item in the top K)", summary["hit_rate"])
    print("app = chunks sent to Gemini under the character budget, mrr = 1 / rank of the first relevant chunk")

    scores = summary["top_score"]
    print("\nTop similarity score (min / mean / max)")
    for name, values in scores.items():
        if values:
            print(f"  {name:13}" + " / ".join(f"{v:.3f}" for v in values))
    if scores["answerable"] and scores["unanswerable"]:
        overlap = scores["unanswerable"][2] >= scores["answerable"][0]
        print("  ranges overlap: " + ("yes, a score cutoff alone cannot separate them" if overlap else "no"))

    if "answers" in summary:
        a = summary["answers"]
        print("\nAnswers")
        print(f"  correct: {a['correct']}/{a['judged_questions']}")
        print(f"  answerable correct: {a['answerable_correct'][0]}/{a['answerable_correct'][1]} (false refusals: {a['false_refusals']})")
        print(f"  unanswerable refused: {a['unanswerable_refused'][0]}/{a['unanswerable_refused'][1]} (answered anyway: {a['false_answers']})")
        print(f"  mean fact coverage of answered questions: {fmt(a['fact_coverage'], width=0)}")
        for name, v in a["by_type"].items():
            print(f"    {name:12}{v['correct']}/{v['total']}")
        print(f"  answers without citation: {a['answered_without_citation']}")
        print(f"  answers with invalid citations: {a['answers_with_invalid_citations']} ({a['total_invalid_citations']} invalid numbers)")
        print(f"  request errors, not judged: {a['request_errors']}")

    print("\nTiming (seconds)")
    print(f"  embedding model load {timing['model_load']:.1f}, document processing {timing['processing']:.1f}")
    for name in ("rewrite_s", "retrieval_s", "generation_s", "total_query_s"):
        if summary.get(name):
            low, avg, high = summary[name]
            print(f"  {name[:-2]:12}min {low:.2f}  mean {avg:.2f}  max {high:.2f}")
    print("  (rewrite covers follow-up questions only)")

    wrong = [r for r in rows if r.get("correct") is False]
    if wrong:
        print("\nFailures to review by hand")
        for r in wrong:
            print(f"  {r['id']} [{r.get('status', 'unknown')}] {r['question']}")
            if r["retrieval_question"] != r["question"]:
                print(f"    searched for: {r['retrieval_question']}")
            print(f"    answer: {r.get('answer', '')[:300]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the Smart Document QA pipeline.")
    parser.add_argument("eval_set", help="path to the evaluation JSON file")
    parser.add_argument("--answers", action="store_true", help="also generate answers with Gemini (uses quota)")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between Gemini calls")
    parser.add_argument("--out", default="data/eval_results.json")
    parser.add_argument("--separate-index", action="store_true", help="one index per document instead of one shared index")
    args = parser.parse_args(argv)
    if args.delay < 0:
        parser.error("--delay cannot be negative.")

    data = load_eval_set(args.eval_set)
    documents, questions = data["_resolved_documents"], data["questions"]
    combined = not args.separate_index
    print(f"Loaded {len(questions)} questions and {len(documents)} document(s). Index: {'combined' if combined else 'separate'}.")

    api_key, model = secret("GEMINI_API_KEY"), secret("GEMINI_MODEL")
    if args.answers and not (api_key and model):
        raise SystemExit("GEMINI_API_KEY and GEMINI_MODEL are required with --answers.")

    corpora, model_load, processing, total_chunks = prepare_corpus(documents, combined)
    print(f"Prepared {total_chunks} chunks from {len(documents)} document(s).")

    rows, errors_in_a_row = [], 0
    for position, item in enumerate(questions, start=1):
        document = item.get("document") or next(iter(documents))
        print(f"[{position}/{len(questions)}] {item['id']}: {item['question']}")
        row = evaluate(item, corpora[document], document, args.answers, api_key, model)
        rows.append(row)

        status = row.get("status") if args.answers or row.get("status") == "retrieval_error" else None
        if status:
            print(f"  {status}, correct: {row.get('correct')}")
        errors_in_a_row = next_error_count(status, errors_in_a_row)
        if should_stop(status, errors_in_a_row):
            print(f"Stopping after {status}" + (f" ({errors_in_a_row} in a row)." if status in TRANSIENT_STATUSES else "."))
            break
        if args.answers and args.delay > 0 and position < len(questions):
            time.sleep(args.delay)

    summary = summarise(rows)
    timing = {"model_load": model_load, "processing": processing}
    print_report(rows, summary, timing)

    report = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model if args.answers else None,
        "embedding_model": MODEL_NAME,
        "vector_index": "FAISS",
        "context_chars": MAX_CONTEXT_CHARS,
        "k_values": list(KS),
        "combined_index": combined,
        "chunks": total_chunks,
        "documents": list(documents),
        "questions_evaluated": len(rows),
        "questions_in_dataset": len(questions),
        "timing": timing,
        "summary": summary,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()