import hashlib
import logging
import os

import streamlit as st

from answer_generator import NO_ANSWER, generate_answer, rewrite_question
from config import MAX_CONTEXT_CHARS
from document_processor import MAX_PAGES, process_file
from retrieval import (
    build_index,
    chunk_documents,
    in_reading_order,
    retrieve_chunks,
    select_within_budget,
)
from summarizer import summarise_document

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

ALLOWED_TYPES = ["pdf", "png", "jpg", "jpeg"]
MAX_FILES = 4


MESSAGES = {
    "invalid_input": ("warning", "Please enter a question."),
    "rate_limited": ("warning", "The Gemini usage limit was reached. Wait a minute and try again. If it keeps happening, the free daily quota may be used up."),
    "authentication_error": ("error", "Gemini authentication failed. Check the API key in the secrets."),
    "configuration_error": ("error", "The Gemini API key or model is missing or invalid. Check the secrets."),
    "network_error": ("warning", "Could not connect to Gemini. Check the connection and try again."),
    "service_error": ("warning", "The Gemini service is temporarily unavailable. Please try again shortly."),
    "safety_blocked": ("warning", "Gemini blocked this response for safety reasons."),
    "retrieval_error": ("error", "Could not search the documents. Please try again."),
    "generation_error": ("error", "Something went wrong while generating the response. Please try again."),
    "empty_document": ("warning", "No readable text was found in the uploaded documents."),
    "too_large": ("warning", "This document is too large to summarise. Try a smaller document."),
}


def setting(name):
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value if value is not None else os.getenv(name)


def plain(text):
    return text.replace("$", r"\$")


def where(chunk):
    page = chunk.get("page")
    return f"Page {page}" if page is not None else "Page unavailable"


GEMINI_API_KEY = setting("GEMINI_API_KEY")
GEMINI_MODEL = setting("GEMINI_MODEL")

MIN_RELEVANCE_SCORE = setting("MIN_RELEVANCE_SCORE")
if MIN_RELEVANCE_SCORE in (None, ""):
    MIN_RELEVANCE_SCORE = None
else:
    try:
        MIN_RELEVANCE_SCORE = float(MIN_RELEVANCE_SCORE)
        if not -1.0 <= MIN_RELEVANCE_SCORE <= 1.0:
            raise ValueError
    except ValueError:
        st.error("MIN_RELEVANCE_SCORE must be a number between -1 and 1.")
        st.stop()

st.set_page_config(page_title="Smart Document QA", page_icon="📄", layout="wide")
st.title("Smart Document QA")
st.write(
    "Upload PDFs or images and ask questions about their contents. "
    "The application extracts text, retrieves relevant passages, "
    "generates evidence-grounded answers, and summarises documents."
)
st.caption(
    "Uploaded text is sent to the Gemini API to generate answers. "
    "Do not upload sensitive documents."
)

for key, default in (
    ("messages", []), ("file_key", None), ("chunks", []), ("records", []),
    ("notes", []), ("index", None), ("summary_result", None),
):
    st.session_state.setdefault(key, default)


def process_uploads(files):
    records, chunks, notes = [], [], []
    progress = st.progress(0, text="Processing documents...")
    for position, file in enumerate(files, start=1):
        try:
            pages = process_file(file)
            if not pages:
                notes.append(f"No readable text found in {file.name}.")
            else:
                records.extend(pages)
                chunks.extend(chunk_documents(pages))
                notes.append(f"{file.name}: extracted {len(pages)} page/image record(s).")
                if pages[-1]["page"] == MAX_PAGES:
                    notes.append(f"{file.name}: only the first {MAX_PAGES} pages are read.")
        except Exception:
            log.exception("Failed to process uploaded file: %s", file.name)
            notes.append(f"Could not process {file.name}. Check that the file is valid and try again.")
        progress.progress(position / len(files), text=f"Processed {position} of {len(files)} file(s)")
    progress.empty()

    try:
        index = build_index(chunks) if chunks else None
    except Exception:
        log.exception("Failed to build the document index")
        index = None
        notes.append("Could not create the search index. Please try uploading your documents again.")
    return records, chunks, notes, index


def answer_question(question):
    chunks = st.session_state.chunks
    try:
        ranked = retrieve_chunks(question, st.session_state.index, chunks, top_k=len(chunks))
        retrieved = in_reading_order(select_within_budget(ranked, MAX_CONTEXT_CHARS))
    except Exception:
        log.exception("Document retrieval failed")
        return {"status": "retrieval_error", "answer": "", "retrieved": [], "cited": [], "invalid_citations": []}

    if not retrieved:
        return {"status": "insufficient_evidence", "answer": NO_ANSWER, "retrieved": [], "cited": [], "invalid_citations": []}

    if MIN_RELEVANCE_SCORE is not None and max(c["score"] for c in retrieved) < MIN_RELEVANCE_SCORE:
        return {
            "status": "insufficient_evidence",
            "answer": "No sufficiently relevant passages were found in the uploaded documents. "
                      "Try rephrasing your question or uploading a more relevant document.",
            "retrieved": retrieved, "cited": [], "invalid_citations": [],
        }

    with st.spinner("Generating an evidence-based answer..."):
        result = generate_answer(question, retrieved, GEMINI_API_KEY, GEMINI_MODEL, total_chunks=len(chunks))
    return {**result, "retrieved": retrieved}


def show_result(result):
    status = result["status"]
    retrieved = result.get("retrieved", [])

    if status == "answered":
        st.markdown(plain(result["answer"]))
        if result.get("invalid_citations"):
            st.warning("Some citation numbers do not match the retrieved passages. Please verify them.")
    elif status == "insufficient_evidence":
        st.info(result.get("answer") or NO_ANSWER)
    else:
        level, text = MESSAGES.get(status, MESSAGES["generation_error"])
        getattr(st, level)(text)

    cited = [n for n in result.get("cited", []) if 1 <= n <= len(retrieved)]
    if status == "answered" and cited:
        with st.expander("Cited sources"):
            for n in cited:
                chunk = retrieved[n - 1]
                st.markdown(f"**[{n}] {chunk.get('source', 'Unknown source')} · {where(chunk)}**")
                st.text(chunk["text"])

    if retrieved:
        with st.expander("Inspect retrieved passages and scores"):
            st.caption(
                "Similarity scores indicate embedding similarity. "
                "They do not prove that a passage supports an answer."
            )
            for position, chunk in enumerate(retrieved, start=1):
                st.markdown(
                    f"**{position}. {chunk.get('source', 'Unknown source')} · {where(chunk)} · score {chunk['score']:.3f}**"
                )
                st.text(chunk["text"])


files = st.file_uploader(
    "Upload PDFs or images",
    type=ALLOWED_TYPES,
    accept_multiple_files=True,
    help="Upload up to four PDF, PNG, JPG, or JPEG files.",
)

if not files:
    st.info("Upload at least one document to get started.")
elif len(files) > MAX_FILES:
    st.error(f"Please upload at most {MAX_FILES} files.")
    files = []

if files:
    file_key = tuple((f.name, f.size, hashlib.sha256(f.getvalue()).hexdigest()) for f in files)
    if st.session_state.file_key != file_key:
        records, chunks, notes, index = process_uploads(files)
        st.session_state.update(
            file_key=file_key, records=records, chunks=chunks, notes=notes, index=index,
            messages=[], summary_result=None,
        )

    st.subheader("Document processing")
    for note in st.session_state.notes:
        st.write(note)
    if st.session_state.index is None:
        st.warning(
            "No searchable text is available. "
            "Try uploading a clearer image or a PDF containing readable text."
        )
    else:
        st.success(f"Ready to search {len(st.session_state.chunks)} text chunk(s).")

if MIN_RELEVANCE_SCORE is not None:
    st.caption(f"Minimum retrieval similarity score: {MIN_RELEVANCE_SCORE:.3f}.")

st.divider()
st.subheader("Summary")
style = st.radio("Summary length", ["brief", "detailed"], horizontal=True, key="summary_style")

if st.button("Summarise document", key="summarise_document_button"):
    if not files:
        st.warning("Please upload a document first.")
    elif not st.session_state.records:
        st.warning(MESSAGES["empty_document"][1])
    else:
        bar = st.progress(0)
        try:
            st.session_state.summary_result = summarise_document(
                st.session_state.records,
                api_key=GEMINI_API_KEY,
                model=GEMINI_MODEL,
                style=style,
                on_progress=lambda done, total: bar.progress(min(done / total, 1.0) if total else 0.0),
            )
        except Exception:
            log.exception("Unexpected document summarisation failure")
            st.session_state.summary_result = {"status": "generation_error", "summary": "", "batch_count": 0}
        finally:
            bar.empty()

summary = st.session_state.summary_result
if summary:
    if summary.get("status") == "success":
        st.markdown("### Document Summary")
        st.markdown(plain(summary["summary"]))
        st.caption(f"Summary generated from {summary.get('batch_count', 0)} text batch(es).")
    else:
        level, text = MESSAGES.get(summary.get("status"), MESSAGES["generation_error"])
        getattr(st, level)(text)

st.divider()
st.subheader("Chat with your documents")
st.caption(
    "Ask questions and continue the conversation using follow-up questions. "
    "The assistant uses your previous messages to understand context."
)

for message in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(plain(message["question"]))
    with st.chat_message("assistant"):
        show_result(message["result"])

with st.bottom:
    button_column, input_column = st.columns([1, 10])
    with input_column:
        question = st.chat_input("Ask a question about your documents...", key="chat_input", width="stretch")
    with button_column:
        if st.button(":red[＋ New Chat]", key="new_chat_button", help="Start a new chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

if question and question.strip():
    if not files:
        st.warning("Please upload a document first using the upload button above.")
    elif st.session_state.index is None:
        st.warning("No searchable text is available. Please upload a document containing readable text.")
    else:
        history = []
        for message in st.session_state.messages:
            history.append({"role": "user", "content": message["question"]})
            history.append({"role": "assistant", "content": message["result"].get("answer", "")})

        with st.spinner("Understanding your question..."):
            rewritten = rewrite_question(question, history, GEMINI_API_KEY, GEMINI_MODEL)
        log.info("Question received (%s characters), rewritten: %s", len(question), rewritten != question.strip())

        with st.spinner("Searching your documents..."):
            result = answer_question(rewritten)

        st.session_state.messages.append({"question": question, "rewritten_question": rewritten, "result": result})
        st.rerun()