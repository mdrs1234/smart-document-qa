# Smart Document QA

Upload a PDF or an image, ask questions about it, and get answers grounded in the document, with the source file and page for each citation. If the document does not contain the answer, the app says so instead of guessing. It can also summarise a document and handle follow-up questions.

**Live demo:** https://smart-document-app-jrhsxkgwvrpqphyfeafoax.streamlit.app/

> The demo sends the text of uploaded documents to the Gemini API. Do not upload sensitive documents. Files are processed in memory and are not stored by the app. The demo runs on a free Gemini quota, so it may show a "rate limited" message when the daily limit is used up.

## How it works

Upload (PDF or image) -> text extraction (PyMuPDF; Tesseract OCR for scanned pages and images) -> chunks of about 800 characters with 150 overlap, each keeping its source file and page -> embeddings (BAAI/bge-small-en-v1.5) -> temporary in-memory FAISS index -> the best-ranked chunks that fit a 24,000-character budget, put back in document order -> Gemini answers using only those passages -> the answer is shown with the cited passages.

Follow-up questions are first rewritten into standalone questions using the recent conversation, then searched like any other question.

Measures against unsupported answers (hallucination is reduced and measured, not eliminated):

- The prompt allows only the numbered passages and requires an exact refusal sentence when they are not enough.
- The answer's citation numbers are checked against the passages, and invalid ones are flagged.
- With no usable passages, the model is not called at all.
- The evaluation includes questions whose answers are absent from the document.

## Tech stack

Python, Streamlit, PyMuPDF, Tesseract (pytesseract), sentence-transformers, FAISS, Gemini API (google-genai).

## Run locally

```bash
git clone https://github.com/mdrs1234/smart-document-qa.git
cd smart-document-qa
python -m venv .venv
source .venv/bin/activate
brew install tesseract        # macOS; on Debian/Ubuntu: sudo apt install tesseract-ocr
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (never commit it):

```toml
GEMINI_API_KEY = "your-key-from-google-ai-studio"
GEMINI_MODEL = "gemini-2.5-flash"
```

Then run `streamlit run app.py`.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests cover retrieval, answer generation, question rewriting, summarisation and the evaluation code. The Gemini API is mocked, so they use no quota.

## Evaluation

`evaluation.py` measures retrieval and answers on a small, manually verified question set.

```bash
python evaluation.py data/eval_set.json                          # retrieval only, no API quota
python evaluation.py data/eval_set.json --answers --delay 20     # also generates answers with Gemini
python evaluation.py data/eval_set.json --separate-index         # one index per document instead of one shared index
```

A full run with answers needs about 17 Gemini calls (follow-up questions use two each), which is most of the free daily quota of 20 requests. The run stops cleanly if the quota is reached.

The dataset is a JSON file with the documents and questions. Each question has a type (direct, multi, confusable, absent or followup), whether it is answerable, the evidence phrases and pages that must be retrieved, and the facts the answer must contain. Follow-up questions carry a short conversation history and are rewritten into standalone questions before retrieval. The dataset in my runs is built on a private document, so it is not included.

Results on one resume (7 chunks) with 15 questions (11 answerable, 4 unanswerable). Retrieval covers all 15. Answers were judged for 14: the last follow-up question could not be judged because the daily Gemini quota ran out. This is a small sample and a first check, not a benchmark.

| Measure | Result |
|---|---|
| Recall@1 / @3 / @5 / @8 | 0.44 / 0.74 / 0.95 / 1.00 |
| Mean reciprocal rank | 0.73 |
| Answers correct | 14 of 14 judged |
| Unanswerable questions refused | 4 of 4 |
| False refusals | 0 |
| Answers without citation / with invalid citation | 0 / 0 |
| Generation time (mean, range) | 6.7 s (1.9 to 33.4 s, includes retried requests) |

Recall@8 is trivially 1.00 here because the document has only 7 chunks, so everything is sent to the model. Correctness is checked by string matching on required facts. Similarity scores of answerable (0.49 to 0.70) and unanswerable (0.44 to 0.54) questions overlap, so no score threshold is used; refusal relies on the prompt.

## Known limitations

- Questions that count or list items across a whole document depend on all the relevant text fitting in the character budget.
- At most 20 pages of a PDF are read.
- OCR quality depends on the image; photos without printed text are skipped.
- The Gemini free tier is limited to 5 requests per minute and 20 requests per day for the model used. Follow-up questions use two calls each, so the demo can show a "rate limited" message once the quota is used up.
- On Streamlit Community Cloud the app sleeps after 12 hours without visitors and runs under shared resource limits.

## Project structure

```
app.py                 Streamlit interface
config.py              shared settings (context budget)
document_processor.py  PDF text extraction and OCR
retrieval.py           chunking, embeddings, FAISS search
answer_generator.py    Gemini answers, citations, question rewriting, error statuses
summarizer.py          document summaries
evaluation.py          evaluation script
tests/                 automated tests
requirements.txt       Python dependencies
packages.txt           system packages (Tesseract)
```