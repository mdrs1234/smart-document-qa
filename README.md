# Smart Document QA

A Streamlit app where you upload PDFs or images, ask questions about them, and get answers that cite the file and page they came from. If the document doesn't have the answer, it says so instead of guessing. It can also summarise a document and handle follow-up questions.

Live demo: https://smart-document-app-jrhsxkgwvrpqphyfeafoax.streamlit.app/

The demo sends the text of uploaded documents to the Gemini API, so please don't upload anything sensitive. Files are processed in memory and not stored. It runs on a free Gemini quota, so it may show a "rate limited" message once the daily limit is used up.

## How it works

1. Text is pulled out of each PDF with PyMuPDF. Scanned pages and images go through Tesseract OCR.
2. The text is split into chunks of about 800 characters (150 overlap), and each chunk keeps its file name and page number.
3. Chunks are embedded with `BAAI/bge-small-en-v1.5` and stored in a temporary FAISS index.
4. For a question, the best-matching chunks that fit a 24,000-character budget are picked and put back in document order.
5. Gemini answers using only those passages and cites them as [1], [2], and so on.

Follow-up questions are first rewritten into standalone questions using the recent chat, then searched the same way.

To cut down on made-up answers, the prompt only allows the numbered passages and requires a fixed refusal sentence when they aren't enough. Citation numbers in the answer are checked against the passages, and if no usable passages are found the model isn't called at all. This reduces hallucination but doesn't remove it, which is why the evaluation includes questions whose answers aren't in the document.

## Stack

Python, Streamlit, PyMuPDF, pytesseract, sentence-transformers, FAISS, Gemini API (google-genai).

## Run it locally

```bash
git clone https://github.com/mdrs1234/smart-document-qa.git
cd smart-document-qa
python -m venv .venv
source .venv/bin/activate
brew install tesseract
pip install -r requirements.txt
```

On Ubuntu, use `sudo apt install tesseract-ocr` instead of brew.

Add your Gemini API key to `.streamlit/secrets.toml` (it's already in `.gitignore`):

```toml
GEMINI_API_KEY = "..."
GEMINI_MODEL = "gemini-2.5-flash"
```

Then start the app:

```bash
streamlit run app.py
```

## Tests

```bash
pip install pytest
python -m pytest
```

The tests cover retrieval, answer generation, question rewriting, summarisation and the evaluation code. Gemini is mocked, so they use no quota.

## Evaluation

`evaluation.py` checks retrieval and answer quality against a hand-written question set.

```bash
python evaluation.py data/eval_set.json
python evaluation.py data/eval_set.json --answers --delay 20
python evaluation.py data/eval_set.json --separate-index
```

The first command only tests retrieval and uses no API calls. The second also generates answers with Gemini. The third builds one index per document instead of a shared one.

Each question in the dataset has a type (direct, multi, confusable, absent or followup), the evidence that should be retrieved, and the facts the answer must contain. Follow-ups include a short chat history. The dataset is built on a private resume, so it isn't in the repo.

I ran it on that one resume (7 chunks) with 15 questions: 11 answerable and 4 not. Retrieval was measured on all 15. Answers were judged for 14, because the daily Gemini quota ran out before the last follow-up question. A full run with answers takes about 17 calls, which is most of the free daily limit.

| Measure | Result |
|---|---|
| Recall@1 / @3 / @5 / @8 | 0.44 / 0.74 / 0.95 / 1.00 |
| Mean reciprocal rank | 0.73 |
| Answers correct | 14 of 14 judged |
| Unanswerable questions refused | 4 of 4 |
| False refusals | 0 |
| Answers without citation / with invalid citation | 0 / 0 |
| Generation time (mean, range) | 6.7 s (1.9 to 33.4 s, includes retried requests) |

It's a small sample from a single document, so treat it as a sanity check, not a benchmark. Recall@8 is 1.00 because the document only has 7 chunks, so everything gets sent to the model anyway. Correctness is checked by string matching on the required facts. Similarity scores for answerable (0.49 to 0.70) and unanswerable (0.44 to 0.54) questions overlap, so a score cutoff can't separate them and refusals rely on the prompt.

## Limitations

- Counting or listing questions across a whole document only work if all the relevant text fits in the character budget.
- Only the first 20 pages of a PDF are read.
- OCR quality depends on the image, and photos without printed text are skipped.
- The Gemini free tier allows 5 requests per minute and 20 per day for this model. Follow-up questions use two calls each, so the demo can hit the limit quickly.
- On Streamlit Community Cloud the app sleeps after a while without visitors and shares limited resources.

## Project layout

```
app.py                 Streamlit interface
config.py              context budget setting
document_processor.py  PDF text extraction and OCR
retrieval.py           chunking, embeddings, FAISS search
answer_generator.py    answers, citations, question rewriting, error handling
summarizer.py          document summaries
evaluation.py          evaluation script
tests/                 automated tests
requirements.txt       Python dependencies
packages.txt           system packages (Tesseract)
```