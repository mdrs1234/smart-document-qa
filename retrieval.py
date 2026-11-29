import re

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

# split order: paragraph, sentence, line, word
SPLIT_LEVELS = [r"\n\s*\n", r"(?<=[.!?])\s+", r"\n", r"\s+"]
_model = None


def split_units(text, size, level=0):
    """Break text into pieces of at most `size` characters, using the biggest natural boundary first."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    if level == len(SPLIT_LEVELS):
        return [text[i:i + size] for i in range(0, len(text), size)]
    units = []
    for part in re.split(SPLIT_LEVELS[level], text):
        units.extend(split_units(part, size, level + 1))
    return units


def overlap_tail(units, overlap):
    tail = []

    for unit in reversed(units):
        if len(" ".join([unit] + tail)) > overlap:
            break
        tail.insert(0, unit)

    return tail


def chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    if not isinstance(text, str) or not text.strip():
        return []

    chunks, current = [], []
    for unit in split_units(text.replace("\x00", ""), chunk_size):
        unit = " ".join(unit.split())
        if current and len(" ".join(current + [unit])) > chunk_size:
            chunks.append(" ".join(current))
            current = overlap_tail(current, chunk_overlap)
            if len(" ".join(current + [unit])) > chunk_size:
                current = []
        current.append(unit)

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(records, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    chunks = []
    for record in records:
        pieces = chunk_text(record["text"], chunk_size, chunk_overlap)
        for index, piece in enumerate(pieces):
            chunks.append(
                {
                    "text": piece,
                    "source": record["source"],
                    "page": record.get("page"),
                    "chunk_index": index,
                }
            )
    return chunks


def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def create_embeddings(texts):
    vectors = get_embedding_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.astype("float32")


def build_index(chunks):
    if not chunks:
        raise ValueError("Cannot build an index without chunks")
    vectors = create_embeddings([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_chunks(question, index, chunks, top_k=3):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks do not match, rebuild the index")
    if index.ntotal == 0:
        return []

    query = create_embeddings([QUERY_PREFIX + question.strip()])
    scores, ids = index.search(query, min(top_k, index.ntotal))
    return [
        {**chunks[int(i)], "score": float(s)}
        for s, i in zip(scores[0], ids[0])
        if i >= 0
    ]
    
def select_within_budget(results, max_chars):
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    picked = []
    used = 0

    for result in results:
        text_length = len(result["text"])

        if picked and used + text_length > max_chars:
            continue

        picked.append(result)
        used += text_length

    return picked

def in_reading_order(chunks):
    return sorted(chunks, key=lambda c: (c["source"], c.get("page") or 0, c["chunk_index"]))