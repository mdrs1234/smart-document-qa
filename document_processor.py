import io
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps

PDF_TYPES = {".pdf"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
MIN_CHARS = 20
MAX_PAGES = 20


def get_file_kind(filename):
    ext = Path(filename).suffix.lower()
    if ext in PDF_TYPES:
        return "pdf"
    if ext in IMAGE_TYPES:
        return "image"
    return "unsupported"


def ocr_image(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    return pytesseract.image_to_string(img).strip()


def extract_pdf(file):
    """Returns [{text, source, page}], using OCR on pages with little selectable text."""
    pages = []
    with pymupdf.open(stream=file.getvalue(), filetype="pdf") as pdf:
        for i, page in enumerate(pdf):
            if i >= MAX_PAGES:
                break
            text = page.get_text("text").strip()
            if len(text) < MIN_CHARS:
                pix = page.get_pixmap(dpi=200)
                with Image.open(io.BytesIO(pix.tobytes("png"))) as image:
                    text = ocr_image(image)
            if len(text) >= MIN_CHARS:
                pages.append({"text": text, "source": file.name, "page": i + 1})
    return pages


def extract_image(file):
    """Returns one record with page=None, or [] if OCR finds too little text."""
    with Image.open(io.BytesIO(file.getvalue())) as image:
        text = ocr_image(image)
    if len(text) < MIN_CHARS:
        return []
    return [{"text": text, "source": file.name, "page": None}]


def process_file(file):
    kind = get_file_kind(file.name)
    if kind == "pdf":
        return extract_pdf(file)
    if kind == "image":
        return extract_image(file)
    raise ValueError(f"Unsupported file type: {file.name}")