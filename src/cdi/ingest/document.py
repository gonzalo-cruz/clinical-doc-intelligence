"""Optional PDF and scanned-image ingestion front-end (V2-09).

Discharge summaries arrive as text in the reference corpus, but a deployed
intake also receives PDFs and scans. This module turns raw uploaded bytes into
plain text plus the OCR confidence that produced it, without adding a heavy
mandatory dependency:

- **Text** is decoded as UTF-8.
- **PDFs** use ``pypdf`` when it is installed and otherwise fall back to a
  small pure-Python extractor for uncompressed and Flate-compressed content
  streams (enough for synthetic fixtures and simple generated PDFs). A PDF with
  an embedded image and an OCR text layer is reported as scanned, and a PDF with
  only an image is OCR'd with Tesseract when the binary is available.
- **Images** are OCR'd with Tesseract when the binary is available; the TSV
  confidence column gives the per-document OCR confidence.

The OCR confidence is passed to the template-free quality proxy so a low-
confidence scan is scored more cautiously than clean native text. Nothing here
calls a model or the network.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import zlib
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cdi.extract import Language
from cdi.ingest.segment import SegmentationError, segment_document


class IngestionError(RuntimeError):
    """An uploaded file cannot be turned into usable document text."""


class IngestFormat(StrEnum):
    """The container format of the submitted document."""

    TEXT = "text"
    PDF = "pdf"
    IMAGE = "image"


class IngestedDocument(BaseModel):
    """Plain text extracted from one uploaded file plus OCR provenance.

    Attributes:
        text: Extracted text, ready for extraction and evidence offsets.
        source_format: Container format (text, PDF or image).
        filename: Original filename when known.
        pages: Page count for a PDF, one for text or a single image.
        ocr_confidence: Mean OCR confidence in ``[0, 1]`` when the text came
            from an OCR text layer or image engine; ``None`` for native text.
        engine: Name of the extractor that produced the text.
        scanned: Whether the source carries an image/scan layer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    source_format: IngestFormat
    filename: str | None = None
    pages: int = Field(default=1, ge=1)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    engine: str
    scanned: bool = False

    @field_validator("text")
    @classmethod
    def _non_blank_text(cls, value: str) -> str:
        """Reject whitespace-only extractions before they reach extraction."""
        if not value.strip():
            raise ValueError("extracted document text is empty")
        return value


_PDF_MAGIC = b"%PDF-"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_GIF_MAGICS = (b"GIF87a", b"GIF89a")
_BMP_MAGIC = b"BM"
_TIFF_MAGICS = (b"II*\x00", b"MM\x00*")
_IMAGE_MAGICS = (_PNG_MAGIC, _JPEG_MAGIC, *_GIF_MAGICS, _BMP_MAGIC, *_TIFF_MAGICS)
_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
)
_PDF_EXTENSIONS = frozenset({".pdf"})
_TEXT_EXTENSIONS = frozenset({".txt", ".text", ".md"})
_OCR_CONFIDENCE_RE = re.compile(
    rb"/(?:CDI)?OCRConfidence\s*(?:\(\s*([0-9]*\.?[0-9]+)\s*\)|([0-9]*\.?[0-9]+))"
)
_IMAGE_SUBTYPE_RE = re.compile(rb"/Subtype\s*/Image\b")
_FILTER_RE = re.compile(rb"/Filter\s*(\[[^\]]*\]|/[A-Za-z0-9]+)")
_DCT_FILTER_RE = re.compile(rb"/DCTDecode\b")

_SPANISH_MARKERS = (
    "paciente",
    "informe de alta",
    "diagnóstico",
    "diagnosticos",
    "alergia",
    "tratamiento",
    "mujer",
    "hombre",
    "niega",
    "juicio clínico",
)
_ENGLISH_MARKERS = (
    "patient",
    "discharge summary",
    "diagnosis",
    "diagnoses",
    "allergy",
    "allergies",
    "treatment",
    "female",
    "male",
    "denies",
    "clinical impression",
)


def _looks_like_image(data: bytes) -> bool:
    """Return whether the magic bytes identify a supported image container."""
    return any(data.startswith(magic) for magic in _IMAGE_MAGICS)


def _detect_format(
    data: bytes,
    *,
    filename: str | None,
    content_type: str | None,
) -> IngestFormat:
    """Choose the container format from magic bytes, then type, then suffix."""
    if data.startswith(_PDF_MAGIC):
        return IngestFormat.PDF
    if _looks_like_image(data):
        return IngestFormat.IMAGE
    suffix = Path(filename or "").suffix.lower()
    if content_type == "application/pdf" or suffix in _PDF_EXTENSIONS:
        return IngestFormat.PDF
    if (content_type or "").startswith("image/") or suffix in _IMAGE_EXTENSIONS:
        return IngestFormat.IMAGE
    return IngestFormat.TEXT


def detect_language(text: str) -> Language:
    """Detect ES/EN from the rendered title or clinical marker words.

    The segmenter is exact for templated discharge summaries; prose notes such
    as the acceptance fixture have no title line, so a small marker count is
    the fallback. Spanish is the default for an uninformative note.
    """
    try:
        return segment_document(text).language
    except SegmentationError:
        pass
    folded = " ".join(text.casefold().split())
    spanish = sum(1 for marker in _SPANISH_MARKERS if marker in folded)
    english = sum(1 for marker in _ENGLISH_MARKERS if marker in folded)
    return Language.EN if english > spanish else Language.ES


def _decode_pdf_string(raw: bytes) -> str:
    """Decode a PDF string object (UTF-16 with BOM or WinAnsi/CP1252)."""
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _read_literal_string(data: bytes, start: int) -> tuple[bytes, int]:
    """Parse a PDF literal ``( ... )`` string starting at ``start``.

    Returns the decoded bytes and the index just past the closing parenthesis.
    Nested parentheses and PDF backslash escapes are handled.
    """
    out = bytearray()
    depth = 1
    index = start + 1
    escapes = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): 40,
        ord(")"): 41,
        ord("\\"): 92,
    }
    while index < len(data) and depth:
        char = data[index]
        if char == 0x5C:  # backslash escape
            index += 1
            if index >= len(data):
                break
            nxt = data[index]
            if nxt in escapes:
                out.append(escapes[nxt])
                index += 1
            elif 48 <= nxt <= 55:
                digits = bytearray()
                while index < len(data) and 48 <= data[index] <= 55:
                    digits.append(data[index])
                    index += 1
                    if len(digits) == 3:
                        break
                out.append(int(digits.decode("ascii"), 8) & 0xFF)
            elif nxt in (10, 13):
                index += 1
                if nxt == 13 and index < len(data) and data[index] == 10:
                    index += 1
            else:
                out.append(nxt)
                index += 1
            continue
        if char == 0x28:  # (
            depth += 1
            out.append(char)
        elif char == 0x29:  # )
            depth -= 1
            if depth:
                out.append(char)
        else:
            out.append(char)
        index += 1
    return bytes(out), index


def _iter_content_tokens(
    stream: bytes,
) -> list[tuple[str, Any]]:
    """Tokenize one PDF content stream into strings, numbers and operators."""
    tokens: list[tuple[str, Any]] = []
    index = 0
    length = len(stream)
    delimiters = b"()<>[]{}/%"
    whitespace = b" \t\r\n\f\x00"
    while index < length:
        char = stream[index]
        if char in whitespace:
            index += 1
            continue
        if char == 0x25:  # comment
            end = stream.find(b"\n", index)
            index = length if end < 0 else end + 1
            continue
        if char == 0x28:  # (
            raw, index = _read_literal_string(stream, index)
            tokens.append(("string", _decode_pdf_string(raw)))
            continue
        if char == 0x3C:  # < or <<
            if stream[index : index + 2] == b"<<":
                index += 2
                continue
            end = stream.find(b">", index + 1)
            if end < 0:
                break
            hex_bytes = re.sub(rb"\s+", b"", stream[index + 1 : end])
            if len(hex_bytes) % 2:
                hex_bytes += b"0"
            try:
                raw = bytes.fromhex(hex_bytes.decode("ascii"))
            except ValueError:
                raw = b""
            tokens.append(("string", _decode_pdf_string(raw)))
            index = end + 1
            continue
        if stream[index : index + 2] == b">>":
            index += 2
            continue
        if char == 0x5B:  # [
            tokens.append(("array_start", None))
            index += 1
            continue
        if char == 0x5D:  # ]
            tokens.append(("array_end", None))
            index += 1
            continue
        if char == 0x2F:  # /name
            index += 1
            start = index
            while index < length and stream[index] not in whitespace + delimiters:
                index += 1
            tokens.append(("name", stream[start:index].decode("latin-1")))
            continue
        if char in b"+-.0123456789":
            match = re.match(rb"[+-]?(?:\d+\.?\d*|\.\d+)", stream[index:])
            if match:
                tokens.append(("number", float(match.group(0))))
                index += len(match.group(0))
                continue
        start = index
        while index < length and stream[index] not in whitespace + delimiters:
            index += 1
        if index == start:
            index += 1
            continue
        tokens.append(
            ("operator", stream[start:index].decode("latin-1", errors="replace"))
        )
    return tokens


def _extract_content_stream_text(stream: bytes) -> str:
    """Extract text from one PDF content stream (``Tj``/``TJ``/line ops)."""
    operands: list[Any] = []
    array_stack: list[list[Any]] = []
    lines: list[str] = []
    current: list[str] = []

    def add(value: Any) -> None:
        if array_stack:
            array_stack[-1].append(value)
        else:
            operands.append(value)

    def flush_line() -> None:
        lines.append("".join(current))
        current.clear()

    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            out: list[str] = []
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, float) and item <= -120:
                    out.append(" ")
            return out
        return []

    for kind, value in _iter_content_tokens(stream):
        if kind == "array_start":
            array_stack.append([])
            continue
        if kind == "array_end":
            if array_stack:
                completed = array_stack.pop()
                add(completed)
            continue
        if kind != "operator":
            add(value)
            continue
        op = value
        if op in {"Tj", "TJ", "'", '"'}:
            if op in {"'", '"'}:
                flush_line()
            argument = operands[-1] if operands else None
            current.extend(strings(argument))
        elif op in {"Td", "TD", "T*", "Tm"}:
            if op in {"T*", "Tm"}:
                if current:
                    flush_line()
            elif (
                len(operands) >= 2
                and isinstance(operands[-1], float)
                and operands[-1] != 0.0
                and current
            ):
                flush_line()
        operands.clear()
    if current or not lines:
        flush_line()
    return "\n".join(lines)


def _pdf_streams(data: bytes) -> list[tuple[bytes, bytes]]:
    """Return ``(dictionary, raw_stream_bytes)`` pairs found in a PDF."""
    streams: list[tuple[bytes, bytes]] = []
    position = 0
    while True:
        index = data.find(b"stream", position)
        if index < 0:
            break
        header_end = index + len(b"stream")
        if data[header_end : header_end + 2] == b"\r\n":
            body_start = header_end + 2
        elif data[header_end : header_end + 1] in {b"\n", b"\r"}:
            body_start = header_end + 1
        else:
            position = header_end
            continue
        end = data.find(b"endstream", body_start)
        if end < 0:
            break
        object_marker = data.rfind(b"obj", max(0, index - 2000), index)
        dict_start = object_marker + 3 if object_marker >= 0 else max(0, index - 600)
        dictionary = data[dict_start:index]
        raw = data[body_start:end]
        if raw.endswith(b"\r\n"):
            raw = raw[:-2]
        elif raw.endswith((b"\n", b"\r")):
            raw = raw[:-1]
        streams.append((dictionary, raw))
        position = end + len(b"endstream")
    return streams


def _decode_stream(dictionary: bytes, raw: bytes) -> bytes | None:
    """Decode one stream; return ``None`` when it is an image/font payload."""
    if _IMAGE_SUBTYPE_RE.search(dictionary):
        return None
    filters = _FILTER_RE.search(dictionary)
    filter_text = filters.group(1) if filters else b""
    if b"DCTDecode" in filter_text or b"JPXDecode" in filter_text:
        return None
    if b"FlateDecode" in filter_text:
        try:
            return zlib.decompress(raw)
        except zlib.error:
            try:
                return zlib.decompress(raw + b"=\n")
            except zlib.error:
                return None
    if b"ASCIIHexDecode" in filter_text:
        cleaned = re.sub(rb"\s+", b"", raw).rstrip(b">")
        if len(cleaned) % 2:
            cleaned += b"0"
        try:
            return bytes.fromhex(cleaned.decode("ascii"))
        except ValueError:
            return None
    if filter_text:
        return None
    return raw


def _pdf_page_count(data: bytes) -> int:
    """Return the number of page objects declared in the PDF."""
    count = len(re.findall(rb"/Type\s*/Page\b", data))
    return max(1, count)


def _ocr_confidence_from_pdf(data: bytes) -> float | None:
    """Read an explicit OCR confidence marker embedded in synthetic PDFs."""
    match = _OCR_CONFIDENCE_RE.search(data)
    if match is None:
        return None
    raw = match.group(1) or match.group(2)
    try:
        value = float(raw.decode("ascii"))
    except (AttributeError, ValueError):
        return None
    return max(0.0, min(1.0, value))


def _ocr_with_tesseract(image_bytes: bytes, suffix: str) -> tuple[str, float]:
    """Run Tesseract over an image, returning text and mean word confidence."""
    binary = shutil.which("tesseract")
    if binary is None:
        raise IngestionError(
            "image OCR requires the tesseract binary; install it or upload text/PDF"
        )
    with tempfile.NamedTemporaryFile(suffix=suffix) as handle:
        handle.write(image_bytes)
        handle.flush()
        try:
            result = subprocess.run(
                [binary, handle.name, "stdout", "--psm", "6", "tsv"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise IngestionError(f"tesseract failed: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise IngestionError(f"tesseract failed: {detail}")
    line_words: dict[tuple[str, str, str, str], list[str]] = {}
    confidences: list[float] = []
    for index, row in enumerate(result.stdout.splitlines()):
        if index == 0:
            continue
        columns = row.split("\t")
        if len(columns) < 12:
            continue
        word = columns[11].strip()
        if not word:
            continue
        key = (columns[1], columns[2], columns[3], columns[4])
        line_words.setdefault(key, []).append(word)
        try:
            confidence = float(columns[10])
        except ValueError:
            continue
        if confidence >= 0:
            confidences.append(confidence / 100.0)
    text = "\n".join(" ".join(words) for words in line_words.values())
    if text:
        text += "\n"
    if not text.strip():
        raise IngestionError("tesseract produced no text for the image")
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return text, max(0.0, min(1.0, confidence))


def _extract_with_pypdf(data: bytes) -> IngestedDocument | None:
    """Use optional ``pypdf`` when installed; fall back on any parse failure."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception:  # optional backend falls back to the stdlib extractor
        return None
    text = "\n".join(pages)
    if not text.strip():
        return None
    scanned = bool(_IMAGE_SUBTYPE_RE.search(data))
    return IngestedDocument(
        text=text,
        source_format=IngestFormat.PDF,
        pages=max(1, len(reader.pages)),
        ocr_confidence=_ocr_confidence_from_pdf(data) if scanned else None,
        engine="pypdf",
        scanned=scanned,
    )


def _ingest_pdf(data: bytes, filename: str | None) -> IngestedDocument:
    """Extract text and OCR confidence from a text or scanned PDF."""
    if not data.startswith(_PDF_MAGIC):
        raise IngestionError("file does not start with a PDF header")
    if b"%%EOF" not in data[-2048:]:
        raise IngestionError("PDF is truncated (missing %%EOF)")
    optional = _extract_with_pypdf(data)
    if optional is not None:
        return optional.model_copy(update={"filename": filename})

    streams = _pdf_streams(data)
    text_parts: list[str] = []
    image_payloads: list[tuple[bytes, bytes]] = []
    for dictionary, raw in streams:
        if _IMAGE_SUBTYPE_RE.search(dictionary):
            image_payloads.append((dictionary, raw))
            continue
        decoded = _decode_stream(dictionary, raw)
        if decoded is None:
            continue
        # Font programs and other non-content streams produce no text tokens.
        if b"BT" not in decoded and b"Tj" not in decoded and b"TJ" not in decoded:
            continue
        extracted = _extract_content_stream_text(decoded).strip("\n")
        if extracted.strip():
            text_parts.append(extracted)
    text = "\n".join(text_parts)
    scanned = bool(image_payloads)
    if not text.strip():
        jpeg = next(
            (
                raw
                for dictionary, raw in image_payloads
                if _DCT_FILTER_RE.search(dictionary)
            ),
            None,
        )
        if jpeg is not None:
            text, confidence = _ocr_with_tesseract(jpeg, ".jpg")
            return IngestedDocument(
                text=text,
                source_format=IngestFormat.PDF,
                filename=filename,
                pages=_pdf_page_count(data),
                ocr_confidence=confidence,
                engine="tesseract",
                scanned=True,
            )
        if scanned:
            raise IngestionError(
                "PDF has no text layer and no OCR-able JPEG image; install "
                "pypdf/tesseract for richer scanned PDFs"
            )
        raise IngestionError("PDF contains no extractable text")
    return IngestedDocument(
        text=text,
        source_format=IngestFormat.PDF,
        filename=filename,
        pages=_pdf_page_count(data),
        ocr_confidence=_ocr_confidence_from_pdf(data) if scanned else None,
        engine="stdlib-pdf",
        scanned=scanned,
    )


def _ingest_image(data: bytes, filename: str | None) -> IngestedDocument:
    """OCR an image with Tesseract and return its mean confidence."""
    suffix = Path(filename or "").suffix.lower() or ".png"
    text, confidence = _ocr_with_tesseract(data, suffix)
    return IngestedDocument(
        text=text,
        source_format=IngestFormat.IMAGE,
        filename=filename,
        ocr_confidence=confidence,
        engine="tesseract",
        scanned=True,
    )


def _ingest_text(data: bytes, filename: str | None) -> IngestedDocument:
    """Decode a UTF-8 text upload."""
    if b"\x00" in data:
        raise IngestionError("upload is binary and is not a supported PDF/image")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IngestionError(f"text upload is not valid UTF-8: {exc}") from exc
    if not text.strip():
        raise IngestionError("uploaded text is empty")
    return IngestedDocument(
        text=text,
        source_format=IngestFormat.TEXT,
        filename=filename,
        engine="utf-8",
    )


def ingest_document(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> IngestedDocument:
    """Turn uploaded bytes into text plus OCR confidence.

    Args:
        data: Raw upload bytes.
        filename: Original filename, used for format hints and provenance.
        content_type: Uploaded MIME type, used as a secondary format hint.

    Returns:
        The validated ingested document.

    Raises:
        IngestionError: If the upload is empty, corrupt, unsupported or cannot
            be turned into non-empty text.
    """
    if not data:
        raise IngestionError("uploaded file is empty")
    source_format = _detect_format(data, filename=filename, content_type=content_type)
    if source_format is IngestFormat.PDF:
        return _ingest_pdf(data, filename)
    if source_format is IngestFormat.IMAGE:
        return _ingest_image(data, filename)
    return _ingest_text(data, filename)


def ingest_path(path: Path) -> IngestedDocument:
    """Ingest one file from disk (convenience for scripts and CLI use)."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"could not read {path}: {exc}") from exc
    return ingest_document(data, filename=path.name)


__all__ = [
    "IngestFormat",
    "IngestedDocument",
    "IngestionError",
    "detect_language",
    "ingest_document",
    "ingest_path",
]
