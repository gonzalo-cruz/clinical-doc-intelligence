"""Tests for the optional PDF/OCR ingestion front-end (V2-09)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.conformal.quality import quality_signals
from cdi.extract import Language
from cdi.ingest import (
    IngestFormat,
    IngestionError,
    detect_language,
    ingest_document,
    ingest_path,
)

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")
PDF = FIXTURES / "scanned_discharge_summary_es.pdf"


def test_synthetic_scanned_pdf_extracts_text_and_ocr_confidence() -> None:
    """The offline scanned PDF fixture yields its text layer and confidence."""
    document = ingest_path(PDF)

    assert document.source_format is IngestFormat.PDF
    assert document.engine == "stdlib-pdf"
    assert document.pages == 1
    assert document.scanned is True
    assert document.ocr_confidence == pytest.approx(0.93)
    assert document.text.strip() == TEXT.strip()


def test_text_upload_is_decoded_without_ocr_confidence() -> None:
    """Plain text needs no OCR and carries no confidence penalty."""
    document = ingest_document(
        "Paciente: Lucía García Ruiz\n".encode(),
        filename="note.txt",
        content_type="text/plain",
    )

    assert document.source_format is IngestFormat.TEXT
    assert document.ocr_confidence is None
    assert document.scanned is False
    assert document.text == "Paciente: Lucía García Ruiz\n"


def test_corrupt_and_empty_uploads_fail_loudly() -> None:
    """Empty or truncated uploads are 422-material, never silent empty text."""
    with pytest.raises(IngestionError, match="empty"):
        ingest_document(b"", filename="empty.pdf")
    with pytest.raises(IngestionError, match="header"):
        ingest_document(b"not a pdf", filename="broken.pdf")
    with pytest.raises(IngestionError, match="truncated"):
        ingest_document(b"%PDF-1.4\n1 0 obj\n", filename="broken.pdf")


def test_language_detection_handles_prose_fixture() -> None:
    """Headerless Spanish prose is detected without a Synthea title line."""
    assert detect_language(TEXT) is Language.ES
    assert (
        detect_language("Patient: John Doe. Discharge summary: hypertension.")
        is Language.EN
    )


def test_ocr_confidence_feeds_the_template_free_quality_proxy() -> None:
    """Low OCR confidence raises OCR noise and lowers the quality score."""
    clean = quality_signals(TEXT, Language.ES, ocr_confidence=1.0)
    low = quality_signals(TEXT, Language.ES, ocr_confidence=0.2)
    native = quality_signals(TEXT, Language.ES)

    assert native.ocr_confidence is None
    assert native.score == pytest.approx(clean.score)
    assert low.ocr_confidence == pytest.approx(0.2)
    assert low.ocr_noise >= 0.8
    assert low.score < clean.score
