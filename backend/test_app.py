from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PyPDF2 import PdfWriter
from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject

import backend.app as api


client = TestClient(api.app)
RESULT = [{
    "noc_code": "00010",
    "title": "Legislators",
    "illustrative_examples": "mayor",
    "employment_requirements": "Election is required.",
    "score": 1.2,
}]


def text_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=400)
    page = writer.pages[-1]
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 300 Td (Experience: analyzed data and created reports using Python.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_text_resume():
    with patch.object(api, "rank_resume", return_value=RESULT) as rank:
        response = client.post("/api/recommendations", data={"text": "Analyzed financial data and created reports for clients."})
    assert response.status_code == 200
    assert response.json() == {"results": RESULT}
    rank.assert_called_once_with("Analyzed financial data and created reports for clients.")


def test_pdf_resume():
    with patch.object(api, "rank_resume", return_value=RESULT) as rank:
        response = client.post("/api/recommendations", files={"file": ("resume.pdf", text_pdf(), "application/pdf")})
    assert response.status_code == 200
    assert response.json() == {"results": RESULT}
    assert "analyzed data" in rank.call_args.args[0]


def test_invalid_inputs_are_rejected_before_inference():
    with patch.object(api, "rank_resume") as rank:
        assert client.post("/api/recommendations", data={"text": "short"}).status_code == 422
        assert client.post("/api/recommendations", files={"file": ("resume.pdf", b"not a pdf", "application/pdf")}).status_code == 422
        assert client.post("/api/recommendations", files={"file": ("resume.txt", b"some text", "text/plain")}).status_code == 422
        assert client.post("/api/recommendations", data={"text": "x" * 100_001}).status_code == 413
        assert client.post("/api/recommendations", files={"file": ("large.pdf", b"x" * (api.MAX_PDF_BYTES + 1), "application/pdf")}).status_code == 413
        assert client.post("/api/recommendations", data={"text": "x" * 40}, files={"file": ("resume.pdf", text_pdf(), "application/pdf")}).status_code == 422
    rank.assert_not_called()


def test_scanned_or_empty_pdf_explains_ocr():
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=400)
    output = BytesIO()
    writer.write(output)
    response = client.post("/api/recommendations", files={"file": ("scan.pdf", output.getvalue(), "application/pdf")})
    assert response.status_code == 422
    assert "OCR" in response.json()["detail"]
