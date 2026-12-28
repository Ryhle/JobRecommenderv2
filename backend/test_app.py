from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastapi.staticfiles import StaticFiles
from PyPDF2 import PdfWriter
from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject
from sklearn.metrics.pairwise import cosine_similarity

import backend.app as api
from noc_recommender import clean_resume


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


def test_frontend_and_api_share_server(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<html>Career Mapper</html>", encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "app.js").write_text("console.log('app');", encoding="utf-8")
    monkeypatch.setattr(api, "FRONTEND_DIST", tmp_path)
    monkeypatch.setattr(api, "frontend_files", StaticFiles(directory=tmp_path, html=True))

    assert client.get("/").text == "<html>Career Mapper</html>"
    assert client.head("/").status_code == 200
    assert client.get("/assets/app.js").text == "console.log('app');"
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/unknown").status_code == 404


def test_missing_frontend_build_reports_error_without_breaking_api(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "FRONTEND_DIST", tmp_path / "missing")

    response = client.get("/")
    assert response.status_code == 503
    assert "npm run build" in response.json()["detail"]
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/unknown").status_code == 404


def test_tfidf_mode_returns_notebook_baseline_results(monkeypatch):
    monkeypatch.setenv("NOC_RECOMMENDER_MODE", "tfidf")
    api.get_recommender.cache_clear()
    try:
        text = "Data analyst using Python and SQL to analyze data and create reports."
        response = client.post("/api/recommendations", data={"text": text})
        assert response.status_code == 200
        results = response.json()["results"]
        recommender = api.get_recommender()
        scores = cosine_similarity(
            recommender.tfidf.transform([clean_resume(text)]), recommender.tfidf_matrix
        )[0]
        expected = recommender.noc.iloc[scores.argsort()[-5:][::-1]]["noc_code"].tolist()
        assert [result["noc_code"] for result in results] == expected
        assert len(results) == 5
    finally:
        api.get_recommender.cache_clear()


def test_invalid_recommender_mode_fails_explicitly(monkeypatch):
    monkeypatch.setenv("NOC_RECOMMENDER_MODE", "invalid")
    api.get_recommender.cache_clear()
    try:
        import pytest

        with pytest.raises(ValueError, match="Unknown NOC_RECOMMENDER_MODE"):
            api.get_recommender()
    finally:
        api.get_recommender.cache_clear()
