from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Optional
import os
import sys

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ipynb"))
from noc_recommender import NocRecommender, TfidfRecommender  # noqa: E402

DATASET = ROOT / "dataset" / "noc_2021_version_1.0_-_elements (1).csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"
frontend_files = StaticFiles(directory=FRONTEND_DIST, html=True, check_dir=False)
MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 100_000
inference_lock = Lock()
app = FastAPI(title="NOC Career Mapper", docs_url=None, redoc_url=None)


def load_occupations():
    df = pd.read_csv(DATASET, dtype=str, encoding="utf-8-sig").rename(columns={
        "Code - NOC 2021 V1.0": "noc_code",
        "Class title": "title",
        "Element Type Label English": "element_type",
        "Element Description English": "text",
    })
    df["text"] = df["text"].str.strip()
    df = df.drop_duplicates(subset=["noc_code", "element_type", "text"])
    df = df[df["text"] != "This group performs some or all of the following duties:"]
    type_cols = {
        "Main duties": "main_duties",
        "Illustrative example(s)": "illustrative_examples",
        "All examples": "all_examples",
        "Inclusion(s)": "inclusions",
        "Exclusion(s)": "exclusions",
        "Employment requirements": "employment_requirements",
        "Additional information": "additional_information",
    }
    lists = {"main_duties", "illustrative_examples", "all_examples", "inclusions", "exclusions"}
    wide = (
        df.groupby(["noc_code", "title", "element_type"])["text"]
        .agg(list)
        .unstack("element_type")
        .rename(columns=type_cols)
        .reindex(columns=list(type_cols.values()))
    )
    for column in wide.columns:
        separator = "; " if column in lists else " "
        wide[column] = wide[column].apply(
            lambda value: separator.join(dict.fromkeys(value)) if isinstance(value, list) else ""
        )
    noc = wide.reset_index()
    noc["job_text"] = noc.apply(
        lambda row: ". ".join(part for part in [
            row["title"], row["main_duties"], row["illustrative_examples"],
            row["inclusions"], row["all_examples"],
        ] if part),
        axis=1,
    )
    return noc


@lru_cache(maxsize=1)
def get_recommender():
    mode = os.environ.get("NOC_RECOMMENDER_MODE", "hybrid")
    if mode == "tfidf":
        return TfidfRecommender(load_occupations())
    if mode == "hybrid":
        return NocRecommender(load_occupations())
    raise ValueError(f"Unknown NOC_RECOMMENDER_MODE: {mode!r}; expected 'hybrid' or 'tfidf'.")


def rank_resume(text):
    with inference_lock:
        recommender = get_recommender()
        if isinstance(recommender, NocRecommender):
            results = recommender.recommend(text, top_n=5, penalty=0.25)
        else:
            results = recommender.recommend(text, top_n=5)
    return results[["noc_code", "title", "illustrative_examples", "employment_requirements", "score"]].to_dict("records")


def extract_pdf(data):
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(status_code=422, detail="Please upload a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise HTTPException(status_code=422, detail="Password-protected PDFs are not supported.")
        if len(reader.pages) > 30:
            raise HTTPException(status_code=422, detail="Please upload a PDF with 30 pages or fewer.")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except (PdfReadError, UnicodeDecodeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail="Could not read this PDF. Please try another file.") from exc


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/recommendations")
async def recommendations(
    text: str = Form(default=""),
    file: Optional[UploadFile] = File(default=None),
):
    if file is not None and text.strip():
        raise HTTPException(status_code=422, detail="Provide either resume text or a PDF, not both.")
    if file is not None:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail="Please upload a PDF file.")
        data = await file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="The PDF must be 5 MB or smaller.")
        text = await run_in_threadpool(extract_pdf, data)
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Resume text must be 100,000 characters or fewer.")
    if len(text.strip()) < 40:
        raise HTTPException(
            status_code=422,
            detail="Please provide at least 40 characters of readable resume text. Scanned PDFs may need OCR.",
        )
    return {"results": await run_in_threadpool(rank_resume, text)}


@app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
async def frontend(path: str, request: Request):
    if path == "api" or path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not Found")
    if not (FRONTEND_DIST / "index.html").is_file():
        raise HTTPException(
            status_code=503,
            detail="Frontend build not found. Run npm run build in the frontend folder.",
        )
    return await frontend_files.get_response(path, request.scope)
