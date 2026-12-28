"""Hybrid (sentence-embedding + TF-IDF) resume -> NOC recommender."""
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Kaggle resume-dataset category -> plausible NOC 2021 unit groups (hand curated)
CATEGORY_NOC = {
    "INFORMATION-TECHNOLOGY": "20012 21211 21222 21223 21230 21231 21232 21233 21234 22220 22221 22222",
    "BUSINESS-DEVELOPMENT": "10022 11201 11202 41402 60010 64101 62100",
    "FINANCE": "10010 10020 10021 11100 11101 11102 11103 11109 12202 41401 63102",
    "ADVOCATE": "41100 41101 42200 13111",
    "ACCOUNTANT": "11100 11109 12200 14200",
    "ENGINEERING": "20010 21231 21300 21301 21310 21311 21320 21321 21322 21330 21331 21332 21390 21399 22300 22301 22302 22310",
    "CHEF": "60030 62020 62200 63200 63202",
    "AVIATION": "22313 64311 72404 72600 72601 74202 93200",
    "FITNESS": "50012 53200 53201 53202 54100 41406 64322",
    "SALES": "60010 60020 62010 62100 62101 63101 63102 64100 64101 65100 65109",
    "BANKING": "10021 11100 11101 11102 11103 14201 63102 64400",
    "HEALTHCARE": "12111 30010 31102 31120 31121 31200 31202 31203 31204 31209 31300 31301 31302 31303 32101 32102 32103 32109 32111 32120 32121 32122 32124 32129 32201 33100 33101 33102 33103 33109 41301",
    "CONSULTANT": "11200 11201 11202 41400 41402 41403 41404 41405",
    "CONSTRUCTION": "22233 22303 70010 72011 72012 72013 72014 72200 72201 72202 72300 72310 72320 75110",
    "PUBLIC-RELATIONS": "10022 11202 51110 51120",
    "HR": "10011 11200 12101 14102",
    "DESIGNER": "21233 22211 52111 52120 52121 53123",
    "ARTS": "50011 51120 51122 52120 53110 53111 53120 53121 53122 53124",
    "TEACHER": "41200 41210 41220 41221 42202 42203 43109 54100",
    "APPAREL": "53123 53125 64200 92015 94130 94133 95105",
    "DIGITAL-MEDIA": "21233 21234 50011 51110 51120 52110 52112 52113 52114 52120 53110 53111",
    "AGRICULTURE": "21112 22111 22114 80020 80021 82030 82031 84120 85100 85101 85102 85103",
    "AUTOMOBILE": "72410 72411 72423 74203 92020 94200",
    "BPO": "13110 14101 14110 14111 14200 14202 14301 62023 64400 64409",
}
CATEGORY_NOC = {k: set(v.split()) for k, v in CATEGORY_NOC.items()}

# Experience and skills count most; education, header and contact details least
SECTION_WEIGHTS = {
    "experience": 1.0,
    "skills": 1.0,
    "summary": 0.8,
    "education": 0.3,
    "other": 0.3,
    "header": 0.3,
}

_HEADINGS = {
    "experience": ["work history", "professional experience", "work experience", "relevant experience",
                   "experience", "employment history", "career overview", "professional background", "employment"],
    "skills": ["skills", "technical skills", "core qualifications", "qualifications", "highlights",
               "areas of expertise", "core competencies", "competencies", "key skills", "skill highlights",
               "professional skills", "skills summary"],
    "summary": ["professional summary", "summary", "career summary", "objective", "career objective", "profile",
                "professional profile", "executive profile", "career focus", "summary of qualifications"],
    "education": ["education and training", "education", "training", "certifications", "certification",
                  "accreditations", "professional affiliations", "affiliations", "licenses"],
    "other": ["additional information", "interests", "references", "awards", "accomplishments", "languages",
              "personal information", "activities", "publications"],
}
_HEAD2SEC = {h: s for s, hs in _HEADINGS.items() for h in hs}
_HEAD_RE = re.compile(
    r"(?:^|(?<=\n)|(?<=\s\s))(?P<h>"
    + "|".join(sorted(map(re.escape, _HEAD2SEC), key=len, reverse=True))
    + r")\s*(?::|(?=\s\s)|(?=\n)|$)",
    re.I,
)

_EDU_RES = [
    (5, re.compile(r"\bph\.?\s?d\b|doctorate|doctoral|\bd\.?phil\b", re.I)),
    (4, re.compile(r"\bmaster'?s?\b|\bMBA\b|\bM\.S\.|\bM\.?Sc\b|\bM\.A\.|\bM\.?Eng\b|\bM\.?Ed\b|\bMFA\b")),
    (3, re.compile(r"\bbachelor'?s?\b|baccalaureate|\bB\.S\.|\bB\.A\.|\bBSc\b|\bBBA\b|\bB\.?Eng\b|\bB\.?Comm?\b"
                   r"|\bB[SA]\b(?=\s*[:\-,]|\s+in\b|\s+degree)", re.I)),
    (2, re.compile(r"\bassociate'?s?\b|\bA\.A\.S?\b|college diploma|\bdiploma\b|vocational|trade school"
                   r"|apprenticeship|technical (school|college)", re.I)),
    (1, re.compile(r"high school|secondary school|\bGED\b", re.I)),
]
_NOC_EDU_RES = [
    (5, re.compile(r"doctorate|doctoral|ph\.?d", re.I)),
    (4, re.compile(r"master'?s", re.I)),
    (3, re.compile(r"bachelor|university|degree", re.I)),
    (2, re.compile(r"college|diploma|apprenticeship|trade|certificate|program", re.I)),
    (1, re.compile(r"secondary school|high school", re.I)),
]
_SOFT = re.compile(r"may be required|asset|preferred|not required", re.I)


def clean_resume(text):
    """Strip non-ASCII PDF artefacts, emails, URLs and phone numbers."""
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    return re.sub(r"\S+@\S+|\S*linkedin\S*|https?://\S+|www\.\S+|[\d\-\(\)\+]{7,}", " ", text)


def parse_sections(text):
    """Split a resume into (section, text) pairs using common heading names."""
    marks = [(m.start(), m.end(), _HEAD2SEC[m.group("h").lower()]) for m in _HEAD_RE.finditer(text)]
    if not marks:
        return [("header", text)]
    out = [("header", text[: marks[0][0]])]
    for i, (_, end, sec) in enumerate(marks):
        stop = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        out.append((sec, text[end:stop]))
    return [(s, t) for s, t in out if t.strip()]


def chunk_text(text, min_words=12, max_words=60):
    pieces = re.split(r"(?<=[.!?])\s+|\s{3,}|\n+|[\u2022\u00b7\u25aa\u25cf]", text)
    chunks, cur = [], []
    for p in (p.strip() for p in pieces):
        if not p:
            continue
        cur.extend(p.split())
        if len(cur) >= min_words:
            chunks.append(" ".join(cur[:max_words]))
            cur = []
    if len(cur) >= 3:
        chunks.append(" ".join(cur))
    return chunks


def chunk_resume(text, max_chunks=60):
    """Return (chunks, weights, sections) for a cleaned resume."""
    chunks, weights, secs = [], [], []
    for sec, body in parse_sections(text):
        for c in chunk_text(body):
            chunks.append(c)
            weights.append(SECTION_WEIGHTS[sec])
            secs.append(sec)
    if not chunks:
        chunks, weights, secs = [" ".join(text.split()[:60]) or "empty"], [1.0], ["header"]
    return chunks[:max_chunks], np.array(weights[:max_chunks]), secs[:max_chunks]


def detect_education(text):
    """Highest education level found (0 unknown, 1 secondary ... 5 doctorate)."""
    sections = dict(parse_sections(text)[::-1])  # last occurrence wins; fine for the education block
    scope = sections.get("education") or text
    scope = re.sub(r"high school diploma", "high school", scope, flags=re.I)
    for level, rx in _EDU_RES:
        if rx.search(scope):
            return level
    return 0


def required_education(requirements):
    """Education level the NOC group usually requires (0 when not stated)."""
    level = 0
    for sent in re.split(r"(?<=[.!?])\s+", requirements):
        if "required" not in sent or _SOFT.search(sent):
            continue
        found = [lv for lv, rx in _NOC_EDU_RES if rx.search(sent)]
        if found:
            level = max(level, min(found))  # "X or Y is required": the lower alternative suffices
    return level


def zscore(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


class NocRecommender:
    def __init__(self, noc, model_name=None, device=None):
        from sentence_transformers import SentenceTransformer

        self.noc = noc.reset_index(drop=True)
        self.codes = self.noc["noc_code"].to_numpy()
        use_local_model = model_name is None
        if use_local_model:
            model_path = Path(__file__).resolve().parent.parent / "models" / "all-mpnet-base-v2"
            if not model_path.is_dir():
                raise FileNotFoundError(f"Local sentence-transformer model not found: {model_path}")
            model_name = str(model_path)
        self.model = SentenceTransformer(
            model_name, device=device, token=False, local_files_only=use_local_model
        )
        self.model.max_seq_length = 384
        duty = (self.noc["title"] + ". " + self.noc["main_duties"]).tolist()
        names = (self.noc["title"] + ". " + self.noc["illustrative_examples"] + "; "
                 + self.noc["inclusions"] + "; " + self.noc["all_examples"]).tolist()
        self.duty_emb = self.encode(duty)
        self.name_emb = self.encode(names)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.tfidf_matrix = self.tfidf.fit_transform(self.noc["job_text"])
        self.req_edu = np.array([required_education(t) for t in self.noc["employment_requirements"]])

    def encode(self, texts, batch_size=64):
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def prepare(self, raw_texts):
        """Clean, section and chunk resumes, then embed every chunk in one batch."""
        docs = []
        for raw in raw_texts:
            text = clean_resume(raw)
            chunks, w, secs = chunk_resume(text)
            docs.append({"text": text, "chunks": chunks, "w": w, "secs": secs, "edu": detect_education(text)})
        flat = [c for d in docs for c in d["chunks"]]
        emb = self.encode(flat, batch_size=128)
        pos = 0
        for d in docs:
            n = len(d["chunks"])
            d["emb"] = emb[pos:pos + n]
            pos += n
        return docs

    def embedding_scores(self, doc, k=3, name_weight=0.3):
        """Weighted mean of each occupation's top-k chunk similarities."""
        sim = (1 - name_weight) * doc["emb"] @ self.duty_emb.T + name_weight * doc["emb"] @ self.name_emb.T
        sim = sim * (doc["w"] / doc["w"].max())[:, None]
        k = min(k, sim.shape[0])
        return np.sort(sim, axis=0)[-k:].mean(axis=0)

    def tfidf_scores(self, doc):
        """TF-IDF similarity where each section's vector is scaled by its weight."""
        vec = 0
        for sec in set(doc["secs"]):
            body = " ".join(c for c, s in zip(doc["chunks"], doc["secs"]) if s == sec)
            vec = vec + SECTION_WEIGHTS[sec] * self.tfidf.transform([body])
        return (self.tfidf_matrix @ vec.T).toarray().ravel() / (np.sqrt(vec.multiply(vec).sum()) + 1e-9)

    def education_gap(self, doc):
        if doc["edu"] == 0:
            return np.zeros(len(self.codes))
        return np.clip(self.req_edu - doc["edu"], 0, None).astype(float)

    @staticmethod
    def combine(emb, tf, gap, alpha=0.6, penalty=0.0):
        return alpha * zscore(emb) + (1 - alpha) * zscore(tf) - penalty * gap

    def recommend(self, raw_text, top_n=5, alpha=0.6, k=3, name_weight=0.3, penalty=0.5):
        doc = self.prepare([raw_text])[0]
        score = self.combine(self.embedding_scores(doc, k, name_weight), self.tfidf_scores(doc),
                             self.education_gap(doc), alpha, penalty)
        top = np.argsort(score)[::-1][:top_n]
        out = self.noc.iloc[top][["noc_code", "title", "illustrative_examples", "employment_requirements"]].copy()
        out["score"] = score[top].round(3)
        out["required_edu"] = self.req_edu[top]
        out.attrs["detected_education"] = doc["edu"]
        return out


class TfidfRecommender:
    """Whole-resume TF-IDF baseline used in the notebook evaluation."""

    def __init__(self, noc):
        self.noc = noc.reset_index(drop=True)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.tfidf_matrix = self.tfidf.fit_transform(self.noc["job_text"])

    def recommend(self, raw_text, top_n=5):
        resume = self.tfidf.transform([clean_resume(raw_text)])
        score = (self.tfidf_matrix @ resume.T).toarray().ravel()
        top = np.argsort(score)[::-1][:top_n]
        out = self.noc.iloc[top][["noc_code", "title", "illustrative_examples", "employment_requirements"]].copy()
        out["score"] = score[top].round(3)
        return out


def evaluate(score_matrix, labels, codes, ks=(1, 3, 5, 10)):
    """Hit@k and MRR where a hit is any top-k NOC code inside the label's mapped set."""
    order = np.argsort(-score_matrix, axis=1)
    hits = {k: 0 for k in ks}
    rr = 0.0
    for row, lab in zip(order, labels):
        good = CATEGORY_NOC[lab]
        ranked = [codes[i] in good for i in row]
        first = next((r for r, g in enumerate(ranked, 1) if g), None)
        if first:
            rr += 1 / first
        for k in ks:
            hits[k] += any(ranked[:k])
    n = len(labels)
    res = {f"hit@{k}": round(v / n, 3) for k, v in hits.items()}
    res["mrr"] = round(rr / n, 3)
    return res
